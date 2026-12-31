// patch_align.cpp
//
// Finds every pair of overlapping patches in a directory and, for each, the 2D
// rigid transform (rotation + translation) that aligns their (ux,uy) systems.
//
// Build:  g++ -O3 -march=native -std=c++17 -fopenmp-simd -pthread patch_align.cpp -o patch_align
// Usage:  patch_align DIR threshold rel.csv [OUTDIR] [options]   (run without arguments for the options)
//
// DIR holds files named patch_<N>.bin. Each unordered pair is checked once,
// with N < M. Pairs that overlap give one CSV row (no header):
//
//         M,N,score,overlap,a,b,c,d,e,f,flipped   <- NOTE: M (the larger number) comes first
//
// overlap is the area of surface the two patches share, in square volume units.
// The transform maps patch M's 2D coordinates into patch N's:
//         uxN = a*uxM + b*uyM + c
//         uyN = d*uxM + e*uyM + f
// With --svg, a..f are in SVG/canvas/PDF order instead:
//         uxN = a*uxM + c*uyM + e,   uyN = b*uxM + d*uyM + f
// flipped is 1 if M only aligns with N when M is turned over (mirrored in 2D),
// otherwise 0. The flip is already included in a..f (a*e - b*d is then -1, not
// +1), so the formulas above apply unchanged either way.
// Pairs that do not overlap have no row.
//
// WITH OUTDIR, the program then chooses which patches to flip so that as few
// rows as possible are flips, and writes every patch to OUTDIR under its own
// name, flipped where chosen. rel.csv then describes the patches in OUTDIR, not
// those in DIR. Flipping a patch means ux -> -ux for every point; uy and the 3D
// position are unchanged. DIR is never modified.
// WITHOUT OUTDIR, nothing is flipped and rel.csv describes DIR.
//
// Rows are written to rel.csv.partial, which is renamed to rel.csv when all
// other output is complete.
// Exit:   0 = complete, 1 = usage/fatal error, 3 = complete, but some files
//         were unreadable and were skipped
//
// FINDING THE PAIRS
//  1. Every file is read once and summarised as a bounding box plus up to 32
//     small boxes that follow the surface (about 400 bytes per patch).
//  2. Patches are sorted along a space-filling (Morton) curve, with a tree of
//     bounding boxes over them. Each patch queries the tree for possible
//     partners, and the small boxes rule out most of those. No files are opened
//     here, and the boxes are conservative: they never reject a true overlap.
//  3. The surviving pairs are aligned. Working in Morton order keeps the patches
//     that are needed together in a fixed-size memory cache.
//
// ALIGNING A PAIR (A = patch N, B = patch M)
//  1. At every vertex, fit the local tangent map J = d(vx,vy,vz)/d(ux,uy) from
//     its nearest neighbours in UV. (Neighbours are taken in UV, not 3D, so
//     nearby wraps/sheets of the same patch are never mixed together.)
//  2. For each vertex of B, find the closest place on A's *surface*, not just
//     its closest vertex. This gives a sub-grid pair (uvB -> uvA). It is kept
//     if the surface distance is <= threshold and the surfaces are roughly
//     parallel there (patches that merely cross do not count as overlapping).
//     Large overlaps use an evenly spread sample of about 2000 vertices.
//  3. Robustly find the rotation + translation which maximises the score below
//     (RANSAC, then least squares on the inliers, repeated to convergence).
//     Points where the surfaces have opposite handedness are fitted separately,
//     with B mirrored, and whichever fit scores higher is reported.
//
// SCORE
//     score = mean over all overlapping pairs of points of max(0, 1 - (r/tol)^2)
//  r is how far apart the transform leaves the pair, measured along the surface
//  in volume units. tol is the threshold unless --uvtol is given.
//  1 = every pair coincides; 0 = no pair lands within tol.
//
// OVERLAP AREA
//  Each vertex of B stands for a patch of surface: its Voronoi cell in UV, cut
//  off at the edge of the patch, converted to 3D area by J. The overlap is the
//  total for the vertices of B that lie on A. It covers everything within the
//  threshold, whether or not the transform fits well there.
//
// CHOOSING THE FLIPS
//  Each row says whether its two patches should face the same way or opposite
//  ways. Where rows contradict each other some flips must remain, and finding
//  the fewest is a hard problem (it is equivalent to max-cut), so it is solved
//  by a strong heuristic search:
//   1. Start from a spanning tree of the most trustworthy rows: those which agree
//      with the others in the triangles they belong to, then by score.
//   2. Domain moves: for random spanning trees, evaluate flipping every subtree
//      at once and apply those that help. These correct whole domains.
//   3. Local moves: starting from each remaining flip, grow a small region patch
//      by patch, and keep it if it helps (Kernighan-Lin).
//   4. Repeat 3 from random disturbances around the remaining flips.
//  The number of flips always comes first. Between solutions with the same
//  number, it prefers the remaining flips to be the rows with low scores.

// GCC on Windows (Cygwin, MinGW) can generate AVX code that crashes: AVX values
// kept on the stack must be 32- or 64-byte aligned, but 64-bit Windows only
// guarantees 16 (GCC bug 54412). -march=native turns AVX on, so turn it off here.
// This must come before every #include.
#if (defined(__CYGWIN__) || defined(__MINGW32__)) && defined(__GNUC__) && !defined(__clang__) && defined(__AVX__)
#pragma GCC target("no-avx")
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#pragma pack(push, 1)
typedef struct {
    float ux, uy, vx, vy, vz;
} gridPointStruct;
#pragma pack(pop)
static_assert(sizeof(gridPointStruct) == 20, "gridPointStruct must be 20 bytes");

// ---------------------------------------------------------------- constants
static const int    UV_NEIGHBOURS   = 8;     // used to fit each tangent map
static const int    CANDIDATES      = 8;     // A vertices tried per B vertex
static const double MIN_NORMAL_COS  = 0.7;   // ~45 degrees
static const double MAX_LATERAL     = 0.75;  // x median neighbour distance
static const size_t MIN_PAIRS       = 10;
static const size_t ENOUGH_PAIRS    = 2000;  // stop matching points once this many are found
static const int    RANSAC_ITERS    = 4000;
static const int    RANSAC_MIN      = 100;
static const size_t RANSAC_SAMPLE   = 1000;
static const int    LEAF_LEVELS     = 5;     // up to 2^5 = 32 small boxes per patch

// ------------------------------------------------------------ small vectors
struct V2 { double x, y; };
struct V2f { float x, y; operator V2() const { return {x, y}; } };
struct V3 { double x, y, z; };
struct F3 {  // compact storage
    float x = 0, y = 0, z = 0;
    F3() = default;
    F3(V3 a) : x((float)a.x), y((float)a.y), z((float)a.z) {}
    operator V3() const { return {x, y, z}; }
};
static V2 operator-(V2 a, V2 b) { return {a.x - b.x, a.y - b.y}; }
static V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static V3 operator*(V3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static double dot(V2 a, V2 b) { return a.x * b.x + a.y * b.y; }
static double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static V3 cross(V3 a, V3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

template <class T> static T median(std::vector<T> v) {
    if (v.empty()) return T(0);
    auto m = v.begin() + v.size() / 2;
    std::nth_element(v.begin(), m, v.end());
    return *m;
}

// ------------------------------------------------------------------- boxes
struct Box {
    float lo[3], hi[3];
    Box() { for (int d = 0; d < 3; d++) { lo[d] = INFINITY; hi[d] = -INFINITY; } }
    void add(const std::array<float, 3>& p) {
        for (int d = 0; d < 3; d++) { lo[d] = std::min(lo[d], p[d]); hi[d] = std::max(hi[d], p[d]); }
    }
    void add(const Box& b) {
        for (int d = 0; d < 3; d++) { lo[d] = std::min(lo[d], b.lo[d]); hi[d] = std::max(hi[d], b.hi[d]); }
    }
    bool contains(const std::array<float, 3>& p) const {
        return p[0] >= lo[0] && p[0] <= hi[0] && p[1] >= lo[1] && p[1] <= hi[1] && p[2] >= lo[2] && p[2] <= hi[2];
    }
    bool meets(const Box& b) const {
        return lo[0] <= b.hi[0] && hi[0] >= b.lo[0] && lo[1] <= b.hi[1] && hi[1] >= b.lo[1] &&
               lo[2] <= b.hi[2] && hi[2] >= b.lo[2];
    }
    Box grown(float r) const {  // rounded outwards
        Box b;
        for (int d = 0; d < 3; d++) {
            b.lo[d] = std::nextafter(lo[d] - r, -INFINITY);
            b.hi[d] = std::nextafter(hi[d] + r, INFINITY);
        }
        return b;
    }
};

// ----------------------------------------------------------------- kd-tree
// Points are stored in tree order; `order[i]` is the original index of point i.
template <int D> class KdTree {
public:
    using P = std::array<float, D>;
    struct Hit { double d2; int i; bool operator<(const Hit& o) const { return d2 < o.d2; } };
    std::vector<P> p;
    std::vector<int> order;

    void build(const std::vector<P>& src) {
        order.resize(src.size());
        ax.assign(src.size(), 0);
        std::iota(order.begin(), order.end(), 0);
        split(src, 0, (int)src.size());
        p.resize(src.size());
        for (size_t i = 0; i < src.size(); i++) p[i] = src[order[i]];
    }
    // up to k nearest points with squared distance < maxD2, closest first
    void knn(const P& q, int k, double maxD2, std::vector<Hit>& out) const {
        out.clear();
        search(q, k, maxD2, 0, (int)p.size(), out);
        std::sort_heap(out.begin(), out.end());
    }

private:
    static const int BUCKET = 8;
    std::vector<unsigned char> ax;

    void split(const std::vector<P>& s, int lo, int hi) {
        if (hi - lo <= BUCKET) return;
        P mn = s[order[lo]], mx = mn;
        for (int i = lo + 1; i < hi; i++)
            for (int d = 0; d < D; d++) {
                mn[d] = std::min(mn[d], s[order[i]][d]);
                mx[d] = std::max(mx[d], s[order[i]][d]);
            }
        int a = 0;
        for (int d = 1; d < D; d++) if (mx[d] - mn[d] > mx[a] - mn[a]) a = d;
        int m = lo + (hi - lo) / 2;
        std::nth_element(order.begin() + lo, order.begin() + m, order.begin() + hi,
                         [&](int i, int j) { return s[i][a] < s[j][a]; });
        ax[m] = (unsigned char)a;
        split(s, lo, m);
        split(s, m + 1, hi);
    }
    void visit(const P& q, int k, double maxD2, int i, std::vector<Hit>& h) const {
        double d2 = 0;
        for (int d = 0; d < D; d++) { double t = (double)q[d] - p[i][d]; d2 += t * t; }
        if (d2 >= maxD2) return;
        if ((int)h.size() < k) {
            h.push_back({d2, i});
            std::push_heap(h.begin(), h.end());
        } else if (d2 < h.front().d2) {
            std::pop_heap(h.begin(), h.end());
            h.back() = {d2, i};
            std::push_heap(h.begin(), h.end());
        }
    }
    void search(const P& q, int k, double maxD2, int lo, int hi, std::vector<Hit>& h) const {
        if (hi - lo <= BUCKET) {
            for (int i = lo; i < hi; i++) visit(q, k, maxD2, i, h);
            return;
        }
        int m = lo + (hi - lo) / 2;
        double t = (double)q[ax[m]] - p[m][ax[m]];
        bool left = t < 0;
        search(q, k, maxD2, left ? lo : m + 1, left ? m : hi, h);
        if (t * t < ((int)h.size() < k ? maxD2 : h.front().d2)) {
            visit(q, k, maxD2, m, h);
            search(q, k, maxD2, left ? m + 1 : lo, left ? hi : m, h);
        }
    }
};

// ------------------------------------------------------------------- patch
struct Tangent {
    F3 ju, jv;             // dP/du, dP/dv
    F3 n;                  // unit normal
    float maxLateral = 0;  // how far (in UV) this tangent may be used
    float reach = -1;      // no point further than this from the vertex can match it
    float area = 0;        // 3D surface area this vertex stands for
    // At the edge of a patch: the direction (in UV) of the empty side, and half
    // the angle it spans. In units of pi/32767; gapHalf = 0 inside the patch.
    int16_t gapDir = 0, gapHalf = 0;
    bool ok() const { return reach >= 0; }
};

// A run of neighbouring vertices in kd-tree order.
struct Block {
    int lo, hi;
    Box box;   // of the usable vertices
    Box zone;  // everything that could match them
};

struct Patch {
    KdTree<3> tree;        // 3D positions
    std::vector<V2f> uv;   // same order as tree.p
    std::vector<Tangent> tan;
    std::vector<Block> blocks;
    float reach = 0;       // largest vertex reach
    size_t filePoints = 0; // including invalid points
    Box box;               // of the vertices
    size_t size() const { return uv.size(); }
    V3 pos(size_t i) const { return {tree.p[i][0], tree.p[i][1], tree.p[i][2]}; }
    size_t bytes() const {
        return sizeof(Patch) + size() * (sizeof(V2f) + sizeof(Tangent) + sizeof(tree.p[0]) + 1) +
               blocks.size() * sizeof(Block);
    }
};

static const double PI = 3.14159265358979323846;

// Area in UV of the Voronoi cell of a vertex, given the offsets to its nearest
// neighbours. If they leave one side empty, the vertex is on the edge of the
// patch: the cell stops there, and the empty side is recorded in t.
static double cellArea(const V2* nb, int count, Tangent& t) {
    V2 poly[32], tmp[32];
    int n = 4;
    double R = 0;
    for (int i = 0; i < count; i++) R = std::max(R, dot(nb[i], nb[i]));
    R = std::sqrt(R);
    poly[0] = {-R, -R}; poly[1] = {R, -R}; poly[2] = {R, R}; poly[3] = {-R, R};
    auto clip = [&](V2 d, double limit) {  // keep points with dot(p, d) <= limit
        double f[32], most = -INFINITY;
        for (int i = 0; i < n; i++) { f[i] = dot(poly[i], d) - limit; most = std::max(most, f[i]); }
        if (most <= 1e-9 * R * R) return;  // cuts nothing off
        int m = 0;
        for (int i = 0; i < n; i++) {
            const int j = i + 1 < n ? i + 1 : 0;
            const V2 a = poly[i], b = poly[j];
            const double fa = f[i], fb = f[j];
            if (fa <= 0) tmp[m++] = a;
            if ((fa < 0 && fb > 0) || (fa > 0 && fb < 0)) {
                double k = fa / (fa - fb);
                tmp[m++] = {a.x + k * (b.x - a.x), a.y + k * (b.y - a.y)};
            }
        }
        n = m;
        std::copy(tmp, tmp + m, poly);
    };
    for (int i = 0; i < count; i++) if (dot(nb[i], nb[i]) > 0) clip(nb[i], dot(nb[i], nb[i]) / 2);
    bool open = false;
    for (int i = 0; i < n; i++) open |= std::max(std::fabs(poly[i].x), std::fabs(poly[i].y)) > 0.9999 * R;
    if (open) {
        double ang[16];
        int k = 0;
        for (int i = 0; i < count && k < 15; i++) if (dot(nb[i], nb[i]) > 0) ang[k++] = std::atan2(nb[i].y, nb[i].x);
        std::sort(ang, ang + k);
        double gap = -1, from = 0;
        for (int i = 0; i < k; i++) {
            double g = (i + 1 < k ? ang[i + 1] : ang[0] + 2 * PI) - ang[i];
            if (g > gap) { gap = g; from = ang[i]; }
        }
        if (gap > 170 * PI / 180) {
            double to = from + gap, mid = std::remainder(from + gap / 2, 2 * PI);
            clip({-std::sin(from) * R, std::cos(from) * R}, 0);
            clip({std::sin(to) * R, -std::cos(to) * R}, 0);
            t.gapDir = (int16_t)std::lround(mid / PI * 32767);
            t.gapHalf = (int16_t)std::lround(std::min(gap / 2, PI) / PI * 32767);
        }
    }
    double area = 0;
    for (int i = 0; i < n; i++) {
        V2 a = poly[i], b = poly[i + 1 < n ? i + 1 : 0];
        area += a.x * b.y - a.y * b.x;
    }
    return std::fabs(area) / 2;
}
// Is this offset from the vertex off the edge of the patch? (2 degrees of slack)
static bool offEdge(const Tangent& t, V2 d) {
    if (!t.gapHalf || dot(d, d) < 1e-6 * t.maxLateral * t.maxLateral) return false;
    double away = std::remainder(std::atan2(d.y, d.x) - t.gapDir * PI / 32767, 2 * PI);
    return std::fabs(away) < t.gapHalf * PI / 32767 - 2 * PI / 180;
}

static void computeTangents(Patch& p, double thr) {
    KdTree<2> uvTree;
    {
        std::vector<KdTree<2>::P> pts(p.size());
        for (size_t i = 0; i < p.size(); i++) pts[i] = {p.uv[i].x, p.uv[i].y};
        uvTree.build(pts);
    }
    p.tan.assign(p.size(), Tangent());
    std::vector<KdTree<2>::Hit> h;
    for (size_t qi = 0; qi < p.size(); qi++) {
        uvTree.knn(uvTree.p[qi], UV_NEIGHBOURS + 1, INFINITY, h);
        if (h.size() < 4) continue;
        size_t i = uvTree.order[qi];
        V2 mu{0, 0};
        V3 mp{0, 0, 0};
        for (auto& k : h) {
            k.i = uvTree.order[k.i];
            mu.x += p.uv[k.i].x; mu.y += p.uv[k.i].y;
            mp = mp + p.pos(k.i);
        }
        double inv = 1.0 / h.size();
        mu = {mu.x * inv, mu.y * inv};
        mp = mp * inv;
        double uu = 0, vv = 0, uvs = 0;
        V3 pu{0, 0, 0}, pv{0, 0, 0};
        for (auto& k : h) {
            V2 d = V2(p.uv[k.i]) - mu;
            V3 q = p.pos(k.i) - mp;
            uu += d.x * d.x; vv += d.y * d.y; uvs += d.x * d.y;
            pu = pu + q * d.x;
            pv = pv + q * d.y;
        }
        double det = uu * vv - uvs * uvs, tr = uu + vv;
        if (!(det > 1e-6 * tr * tr)) continue;  // neighbours collinear in UV
        V3 ju = (pu * vv - pv * uvs) * (1 / det);
        V3 jv = (pv * uu - pu * uvs) * (1 / det);
        V3 n = cross(ju, jv);
        double len = std::sqrt(dot(n, n)), E = dot(ju, ju), F = dot(ju, jv), G = dot(jv, jv);
        if (!(len > 1e-6 * (E + G))) continue;
        double lat = MAX_LATERAL * std::sqrt(h[h.size() / 2].d2);
        double stretch2 = (E + G + std::sqrt((E - G) * (E - G) + 4 * F * F)) / 2;
        Tangent t;
        t.ju = ju; t.jv = jv; t.n = n * (1 / len);
        t.maxLateral = (float)lat;
        t.reach = (float)(std::sqrt(thr * thr + stretch2 * lat * lat) * 1.0001);
        if (!std::isfinite(t.reach)) continue;
        V2 nb[UV_NEIGHBOURS + 1];
        int count = 0;
        for (auto& k : h) if ((size_t)k.i != i) nb[count++] = V2(p.uv[k.i]) - V2(p.uv[i]);
        t.area = (float)(cellArea(nb, count, t) * len);
        p.tan[i] = t;
        p.reach = std::max(p.reach, t.reach);
    }
}

static void makeBlocks(Patch& p, int lo, int hi) {
    if (hi - lo > 64) {
        int m = lo + (hi - lo) / 2;  // matches the kd-tree's own split
        makeBlocks(p, lo, m);
        makeBlocks(p, m, hi);
        return;
    }
    Block b{lo, hi, Box(), Box()};
    float reach = -1;
    for (int i = lo; i < hi; i++)
        if (p.tan[i].ok()) { b.box.add(p.tree.p[i]); reach = std::max(reach, p.tan[i].reach); }
    if (reach < 0) return;
    b.zone = b.box.grown(reach);
    p.blocks.push_back(b);
}

static std::vector<gridPointStruct> readPoints(const std::string& path) {
    std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "rb"), std::fclose);
    if (!f) throw std::runtime_error("cannot open");
    if (std::fseek(f.get(), 0, SEEK_END)) throw std::runtime_error("cannot read");
    long bytes = std::ftell(f.get());
    if (bytes < 0) throw std::runtime_error("cannot read");
    if (bytes % (long)sizeof(gridPointStruct)) throw std::runtime_error("size is not a multiple of 20 bytes");
    std::rewind(f.get());
    std::vector<gridPointStruct> g((size_t)bytes / sizeof(gridPointStruct));
    if (g.size() > (size_t)std::numeric_limits<int>::max()) throw std::runtime_error("too many points");
    if (std::fread(g.data(), sizeof(gridPointStruct), g.size(), f.get()) != g.size())
        throw std::runtime_error("cannot read");
    return g;
}

static std::shared_ptr<const Patch> loadPatch(const std::string& path, double thr) {
    const std::vector<gridPointStruct> g = readPoints(path);
    std::vector<KdTree<3>::P> pos;
    std::vector<V2f> uv;
    pos.reserve(g.size());
    uv.reserve(g.size());
    for (const auto& q : g) {
        bool finite = std::isfinite(q.ux) && std::isfinite(q.uy) && std::isfinite(q.vx) &&
                      std::isfinite(q.vy) && std::isfinite(q.vz);
        // (0,0,0) and (-1,-1,-1) are commonly used to mark "no data"
        bool hole = q.vx == q.vy && q.vy == q.vz && (q.vx == 0.f || q.vx == -1.f);
        if (!finite || hole) continue;
        pos.push_back({q.vx, q.vy, q.vz});
        uv.push_back({q.ux, q.uy});
    }
    auto p = std::make_shared<Patch>();
    p->filePoints = g.size();
    p->tree.build(pos);
    p->uv.resize(uv.size());
    for (size_t i = 0; i < uv.size(); i++) p->uv[i] = uv[p->tree.order[i]];
    std::vector<int>().swap(p->tree.order);
    for (auto& q : p->tree.p) p->box.add(q);
    computeTangents(*p, thr);
    makeBlocks(*p, 0, (int)p->size());
    p->blocks.shrink_to_fit();
    return p;
}

// least-squares UV displacement which moves by d in the tangent plane of t
static V2 toUV(const Tangent& t, V3 d) {
    V3 ju = t.ju, jv = t.jv;
    double E = dot(ju, ju), F = dot(ju, jv), G = dot(jv, jv);
    double pu = dot(ju, d), pv = dot(jv, d), det = E * G - F * F;
    return {(G * pu - F * pv) / det, (E * pv - F * pu) / det};
}

// ------------------------------------------------------------------- pairs
struct Pair {
    V2 b, a;         // corresponding UV positions (b.x is negated if flipped)
    double rc, rs;   // cos, sin of the local estimate of the B->A rotation
    float scale;     // local estimate of the B->A scale (should be 1)
    float voxPerUV;  // volume units per UV unit on A
    bool flipped;    // the surfaces have opposite handedness here
};

// Returns the overlap area.
static double findPairs(const Patch& A, const Patch& B, double thr, std::vector<Pair>& out) {
    out.clear();
    double area = 0;
    size_t visited = 0;
    static thread_local std::vector<KdTree<3>::Hit> h;
    static thread_local std::vector<int> todo;
    const Box zone = A.box.grown(A.reach);
    const double maxD2 = (double)A.reach * A.reach;
    // Keep only the vertices of B that are inside the zone of some block of A.
    static thread_local std::vector<const Block*> near, hits;
    near.clear();
    todo.clear();
    for (auto& a : A.blocks) if (a.zone.meets(B.box)) near.push_back(&a);
    for (auto& b : B.blocks) {
        if (!b.box.meets(zone)) continue;
        hits.clear();
        for (auto* a : near) if (a->zone.meets(b.box)) hits.push_back(a);
        if (hits.empty()) continue;
        for (int i = b.lo; i < b.hi; i++) {
            if (!B.tan[i].ok()) continue;
            for (auto* a : hits) if (a->zone.contains(B.tree.p[i])) { todo.push_back(i); break; }
        }
    }
    // Work through B in passes, each spread evenly over the surface (the points
    // are in kd-tree order). Large overlaps stop after a pass that brings the
    // total to ENOUGH_PAIRS; smaller ones use every point.
    const size_t stride = std::max<size_t>(1, todo.size() / 1000);
    for (size_t pass = 0; pass < stride && out.size() < ENOUGH_PAIRS; pass++)
    for (size_t t = pass; t < todo.size(); t += stride) {
        const int i = todo[t];
        visited++;
        const Tangent& tb = B.tan[i];
        A.tree.knn(B.tree.p[i], CANDIDATES, maxD2, h);
        V3 q = B.pos(i), nb = tb.n;
        double best = std::numeric_limits<double>::infinity(), bestCos = 0;
        int bi = -1;
        V2 bestUV{0, 0};
        for (auto& k : h) {
            const Tangent& ta = A.tan[k.i];
            if (!ta.ok()) continue;
            V3 d = q - A.pos(k.i), na = ta.n;
            double dist = std::fabs(dot(d, na));
            if (dist > thr) continue;
            double c = dot(na, nb);
            if (std::fabs(c) < MIN_NORMAL_COS) continue;
            V2 duv = toUV(ta, d);
            if (!(dot(duv, duv) <= (double)ta.maxLateral * ta.maxLateral)) continue;  // also rejects NaN
            // Prefer the closest surface, then the closest vertex on it.
            double cost = dist * dist + 0.1 * std::max(0.0, dot(d, d) - dist * dist);
            if (cost >= best) continue;
            best = cost; bestCos = c; bestUV = duv; bi = k.i;
        }
        if (bi < 0) continue;
        const Tangent& ta = A.tan[bi];
        if (!offEdge(ta, bestUV)) area += tb.area;
        V2 cu = toUV(ta, tb.ju), cv = toUV(ta, tb.jv);  // columns of dUVa/dUVb
        Pair r;
        r.b = B.uv[i];
        if (!std::isfinite(cu.x + cu.y + cv.x + cv.y)) continue;  // degenerate geometry
        r.flipped = bestCos < 0;
        if (r.flipped) { r.b.x = -r.b.x; cu = {-cu.x, -cu.y}; }  // mirror B: u -> -u
        r.a = {A.uv[bi].x + bestUV.x, A.uv[bi].y + bestUV.y};
        r.rc = cu.x + cv.y; r.rs = cu.y - cv.x;
        double len = std::hypot(r.rc, r.rs);
        if (len > 0) { r.rc /= len; r.rs /= len; }
        r.scale = (float)std::sqrt(std::fabs(cu.x * cv.y - cu.y * cv.x));
        V3 n = cross(ta.ju, ta.jv);
        r.voxPerUV = (float)std::sqrt(std::sqrt(dot(n, n)));
        out.push_back(r);
    }
    return visited ? area * todo.size() / visited : 0;  // allow for the vertices not visited
}

// --------------------------------------------------------------- rigid fit
struct Rigid {
    double c = 1, s = 0, tx = 0, ty = 0;
    V2 apply(V2 p) const { return {c * p.x - s * p.y + tx, s * p.x + c * p.y + ty}; }
};
static double residual2(const Rigid& T, const Pair& p) {
    V2 d = T.apply(p.b) - p.a;
    return dot(d, d);
}
// sum of max(0, 1 - r^2/tol^2)
static double support(const Rigid& T, const std::vector<Pair>& v, double tol) {
    double s = 0, k = 1 / (tol * tol);
    for (auto& p : v) s += std::max(0.0, 1 - residual2(T, p) * k);
    return s;
}
// Least-squares rigid fit to the pairs within tol of `from`. The inlier fit is
// the exact maximiser of support() for a fixed inlier set, so iterating this
// never decreases the score.
static bool refit(const Rigid& from, const std::vector<Pair>& v, double tol, Rigid& out) {
    V2 mb{0, 0}, ma{0, 0};
    size_t n = 0;
    double t2 = tol * tol;
    for (auto& p : v) if (residual2(from, p) < t2) {
        mb.x += p.b.x; mb.y += p.b.y; ma.x += p.a.x; ma.y += p.a.y; n++;
    }
    if (n < 2) return false;
    mb = {mb.x / n, mb.y / n};
    ma = {ma.x / n, ma.y / n};
    double C = 0, S = 0;
    for (auto& p : v) if (residual2(from, p) < t2) {
        V2 b = p.b - mb, a = p.a - ma;
        C += b.x * a.x + b.y * a.y;
        S += b.x * a.y - b.y * a.x;
    }
    double h = std::hypot(C, S);
    if (!(h > 0)) return false;
    out.c = C / h; out.s = S / h;
    out.tx = ma.x - (out.c * mb.x - out.s * mb.y);
    out.ty = ma.y - (out.s * mb.x + out.c * mb.y);
    return true;
}
static Rigid converge(Rigid T, const std::vector<Pair>& v, double tol, int iters) {
    double cur = support(T, v, tol);
    for (int i = 0; i < iters; i++) {
        Rigid N;
        if (!refit(T, v, tol, N)) break;
        double s = support(N, v, tol);
        if (s <= cur * (1 + 1e-12)) break;
        T = N; cur = s;
    }
    return T;
}

// support() over a fixed sample, laid out so that the compiler can vectorise it
struct Sample {
    std::vector<double> bx, by, ax, ay;
    explicit Sample(const std::vector<Pair>& v) {
        for (auto& p : v) {
            bx.push_back(p.b.x); by.push_back(p.b.y); ax.push_back(p.a.x); ay.push_back(p.a.y);
        }
    }
    double support(const Rigid& T, double tol) const {
        const double *px = bx.data(), *py = by.data(), *qx = ax.data(), *qy = ay.data();
        const double c = T.c, s = T.s, tx = T.tx, ty = T.ty, k = 1 / (tol * tol);
        const int n = (int)bx.size();
        double sum = 0;
#pragma omp simd reduction(+ : sum)
        for (int i = 0; i < n; i++) {
            double x = c * px[i] - s * py[i] + tx - qx[i], y = s * px[i] + c * py[i] + ty - qy[i];
            double w = 1 - (x * x + y * y) * k;
            sum += w > 0 ? w : 0;
        }
        return sum;
    }
};

static Rigid fitRigid(const std::vector<Pair>& pairs, double tol) {
    std::mt19937 rng(12345);  // fixed seed: results do not depend on threads or order
    std::vector<Pair> sub;
    if (pairs.size() <= RANSAC_SAMPLE) sub = pairs;
    else {  // one random pick from each of RANSAC_SAMPLE equal slices
        for (size_t i = 0; i < RANSAC_SAMPLE; i++) {
            size_t lo = i * pairs.size() / RANSAC_SAMPLE, hi = (i + 1) * pairs.size() / RANSAC_SAMPLE;
            sub.push_back(pairs[lo + rng() % (hi - lo)]);
        }
    }
    const Sample fast(sub);
    std::vector<std::pair<double, Rigid>> hyp;

    // Start 1: typical local rotation, annealed from a loose tolerance.
    {
        double c = 0, s = 0;
        for (auto& p : sub) { c += p.rc; s += p.rs; }
        double h = std::hypot(c, s);
        Rigid T;
        if (h > 0) { T.c = c / h; T.s = s / h; }
        std::vector<double> x, y, r;
        for (auto& p : sub) {
            V2 d = p.a - T.apply(p.b);
            x.push_back(d.x); y.push_back(d.y);
        }
        T.tx = median(x); T.ty = median(y);
        for (auto& p : sub) r.push_back(std::sqrt(residual2(T, p)));
        for (double t = 3 * median(r); t > tol; t *= 0.7) T = converge(T, sub, t, 5);
        T = converge(T, sub, tol, 30);
        hyp.push_back({fast.support(T, tol), T});
    }
    // Start 2: rotation + translation from random pairs of correspondences.
    // Stop once a better consensus is very unlikely to have been missed.
    double best = hyp[0].first;
    int need = RANSAC_ITERS;
    for (int it = 0; it < need; it++) {
        double w = best / sub.size(), miss = std::log1p(-std::min(w * w, 0.999999));
        if (miss < 0) need = (int)std::min<double>(RANSAC_ITERS, std::max<double>(RANSAC_MIN, std::log(1e-6) / miss));
        const Pair &p = sub[rng() % sub.size()], &q = sub[rng() % sub.size()];
        V2 db = q.b - p.b, da = q.a - p.a;
        double lb = std::sqrt(dot(db, db)), la = std::sqrt(dot(da, da));
        if (lb < 2 * tol || la <= 0 || std::fabs(la - lb) > 2 * tol) continue;
        double C = dot(db, da), S = db.x * da.y - db.y * da.x, h = std::hypot(C, S);
        if (!(h > 0)) continue;
        Rigid T;
        T.c = C / h; T.s = S / h;
        V2 mb{(p.b.x + q.b.x) / 2, (p.b.y + q.b.y) / 2}, ma{(p.a.x + q.a.x) / 2, (p.a.y + q.a.y) / 2};
        T.tx = ma.x - (T.c * mb.x - T.s * mb.y);
        T.ty = ma.y - (T.s * mb.x + T.c * mb.y);
        hyp.push_back({fast.support(T, tol), T});
        best = std::max(best, hyp.back().first);
    }
    size_t keep = std::min<size_t>(10, hyp.size());
    std::partial_sort(hyp.begin(), hyp.begin() + keep, hyp.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
    // Refine the leaders on the sample, then polish the winner on all pairs.
    Rigid win;
    double winS = -1;
    for (size_t i = 0; i < keep; i++) {
        Rigid T = converge(hyp[i].second, sub, tol, 50);
        double s = fast.support(T, tol);
        if (s > winS) { winS = s; win = T; }
    }
    return pairs.size() > sub.size() ? converge(win, pairs, tol, 50) : win;
}

struct Alignment {
    double m[6] = {1, 0, 0, 0, 1, 0};  // row-major, B -> A, including any flip
    double score = 0, area = 0;
    bool overlap = false, flipped = false, scaled = false;
};

static Alignment align(const Patch& A, const Patch& B, double thr, double uvtol) {
    static thread_local std::vector<Pair> pairs, use;
    Alignment r;
    r.area = findPairs(A, B, thr, pairs);
    if (pairs.size() < MIN_PAIRS) return r;
    r.overlap = true;
    std::vector<float> vpu, scale;
    for (auto& p : pairs) {
        vpu.push_back(p.voxPerUV);
        scale.push_back(p.scale);
    }
    r.scaled = std::fabs(median(scale) - 1) > 0.05;
    const double tol = uvtol / median(vpu);  // tolerance in UV units
    // Fit the points of each handedness separately and keep the better fit.
    // The points of the other handedness still count (as 0) in the score.
    for (bool flip : {false, true}) {
        use.clear();
        for (auto& p : pairs) if (p.flipped == flip) use.push_back(p);
        if (use.size() < MIN_PAIRS) continue;
        const Rigid T = fitRigid(use, tol);
        const double score = support(T, use, tol) / pairs.size();
        if (score <= r.score) continue;
        const double f = flip ? -1 : 1;
        const double m[6] = {f * T.c, -T.s, T.tx, f * T.s, T.c, T.ty};
        std::copy(m, m + 6, r.m);
        r.score = score;
        r.flipped = flip;
    }
    return r;
}

// --------------------------------------------------------------- directory
struct Entry {
    uint64_t num;
    uint8_t digits;  // so that names with leading zeros can be rebuilt
};

static std::string patchPath(const std::string& dir, const Entry& e) {
    std::string n = std::to_string(e.num);
    return dir + "/patch_" + std::string(e.digits - n.size(), '0') + n + ".bin";
}

static std::vector<Entry> listPatches(const std::string& dir) {
    std::vector<Entry> v;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
        std::string n = e.path().filename().string();
        if (n.size() < 11 || n.compare(0, 6, "patch_") || n.compare(n.size() - 4, 4, ".bin")) continue;
        std::string d = n.substr(6, n.size() - 10);
        if (d.size() > 18 || d.find_first_not_of("0123456789") != std::string::npos) continue;
        v.push_back({std::stoull(d), (uint8_t)d.size()});
    }
    std::sort(v.begin(), v.end(), [](const Entry& a, const Entry& b) { return a.num < b.num; });
    for (size_t i = 1; i < v.size(); i++)
        if (v[i].num == v[i - 1].num)
            throw std::runtime_error("two files have patch number " + std::to_string(v[i].num));
    if (v.size() >= 0xffffffffu) throw std::runtime_error("too many patches");
    return v;
}

// Thread-safe least-recently-used cache of loaded patches. Indices are
// positions in the list of entries (sorted by patch number).
class Cache {
public:
    std::atomic<uint64_t> loads{0};
    std::atomic<uint64_t> failures{0};

    Cache(std::string d, const std::vector<Entry>& e, double t, size_t b)
        : dir(std::move(d)), entries(e), thr(t), budget(b), slots(e.size()) {}

    // null if the file cannot be read (reported once)
    std::shared_ptr<const Patch> get(uint32_t i) {
        std::unique_lock<std::mutex> lk(mx);
        Slot& s = slots[i];
        cv.wait(lk, [&] { return s.state != LOADING; });
        if (s.state == BAD) return nullptr;
        if (s.state == READY) { unlink(i); pushFront(i); return s.p; }
        s.state = LOADING;
        lk.unlock();
        std::shared_ptr<const Patch> p;
        std::string err;
        try { p = loadPatch(patchPath(dir, entries[i]), thr); }
        catch (const std::exception& e) { err = e.what(); }
        loads++;
        if (!p) {
            failures++;
            std::fprintf(stderr, "\nSkipping %s: %s\n", patchPath(dir, entries[i]).c_str(), err.c_str());
        }
        std::vector<std::shared_ptr<const Patch>> drop;  // freed outside the lock
        lk.lock();
        if (p) {
            s.p = p; s.state = READY;
            used += p->bytes();
            pushFront(i);
            while (used > budget && tail != i) {
                uint32_t t = tail;
                unlink(t);
                used -= slots[t].p->bytes();
                drop.push_back(std::move(slots[t].p));
                slots[t].p = nullptr;
                slots[t].state = EMPTY;
            }
        } else s.state = BAD;
        lk.unlock();
        cv.notify_all();
        return p;
    }

    bool unreadable(uint32_t i) {
        std::lock_guard<std::mutex> lk(mx);
        return slots[i].state == BAD;
    }
    void clear() {  // free all patches
        std::lock_guard<std::mutex> lk(mx);
        for (auto& s : slots) if (s.state == READY) { s.p = nullptr; s.state = EMPTY; s.prev = s.next = NONE; }
        head = tail = NONE;
        used = 0;
    }

private:
    enum State : uint8_t { EMPTY, LOADING, READY, BAD };
    static constexpr uint32_t NONE = 0xffffffffu;
    struct Slot { std::shared_ptr<const Patch> p; uint32_t prev = NONE, next = NONE; State state = EMPTY; };
    std::string dir;
    const std::vector<Entry>& entries;
    double thr;
    size_t budget, used = 0;
    std::vector<Slot> slots;
    uint32_t head = NONE, tail = NONE;
    std::mutex mx;
    std::condition_variable cv;

    void unlink(uint32_t i) {
        Slot& s = slots[i];
        (s.prev == NONE ? head : slots[s.prev].next) = s.next;
        (s.next == NONE ? tail : slots[s.next].prev) = s.prev;
        s.prev = s.next = NONE;
    }
    void pushFront(uint32_t i) {
        slots[i].next = head;
        (head == NONE ? tail : slots[head].prev) = i;
        head = i;
    }
};

// ----------------------------------------------- which pairs could overlap?
// Small boxes are stored as 8-bit offsets within the patch's box, rounded outwards.
struct SmallBox { uint8_t lo[3], hi[3]; float reach; };
struct Summary {
    Box box;                      // of the vertices
    float reach = 0;
    std::vector<SmallBox> small;  // empty = nothing to match
    Box unpack(const SmallBox& s) const {
        Box b;
        for (int d = 0; d < 3; d++) {
            float step = (box.hi[d] - box.lo[d]) / 254;
            b.lo[d] = box.lo[d] + step * ((int)s.lo[d] - 1);
            b.hi[d] = box.lo[d] + step * (s.hi[d] + 1);
        }
        return b;
    }
};

static void addSmall(const Patch& p, Summary& s, size_t lo, size_t hi, int level) {
    if (level > 0 && hi - lo > 16) {
        size_t m = lo + (hi - lo) / 2;  // matches the kd-tree's own split
        addSmall(p, s, lo, m, level - 1);
        addSmall(p, s, m, hi, level - 1);
        return;
    }
    Box b;
    float reach = -1;
    for (size_t i = lo; i < hi; i++)
        if (p.tan[i].ok()) { b.add(p.tree.p[i]); reach = std::max(reach, p.tan[i].reach); }
    if (reach < 0) return;
    SmallBox q;
    q.reach = reach;
    for (int d = 0; d < 3; d++) {
        float step = (s.box.hi[d] - s.box.lo[d]) / 254;
        auto cell = [&](float v) { return step > 0 ? std::min(254.f, std::max(0.f, (v - s.box.lo[d]) / step)) : 0.f; };
        q.lo[d] = (uint8_t)std::floor(cell(b.lo[d]));
        q.hi[d] = (uint8_t)std::ceil(cell(b.hi[d]));
    }
    s.small.push_back(q);
}

static Summary summarise(const Patch& p) {
    Summary s;
    s.box = p.box;
    s.reach = p.reach;
    if (p.size()) addSmall(p, s, 0, p.size(), LEAF_LEVELS);
    s.small.shrink_to_fit();
    return s;
}

// Could any vertex of B be close enough to match a vertex of A?
static bool mayOverlap(const Summary& A, const Summary& B) {
    Box zoneA = A.box.grown(A.reach);
    if (!zoneA.meets(B.box)) return false;
    Box b[1 << LEAF_LEVELS];
    int nb = 0;
    for (auto& s : B.small) {
        b[nb] = B.unpack(s);
        if (b[nb].meets(zoneA)) nb++;
    }
    if (!nb) return false;
    for (auto& s : A.small) {
        Box a = A.unpack(s).grown(s.reach);
        if (!a.meets(B.box.grown(0))) continue;
        for (int j = 0; j < nb; j++) if (a.meets(b[j])) return true;
    }
    return false;
}

static uint64_t spread3(uint64_t x) {  // 21 bits -> every third bit
    x &= 0x1fffff;
    x = (x | x << 32) & 0x1f00000000ffffull;
    x = (x | x << 16) & 0x1f0000ff0000ffull;
    x = (x | x << 8) & 0x100f00f00f00f00full;
    x = (x | x << 4) & 0x10c30c30c30c30c3ull;
    x = (x | x << 2) & 0x1249249249249249ull;
    return x;
}

// Patches in Morton order, with a binary tree of bounding boxes over them.
class SpatialIndex {
public:
    std::vector<uint32_t> order;  // rank -> entry index

    explicit SpatialIndex(const std::vector<Summary>& s) : sum(s) {
        Box all;
        for (size_t i = 0; i < s.size(); i++)
            if (!s[i].small.empty()) { order.push_back((uint32_t)i); all.add(s[i].box); }
        if (order.empty()) return;
        double ext = 0;
        for (int d = 0; d < 3; d++) ext = std::max(ext, (double)all.hi[d] - all.lo[d]);
        double k = ext > 0 ? 2097151 / ext : 0;
        std::vector<uint64_t> code(s.size());
        for (uint32_t i : order)
            for (int d = 0; d < 3; d++)
                code[i] |= spread3((uint64_t)std::max(0.0, ((s[i].box.lo[d] + (double)s[i].box.hi[d]) / 2 - all.lo[d]) * k)) << d;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return code[a] != code[b] ? code[a] < code[b] : a < b; });
        size_t cap = 1;
        while (cap < order.size()) cap *= 2;
        node.resize(2 * cap);
        build(1, 0, order.size());
    }
    // entries ranked after `rank` which may overlap it
    void partners(size_t rank, std::vector<uint32_t>& out) const {
        out.clear();
        const Summary& s = sum[order[rank]];
        query(1, 0, order.size(), rank, s.box.grown(s.reach), out);
    }

private:
    const std::vector<Summary>& sum;
    std::vector<Box> node;

    void build(size_t n, size_t lo, size_t hi) {
        if (hi - lo == 1) { const Summary& s = sum[order[lo]]; node[n] = s.box.grown(s.reach); return; }
        size_t m = lo + (hi - lo + 1) / 2;
        build(2 * n, lo, m);
        build(2 * n + 1, m, hi);
        node[n] = node[2 * n];
        node[n].add(node[2 * n + 1]);
    }
    void query(size_t n, size_t lo, size_t hi, size_t rank, const Box& q, std::vector<uint32_t>& out) const {
        if (hi <= rank + 1 || !node[n].meets(q)) return;
        if (hi - lo == 1) {
            uint32_t a = order[rank], b = order[lo];
            if (a > b) std::swap(a, b);  // entries are sorted by number, so a is patch N
            if (mayOverlap(sum[a], sum[b])) out.push_back(order[lo]);
            return;
        }
        size_t m = lo + (hi - lo + 1) / 2;
        query(2 * n, lo, m, rank, q, out);
        query(2 * n + 1, m, hi, rank, q, out);
    }
};

// ------------------------------------------------- choosing which to flip
struct Row {
    uint32_t m, n;  // entry indices
    double score, area;
    double t[6];    // row-major, M -> N
    bool flipped;
};

struct Edge { uint32_t u, v; bool flipped; int64_t w; };

struct UnionFind {
    std::vector<uint32_t> p;
    explicit UnionFind(size_t n) : p(n) { std::iota(p.begin(), p.end(), 0u); }
    uint32_t find(uint32_t x) { while (p[x] != x) x = p[x] = p[p[x]]; return x; }
    bool join(uint32_t a, uint32_t b) { a = find(a); b = find(b); p[a] = b; return a != b; }
};

class Solver {
public:
    std::vector<char> x;  // 1 = flip this patch

    Solver(size_t nodes, std::vector<Edge> e)
        : x(nodes, 0), n(nodes), edge(std::move(e)), start(nodes + 1, 0), gain(nodes, 0), locked(nodes, 0), seen(nodes, 0) {
        for (auto& k : edge) maxWeight = std::max(maxWeight, k.w);
        for (auto& k : edge) { start[k.u + 1]++; start[k.v + 1]++; }
        for (size_t i = 0; i < n; i++) start[i + 1] += start[i];
        adj.resize(2 * edge.size());
        std::vector<size_t> at(start.begin(), start.end() - 1);
        for (auto& k : edge) {
            adj[at[k.u]++] = {k.v, k.flipped, k.w};
            adj[at[k.v]++] = {k.u, k.flipped, k.w};
        }
    }

    bool bad(const Edge& e) const { return e.flipped ^ x[e.u] ^ x[e.v]; }
    size_t flips() const {
        size_t c = 0;
        for (auto& e : edge) c += bad(e);
        return c;
    }

    void solve(double effort) {
        // 1. spanning tree of the most trustworthy relations
        trusted = trust();
        std::vector<double> key = trusted;
        for (size_t i = 0; i < edge.size(); i++) key[i] = -key[i] - 1e-3 * (double)edge[i].w / (double)maxWeight;
        spanningTree(key);
        for (uint32_t v : order) if (parent[v] != NONE) x[v] = x[parent[v]] ^ parentFlip[v];
        computeGains();
        report("after spanning tree");
        if (flips() == 0) { fewestPatches(); return; }

        // 2 + 3
        const double million = 1e6, big = std::max(1.0, edge.size() / million);
        const int treeRounds = std::max(3, (int)(20 * effort / big));
        localMoves();
        for (int quiet = 0; quiet < treeRounds;) {
            bool better = domainMoves();
            better |= localMoves();
            quiet = better ? 0 : quiet + 1;
        }
        report("after domain moves");

        // 4
        const double tries = 300 * effort;
        for (int round = 0, quiet = 0; round < 50 && quiet < 2; round++) {
            size_t before = flips();
            std::vector<uint32_t> badEdges = listBad();
            if (badEdges.empty()) break;
            size_t count = (size_t)std::min(std::max(tries * badEdges.size(), 0.05 * million * effort), 2 * million * effort);
            for (size_t i = 0; i < count; i++) {
                const Edge& e = edge[badEdges[rng() % badEdges.size()]];
                ball(rng() & 1 ? e.u : e.v, 1 + (rng() % (1u << (1 + rng() % 7))));
                improve();
            }
            for (int i = 0; i < std::min(5, treeRounds); i++) { domainMoves(); localMoves(); }
            report("after search round");
            quiet = before - flips() <= before / 1000 ? quiet + 1 : 0;
        }
        fewestPatches();
    }

private:
    static constexpr uint32_t NONE = 0xffffffffu;
    struct Link { uint32_t to; bool flipped; int64_t w; };
    size_t n;
    int64_t maxWeight = 1;
    std::vector<Edge> edge;
    std::vector<size_t> start;
    std::vector<Link> adj;
    std::vector<int64_t> gain;  // drop in cost if this patch alone is flipped
    std::mt19937_64 rng{12345};
    // spanning forest
    std::vector<uint32_t> parent, order, depth;
    std::vector<char> parentFlip;
    std::vector<double> trusted;  // see trust()
    // scratch for improve()
    std::vector<uint32_t> locked, seen, seeds, journal;
    uint32_t stamp = 0;

    void report(const char* what) const { std::fprintf(stderr, "  %s: %zu flips remain\n", what, flips()); }

    std::vector<uint32_t> listBad() const {
        std::vector<uint32_t> b;
        for (size_t i = 0; i < edge.size(); i++) if (bad(edge[i])) b.push_back((uint32_t)i);
        return b;
    }
    void computeGains() {
        std::fill(gain.begin(), gain.end(), 0);
        for (auto& e : edge) { int64_t g = bad(e) ? e.w : -e.w; gain[e.u] += g; gain[e.v] += g; }
    }
    void flip(uint32_t v) {
        x[v] ^= 1;
        gain[v] = -gain[v];
        for (size_t i = start[v]; i < start[v + 1]; i++) {
            const Link& l = adj[i];
            gain[l.to] += (l.flipped ^ x[v] ^ x[l.to]) ? 2 * l.w : -2 * l.w;
        }
    }

    // How well each relation agrees with the others: for every triangle it belongs
    // to, do the three relations contradict each other? From -1 (always) to 1
    // (never); 0 if it is in no triangles.
    std::vector<double> trust() const {
        std::vector<double> t(edge.size(), 0);
        std::vector<uint32_t> by(edge.size()), mark(n, NONE);
        std::vector<char> markFlip(n, 0);
        auto deg = [&](uint32_t v) { return start[v + 1] - start[v]; };
        auto hub = [&](const Edge& e) { return deg(e.u) > deg(e.v) || (deg(e.u) == deg(e.v) && e.u > e.v) ? e.u : e.v; };
        std::iota(by.begin(), by.end(), 0u);
        std::sort(by.begin(), by.end(), [&](uint32_t a, uint32_t b) { return hub(edge[a]) < hub(edge[b]); });
        uint32_t marked = NONE;
        for (uint32_t i : by) {
            const Edge& e = edge[i];
            const uint32_t h = hub(e), o = h == e.u ? e.v : e.u;
            if (marked != h) {
                marked = h;
                for (size_t k = start[h]; k < start[h + 1]; k++) { mark[adj[k].to] = h; markFlip[adj[k].to] = adj[k].flipped; }
            }
            int agree = 0, total = 0;
            for (size_t k = start[o]; k < start[o + 1]; k++) {
                const Link& l = adj[k];
                if (l.to == h || mark[l.to] != h) continue;
                total++;
                agree += !(e.flipped ^ l.flipped ^ markFlip[l.to]);
            }
            t[i] = (2.0 * agree - total) / (total + 1);
        }
        return t;
    }

    // Kruskal, lowest key first; leaves the forest rooted, `order` parents-first
    void spanningTree(const std::vector<double>& key) {
        std::vector<uint32_t> by(edge.size());
        std::iota(by.begin(), by.end(), 0u);
        std::sort(by.begin(), by.end(), [&](uint32_t a, uint32_t b) { return key[a] != key[b] ? key[a] < key[b] : a < b; });
        UnionFind uf(n);
        std::vector<uint32_t> tree, off(n + 1, 0);
        for (uint32_t i : by) if (uf.join(edge[i].u, edge[i].v)) { tree.push_back(i); off[edge[i].u + 1]++; off[edge[i].v + 1]++; }
        for (size_t i = 0; i < n; i++) off[i + 1] += off[i];
        std::vector<uint32_t> links(2 * tree.size()), at(off.begin(), off.end() - 1);
        for (uint32_t i : tree) { links[at[edge[i].u]++] = i; links[at[edge[i].v]++] = i; }
        parent.assign(n, NONE);
        parentFlip.assign(n, 0);
        depth.assign(n, 0);
        order.clear();
        std::vector<char> done(n, 0);
        for (uint32_t r = 0; r < n; r++) {
            if (done[r]) continue;
            done[r] = 1;
            size_t head = order.size();
            order.push_back(r);
            for (; head < order.size(); head++) {
                uint32_t v = order[head];
                for (uint32_t k = off[v]; k < off[v + 1]; k++) {
                    const Edge& e = edge[links[k]];
                    uint32_t u = e.u == v ? e.v : e.u;
                    if (done[u]) continue;
                    done[u] = 1;
                    parent[u] = v; parentFlip[u] = e.flipped; depth[u] = depth[v] + 1;
                    order.push_back(u);
                }
            }
        }
    }

    // Build a random spanning tree and flip any subtrees that reduce the cost.
    bool domainMoves() {
        std::vector<double> key(edge.size());
        // Weak links between domains tend to be flips, or to have contradictions
        // around them. Avoiding those gives trees that cross between domains only
        // once, so that a whole domain is a single subtree. Vary how strongly.
        const double lean = ((int)(rng() % 4) - 1) * 0.5, faith = (rng() % 4) * 0.5;
        for (size_t i = 0; i < edge.size(); i++)
            key[i] = (double)(rng() >> 11) * 0x1p-53 + (bad(edge[i]) ? lean : 0) - faith * trusted[i];
        spanningTree(key);
        // Lowest common ancestors, by jumping up a heavy-path decomposition
        std::vector<uint32_t> size(n, 1), heavy(n, NONE), top(n);
        for (size_t i = n; i-- > 0;) {
            uint32_t v = order[i], p = parent[v];
            if (p == NONE) continue;
            size[p] += size[v];
            if (heavy[p] == NONE || size[v] > size[heavy[p]]) heavy[p] = v;
        }
        for (uint32_t v : order) top[v] = parent[v] != NONE && heavy[parent[v]] == v ? top[parent[v]] : v;
        std::vector<uint32_t> lca(edge.size());
        for (size_t i = 0; i < edge.size(); i++) {
            uint32_t a = edge[i].u, b = edge[i].v;
            while (top[a] != top[b]) {
                if (depth[top[a]] < depth[top[b]]) std::swap(a, b);
                a = parent[top[a]];
            }
            lca[i] = depth[a] < depth[b] ? a : b;
        }
        // Depth-first positions: the subtree under v is pre[place[v] ...  + size[v])
        std::vector<uint32_t> place(n), pre(n), next(n);
        uint32_t roots = 0;
        for (uint32_t v : order) {
            if (parent[v] == NONE) { place[v] = roots; roots += size[v]; }
            else { place[v] = next[parent[v]]; next[parent[v]] += size[v]; }
            next[v] = place[v] + 1;
            pre[place[v]] = v;
        }
        bool any = false;
        for (int pass = 0; pass < 100; pass++) {
            // drop[v] = fall in cost if the whole subtree under v is flipped
            std::vector<int64_t> drop(n, 0);
            for (size_t i = 0; i < edge.size(); i++) {
                int64_t g = bad(edge[i]) ? edge[i].w : -edge[i].w;
                drop[edge[i].u] += g; drop[edge[i].v] += g; drop[lca[i]] -= 2 * g;
            }
            for (size_t i = n; i-- > 0;) if (parent[order[i]] != NONE) drop[parent[order[i]]] += drop[order[i]];
            std::vector<uint32_t> cand;
            for (uint32_t v = 0; v < n; v++) if (drop[v] > 0) cand.push_back(v);
            if (cand.empty()) break;
            std::sort(cand.begin(), cand.end(), [&](uint32_t a, uint32_t b) {
                return drop[a] != drop[b] ? drop[a] > drop[b] : a < b; });
            // Apply them best first. Each one can change the value of the others,
            // so measure the true effect of each and undo any that no longer help.
            // The first always helps, so every pass makes progress.
            size_t work = 0;
            for (uint32_t c : cand) {
                if (work > 0 && work + size[c] > 2 * n) continue;
                work += size[c];
                int64_t total = 0;
                for (uint32_t k = 0; k < size[c]; k++) { uint32_t v = pre[place[c] + k]; total += gain[v]; flip(v); }
                if (total > 0) any = true;
                else for (uint32_t k = 0; k < size[c]; k++) flip(pre[place[c] + k]);
            }
        }
        return any;
    }

    void nextStamp() {
        if (++stamp == 0) {
            std::fill(locked.begin(), locked.end(), 0u);
            std::fill(seen.begin(), seen.end(), 0u);
            stamp = 1;
        }
    }
    // seeds = `count` patches around v
    void ball(uint32_t v, size_t count) {
        nextStamp();
        seeds.assign(1, v);
        seen[v] = stamp;
        while (seeds.size() < count) {
            uint32_t from = seeds[rng() % seeds.size()], to = NONE;
            size_t deg = start[from + 1] - start[from], off = rng() % deg;
            for (size_t k = 0; k < deg && to == NONE; k++) {
                uint32_t u = adj[start[from] + (k + off) % deg].to;
                if (seen[u] != stamp) to = u;
            }
            if (to == NONE) break;
            seen[to] = stamp;
            seeds.push_back(to);
        }
    }
    // Flip the seeds, then keep flipping whichever nearby patch helps most (or
    // hurts least). Keep the best state passed through; undo the rest.
    bool improve() {
        nextStamp();
        journal.clear();
        std::priority_queue<std::pair<int64_t, uint32_t>> heap;
        int64_t total = 0, best = 0;
        size_t bestLen = 0;
        auto apply = [&](uint32_t v) {
            total += gain[v];
            flip(v);
            journal.push_back(v);
            if (total > best) { best = total; bestLen = journal.size(); }
            for (size_t i = start[v]; i < start[v + 1]; i++)
                if (locked[adj[i].to] != stamp) heap.push({gain[adj[i].to], adj[i].to});
        };
        for (uint32_t v : seeds) apply(v);
        for (uint32_t v : seeds) heap.push({gain[v], v});
        const size_t patience = 30 + seeds.size();
        size_t since = journal.size();
        while (!heap.empty() && journal.size() - std::max(bestLen, since) < patience) {
            auto [g, v] = heap.top();
            heap.pop();
            if (locked[v] == stamp || g != gain[v]) continue;
            locked[v] = stamp;
            apply(v);
        }
        while (journal.size() > bestLen) { flip(journal.back()); journal.pop_back(); }
        return best > 0;
    }
    bool localMoves() {
        bool any = false;
        for (bool again = true; again;) {
            again = false;
            for (uint32_t i : listBad())
                for (uint32_t v : {edge[i].u, edge[i].v}) {
                    if (!bad(edge[i])) break;
                    seeds.assign(1, v);
                    again |= improve();
                }
            any |= again;
        }
        return any;
    }
    // Flipping everything in a connected group changes no relation's flag, so
    // choose the version of each group which flips fewer patches.
    void fewestPatches() {
        UnionFind uf(n);
        for (auto& e : edge) uf.join(e.u, e.v);
        std::vector<int64_t> bal(n, 0);
        for (uint32_t v = 0; v < n; v++) bal[uf.find(v)] += x[v] ? 1 : -1;
        for (uint32_t v = 0; v < n; v++) if (bal[uf.find(v)] > 0) x[v] ^= 1;
    }
};

// Chooses the patches to flip and updates the rows to match.
static std::vector<char> unflip(std::vector<Row>& rows, size_t patches, double effort) {
    // One flip outweighs all score differences put together.
    std::vector<Edge> edges;
    edges.reserve(rows.size());
    int64_t unit = 1;
    for (auto& r : rows) unit += std::llround(1000 * r.score);
    for (auto& r : rows) edges.push_back({r.m, r.n, r.flipped, unit + std::llround(1000 * r.score)});
    Solver s(patches, std::move(edges));
    s.solve(effort);
    // T' = X_N * T * X_M, where X negates ux (0 - v avoids writing "-0")
    for (auto& r : rows) {
        const bool xm = s.x[r.m], xn = s.x[r.n];
        if (xm != xn) { r.t[0] = 0 - r.t[0]; r.flipped = !r.flipped; }
        if (xn) { r.t[1] = 0 - r.t[1]; r.t[2] = 0 - r.t[2]; }
        if (xm) r.t[3] = 0 - r.t[3];
    }
    return s.x;
}

static void copyPatch(const std::string& from, const std::string& to, bool flip) {
    std::vector<gridPointStruct> g;
    try { g = readPoints(from); }
    catch (const std::exception& e) { throw std::runtime_error(from + ": " + e.what()); }
    if (flip) for (auto& q : g) q.ux = 0 - q.ux;
    std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(to.c_str(), "wb"), std::fclose);
    if (!f) throw std::runtime_error("cannot write " + to);
    if (std::fwrite(g.data(), sizeof(gridPointStruct), g.size(), f.get()) != g.size() || std::fclose(f.release()))
        throw std::runtime_error("error writing " + to);
}

// -------------------------------------------------------------------- main
static double positiveNumber(const char* s, const char* what) {
    char* end = nullptr;
    double v = std::strtod(s, &end);
    if (end == s || *end || !std::isfinite(v) || v <= 0)
        throw std::runtime_error(std::string(what) + " must be a positive number");
    return v;
}

// Runs fn(i) for i = 0..n-1, in order, across threads, showing progress.
template <class F> static void parallelFor(const char* what, size_t n, unsigned threads, F fn) {
    using clock = std::chrono::steady_clock;
    std::atomic<size_t> next{0}, done{0};
    std::atomic<bool> stop{false};
    std::mutex mx;
    std::exception_ptr err;
    auto t0 = clock::now(), last = t0;
    auto secs = [&](clock::time_point t) { return std::chrono::duration<double>(t - t0).count(); };
    auto work = [&] {
        try {
            for (size_t i; !stop && (i = next++) < n;) {
                fn(i);
                size_t d = ++done;
                std::unique_lock<std::mutex> lk(mx, std::try_to_lock);
                auto now = clock::now();
                if (lk && now - last > std::chrono::seconds(2)) {
                    last = now;
                    std::fprintf(stderr, "\r%s: %zu / %zu (about %.0f s left)      ", what, d, n, secs(now) * (n - d) / d);
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(mx);
            if (!err) err = std::current_exception();
            stop = true;
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; t++) pool.emplace_back(work);
    work();
    for (auto& t : pool) t.join();
    if (err) std::rethrow_exception(err);
    std::fprintf(stderr, "\r%s: %zu in %.1f s                              \n", what, n, secs(clock::now()));
}

int main(int argc, char** argv) {
    try {
        std::vector<const char*> pos;
        double uvtol = 0, minScore = 0, memGB = 4, effort = 1;
        unsigned threads = std::max(1u, std::thread::hardware_concurrency());
        bool svg = false;
        for (int i = 1; i < argc; i++) {
            auto opt = [&](const char* name) { return !std::strcmp(argv[i], name) && i + 1 < argc; };
            if (!std::strcmp(argv[i], "--svg")) svg = true;
            else if (opt("--uvtol")) uvtol = positiveNumber(argv[++i], "--uvtol");
            else if (opt("--minscore")) minScore = positiveNumber(argv[++i], "--minscore");
            else if (opt("--effort")) effort = positiveNumber(argv[++i], "--effort");
            else if (opt("--mem")) memGB = positiveNumber(argv[++i], "--mem");
            else if (opt("--threads")) threads = (unsigned)std::max(1.0, std::min(1024.0, positiveNumber(argv[++i], "--threads")));
            else if (!std::strncmp(argv[i], "--", 2)) throw std::runtime_error(std::string("bad option ") + argv[i]);
            else pos.push_back(argv[i]);
        }
        if (pos.size() != 3 && pos.size() != 4) {
            std::fprintf(stderr,
                "Usage: %s DIR threshold rel.csv [OUTDIR] [options]\n"
                "  DIR            directory of patch_<N>.bin files\n"
                "  threshold      max 3D distance between overlapping surfaces (volume units)\n"
                "  rel.csv        rows of M,N,score,overlap,a,b,c,d,e,f,flipped (transform maps\n"
                "                 M to N; N < M; flipped = 1 if M must be mirrored to align with N)\n"
                "  OUTDIR         write all patches here, flipping some (ux -> -ux) to leave as\n"
                "                 few flipped rows as possible; rel.csv then describes OUTDIR\n"
                "  --uvtol X      in-surface error at which a point scores 0 (volume units;\n"
                "                 default: threshold)\n"
                "  --minscore S   only write pairs scoring more than S (default 0)\n"
                "  --svg          a..f in SVG/canvas order instead of row-major order\n"
                "  --effort X     search X times as hard for the best flips (default 1)\n"
                "  --threads T    default: all cores\n"
                "  --mem GB       memory for loaded patches (default 4); more means fewer re-reads\n",
                argv[0]);
            return 1;
        }
        const std::string dir = pos[0], csv = pos[2], partial = csv + ".partial";
        const double thr = positiveNumber(pos[1], "threshold");
        if (uvtol == 0) uvtol = thr;

        const std::string outDir = pos.size() == 4 ? pos[3] : "";
        const std::vector<Entry> entries = listPatches(dir);
        std::fprintf(stderr, "%zu patches\n", entries.size());
        if (!outDir.empty()) {  // find any problem now, not after hours of work
            std::filesystem::create_directories(outDir);
            if (std::filesystem::equivalent(dir, outDir)) throw std::runtime_error("OUTDIR must not be DIR");
            if (!listPatches(outDir).empty())
                throw std::runtime_error(outDir + " already contains patches; empty it or choose another folder");
        }
        std::unique_ptr<FILE, int (*)(FILE*)> out(std::fopen(partial.c_str(), "wb"), std::fclose);
        if (!out) throw std::runtime_error("cannot write " + partial);

        Cache cache(dir, entries, thr, (size_t)(memGB * 1e9));
        std::vector<Summary> summary(entries.size());
        std::atomic<uint64_t> points{0};
        parallelFor("Reading patches", entries.size(), threads, [&](size_t i) {
            if (auto p = cache.get((uint32_t)i)) {
                summary[i] = summarise(*p);
                points += p->filePoints;
            }
        });
        if (!outDir.empty()) {
            const double need = (double)points * sizeof(gridPointStruct);
            const double room = (double)std::filesystem::space(outDir).available;
            if (need > room) {
                char msg[160];
                std::snprintf(msg, sizeof msg, ": not enough disk space (%.1f GB needed, %.1f GB free)", need / 1e9, room / 1e9);
                throw std::runtime_error(outDir + msg);
            }
        }
        const uint64_t firstLoads = cache.loads;
        const SpatialIndex index(summary);

        std::atomic<uint64_t> tested{0}, overlaps{0}, flipped{0}, scaled{0}, rows{0};
        std::mutex outMx;
        std::vector<Row> kept;  // only used with OUTDIR
        auto format = [&](const Row& r, std::string& text) {
            const double svgOrder[6] = {r.t[0], r.t[3], r.t[1], r.t[4], r.t[2], r.t[5]};
            const double* m = svg ? svgOrder : r.t;
            char line[360];
            // M before N is deliberate: existing tools expect it.
            std::snprintf(line, sizeof line, "%llu,%llu,%.6f,%.6g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%d\n",
                          (unsigned long long)entries[r.m].num, (unsigned long long)entries[r.n].num, r.score, r.area,
                          m[0], m[1], m[2], m[3], m[4], m[5], (int)r.flipped);
            text += line;
        };
        auto write = [&](const std::string& text) {
            if (std::fwrite(text.data(), 1, text.size(), out.get()) != text.size())
                throw std::runtime_error("error writing " + partial);
        };
        parallelFor("Aligning patches", index.order.size(), threads, [&](size_t rank) {
            static thread_local std::vector<uint32_t> cand;
            index.partners(rank, cand);
            if (cand.empty()) return;
            const uint32_t me = index.order[rank];
            auto mine = cache.get(me);
            if (!mine) return;
            std::vector<Row> mineRows;
            for (uint32_t other : cand) {
                auto theirs = cache.get(other);
                if (!theirs) continue;
                const bool first = me < other;  // is `me` patch N (the lower number)?
                Alignment r = align(first ? *mine : *theirs, first ? *theirs : *mine, thr, uvtol);
                tested++;
                if (!r.overlap) continue;
                overlaps++;
                scaled += r.scaled;
                if (!(r.score > minScore)) continue;
                rows++;
                flipped += r.flipped;
                Row row{std::max(me, other), std::min(me, other), r.score, r.area, {}, r.flipped};
                std::copy(r.m, r.m + 6, row.t);
                mineRows.push_back(row);
            }
            if (mineRows.empty()) return;
            std::string text;
            if (outDir.empty()) for (auto& row : mineRows) format(row, text);
            std::lock_guard<std::mutex> lk(outMx);
            if (outDir.empty()) write(text);
            else kept.insert(kept.end(), mineRows.begin(), mineRows.end());
        });
        const uint64_t reloads = cache.loads - firstLoads;

        if (!outDir.empty()) {
            cache.clear();
            // Sorted, so that the result does not depend on thread timing
            std::sort(kept.begin(), kept.end(), [](const Row& a, const Row& b) { return a.m != b.m ? a.m < b.m : a.n < b.n; });
            std::fprintf(stderr, "Choosing patches to flip: %llu of %zu rows are flips\n", (unsigned long long)flipped, kept.size());
            const std::vector<char> flip = unflip(kept, entries.size(), effort);
            flipped = 0;
            std::string text;
            for (auto& r : kept) {
                flipped += r.flipped;
                format(r, text);
                if (text.size() > (1 << 20)) { write(text); text.clear(); }
            }
            write(text);
            std::atomic<uint64_t> nFlipped{0}, nWritten{0};
            parallelFor("Writing patches", entries.size(), threads, [&](size_t i) {
                if (cache.unreadable((uint32_t)i)) return;
                copyPatch(patchPath(dir, entries[i]), patchPath(outDir, entries[i]), flip[i]);
                nWritten++;
                nFlipped += flip[i];
            });
            std::fprintf(stderr, "%llu patches written to %s, %llu of them flipped\n",
                         (unsigned long long)nWritten, outDir.c_str(), (unsigned long long)nFlipped);
        }
        if (std::fclose(out.release())) throw std::runtime_error("error writing " + partial);
        std::filesystem::rename(partial, csv);

        std::fprintf(stderr, "%llu pairs tested, %llu overlap, %llu rows written to %s\n",
                     (unsigned long long)tested, (unsigned long long)overlaps, (unsigned long long)rows, csv.c_str());
        std::fprintf(stderr, "Files re-read because of the memory limit: %llu\n",
                     (unsigned long long)reloads);
        std::fprintf(stderr, "Rows where M is%s flipped: %llu\n", outDir.empty() ? "" : " still", (unsigned long long)flipped);
        if (scaled) std::fprintf(stderr, "WARNING: %llu overlapping pairs have UV scales more than 5%% apart, so "
                                 "their alignment is only approximate\n", (unsigned long long)scaled);
        if (cache.failures) {
            std::fprintf(stderr, "WARNING: %llu files were skipped\n", (unsigned long long)cache.failures);
            return 3;
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "\nError: %s\n", e.what());
        return 1;
    }
}