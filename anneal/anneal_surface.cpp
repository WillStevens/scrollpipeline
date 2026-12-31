// anneal_surface.cpp - choose which patches to omit from a 2D surface embedded in 3D.
//
// Build:  g++ -std=c++17 -O3 -march=native -fno-math-errno -fopenmp anneal_surface.cpp -o anneal_surface
//         (also builds and runs correctly without -fopenmp)
//
// How it works
//  * Best-first placement (always the best relation between a placed and an unplaced patch) is the
//    same thing as a maximum spanning tree. The tree is kept up to date as patches are omitted or
//    reinstated, so only patches whose route to the root changes are placed again.
//  * Relations whose two patches lie on different sheets where they overlap (a 3D gap) are ignored,
//    because a high alignment score does not show that two patches are on the same sheet.
//  * Pieces are assembled by joining parts along relations, best supported first. A join needs several
//    patches on each side whose relations agree on it, and is refused if the two parts would then lie
//    on top of each other at different depths in 3D.
//  * Positions are averaged over all neighbours ("smoothing") at the start, at intervals and at the end.
//    Each relation that agrees with the averaged layout is replaced by its averaged value, so that
//    small errors no longer add up along the tree and pieces come out straight.
//  * Each patch is a truncated 4th-degree polynomial surface. Placed patches are sampled on a fixed
//    2D grid. Every grid cell lists the patches covering it, with 3D position and normal.
//  * Penalties are accumulated as integers, so incremental totals equal a full recomputation exactly,
//    whatever the order of operations or number of threads.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#else
static int omp_get_thread_num() { return 0; }
static int omp_get_max_threads() { return 1; }
#endif
using std::string;
using std::vector;
typedef int64_t i64;

// ---------------------------------------------------------------- options
struct Options {
    string rel = "rel.csv", centres = "patchVolCoords.csv", samples = "samples", bad, initial, initialPoses, out = ".";
    bool keepBad = false, scoreOnly = false, checkedOnly = false;
    double scale3d = 0.25, minScore = 0.5, cellSize = 1, maxGap = 7, smoothCut = 40, orderScore = 1, orderOverlap = 3e-4, joinConflict = 0.2, joinSlack = 1200, pieceCost = 1000000;
    int sampleStep = 5, minPiece = 20, smoothRounds = 6, joinSupport = 1, topPieces = 50, joinTrials = 4;
    double normalOk = 4, normalBad = 12, tangentOk = 10, tangentBad = 40, stretchOk = 10, stretchBad = 40, drift = 0.4;
    double wOverlap = 10, wStretch = 0.2;
    double roundRest = 4, tStart = 0.1, tEnd = 0.02, groupProb = 0.1;
    i64 iterations = 0, checkEvery = 100000;
    double timeLimit = 900, report = 30, centreWarn = 20, fitWarn = 8;
    uint64_t seed = 1;
    int threads = 0, parallelMin = 100, bigMove = 500;
};

static const char *USAGE =
"anneal_surface: choose which patches to omit from a surface, by simulated annealing\n"
"Inputs\n"
"  --rel FILE           relations (default rel.csv)\n"
"  --centres FILE       3D patch centres (patchVolCoords.csv)\n"
"  --samples DIR        directory of sample_<N>.bin (samples)\n"
"  --bad FILE           suspected bad patches; they start omitted but may be reinstated\n"
"  --keep-bad           keep every patch in --bad omitted permanently\n"
"  --initial FILE       patches to omit at the start; replaces --bad as the starting state\n"
"  --initial-poses FILE start from the layout in a poses.csv; patches not in it start omitted\n"
"  --out DIR            existing directory for excluded.csv and poses.csv (.)\n"
"Geometry\n"
"  --scale3d X          3D distance * X = 2D distance (0.25)\n"
"  --min-score X        ignore relations scoring below X (0.5)\n"
"  --order-score A      relations are used for placement in order of A * score + B * overlap,\n"
"  --order-overlap B    highest first; overlap is in square voxels (1 and 0.0003)\n"
"  --max-gap X          ignore relations whose patches are more than X voxels apart, along the\n"
"                       normal, where they overlap (median); 0 = no check (7)\n"
"  --checked-only       also ignore relations whose patches do not overlap, so cannot be checked\n"
"  --join-support N     patches on each side that must agree on a join, for the weakest joins allowed (1)\n"
"  --join-conflict X    refuse to join two parts if more than this fraction of their overlap\n"
"                       conflicts in 3D (0.2)...\n"
"  --join-slack X       ...unless the conflict covers less than X area units per supporting patch;\n"
"                       annealing can then omit the few patches responsible (1200)\n"
"  --join-trials N      well supported joins refused above are averaged and scored, and kept if the\n"
"                       score improves; stop after N failures per round (4)\n"
"  --piece-cost X       a piece adds its area minus X to the score, or nothing if that is negative,\n"
"                       so joining two large pieces gains X (1000000)\n"
"  --smooth-rounds N    how many times to re-average the layout while annealing; 0 = never average (6)\n"
"  --smooth-cut X       relations further than X voxels from the averaged layout are not smoothed (40)\n"
"  --cell-size X        2D grid spacing (1)\n"
"  --sample-step N      score every Nth grid point in x and y; 1 = full resolution (5)\n"
"  --top-pieces N       only the area of the N largest pieces counts, which encourages pieces to\n"
"                       join; penalties count for every piece; 0 = no limit (50)\n"
"  --min-piece N        pieces with fewer than N patches add no area (20)\n"
"Score = area - w-overlap * overlap - w-stretch * stretch   (distances in voxels)\n"
"  --w-overlap X (10)    --w-stretch X (0.2)\n"
"  --normal-ok X (4)    --normal-bad X (12)\n"
"  --tangent-ok X (10)  --tangent-bad X (40)\n"
"  --stretch-ok X (10)  --stretch-bad X (40)\n"
"  --drift X            allowed drift is X * L^2 voxels for a loop of L patches (0.4)\n"
"Annealing\n"
"  --iterations N       number of moves; 0 = run until the time limit (0)\n"
"  --time-limit SEC     0 = no limit (900). A given seed and --iterations is repeatable\n"
"                       provided the time limit does not cut the run short.\n"
"  --seed N (1)\n"
"  --t-start X (0.1)    start temperature / median score change of recent random moves\n"
"  --t-end X (0.02)     end temperature, same units\n"
"  --group-prob X (0.1) chance of a multi-patch move at the start; falls to 0 half way\n"
"  --round-rest X       with a time limit, anneal for at least X times as long as the last layout\n"
"                       round took before starting another (4)\n"
"  --big-move N         omitting a patch with M > N patches placed beyond it is tried with\n"
"                       probability N/M, because its cost is proportional to M; 0 = off (500)\n"
"Other\n"
"  --threads N          (all cores)\n"
"  --parallel-min N     use threads for moves that re-place at least N patches (100)\n"
"  --check-every N      moves between full-recomputation checks; 0 = only at the end (100000)\n"
"  --report SEC (30)    --centre-warn VOXELS (20)   --fit-warn VOXELS (8)\n"
"  --score-only         score the starting state, write poses.csv and stop\n";

static void die(const string &m) { fprintf(stderr, "ERROR: %s\n", m.c_str()); exit(1); }
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static Options parse(int argc, char **argv) {
    Options o;
    std::map<string, string *> S{{"--rel", &o.rel}, {"--centres", &o.centres}, {"--samples", &o.samples},
                                 {"--bad", &o.bad}, {"--initial", &o.initial}, {"--initial-poses", &o.initialPoses}, {"--out", &o.out}};
    std::map<string, bool *> B{{"--keep-bad", &o.keepBad}, {"--score-only", &o.scoreOnly}, {"--checked-only", &o.checkedOnly}};
    std::map<string, int *> I{{"--sample-step", &o.sampleStep}, {"--min-piece", &o.minPiece}, {"--threads", &o.threads},
                              {"--parallel-min", &o.parallelMin}, {"--big-move", &o.bigMove}, {"--smooth-rounds", &o.smoothRounds}, {"--join-support", &o.joinSupport}, {"--top-pieces", &o.topPieces}, {"--join-trials", &o.joinTrials}};
    std::map<string, i64 *> L{{"--iterations", &o.iterations}, {"--check-every", &o.checkEvery}};
    std::map<string, double *> D{
        {"--scale3d", &o.scale3d}, {"--min-score", &o.minScore}, {"--max-gap", &o.maxGap}, {"--smooth-cut", &o.smoothCut}, {"--order-score", &o.orderScore}, {"--order-overlap", &o.orderOverlap}, {"--join-conflict", &o.joinConflict}, {"--join-slack", &o.joinSlack}, {"--piece-cost", &o.pieceCost}, {"--cell-size", &o.cellSize},
        {"--normal-ok", &o.normalOk}, {"--normal-bad", &o.normalBad}, {"--tangent-ok", &o.tangentOk},
        {"--tangent-bad", &o.tangentBad}, {"--stretch-ok", &o.stretchOk}, {"--stretch-bad", &o.stretchBad},
        {"--drift", &o.drift}, {"--w-overlap", &o.wOverlap}, {"--w-stretch", &o.wStretch}, {"--round-rest", &o.roundRest}, {"--t-start", &o.tStart},
        {"--t-end", &o.tEnd}, {"--group-prob", &o.groupProb}, {"--time-limit", &o.timeLimit}, {"--report", &o.report},
        {"--centre-warn", &o.centreWarn}, {"--fit-warn", &o.fitWarn}};
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--help" || a == "-h") { fputs(USAGE, stdout); exit(0); }
        if (B.count(a)) { *B[a] = true; continue; }
        bool known = S.count(a) || I.count(a) || L.count(a) || D.count(a) || a == "--seed";
        if (!known) die("unknown option " + a + " (try --help)");
        if (++i >= argc) die("missing value for " + a);
        if (S.count(a)) { *S[a] = argv[i]; continue; }
        char *end;
        if (D.count(a)) *D[a] = strtod(argv[i], &end);
        else {
            i64 v = strtoll(argv[i], &end, 10);
            if (I.count(a)) *I[a] = (int)v; else if (L.count(a)) *L[a] = v; else o.seed = (uint64_t)v;
        }
        if (*end || end == argv[i]) die("bad value for " + a + ": " + argv[i]);
    }
    if (o.sampleStep < 1 || o.cellSize <= 0 || o.scale3d <= 0) die("--sample-step, --cell-size and --scale3d must be positive");
    if (o.normalBad <= o.normalOk || o.tangentBad <= o.tangentOk || o.stretchBad <= o.stretchOk) die("each -bad limit must exceed its -ok limit");
    if (o.tStart <= 0 || o.tEnd <= 0) die("temperatures must be positive");
    if (!o.scoreOnly && o.iterations <= 0 && o.timeLimit <= 0) die("give --iterations or --time-limit");
    if (o.keepBad && o.bad.empty()) die("--keep-bad needs --bad");
    if (o.threads <= 0) o.threads = omp_get_max_threads();
#ifndef _OPENMP
    o.threads = 1;
#endif
    return o;
}

// ---------------------------------------------------------------- input data
struct Pose { double c = 1, s = 0, x = 0, y = 0; };               // rotation (cos, sin) then translation
static Pose mul(const Pose &p, const Pose &q) {                    // p after q
    return {p.c * q.c - p.s * q.s, p.s * q.c + p.c * q.s, p.c * q.x - p.s * q.y + p.x, p.s * q.x + p.c * q.y + p.y};
}
// Without this, rounding errors in the length of (c, s) grow every time poses are averaged.
static Pose unit(const Pose &p) { double g = std::hypot(p.c, p.s); return {p.c / g, p.s / g, p.x, p.y}; }
static Pose inverse(const Pose &p) { return {p.c, -p.s, -(p.c * p.x + p.s * p.y), p.s * p.x - p.c * p.y}; }

struct Relation {                                                  // A maps u's frame into v's frame
    int u, v;
    float score, overlap;                                          // overlap: area on the 3D surface, square voxels
    double order;                                                  // placement priority, higher first
    bool off;                                                      // conflicts with the current layout: not used for placement
    bool checked;                                                  // passed the 3D check
    Pose A, inv, raw;                                              // raw: as read from the file
};
struct Point2 { float x, y; };
struct Patch {
    int id = 0;
    float cx = 0, cy = 0, cz = 0;                                  // 3D centre
    float radius = 0, area = 0;
    float coef[3][16] = {};                                        // polynomial in (ux/radius, uy/radius)
    vector<Point2> hull;                                           // counter-clockwise
};
struct Adj { int node, rel; };
struct Problem {
    vector<Patch> P;
    vector<Relation> R;                                            // sorted best first, so index = rank
    int usable = 0;                                                // R[usable...] are off
    vector<int> start;                                             // CSR adjacency
    vector<Adj> adj;
    std::unordered_map<int, int> index;                            // patch number -> index
};

static vector<char> readFile(const string &name, bool must = true) {
    FILE *f = fopen(name.c_str(), "rb");
    if (!f) { if (must) die("cannot open " + name); return {}; }
    vector<char> b;
    char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) b.insert(b.end(), buf, buf + n);
    fclose(f);
    return b;
}

// Calls fn(values) for each line; lines without exactly nf finite numbers are counted as malformed.
template <class F> static void readCsv(const string &name, int nf, F fn) {
    vector<char> b = readFile(name);
    b.push_back('\n'); b.push_back(0);
    i64 malformed = 0;
    double v[16];
    for (char *p = b.data(), *endAll = b.data() + b.size() - 1; p < endAll;) {
        char *nl = (char *)memchr(p, '\n', endAll - p);
        *nl = 0;
        if (nl > p && nl[-1] == '\r') nl[-1] = 0;
        if (*p) {
            char *q = p;
            bool ok = true;
            for (int k = 0; k < nf && ok; k++) {
                char *e;
                v[k] = strtod(q, &e);
                ok = e != q && std::isfinite(v[k]) && *e == (k + 1 < nf ? ',' : 0);
                q = e + 1;
            }
            if (ok) fn(v); else malformed++;
        }
        p = nl + 1;
    }
    if (malformed) printf("WARNING: %s: skipped %lld malformed lines\n", name.c_str(), (long long)malformed);
}

static inline void basis(float u, float v, float *m) {
    int k = 0;
    float a = 1;
    for (int i = 0; i < 5; i++, a *= u) { float b = a; for (int j = 0; i + j < 5; j++, b *= v) m[k++] = b; }
    m[15] = 0;
}

// Least squares for one degree. Returns false when the points do not determine the fit.
static bool fitDegree(const vector<double> &pt, double radius, int degree, float coef[3][16]) {
    int n = (int)pt.size() / 5, use[15], K = 0, k = 0;
    for (int i = 0; i < 5; i++) for (int j = 0; i + j < 5; j++, k++) if (i + j <= degree) use[K++] = k;
    if (n < K + 3) return false;
    double A[15][18] = {};
    // positions are fitted relative to the last point (the centre) to keep the numbers small
    const double *o = &pt[(n - 1) * 5];
    for (int q = 0; q < n; q++) {
        double u = pt[q * 5] / radius, v = pt[q * 5 + 1] / radius, m[15];
        int t = 0;
        double a = 1;
        for (int i = 0; i < 5; i++, a *= u) { double b = a; for (int j = 0; i + j < 5; j++, b *= v) m[t++] = b; }
        for (int i = 0; i < K; i++) {
            for (int j = 0; j < K; j++) A[i][j] += m[use[i]] * m[use[j]];
            for (int d = 0; d < 3; d++) A[i][15 + d] += m[use[i]] * (pt[q * 5 + 2 + d] - o[2 + d]);
        }
    }
    double diag[15];
    for (int i = 0; i < K; i++) diag[i] = A[i][i];
    for (int i = 0; i < K; i++) {                                  // elimination (matrix is positive definite)
        if (!(A[i][i] > 1e-7 * diag[i])) return false;
        for (int r = i + 1; r < K; r++) {
            double f = A[r][i] / A[i][i];
            for (int c = i; c < K; c++) A[r][c] -= f * A[i][c];
            for (int d = 0; d < 3; d++) A[r][15 + d] -= f * A[i][15 + d];
        }
    }
    memset(coef, 0, sizeof(float) * 48);
    for (int d = 0; d < 3; d++) {
        double x[15];
        for (int i = K - 1; i >= 0; i--) {
            double t = A[i][15 + d];
            for (int c = i + 1; c < K; c++) t -= A[i][c] * x[c];
            x[i] = t / A[i][i];
            coef[d][use[i]] = (float)x[i];
        }
        coef[d][0] = (float)(x[0] + o[2 + d]);
    }
    return true;
}
static bool fit(const vector<double> &pt, double radius, float coef[3][16]) {
    for (int d = 4; d >= 1; d--) if (fitDegree(pt, radius, d, coef)) return true;
    return false;
}
static void evalPatch(const Patch &p, float ux, float uy, float *out) {
    float m[16];
    basis(ux / p.radius, uy / p.radius, m);
    for (int d = 0; d < 3; d++) { float t = 0; for (int k = 0; k < 16; k++) t += p.coef[d][k] * m[k]; out[d] = t; }
}

// Position and unit normal at (u, v) = (ux, uy) / radius.
static inline void surfaceAt(const Patch &P, float u, float v, float *w, float *N) {
    float pu[5] = {1, u, u * u, u * u * u, u * u * u * u}, pv[5] = {1, v, v * v, v * v * v, v * v * v * v};
    float B[15], U[15], V[15], du[3], dv[3];
    int k = 0;
    for (int c = 0; c < 5; c++) for (int d = 0; c + d < 5; d++, k++) {
        B[k] = pu[c] * pv[d];
        U[k] = c ? c * pu[c - 1] * pv[d] : 0;
        V[k] = d ? d * pu[c] * pv[d - 1] : 0;
    }
    for (int d = 0; d < 3; d++) {
        float s0 = 0, s1 = 0, s2 = 0;
        for (int q = 0; q < 15; q++) { s0 += P.coef[d][q] * B[q]; s1 += P.coef[d][q] * U[q]; s2 += P.coef[d][q] * V[q]; }
        w[d] = s0; du[d] = s1; dv[d] = s2;
    }
    N[0] = du[1] * dv[2] - du[2] * dv[1]; N[1] = du[2] * dv[0] - du[0] * dv[2]; N[2] = du[0] * dv[1] - du[1] * dv[0];
    float g = std::sqrt(N[0] * N[0] + N[1] * N[1] + N[2] * N[2]);
    g = g > 0 ? 1 / g : 0;
    for (int d = 0; d < 3; d++) N[d] *= g;
}

static vector<Point2> convexHull(vector<Point2> p) {
    std::sort(p.begin(), p.end(), [](Point2 a, Point2 b) { return a.x < b.x || (a.x == b.x && a.y < b.y); });
    auto cross = [](Point2 o, Point2 a, Point2 b) {
        return (double)(a.x - o.x) * (b.y - o.y) - (double)(a.y - o.y) * (b.x - o.x);
    };
    vector<Point2> h(2 * p.size() + 1);
    int k = 0;
    for (size_t i = 0; i < p.size(); i++) { while (k >= 2 && cross(h[k - 2], h[k - 1], p[i]) <= 0) k--; h[k++] = p[i]; }
    for (int i = (int)p.size() - 2, t = k + 1; i >= 0; i--) { while (k >= t && cross(h[k - 2], h[k - 1], p[i]) <= 0) k--; h[k++] = p[i]; }
    h.resize(k > 1 ? k - 1 : k);
    return h;
}
static bool inside(const Patch &p, double x, double y) {
    for (size_t i = 0; i < p.hull.size(); i++) {
        Point2 a = p.hull[i], b = p.hull[(i + 1) % p.hull.size()];
        if ((b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x) < 0) return false;
    }
    return true;
}

// Median distance between two related patches, along the normal, where they overlap; -1 if they do not.
static float gapOf(const Problem &pr, const Relation &r) {
    const Patch &a = pr.P[r.u], &b = pr.P[r.v];
    const double st = 4;
    vector<float> g;
    int m = (int)(a.radius / st);
    for (int j = -m; j <= m; j++) for (int i = -m; i <= m; i++) {
        double x = i * st, y = j * st;
        double X = r.A.c * x - r.A.s * y + r.A.x, Y = r.A.s * x + r.A.c * y + r.A.y;
        if (X * X + Y * Y > b.radius * b.radius || !inside(a, x, y) || !inside(b, X, Y)) continue;
        float p[3], q[3], N[3];
        surfaceAt(a, (float)x / a.radius, (float)y / a.radius, p, N);
        surfaceAt(b, (float)X / b.radius, (float)Y / b.radius, q, N);
        g.push_back(std::fabs((p[0] - q[0]) * N[0] + (p[1] - q[1]) * N[1] + (p[2] - q[2]) * N[2]));
    }
    if (g.size() < 2) return -1;
    std::nth_element(g.begin(), g.begin() + g.size() / 2, g.end());
    return g[g.size() / 2];
}

// Sorts relations into placement order (best first) and rebuilds the neighbour lists.
static void indexRelations(Problem &pr) {
    std::sort(pr.R.begin(), pr.R.end(), [](const Relation &a, const Relation &b) {
        if (a.off != b.off) return !a.off;
        if (a.checked != b.checked) return a.checked;
        if (a.order != b.order) return a.order > b.order;
        if (a.u != b.u) return a.u < b.u;
        if (a.v != b.v) return a.v < b.v;
        return a.raw.x < b.raw.x;
    });
    pr.usable = 0;
    while (pr.usable < (int)pr.R.size() && !pr.R[pr.usable].off) pr.usable++;
    int n = (int)pr.P.size();
    pr.start.assign(n + 1, 0);
    for (auto &r : pr.R) { pr.start[r.u + 1]++; pr.start[r.v + 1]++; }
    for (int i = 0; i < n; i++) pr.start[i + 1] += pr.start[i];
    pr.adj.resize(pr.R.size() * 2);
    vector<int> pos(pr.start.begin(), pr.start.end());
    for (int i = 0; i < (int)pr.R.size(); i++) {
        pr.adj[pos[pr.R[i].u]++] = {pr.R[i].v, i};
        pr.adj[pos[pr.R[i].v]++] = {pr.R[i].u, i};
    }
}

static void load(const Options &o, Problem &pr) {
    double t0 = now();
    vector<Patch> all;
    readCsv(o.centres, 4, [&](double *v) {
        Patch p;
        p.id = (int)v[0]; p.cx = (float)v[1]; p.cy = (float)v[2]; p.cz = (float)v[3];
        all.push_back(p);
    });
    std::sort(all.begin(), all.end(), [](const Patch &a, const Patch &b) { return a.id < b.id; });
    size_t before = all.size();
    all.erase(std::unique(all.begin(), all.end(), [](const Patch &a, const Patch &b) { return a.id == b.id; }), all.end());
    if (before != all.size()) printf("WARNING: %zu duplicate centres ignored\n", before - all.size());

    int n = (int)all.size();
    vector<char> good(n, 0);
    vector<float> rms(n, 0), off(n, 0);
#pragma omp parallel for schedule(dynamic, 64) num_threads(o.threads)
    for (int i = 0; i < n; i++) {
        Patch &p = all[i];
        vector<char> b = readFile(o.samples + "/sample_" + std::to_string(p.id) + ".bin", false);
        int k = (int)(b.size() / 20);
        if (b.size() % 20 || k < 4) continue;
        const float *f = (const float *)b.data();
        vector<double> pt(f, f + k * 5);
        bool finite = true;
        double r = 0;
        for (double x : pt) finite &= std::isfinite(x);
        if (!finite) continue;
        for (int q = 0; q < k; q++) r = std::max(r, std::hypot(pt[q * 5], pt[q * 5 + 1]));
        if (r <= 0) continue;
        p.radius = (float)r;
        float c[3][16];
        if (fit(pt, r, c)) off[i] = (float)std::sqrt((c[0][0] - p.cx) * (c[0][0] - p.cx) + (c[1][0] - p.cy) * (c[1][0] - p.cy) + (c[2][0] - p.cz) * (c[2][0] - p.cz));
        pt.insert(pt.end(), {0, 0, p.cx, p.cy, p.cz});             // the definitive centre
        if (!fit(pt, r, p.coef)) continue;
        double e = 0;
        vector<Point2> hp;
        for (int q = 0; q <= k; q++) {
            float w[3];
            evalPatch(p, (float)pt[q * 5], (float)pt[q * 5 + 1], w);
            for (int d = 0; d < 3; d++) e += (w[d] - pt[q * 5 + 2 + d]) * (w[d] - pt[q * 5 + 2 + d]);
            hp.push_back({(float)pt[q * 5], (float)pt[q * 5 + 1]});
        }
        rms[i] = (float)std::sqrt(e / (k + 1));
        p.hull = convexHull(hp);
        for (size_t q = 0; q < p.hull.size(); q++) {
            Point2 a = p.hull[q], d = p.hull[(q + 1) % p.hull.size()];
            p.area += 0.5f * (a.x * d.y - a.y * d.x);
        }
        good[i] = p.hull.size() >= 3 && p.area > 0;
    }
    auto list = [&](const char *what, auto test) {
        i64 c = 0;
        string s;
        for (int i = 0; i < n; i++) if (test(i)) if (++c <= 10) s += " " + std::to_string(all[i].id);
        if (c) printf("WARNING: %lld patches %s, e.g.%s\n", (long long)c, what, s.c_str());
    };
    list("skipped: missing or malformed samples", [&](int i) { return !good[i]; });
    list("have a fit to the samples that passes far from the given centre", [&](int i) { return good[i] && off[i] > o.centreWarn; });
    list("have a large polynomial fit error", [&](int i) { return good[i] && rms[i] > o.fitWarn; });
    for (int i = 0; i < n; i++) if (good[i]) { pr.index[all[i].id] = (int)pr.P.size(); pr.P.push_back(std::move(all[i])); }

    i64 rows = 0, flipped = 0, low = 0, unknown = 0, nonRigid = 0;
    // Rows are patch1,patch2,score,overlap,a,b,c,d,e,f,flip. Files without the overlap column still work.
    int columns = 1;
    {
        FILE *f = fopen(o.rel.c_str(), "rb");
        if (!f) die("cannot open " + o.rel);
        for (int c; (c = fgetc(f)) != EOF && c != '\n';) columns += c == ',';
        fclose(f);
    }
    if (columns != 10 && columns != 11) die(o.rel + ": expected 11 columns (or 10 without overlap), found " + std::to_string(columns));
    if (columns == 10) printf("WARNING: %s has no overlap column; relations are ordered by score only\n", o.rel.c_str());
    readCsv(o.rel, columns, [&](double *w) {
        rows++;
        double v[10], overlap = columns == 11 ? w[3] : 0;
        for (int i = 0; i < 10; i++) v[i] = w[i < 3 || columns == 10 ? i : i + 1];
        if (v[9] != 0) { flipped++; return; }
        if (v[2] < o.minScore) { low++; return; }
        auto a = pr.index.find((int)v[0]), b = pr.index.find((int)v[1]);
        if (a == pr.index.end() || b == pr.index.end() || a->second == b->second) { unknown++; return; }
        double g = std::hypot(v[3], v[6]);
        if (std::fabs(g - 1) > 0.01 || std::fabs(v[3] - v[7]) > 0.01 || std::fabs(v[4] + v[6]) > 0.01) { nonRigid++; return; }
        Relation r;
        r.u = a->second; r.v = b->second; r.score = (float)v[2]; r.overlap = (float)overlap;
        r.order = o.orderScore * v[2] + o.orderOverlap * overlap;
        r.A = {v[3] / g, v[6] / g, v[5], v[8]};
        r.raw = r.A;
        r.off = r.checked = false;
        r.inv = inverse(r.A);
        pr.R.push_back(r);
    });
    indexRelations(pr);
    printf("Loaded %d patches and %zu relations in %.1f s (of %lld rows: %lld flipped, %lld low score, %lld unknown patch, %lld not rigid)\n",
           (int)pr.P.size(), pr.R.size(), now() - t0, (long long)rows, (long long)flipped, (long long)low, (long long)unknown, (long long)nonRigid);
    if (pr.P.empty() || pr.R.empty()) die("no usable data");
}

// Checks that relations map patch 1 -> patch 2: overlapping patches should then agree in 3D.
static void checkConvention(const Problem &pr) {
    vector<double> d[2];
    for (size_t i = 0; i < pr.R.size() && d[0].size() < 3000; i += std::max<size_t>(1, pr.R.size() / 20000)) {
        const Relation &r = pr.R[i];
        for (int mode = 0; mode < 2; mode++) {
            const Pose &A = mode ? r.inv : r.A;
            for (Point2 h : pr.P[r.u].hull) {
                double x = 0.7 * h.x, y = 0.7 * h.y, X = A.c * x - A.s * y + A.x, Y = A.s * x + A.c * y + A.y;
                if (!inside(pr.P[r.u], x, y) || !inside(pr.P[r.v], X, Y)) continue;
                float a[3], b[3];
                evalPatch(pr.P[r.u], (float)x, (float)y, a);
                evalPatch(pr.P[r.v], (float)X, (float)Y, b);
                d[mode].push_back(std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])));
                break;
            }
        }
    }
    if (d[0].size() < 30 || d[1].size() < 30) { printf("WARNING: too few overlapping relations to check the transform direction\n"); return; }
    for (auto &v : d) std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    double f = d[0][d[0].size() / 2], b = d[1][d[1].size() / 2];
    printf("Transform check: median 3D mismatch %.1f voxels as documented, %.1f if reversed\n", f, b);
    if (f > 0.5 * b) die("the relations do not look like patch 1 -> patch 2 transforms");
}

// Drops relations that fail the 3D check. Run after checkConvention().
static void dropGaps(const Options &o, Problem &pr) {
    if (o.maxGap <= 0) return;
    double t0 = now();
    int m = (int)pr.R.size(), wide = 0, unchecked = 0, k = 0;
    vector<float> gap(m);
#pragma omp parallel for schedule(dynamic, 256) num_threads(o.threads)
    for (int i = 0; i < m; i++) gap[i] = gapOf(pr, pr.R[i]);
    for (int i = 0; i < m; i++) {
        if (gap[i] > o.maxGap) { wide++; continue; }
        if (gap[i] < 0) { unchecked++; if (o.checkedOnly) continue; }
        pr.R[k] = pr.R[i];
        pr.R[k++].checked = gap[i] >= 0;
    }
    pr.R.resize(k);
    indexRelations(pr);
    printf("3D check: %d relations kept, %d dropped for a gap over %g voxels, %d without overlap %s (%.1f s)\n", k, wide, o.maxGap,
           unchecked, o.checkedOnly ? "dropped" : "kept", now() - t0);
    if (!k) die("no relations left");
}

// ---------------------------------------------------------------- surface: layout + score, kept incrementally
static const int TB = 4, TS = 1 << TB, TC = TS * TS;               // grid tiles of 16 x 16 cells
static const double Q = 1024;                                      // penalties are stored in units of 1/Q
struct Entry { float v[6]; int p; };                               // one patch over one grid point: position, normal
struct Cell {                                                      // the patches over one grid point
    float *f = nullptr;                                            // arrays of cap: x y z nx ny nz, patch
    int m = 0, cap = 0;
    i64 S = 0;                                                     // sum of pair penalties
    int *who() const { return (int *)(f + 6 * cap); }
};
struct Tile { int root = 0, ti = 0, tj = 0; i64 entries = 0; bool used = false; Cell cell[TC]; };
struct Sample { int ti, tj, k; Entry e; };
struct Link { int par, dep, skip, pad; };                           // skip: nearest ancestor whose depth is a multiple of 16
struct Node { Pose pose; int root = -1, parRel = -1; };            // root = -1: omitted
struct Totals { i64 cells = 0, overlap = 0; double stretch = 0, area = 0, score = 0; i64 stretchQ = 0; int pieces = 0, omitted = 0; };

struct Surface {
    const Problem &pr;
    const Options &o;
    int n;
    double h;                                                      // spacing of scored grid points
    // layout
    vector<Node> node, oldNode;
    vector<Link> link, oldLink;
    vector<char> inTree;
    // pieces, identified by the index of their root (the lowest-numbered patch)
    vector<int> size;
    vector<i64> cells;
    std::set<std::pair<i64, int>> ranked;                          // (-cells, root) of pieces that can count
    i64 topCells = 0;                                              // area of the pieces that count
    int nCounted = 0;
    // grid
    vector<Tile *> tiles;
    vector<int> freeTiles;
    struct Key { int r, i, j; bool operator==(const Key &k) const { return r == k.r && i == k.i && j == k.j; } };
    struct Hash { size_t operator()(const Key &k) const {
        uint64_t x = (uint64_t)(uint32_t)k.r * 0x9E3779B97F4A7C15ull ^ (uint64_t)(uint32_t)k.i * 0xC2B2AE3D27D4EB4Full ^ (uint64_t)(uint32_t)k.j * 0x165667B19E3779F9ull;
        return x ^ (x >> 29); } };
    std::unordered_map<Key, int, Hash> tileOf;
    vector<vector<uint32_t>> cover, oldCover;                      // grid cells under each placed patch
    vector<int> relPen;                                            // stretch penalty per relation
    int section = 0, sections = 1;                                 // see build()
    i64 areaCells = 0, overlapQ = 0, stretchQ = 0;
    int nPieces = 0, nOmitted = 0, nBig = 0;                       // nBig: pieces of at least minPiece patches

    // current move (for undo)
    int move = 0;
    vector<int> stamp, touched;
    vector<std::pair<int, char>> treeLog;
    vector<std::pair<int, int>> penLog;
    struct RootLog { int r, size; i64 cells; };
    vector<RootLog> rootLog;
    vector<int> rootStamp, relStamp;
    struct Op { uint32_t cell; bool added; Entry e; i64 S; };
    struct LoopCache { int key, L, lim; float clear; };            // see pairPenalties
    struct Worker {                                                // per-thread scratch
        vector<Op> log;
        struct Delta { int root; i64 cells; };
        vector<Delta> rootCells;
        i64 overlap = 0;
        vector<LoopCache> loops; int key = 0;
        vector<Sample> buf;
    };
    vector<Worker> W;
    i64 sArea = 0, sOverlap = 0, sStretch = 0;
    int sPieces = 0, sOmitted = 0, sBig = 0;
    // scratch for tree edits
    int op = 0;
    vector<int> lab, labStamp, cutStamp, stack, D, uf;
    bool moveActive = false;

    Surface(const Problem &p, const Options &opt) : pr(p), o(opt), n((int)p.P.size()), h(opt.cellSize * opt.sampleStep) {
        node.resize(n); oldNode.resize(n); link.assign(n, {-1, 0, -1, 0}); oldLink = link;
        inTree.assign(p.R.size(), 0); relPen.assign(p.R.size(), 0); relStamp.assign(p.R.size(), 0);
        size.assign(n, 0); cells.assign(n, 0);  stamp.assign(n, 0); rootStamp.assign(n, 0);
        cover.resize(n); oldCover.resize(n);
        lab.assign(n, 0); labStamp.assign(n, 0); cutStamp.assign(n, 0);
        W.resize(o.threads);
        for (auto &w : W) w.loops.assign(n, {0, 0, 0, 0});
        nOmitted = n;
    }
    ~Surface() { clearGrid(); }
    void clearGrid() {
        for (Tile *t : tiles) { for (Cell &c : t->cell) free(c.f); delete t; }
        tiles.clear(); freeTiles.clear(); tileOf.clear();
    }
    Surface(const Surface &) = delete;

    bool included(int i) const { return node[i].root >= 0; }

    // ---- score terms
    static double ramp(double d, double ok, double bad) { return d <= ok ? 0 : d < bad ? (d - ok) / (bad - ok) : d / bad; }
    // Number of patches in the loop made by joining a and b through the layout tree. Counting stops at
    // `enough`: a loop that long already allows all the drift seen.
    int loop(int a, int b, bool old, int enough) const {
        auto at = [&](int i) -> const Link & { return old && stamp[i] == move ? oldLink[i] : link[i]; };
        Link A = at(a), B = at(b);
        const int total = A.dep + B.dep;
        int least = std::abs(A.dep - B.dep) + 1;
        if (least >= enough) return least;
        // climb 16 levels at a time while the two are in different blocks, then one at a time
        while (a != b) {
            int ba = (A.dep + 15) >> 4, bb = (B.dep + 15) >> 4;    // skip leads to depth 16 * (block - 1)
            bool jump = ba != bb || A.skip != B.skip;
            if (ba > bb || (ba == bb && jump)) { a = A.skip; if (a < 0) return 1 << 14; A = at(a); if (ba > bb) goto next; }
            if (bb > ba || (ba == bb && jump)) { b = B.skip; if (b < 0) return 1 << 14; B = at(b); goto next; }
            if (A.dep >= B.dep) { a = A.par; if (a < 0) return 1 << 14; A = at(a); }
            else { b = B.par; if (b < 0) return 1 << 14; B = at(b); }
        next:
            if (total - A.dep - B.dep + 1 >= enough) return total - A.dep - B.dep + 1;
        }
        return total - 2 * A.dep + 1;
    }
    // smallest loop length whose allowed drift covers `excess` voxels
    int enoughFor(double excess) const {
        double L = std::ceil(std::sqrt(excess / std::max(o.drift, 1e-9)));
        return L < 1e6 ? (int)L + 1 : 1000000;
    }
    // Sum of penalties between one patch and others at one grid point. Symmetric in each pair, so what
    // was added when a patch arrived is exactly what is subtracted when it leaves.
    i64 pairPenalties(const Entry &a, const Cell &cell, Worker &w, bool old) const {
        const int BL = 32;
        const float clear0 = (float)(o.tangentOk * o.tangentOk);
        const float ok = (float)o.normalOk, bad = (float)o.normalBad, slope = 1 / (bad - ok), slope2 = 1 / bad;
        const float ax = a.v[0], ay = a.v[1], az = a.v[2], anx = a.v[3], any = a.v[4], anz = a.v[5];
        i64 S = 0;
        for (int at = 0; at < cell.m; at += BL) {
            int c = std::min(cell.m - at, BL), cap = cell.cap;
            const float *__restrict bx = cell.f + at, *__restrict by = bx + cap, *__restrict bz = by + cap,
                        *__restrict nx = bz + cap, *__restrict ny = nx + cap, *__restrict nz = ny + cap;
            const int *who = cell.who() + at;
            float dt2[BL];
            int32_t pen[BL];
#pragma GCC ivdep
            for (int i = 0; i < c; i++) {
                float dx = ax - bx[i], dy = ay - by[i], dz = az - bz[i];
                float na = std::fabs(dx * anx + dy * any + dz * anz), nb = std::fabs(dx * nx[i] + dy * ny[i] + dz * nz[i]);
                float dn = na < nb ? na : nb;
                dt2[i] = dx * dx + dy * dy + dz * dz - dn * dn;
                float r1 = (dn - ok) * slope, r2 = dn * slope2, f = dn < bad ? r1 : r2;
                f = f > 0 ? f : 0;
                pen[i] = (int32_t)(f * (float)Q + 0.5f);
            }
            for (int i = 0; i < c; i++) S += pen[i];
            for (int i = 0; i < c; i++) {
                if (dt2[i] <= clear0) continue;
                LoopCache &q = w.loops[who[i]];
                if (q.key != w.key) q = {w.key, 0, 0, clear0};
                if (dt2[i] <= q.clear) continue;                   // drift explains it
                double dt = std::sqrt((double)dt2[i]);
                if (q.L >= q.lim) {                                // not known, or only a lower bound
                    int enough = enoughFor(dt - o.tangentOk);
                    q.lim = enough + enough / 4 + 2;
                    q.L = loop(a.p, who[i], old, q.lim);
                    double t = o.tangentOk + o.drift * q.L * (double)q.L;
                    q.clear = (float)std::min(t * t, 1e30) * 0.99999f;
                    if (q.L >= q.lim) continue;
                }
                S += (i64)(ramp(dt - o.drift * q.L * (double)q.L, o.tangentOk, o.tangentBad) * Q + 0.5);
            }
        }
        return S;
    }
    // Penalty of a cell: pair penalties averaged over partners, so one stray patch over any number of
    // good ones counts once, and two patches in conflict count once.
    static i64 cellPenalty(const Cell &c) { return c.m > 1 ? c.S / (c.m - 1) : 0; }

    int stretchPenalty(int r) const {
        const Relation &R = pr.R[r];
        if (!included(R.u) || node[R.u].root != node[R.v].root || inTree[r]) return 0;
        Pose e = mul(node[R.v].pose, R.A);
        const Pose &a = node[R.u].pose;
        double rad = pr.P[R.u].radius;
        // RMS displacement over the centre and four points on the rim of patch u
        double dr = (e.c - a.c) * (e.c - a.c) + (e.s - a.s) * (e.s - a.s);
        double d = std::sqrt((e.x - a.x) * (e.x - a.x) + (e.y - a.y) * (e.y - a.y) + 0.8 * dr * rad * rad) / o.scale3d;
        if (d <= o.stretchOk) return 0;
        int enough = enoughFor(d - o.stretchOk);
        double L = loop(R.u, R.v, false, enough);
        if (L >= enough) return 0;
        double f = std::min(1.0, ramp(d - o.drift * L * L, o.stretchOk, o.stretchBad));
        return (int)(f * R.score * 0.5 * (pr.P[R.u].area + pr.P[R.v].area) * 64 + 0.5);
    }
    void sumTop() {
        topCells = 0;
        nCounted = 0;
        for (auto &t : ranked) {
            if ((o.topPieces > 0 && nCounted >= o.topPieces) || -t.first * h * h <= o.pieceCost) break;
            nCounted++;
            topCells -= t.first;
        }
    }
    i64 counted(int r) const { return size[r] >= o.minPiece ? cells[r] : 0; }
    double score() const {
        double a = h * h;
        return a * (double)topCells - o.wOverlap * a * (double)overlapQ / Q - o.wStretch * (double)stretchQ / 64 - o.pieceCost * nCounted;
    }
    Totals totals() const {
        Totals t;
        t.cells = areaCells; t.overlap = overlapQ; t.stretchQ = stretchQ;
        t.area = topCells * h * h; t.stretch = stretchQ / 64.0; t.score = score(); t.pieces = nPieces; t.omitted = nOmitted;
        return t;
    }

    // ---- layout tree
    void touchRoot(int r) {
        if (rootStamp[r] == move) return;
        rootStamp[r] = move;
        rootLog.push_back({r, size[r], cells[r]});
    }
    void touch(int i) {
        if (stamp[i] == move) return;
        stamp[i] = move;
        oldNode[i] = node[i]; oldLink[i] = link[i];
        touched.push_back(i);
    }
    void setRoot(int i, int r) {
        int q = node[i].root;
        if (q == r) return;
        if (q >= 0) { touchRoot(q); size[q]--; } else nOmitted--;
        if (r >= 0) { touchRoot(r); size[r]++; } else nOmitted++;
        node[i].root = r;
    }
    void setTree(int r, char v) { if (inTree[r] != v) { treeLog.push_back({r, inTree[r]}); inTree[r] = v; } }
    int find(int a) { while (uf[a] != a) a = uf[a] = uf[uf[a]]; return a; }

    // Places x (joined to its parent by relation rel, or a root) and everything beyond it in the tree.
    void place(int x, int parent, int rel) {
        struct Todo { int x, par, rel; };
        static thread_local vector<Todo> todo;
        todo.clear();
        todo.push_back({x, parent, rel});
        int root = parent < 0 ? x : node[parent].root;
        while (!todo.empty()) {
            Todo t = todo.back();
            todo.pop_back();
            touch(t.x);
            setRoot(t.x, root);
            node[t.x].parRel = t.rel;
            if (t.par < 0) link[t.x] = {-1, 0, -1, 0};
            else { const Link &q = link[t.par]; link[t.x] = {t.par, q.dep + 1, q.dep % 16 == 0 ? t.par : q.skip, 0}; }
            if (t.par < 0) node[t.x].pose = Pose();
            else node[t.x].pose = mul(node[t.par].pose, pr.R[t.rel].u == t.x ? pr.R[t.rel].A : pr.R[t.rel].inv);
            for (int k = pr.start[t.x]; k < pr.start[t.x + 1]; k++)
                if (inTree[pr.adj[k].rel] && pr.adj[k].rel != t.rel) todo.push_back({pr.adj[k].node, t.x, pr.adj[k].rel});
        }
    }

    // Removing v leaves the tree in fragments; rejoin them with the best remaining relations.
    void omit(int v) {
        op++;
        touch(v);
        vector<int> child;
        int up = node[v].parRel;
        for (int k = pr.start[v]; k < pr.start[v + 1]; k++) {
            int r = pr.adj[k].rel;
            if (!inTree[r]) continue;
            if (r != up) child.push_back(pr.adj[k].node);
            setTree(r, 0);
        }
        setRoot(v, -1);
        link[v] = {-1, 0, -1, 0};
        node[v].parRel = -1;
        if (child.empty()) return;
        D.clear();                                                 // patches below v; label 0 = everything else
        for (size_t c = 0; c < child.size(); c++) {
            stack.assign(1, child[c]);
            lab[child[c]] = (int)c + 1; labStamp[child[c]] = op;
            while (!stack.empty()) {
                int x = stack.back();
                stack.pop_back();
                D.push_back(x);
                for (int k = pr.start[x]; k < pr.start[x + 1]; k++) {
                    int y = pr.adj[k].node;
                    if (inTree[pr.adj[k].rel] && labStamp[y] != op) { labStamp[y] = op; lab[y] = (int)c + 1; stack.push_back(y); }
                }
            }
        }
        auto L = [&](int x) { return labStamp[x] == op ? lab[x] : 0; };
        vector<int> cand;
        for (int x : D)
            for (int k = pr.start[x]; k < pr.start[x + 1]; k++) {
                int y = pr.adj[k].node;
                if (included(y) && L(y) != lab[x] && pr.adj[k].rel < pr.usable) cand.push_back(pr.adj[k].rel);
            }
        std::sort(cand.begin(), cand.end());
        uf.resize(child.size() + 1);
        for (size_t i = 0; i < uf.size(); i++) uf[i] = (int)i;
        vector<int> joins;
        for (int r : cand) {
            int a = find(L(pr.R[r].u)), b = find(L(pr.R[r].v));
            if (a == b) continue;
            uf[a] = b;
            setTree(r, 1);
            joins.push_back(r);
        }
        for (int r : joins) {                                      // fragments rejoined to the main part
            int a = pr.R[r].u, b = pr.R[r].v;
            if (L(a) == 0) place(b, a, r); else if (L(b) == 0) place(a, b, r);
        }
        int main = find(0);                                        // fragments that are now separate pieces
        vector<int> lowest(uf.size(), n);
        for (int x : D) { int f = find(lab[x]); if (f != main) lowest[f] = std::min(lowest[f], x); }
        for (int r : lowest) if (r < n) place(r, -1, -1);
    }

    // Adding v creates loops; in each, the worst relation leaves the tree.
    void reinstate(int v) {
        op++;
        touch(v);
        vector<int> edges, front;
        std::vector<std::pair<int, int>> byRoot;
        for (int k = pr.start[v]; k < pr.start[v + 1]; k++) {
            int y = pr.adj[k].node;
            if (!included(y) || pr.adj[k].rel >= pr.usable) continue;
            edges.push_back(pr.adj[k].rel);
            byRoot.push_back({node[y].root, y});
        }
        if (edges.empty()) { place(v, -1, -1); return; }
        std::sort(byRoot.begin(), byRoot.end());
        byRoot.erase(std::unique(byRoot.begin(), byRoot.end()), byRoot.end());
        for (size_t i = 0; i < byRoot.size();) {                   // tree paths connecting v's neighbours
            front.clear();
            size_t j = i;
            for (; j < byRoot.size() && byRoot[j].first == byRoot[i].first; j++) front.push_back(byRoot[j].second);
            while (front.size() > 1) {
                size_t d = 0;
                for (size_t k = 1; k < front.size(); k++) if (link[front[k]].dep > link[front[d]].dep) d = k;
                edges.push_back(node[front[d]].parRel);
                int up = link[front[d]].par;
                bool merged = false;
                for (size_t k = 0; k < front.size(); k++) merged |= k != d && front[k] == up;
                if (merged) { front[d] = front.back(); front.pop_back(); } else front[d] = up;
            }
            i = j;
        }
        std::sort(edges.begin(), edges.end());
        uf.clear();
        auto id = [&](int x) { if (labStamp[x] != op) { labStamp[x] = op; lab[x] = (int)uf.size(); uf.push_back(lab[x]); } return find(lab[x]); };
        vector<Adj> kept;
        for (int r : edges) {
            int a = pr.R[r].u, b = pr.R[r].v, fa = id(a), fb = id(b);
            if (fa != fb) {
                uf[fa] = fb;
                if (a == v || b == v) { setTree(r, 1); kept.push_back({a == v ? b : a, r}); }
            } else if (inTree[r]) {
                setTree(r, 0);
                cutStamp[link[a].par == b && node[a].parRel == r ? a : b] = op;
            }
        }
        int root = std::min(v, byRoot[0].first);
        if (root == v) { place(v, -1, -1); return; }
        for (Adj k : kept) {
            int x = k.node;
            while (cutStamp[x] != op && link[x].par >= 0) x = link[x].par;
            if (x == root && cutStamp[x] != op) { place(v, x = k.node, k.rel); return; }
        }
        die("internal error: reinstated patch has no parent");
    }

    // ---- grid
    void rasterise(int p, vector<Sample> &out) const { rasterise(p, node[p].pose, out); }
    void rasterise(int p, const Pose &T, vector<Sample> &out) const {
        out.clear();
        const Patch &P = pr.P[p];
        static thread_local vector<double> X, Y;
        size_t m = P.hull.size();
        X.resize(m + 1); Y.resize(m + 1);
        double lo = 1e300, hi = -1e300;
        for (size_t i = 0; i < m; i++) {
            X[i] = (T.c * P.hull[i].x - T.s * P.hull[i].y + T.x) / h;
            Y[i] = (T.s * P.hull[i].x + T.c * P.hull[i].y + T.y) / h;
            lo = std::min(lo, Y[i]); hi = std::max(hi, Y[i]);
        }
        X[m] = X[0]; Y[m] = Y[0];
        float inv = 1 / P.radius;
        for (int j = (int)std::ceil(lo); j <= (int)std::floor(hi); j++) {
            double a = 1e300, b = -1e300;
            for (size_t i = 0; i < m; i++) {
                double y0 = Y[i], y1 = Y[i + 1];
                if ((y0 < j && y1 < j) || (y0 > j && y1 > j)) continue;
                if (y0 == y1) { a = std::min(a, std::min(X[i], X[i + 1])); b = std::max(b, std::max(X[i], X[i + 1])); continue; }
                double x = X[i] + (X[i + 1] - X[i]) * (j - y0) / (y1 - y0);
                a = std::min(a, x); b = std::max(b, x);
            }
            if (a > b) continue;
            if (sections > 1 && ((j >> TB) % sections + sections) % sections != section) continue;
            for (int i = (int)std::ceil(a); i <= (int)std::floor(b); i++) {
                double gx = i * h - T.x, gy = j * h - T.y;
                float u = (float)(T.c * gx + T.s * gy) * inv, v = (float)(T.c * gy - T.s * gx) * inv;
                float w[3], N[3];
                surfaceAt(P, u, v, w, N);
                Sample q;
                q.ti = i >> TB; q.tj = j >> TB; q.k = ((j & (TS - 1)) << TB) | (i & (TS - 1));
                q.e = {{w[0], w[1], w[2], N[0], N[1], N[2]}, p};
                out.push_back(q);
            }
        }
    }
    int tileIndex(int root, int ti, int tj) {
        auto it = tileOf.find({root, ti, tj});
        if (it != tileOf.end()) return it->second;
        int t;
        if (freeTiles.empty()) { t = (int)tiles.size(); tiles.push_back(new Tile); } else { t = freeTiles.back(); freeTiles.pop_back(); }
        tiles[t]->root = root; tiles[t]->ti = ti; tiles[t]->tj = tj; tiles[t]->used = true;
        tileOf[{root, ti, tj}] = t;
        return t;
    }
    void locate(int p, const vector<Sample> &s) {
        vector<uint32_t> &c = cover[p];
        c.resize(s.size());
        int li = 0, lj = 0, lt = -1;
        for (size_t i = 0; i < s.size(); i++) {
            if (lt < 0 || s[i].ti != li || s[i].tj != lj) { li = s[i].ti; lj = s[i].tj; lt = tileIndex(node[p].root, li, lj); }
            c[i] = (uint32_t)lt * TC + s[i].k;
        }
    }
    Cell &cellAt(uint32_t c) { return tiles[c / TC]->cell[c % TC]; }
    void prefetch(const vector<uint32_t> &c, size_t i) {
        if (i + 8 < c.size()) __builtin_prefetch(&cellAt(c[i + 8]));
        if (i + 4 < c.size()) { const Cell &e = cellAt(c[i + 4]); for (int k = 0; k < 7 * e.cap; k += 16) __builtin_prefetch(e.f + k); }
    }
    static void push(Cell &c, const Entry &e) {
        if (c.m == c.cap) {
            int cap = c.cap ? c.cap * 2 : 4;
            float *f = (float *)malloc(7 * cap * sizeof(float));
            if (!f) die("out of memory");
            for (int k = 0; k < 7 && c.m; k++) memcpy(f + k * cap, c.f + k * c.cap, c.m * sizeof(float));
            free(c.f);
            c.f = f; c.cap = cap;
        }
        for (int k = 0; k < 6; k++) c.f[k * c.cap + c.m] = e.v[k];
        c.who()[c.m++] = e.p;
    }
    static Entry take(Cell &c, int p) {
        int i = 0, *who = c.who();
        while (who[i] != p) i++;
        Entry e;
        e.p = p;
        c.m--;
        for (int k = 0; k < 6; k++) { float *a = c.f + k * c.cap; e.v[k] = a[i]; a[i] = a[c.m]; }
        who[i] = who[c.m];
        return e;
    }
    // Threads own disjoint sets of tiles, so no locking is needed.
    void addPatch(int p, const vector<Sample> &s, int me, int T) {
        Worker &w = W[me];
        w.key++;
        i64 fresh = 0;
        for (size_t i = 0; i < s.size(); i++) {
            uint32_t ci = cover[p][i];
            prefetch(cover[p], i);
            if (T > 1 && (int)(ci / TC % T) != me) continue;
            Cell &c = cellAt(ci);
            i64 before = cellPenalty(c), S = 0;
            S = pairPenalties(s[i].e, c, w, false);
            if (moveActive) w.log.push_back({ci, true, s[i].e, c.S});
            fresh += c.m == 0;
            c.S += S;
            push(c, s[i].e);
            tiles[ci / TC]->entries++;
            w.overlap += cellPenalty(c) - before;
        }
        if (fresh) w.rootCells.push_back({node[p].root, fresh});
    }
    void removePatch(int p, int me, int T) {
        Worker &w = W[me];
        w.key++;
        i64 gone = 0;
        for (size_t i = 0; i < cover[p].size(); i++) {
            uint32_t ci = cover[p][i];
            prefetch(cover[p], i);
            if (T > 1 && (int)(ci / TC % T) != me) continue;
            Cell &c = cellAt(ci);
            i64 before = cellPenalty(c), old = c.S, S = 0;
            Entry e = take(c, p);
            S = pairPenalties(e, c, w, true);
            w.log.push_back({ci, false, e, old});
            c.S -= S;
            gone += c.m == 0;
            tiles[ci / TC]->entries--;
            w.overlap += cellPenalty(c) - before;
        }
        if (gone) w.rootCells.push_back({oldNode[p].root, -gone});
    }
    void collect() {
        for (auto &w : W) {
            overlapQ += w.overlap;
            w.overlap = 0;
            for (auto &c : w.rootCells) { touchRoot(c.root); cells[c.root] += c.cells; }
            w.rootCells.clear();
        }
    }
    void addAll(const vector<int> &list, int T) {
        if (T == 1) {
            for (int p : list) { rasterise(p, W[0].buf); locate(p, W[0].buf); addPatch(p, W[0].buf, 0, 1); }
        } else {
            const size_t CH = 4096;                                // in chunks, to limit memory
            vector<vector<Sample>> buf(std::min(CH, list.size()));
            for (size_t b = 0; b < list.size(); b += CH) {
                int m = (int)std::min(CH, list.size() - b);
#pragma omp parallel for schedule(dynamic, 16) num_threads(T)
                for (int i = 0; i < m; i++) rasterise(list[b + i], buf[i]);
                for (int i = 0; i < m; i++) locate(list[b + i], buf[i]);
#pragma omp parallel for schedule(static, 1) num_threads(T)
                for (int t = 0; t < T; t++) for (int i = 0; i < m; i++) addPatch(list[b + i], buf[i], t, T);
            }
        }
        collect();
    }
    void removeAll(const vector<int> &list, int T) {
        if (T == 1) for (int p : list) removePatch(p, 0, 1);
        else {
#pragma omp parallel for schedule(static, 1) num_threads(T)
            for (int t = 0; t < T; t++) for (int p : list) removePatch(p, t, T);
        }
        collect();
    }
    void releaseTiles(const vector<uint32_t> &c) {
        uint32_t last = UINT32_MAX;
        for (uint32_t ci : c) {
            uint32_t t = ci / TC;
            if (t == last) continue;
            last = t;
            Tile &x = *tiles[t];
            if (x.used && x.entries == 0) { x.used = false; tileOf.erase({x.root, x.ti, x.tj}); freeTiles.push_back((int)t); }
        }
    }
    void finishRoots() {
        for (auto &r : rootLog) {
            i64 was = r.size >= o.minPiece ? r.cells : 0, is = counted(r.r);
            areaCells += is - was;
            if (was != is) { if (was) ranked.erase({-was, r.r}); if (is) ranked.insert({-is, r.r}); }
            nBig += (size[r.r] >= o.minPiece) - (r.size >= o.minPiece);
            nPieces += (size[r.r] > 0) - (r.size > 0);
        }
        sumTop();
    }

    // Number of patches placed beyond v in the layout tree.
    int beyond(int v) {
        int c = -1;
        stack.assign(1, v);
        while (!stack.empty()) {
            int x = stack.back();
            stack.pop_back();
            c++;
            for (int k = pr.start[x]; k < pr.start[x + 1]; k++)
                if (inTree[pr.adj[k].rel] && pr.adj[k].rel != node[x].parRel) stack.push_back(pr.adj[k].node);
        }
        return c;
    }

    // ---- moves
    // Omits the included patches in `list` and reinstates the omitted ones; follow with commit() or undo().
    void apply(const vector<int> &list) {
        move++;
        moveActive = true;
        touched.clear(); treeLog.clear(); penLog.clear(); rootLog.clear();
        for (auto &w : W) w.log.clear();
        sArea = areaCells; sOverlap = overlapQ; sStretch = stretchQ; sBig = nBig; sPieces = nPieces; sOmitted = nOmitted;
        for (int p : list) if (included(p)) omit(p); else reinstate(p);
        static thread_local vector<int> a, b;
        a.clear(); b.clear();
        for (int p : touched) {
            if (oldNode[p].root >= 0) a.push_back(p);
            if (node[p].root >= 0) b.push_back(p);
        }
        // the same threads must handle the removals and the additions, so that undo() can replay each log
        int T = (int)touched.size() >= o.parallelMin ? o.threads : 1;
        removeAll(a, T);
        for (int p : touched) { oldCover[p].swap(cover[p]); cover[p].clear(); }
        addAll(b, T);
        for (int p : touched)
            for (int k = pr.start[p]; k < pr.start[p + 1]; k++) {
                int r = pr.adj[k].rel;
                if (relStamp[r] == move) continue;
                relStamp[r] = move;
                int q = stretchPenalty(r);
                if (q != relPen[r]) { penLog.push_back({r, relPen[r]}); stretchQ += q - relPen[r]; relPen[r] = q; }
            }
        finishRoots();
    }
    void commit() {
        for (int p : touched) { releaseTiles(oldCover[p]); oldCover[p].clear(); }
        moveActive = false;
    }
    void undo() {
        for (auto &w : W)
            for (size_t i = w.log.size(); i-- > 0;) {
                Op &q = w.log[i];
                Cell &c = cellAt(q.cell);
                if (q.added) { take(c, q.e.p); tiles[q.cell / TC]->entries--; } else { push(c, q.e); tiles[q.cell / TC]->entries++; }
                c.S = q.S;
            }
        for (int p : touched) { oldCover[p].swap(cover[p]); releaseTiles(oldCover[p]); oldCover[p].clear(); node[p] = oldNode[p]; link[p] = oldLink[p]; }
        for (size_t i = treeLog.size(); i-- > 0;) inTree[treeLog[i].first] = treeLog[i].second;
        for (auto &r : penLog) relPen[r.first] = r.second;
        for (auto &r : rootLog) {
            i64 was = r.size >= o.minPiece ? r.cells : 0, is = counted(r.r);
            if (was != is) { if (is) ranked.erase({-is, r.r}); if (was) ranked.insert({-was, r.r}); }
            size[r.r] = r.size; cells[r.r] = r.cells;
        }
        sumTop();
        areaCells = sArea; overlapQ = sOverlap; stretchQ = sStretch; nBig = sBig; nPieces = sPieces; nOmitted = sOmitted;
        moveActive = false;
    }

    // Lays out and scores everything from scratch. Call once, on a new Surface. With keepGrid = false the
    // grid is scored in sections to limit memory, and the surface cannot be changed afterwards.
    void build(const vector<char> &omitted, bool keepGrid) {
        move++;
        uf.resize(n);
        for (int i = 0; i < n; i++) uf[i] = i;
        for (int r = 0; r < pr.usable; r++) {
            int u = pr.R[r].u, v = pr.R[r].v;
            if (omitted[u] || omitted[v]) continue;
            int a = find(u), b = find(v);
            if (a != b) { uf[a] = b; inTree[r] = 1; }
        }
        for (int i = 0; i < n; i++) if (!omitted[i] && !included(i)) place(i, -1, -1);
        vector<int> all;
        for (int i = 0; i < n; i++) if (included(i)) all.push_back(i);
        double points = 0;
        for (int i : all) points += pr.P[i].area / (h * h);
        sections = keepGrid ? 1 : 1 + (int)(points / 4e6);
        for (section = 0; section < sections; section++) { addAll(all, o.threads); if (!keepGrid) clearGrid(); }
        section = 0; sections = 1;                                 // rasterise() is used again later, by assemble()
        i64 s = 0;
        int m = (int)pr.R.size();
#pragma omp parallel for schedule(dynamic, 1024) reduction(+ : s) num_threads(o.threads)
        for (int r = 0; r < m; r++) s += relPen[r] = stretchPenalty(r);
        stretchQ = s;
        finishRoots();
    }
};

static bool sameAsRebuilt(const Problem &pr, const Options &o, const Surface &s) {
    vector<char> om(s.n);
    for (int i = 0; i < s.n; i++) om[i] = !s.included(i);
    Surface f(pr, o);
    f.build(om, false);
    bool ok = f.areaCells == s.areaCells && f.overlapQ == s.overlapQ && f.stretchQ == s.stretchQ && f.score() == s.score() && f.nPieces == s.nPieces && f.nOmitted == s.nOmitted;
    for (int i = 0; i < s.n && ok; i++)
        ok = f.node[i].root == s.node[i].root && (!s.included(i) || (f.link[i].par == s.link[i].par && !memcmp(&f.node[i].pose, &s.node[i].pose, sizeof(Pose))));
    if (!ok) fprintf(stderr, "incremental: cells %lld overlap %lld stretch %lld pieces %d omitted %d\nrebuilt:     cells %lld overlap %lld stretch %lld pieces %d omitted %d\n",
                     (long long)s.areaCells, (long long)s.overlapQ, (long long)s.stretchQ, s.nPieces, s.nOmitted,
                     (long long)f.areaCells, (long long)f.overlapQ, (long long)f.stretchQ, f.nPieces, f.nOmitted);
    return ok;
}

// Decides which relations may be used for placement. Starting from the pieces of `s` (or from single
// patches), joins parts along the best relations first. A join is refused if the parts would then
// overlap in 2D with different 3D positions. Refused relations are marked off. Rebuild afterwards.
// A join refused for 3D conflict: pose of patch a relative to patch b, and conflict per supporting patch.
struct Trial { int a, b; double conflict; Pose rel; };
static vector<Pose> assemble(const Options &o, Problem &pr, const Surface &s, bool fromPieces, vector<Trial> &trials) {
    trials.clear();
    int n = s.n, joined = 0, refused = 0;
    vector<Pose> P(n);
    vector<int> part(n, -1);
    vector<vector<int>> member(n);
    for (int i = 0; i < n; i++) if (s.included(i)) {
        part[i] = fromPieces ? s.node[i].root : i;
        if (fromPieces) P[i] = s.node[i].pose;
        member[part[i]].push_back(i);
    }
    struct Hit { float v[6]; int p; };
    std::unordered_map<Surface::Key, vector<Hit>, Surface::Hash> grid;
    grid.reserve(1 << 20);
    vector<Sample> buf;
    auto key = [](int root, const Sample &q) { return Surface::Key{root, q.ti * TS + (q.k & (TS - 1)), q.tj * TS + (q.k >> TB)}; };
    auto put = [&](int i) {
        s.rasterise(i, P[i], buf);
        for (const Sample &q : buf) { Hit t; memcpy(t.v, q.e.v, sizeof t.v); t.p = i; grid[key(part[i], q)].push_back(t); }
    };
    auto lift = [&](int i) {
        s.rasterise(i, P[i], buf);
        for (const Sample &q : buf) {
            auto it = grid.find(key(part[i], q));
            auto &c = it->second;
            for (size_t k = 0; k < c.size(); k++) if (c[k].p == i) { c[k] = c.back(); c.pop_back(); break; }
            if (c.empty()) grid.erase(it);
        }
    };
    for (int i = 0; i < n; i++) if (part[i] >= 0) put(i);
    const double wide = 0.5 * (o.normalOk + o.normalBad), far = 5 * o.tangentBad;
    vector<int> seen(n, 0), queue;
    int tag = 0;
    struct Attempt { size_t size = 0; vector<Pose> failed; };
    std::map<std::pair<int, int>, Attempt> tries;                  // placements that failed for a pair of parts, since either grew
    vector<int> seenTo(n, 0);
    struct Vote { Pose at, target; double rad; };                  // where a patch is, and where a relation puts it
    vector<Vote> votes;
    for (Relation &r : pr.R) r.off = false;
    indexRelations(pr);
    int voteTag = 0;
    // Collects relations between the two parts that agree with placement M of part `from`.
    auto count = [&](const Pose &M, int from, int to, const Pose &centre, size_t &nf, size_t &nt, int &against) {
        votes.clear();
        nf = nt = 0;
        against = 0;
        voteTag++;
        for (int i : member[from]) {
            bool any = false;
            for (int j = pr.start[i]; j < pr.start[i + 1]; j++) {
                int y = pr.adj[j].node;
                if (part[y] != to) continue;
                const Relation &q = pr.R[pr.adj[j].rel];
                Pose t = mul(P[y], q.u == i ? q.raw : inverse(q.raw)), c = mul(M, P[i]);
                double d = std::hypot(t.x - c.x, t.y - c.y), reach = std::hypot(c.x - centre.x, c.y - centre.y);
                if (d > o.smoothCut * o.scale3d + 0.05 * reach || t.c * c.c + t.s * c.s < 0.95) { against++; continue; }
                votes.push_back({P[i], t, pr.P[i].radius});
                any = true;
                if (seenTo[y] != voteTag) { seenTo[y] = voteTag; nt++; }
            }
            nf += any;
        }
    };
    // Rigid fit of all agreeing relations.
    auto fitVotes = [&]() {
        double ax = 0, ay = 0, bx = 0, by = 0, c = 0, sn = 0;
        double m = 3.0 * votes.size();
        auto each = [&](auto f) {
            for (const Vote &v : votes) for (int k = 0; k < 3; k++) {
                double x = k == 1 ? v.rad : 0, y = k == 2 ? v.rad : 0;
                f(v.at.c * x - v.at.s * y + v.at.x, v.at.s * x + v.at.c * y + v.at.y,
                  v.target.c * x - v.target.s * y + v.target.x, v.target.s * x + v.target.c * y + v.target.y);
            }
        };
        each([&](double x, double y, double X, double Y) { ax += x / m; ay += y / m; bx += X / m; by += Y / m; });
        each([&](double x, double y, double X, double Y) { x -= ax; y -= ay; X -= bx; Y -= by; c += x * X + y * Y; sn += x * Y - y * X; });
        Pose M = unit({c, sn, 0, 0});
        M.x = bx - (M.c * ax - M.s * ay); M.y = by - (M.s * ax + M.c * ay);
        return M;
    };
    for (int need = std::max(3, o.joinSupport); need >= o.joinSupport; need--) {
        tries.clear();
        for (int pass = 0, before = -1; pass < 8 && joined != before; pass++) {
            before = joined;
            for (int k = 0; k < (int)pr.R.size(); k++) {
                const Relation &r = pr.R[k];
                int a = r.u, b = r.v;
                if (part[a] < 0 || part[b] < 0 || part[a] == part[b]) continue;
                Pose A = r.raw;                                    // moves a's part into b's frame
                if (member[part[a]].size() > member[part[b]].size()) { std::swap(a, b); A = inverse(A); }
                int from = part[a], to = part[b];
                size_t sf = member[from].size(), st = member[to].size();
                Attempt &t = tries[{std::min(from, to), std::max(from, to)}];
                if (t.size != sf + st) t = {sf + st, {}};
                // Two parts are often linked at several placements, for example the right one and one on the
                // neighbouring sheet. Try each placement once.
                if (t.failed.size() >= 12) continue;
                Pose target = mul(P[b], A);
                bool tried = false;
                for (const Pose &f : t.failed) { Pose c = mul(f, P[a]); tried |= std::hypot(c.x - target.x, c.y - target.y) < 2 * o.smoothCut * o.scale3d; }
                if (tried) continue;
                Pose M = mul(target, inverse(P[a]));
                size_t nf, nt;
                int against;
                count(M, from, to, mul(M, P[a]), nf, nt, against);
                auto weak = [&]() { return nf < std::min<size_t>(need, sf) || nt < std::min<size_t>(need, st) || (std::min(nf, nt) < 3 && against > (int)votes.size()); };
                if (weak()) { t.failed.push_back(M); continue; }
                M = fitVotes();
                count(M, from, to, mul(M, P[a]), nf, nt, against);
                if (weak()) { t.failed.push_back(M); continue; }
                M = fitVotes();
                const double slack = o.joinSlack / (s.h * s.h) * (double)std::min(nf, nt);
                int good = 0, clash = 0;
                tag++;
                queue.assign(1, a);                                // work outwards from the join
                seen[a] = tag;
                for (size_t h = 0; h < queue.size(); h++) {
                    int i = queue[h];
                    s.rasterise(i, mul(M, P[i]), buf);
                    for (const Sample &q : buf) {
                        auto it = grid.find(key(to, q));
                        if (it == grid.end()) continue;
                        bool fits = false;
                        for (const Hit &e : it->second) {
                            double d2 = 0, da = 0, db = 0;
                            for (int d = 0; d < 3; d++) { double g = q.e.v[d] - e.v[d]; d2 += g * g; da += g * e.v[d + 3]; db += g * q.e.v[d + 3]; }
                            if (std::min(std::fabs(da), std::fabs(db)) < wide && d2 < far * far) { fits = true; break; }
                        }
                        if (fits) good++; else clash++;
                    }
                    if (h % 64 == 63 && clash > 30 + slack && clash > 0.5 * (good + clash)) break;
                    for (int j = pr.start[i]; j < pr.start[i + 1]; j++) {
                        int y = pr.adj[j].node;
                        if (part[y] == from && seen[y] != tag) { seen[y] = tag; queue.push_back(y); }
                    }
                }
                if (clash > std::max(o.joinConflict * (good + clash) + 3, slack)) {
                    t.failed.push_back(M);
                    refused++;
                    if (std::min(nf, nt) >= 5) trials.push_back({a, b, (double)clash / std::min(nf, nt), mul(inverse(P[b]), mul(M, P[a]))});
                    continue;
                }
                joined++;
                for (int i : member[from]) lift(i);
                for (int i : member[from]) { P[i] = unit(mul(M, P[i])); part[i] = to; put(i); member[to].push_back(i); }
                member[from].clear();
            }
        }
    }
    int off = 0;                                                   // relations across parts are not used for placement
    for (Relation &r : pr.R) if (part[r.u] >= 0 && part[r.v] >= 0 && part[r.u] != part[r.v]) { r.off = true; off++; }
    printf("Assembled the layout: %d joins made, %d refused for 3D conflict, %d relations left between pieces\n", joined, refused, off);
    // drop relations inside a part that its layout contradicts, so that the tree starts close to it
    for (Relation &r : pr.R) if (part[r.u] >= 0 && part[r.u] == part[r.v]) {
        Pose t = mul(P[r.v], r.raw);
        r.off = std::hypot(t.x - P[r.u].x, t.y - P[r.u].y) > 2.5 * o.smoothCut * o.scale3d;
    }
    indexRelations(pr);
    return P;
}

// Averages the layout over all relations between included patches, giving little weight to outliers, then
// replaces each relation that agrees with the result by its averaged value. Relations are re-sorted, so
// the surface must be rebuilt afterwards.
static void smooth(const Options &o, Problem &pr, const Surface &s, const vector<Pose> &assembled) {
    int n = s.n;
    struct Edge { int u, v, rel; double w, bu; };
    vector<Edge> E;                                                // relations inside a piece
    for (int i = 0; i < (int)pr.R.size(); i++) if (s.included(pr.R[i].u) && s.included(pr.R[i].v) && s.node[pr.R[i].u].root == s.node[pr.R[i].v].root) E.push_back({pr.R[i].u, pr.R[i].v, i, 1, 0});
    vector<int> order;                                             // parents before children
    for (int i = 0; i < n; i++) if (s.included(i)) order.push_back(i);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s.link[a].dep < s.link[b].dep; });
    vector<Pose> P(n);
    for (int i = 0; i < n; i++) P[i] = mul(inverse(assembled[s.included(i) ? s.node[i].root : i]), assembled[i]);
    vector<double> up(n, 0);                                       // weight of the tree relation to the parent

    // Weighted least squares for x[u] - x[v] = b on every edge, with roots fixed at 0: conjugate
    // gradients, preconditioned by solving exactly on the layout tree.
    auto solve = [&](vector<double> &x) {
        vector<double> r(n, 0), z(n), p(n, 0), q(n);
        x.assign(n, 0);
        for (Edge &e : E) { r[e.u] += e.w * e.bu; r[e.v] -= e.w * e.bu; }
        auto precondition = [&]() {
            z = r;
            for (size_t k = order.size(); k-- > 0;) { int i = order[k], a = s.link[i].par; if (a >= 0) z[a] += z[i]; }
            for (int i : order) { int a = s.link[i].par; z[i] = a < 0 ? 0 : z[a] + z[i] / up[i]; }
        };
        double rz = 0, first = 0;
        for (int it = 0; it < 80; it++) {
            for (int i : order) if (s.link[i].par < 0) r[i] = 0;
            precondition();
            double t = 0;
            for (int i : order) t += r[i] * z[i];
            if (it == 0) first = t;
            if (t <= 1e-5 * first || t <= 0) break;
            double beta = it ? t / rz : 0;
            rz = t;
            for (int i : order) { p[i] = z[i] + beta * p[i]; q[i] = 0; }
            for (const Edge &e : E) { double d = e.w * (p[e.u] - p[e.v]); q[e.u] += d; q[e.v] -= d; }
            double pq = 0;
            for (int i : order) if (s.link[i].par >= 0) pq += p[i] * q[i];
            if (pq <= 0) break;
            double al = rz / pq;
            for (int i : order) { x[i] += al * p[i]; r[i] -= al * q[i]; }
        }
    };
    auto weight = [](double r, double scale) { double t = 1 + r * r / (scale * scale); return 1 / (t * t) + 1e-6; };
    auto setUp = [&]() { for (const Edge &e : E) if (s.inTree[e.rel]) up[s.link[e.u].par == e.v ? e.u : e.v] = e.w; };
    vector<double> dx, dy;
    // The outlier scale starts wide, so that seams with a small misfit close, then tightens.
    for (double scale : {480., 240., 120., 60., 60., 60., 60.}) {
        for (Edge &e : E) {                                        // rotations
            const Pose &A = pr.R[e.rel].raw, &a = P[e.u], &b = P[e.v];
            Pose t = mul(b, A);
            e.bu = std::atan2(t.s * a.c - t.c * a.s, t.c * a.c + t.s * a.s);
            e.w = weight(e.bu, 0.15);
        }
        setUp();
        solve(dx);
        for (int i : order) { double c = std::cos(dx[i]), sn = std::sin(dx[i]); Pose p = P[i]; P[i].c = p.c * c - p.s * sn; P[i].s = p.s * c + p.c * sn; P[i] = unit(P[i]); }
        vector<double> ey(E.size());                               // positions
        for (size_t k = 0; k < E.size(); k++) {
            Edge &e = E[k];
            Pose t = mul(P[e.v], pr.R[e.rel].raw);
            e.bu = t.x - P[e.u].x; ey[k] = t.y - P[e.u].y;
            e.w = weight(std::hypot(e.bu, ey[k]), scale * o.scale3d);
        }
        setUp();
        solve(dx);
        for (size_t k = 0; k < E.size(); k++) E[k].bu = ey[k];
        solve(dy);
        for (int i : order) { P[i].x += dx[i]; P[i].y += dy[i]; }
    }
    int off = 0;
    for (Relation &r : pr.R) {
        r.A = r.raw; r.inv = inverse(r.raw);
        if (!s.included(r.u) || !s.included(r.v)) r.off = false;
    }
    for (const Edge &e : E) {
        Relation &r = pr.R[e.rel];
        Pose t = mul(P[e.v], r.raw);
        const Pose &a = P[e.u];
        double rad = pr.P[e.u].radius, d = (t.x - a.x) * (t.x - a.x) + (t.y - a.y) * (t.y - a.y) + 0.8 * rad * rad * ((t.c - a.c) * (t.c - a.c) + (t.s - a.s) * (t.s - a.s));
        r.off = d > o.smoothCut * o.smoothCut * o.scale3d * o.scale3d;
        if (r.off) { off++; continue; }
        r.A = unit(mul(inverse(P[e.v]), a));
        r.inv = inverse(r.A);
    }
    printf("Averaged the layout: %d of %zu relations disagree with it\n", off, E.size());
    indexRelations(pr);
}

// ---------------------------------------------------------------- output and annealing
static void printTotals(const char *what, const Surface &s) {
    Totals t = s.totals();
    printf("%s score %.0f  area %.0f  overlap %.0f  stretch %.0f  omitted %d  pieces %d (%d count, %d of at least %d patches)\n", what, t.score, t.area,
           t.overlap / Q * s.h * s.h, t.stretch, t.omitted, t.pieces, s.nCounted, s.nBig, s.o.minPiece);
}
static void writeExcluded(const Problem &pr, const string &name, const vector<char> &omitted) {
    string tmp = name + ".tmp";                                    // so an interrupted save leaves the old file
    FILE *f = fopen(tmp.c_str(), "w");
    if (!f) die("cannot write " + tmp);
    for (size_t i = 0; i < pr.P.size(); i++) if (omitted[i]) fprintf(f, "%d\n", pr.P[i].id);
    if (fclose(f) || rename(tmp.c_str(), name.c_str())) die("cannot write " + name);
}
static void writePoses(const Problem &pr, const string &name, const Surface &s) {
    FILE *f = fopen(name.c_str(), "w");
    if (!f) die("cannot write " + name);
    std::map<int, int> piece;
    for (int i = 0; i < s.n; i++) {
        if (!s.included(i)) continue;
        int k = piece.emplace(s.node[i].root, (int)piece.size()).first->second;
        const Pose &p = s.node[i].pose;
        fprintf(f, "%d,%d,%.6f,%.6f,%.9f\n", pr.P[i].id, k, p.x, p.y, std::atan2(p.s, p.c));
    }
    if (fclose(f)) die("cannot write " + name);
}
struct Rng {                                                       // splitmix64: same sequence on every platform
    uint64_t s;
    uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    int below(int n) { return (int)(((next() >> 32) * (uint64_t)n) >> 32); }
    double unit() { return (double)(next() >> 11) / 9007199254740992.0; }
};

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    Options o = parse(argc, argv);
    Problem pr;
    load(o, pr);
    checkConvention(pr);
    dropGaps(o, pr);
    int n = (int)pr.P.size();

    auto readList = [&](const string &name) {
        vector<char> m(n, 0);
        i64 unknown = 0;
        if (!name.empty()) readCsv(name, 1, [&](double *v) { auto i = pr.index.find((int)v[0]); if (i == pr.index.end()) unknown++; else m[i->second] = 1; });
        if (unknown) printf("WARNING: %s: %lld patch numbers not in the data\n", name.c_str(), (long long)unknown);
        return m;
    };
    vector<char> bad = readList(o.bad), omitted = o.initial.empty() ? bad : readList(o.initial);
    if (o.keepBad) for (int i = 0; i < n; i++) omitted[i] |= bad[i];

    double t0 = now();
    std::unique_ptr<Surface> cur;
    vector<Trial> trials;
    std::set<std::pair<int, int>> failedTrials;                    // not worth repeating in later rounds
    bool freshStart = true;                                        // false once re-assembling is clearly worse
    // Works out which relations to place patches by, and their averaged values.
    auto layOut = [&](const vector<char> &om, bool fromPieces) {
        Options coarse = o, none = o;
        coarse.sampleStep = std::max(1, (int)std::lround(10 / o.cellSize));    // enough to compare parts in 3D
        none.sampleStep = 1000000;                                 // when only the layout is needed
        for (int pass = fromPieces; pass < 2; pass++) {
            vector<Pose> P;
            { Surface t(pr, coarse); t.build(om, false); P = assemble(o, pr, t, pass > 0, trials); }
            { Surface t(pr, none); t.build(om, false); smooth(o, pr, t, P); }
        }
    };
    // Lays out from given poses and pieces: averages them and marks relations that contradict them.
    auto layOutFrom = [&](const vector<char> &om, const vector<Pose> &P, const vector<int> &piece) {
        for (Relation &r : pr.R) {
            r.off = false;
            if (om[r.u] || om[r.v]) continue;
            Pose t = mul(P[r.v], r.raw);
            r.off = piece[r.u] != piece[r.v] || std::hypot(t.x - P[r.u].x, t.y - P[r.u].y) > 500 * o.scale3d;
        }
        indexRelations(pr);
        Options none = o;
        none.sampleStep = 1000000;
        Surface t(pr, none);
        t.build(om, false);
        smooth(o, pr, t, P);
    };
    auto score = [&](const vector<char> &om) { Surface t(pr, o); t.build(om, false); return t.score(); };
    // Makes refused joins that improve the score once the joined layout has been averaged. With `early`, a
    // small loss is accepted, because annealing can then omit the few patches responsible.
    auto tryJoins = [&](const vector<char> &om, bool early) {
        std::stable_sort(trials.begin(), trials.end(), [](const Trial &a, const Trial &b) { return a.conflict < b.conflict; });
        if (o.joinTrials <= 0 || trials.empty()) return;
        double top = score(om);
        int made = 0, tried = 0;
        vector<Trial> done;
        for (const Trial &c : trials) {
            if (tried - made >= o.joinTrials) break;
            if (om[c.a] || om[c.b] || failedTrials.count({c.a, c.b})) continue;
            vector<Pose> P(n);
            vector<int> piece(n, -1);
            {
                Options none = o;
                none.sampleStep = 1000000;
                Surface t(pr, none);
                t.build(om, false);
                for (int i = 0; i < n; i++) { P[i] = t.node[i].pose; piece[i] = t.node[i].root; }
            }
            int from = piece[c.a], to = piece[c.b];
            if (from == to) continue;
            Pose M = mul(mul(P[c.b], c.rel), inverse(P[c.a]));
            bool seen = false;                                     // much the same join as one already tried
            for (const Trial &d : done) if (piece[d.a] == from && piece[d.b] == to) {
                Pose x = mul(mul(mul(P[d.b], d.rel), inverse(P[d.a])), P[c.a]), y = mul(M, P[c.a]);
                seen |= std::hypot(x.x - y.x, x.y - y.y) < 5 * o.smoothCut * o.scale3d;
            }
            if (seen) continue;
            tried++;
            done.push_back(c);
            for (int i = 0; i < n; i++) if (piece[i] == from) { P[i] = mul(M, P[i]); piece[i] = to; }
            vector<Relation> keep = pr.R;
            layOutFrom(om, P, piece);
            double v = score(om);
            if (v > top - (early ? 0.5 * o.pieceCost : 0)) { top = v; made++; }
            else { pr.R = keep; indexRelations(pr); failedTrials.insert({c.a, c.b}); }
        }
        if (tried) printf("  trial joins: %d of %d accepted, score now %.0f\n", made, tried, top);
    };
    bool first = true;
    // With `early`, more joins are accepted even if they cost score at first: annealing then tidies the seams.
    auto rebuild = [&](const vector<char> &om, bool average, bool keepGrid, bool early) {
        cur.reset();
        if (average && first) { layOut(om, false); tryJoins(om, true); }
        else if (average) {                                        // keep the best of: no change, more joins, a fresh start
            vector<Relation> keep = pr.R;
            double top = score(om);
            for (int way = 1; way >= (early && freshStart ? 0 : 1); way--) {        // a fresh start rarely wins late in a run
                layOut(om, way == 1);
                double v = score(om);
                printf("  %s: %.0f (was %.0f)\n", way ? "joining pieces" : "re-assembling from scratch", v, top);
                if (way == 0 && v < top - 0.1 * std::fabs(top)) freshStart = false;
                if (v > top || (early && way == 1 && v > top - 0.1 * std::fabs(top))) { top = v; keep = pr.R; }
                else { pr.R = keep; indexRelations(pr); }
                if (way == 1) { tryJoins(om, early); top = score(om); }
            }
        }
        first = false;
        cur = std::make_unique<Surface>(pr, o);
        cur->build(om, keepGrid);
    };
    if (!o.initialPoses.empty()) {
        vector<Pose> P(n);
        vector<int> piece(n, -1);
        omitted.assign(n, 1);
        readCsv(o.initialPoses, 5, [&](double *v) {
            auto i = pr.index.find((int)v[0]);
            if (i == pr.index.end()) return;
            P[i->second] = {std::cos(v[4]), std::sin(v[4]), v[2], v[3]};
            piece[i->second] = (int)v[1];
            omitted[i->second] = o.keepBad && bad[i->second];
        });
        layOutFrom(omitted, P, piece);
        rebuild(omitted, false, !o.scoreOnly, false);
    } else rebuild(omitted, o.smoothRounds > 0, !o.scoreOnly, false);
    const double layoutTime = now() - t0;
    printf("First layout and scoring took %.3f s with %d thread(s)\n", now() - t0, o.threads);
    printTotals("Start:", *cur);
    if (o.scoreOnly) { writePoses(pr, o.out + "/poses.csv", *cur); return 0; }

    Rng rng{o.seed};
    vector<int> order;
    for (int i = 0; i < n; i++) if (!(o.keepBad && bad[i])) order.push_back(i);
    if (order.empty()) die("no patches to anneal");
    size_t at = order.size();
    auto draw = [&]() {                                            // shuffled order, reshuffled after each pass
        if (at == order.size()) { for (size_t i = order.size(); i > 1; i--) std::swap(order[i - 1], order[rng.below((int)i)]); at = 0; }
        return order[at++];
    };
    vector<int> mv;
    vector<double> change;
    for (int i = 0; i < 400; i++) {
        double before = cur->score();
        cur->apply(mv = {draw()});
        double d = std::fabs(cur->score() - before);
        cur->undo();
        if (d > 0) change.push_back(d);
    }
    double typical = 1;
    if (!change.empty()) { std::nth_element(change.begin(), change.begin() + change.size() / 2, change.end()); typical = change[change.size() / 2]; }
    double T = o.tStart * typical;
    printf("Typical score change %.0f, starting temperature %.0f\n", typical, T);

    // The typical change shrinks enormously as the surface improves, so the median is kept up to date
    // from the latest single-patch moves and the temperature follows it.
    vector<double> recent(1000, 0.0), sorted;
    size_t nRecent = 0;

    // The best state is the current one with the toggles in `since` reversed.
    double best = cur->score(), start = now(), lastReport = start, elapsed = 0, lastSaved = -1e300;
    vector<int> since;
    auto bestOmitted = [&]() {
        vector<char> m(n);
        for (int i = 0; i < n; i++) m[i] = !cur->included(i);
        for (int i : since) m[i] ^= 1;
        return m;
    };
    i64 it = 0, accepted = 0, replaced = 0, skipped = 0;
    int smoothed = 0;
    double roundEnd = now(), roundTime = layoutTime, annealed = 0;
    double topScore = -1e300;                                      // best state from before an earlier layout round
    vector<Relation> topRelations;
    vector<char> topOmitted;
    auto report = [&]() {
        printf("[%6.0f s] move %lld (%.1f per patch, %lld tried)  accepted %.1f%%  re-placed %.0f per move  T %.1f  best %.0f\n          ", elapsed, (long long)it, (double)it / order.size(), (long long)(it - skipped),
               100.0 * accepted / std::max<i64>(it - skipped, 1), (double)replaced / std::max<i64>(it - skipped, 1), T, best);
        printTotals("now:", *cur);
    };
    while (true) {
        elapsed = now() - start;
        double f = o.iterations > 0 ? (double)it / o.iterations : elapsed / o.timeLimit;
        if (f >= 1 || (o.timeLimit > 0 && elapsed >= o.timeLimit)) break;
        int stage = (int)(f * (o.smoothRounds + 1));
        // With a time limit, wait until annealing has had several times as long as the last round took.
        // Otherwise, on large inputs, the next round is due as soon as one ends and nothing is annealed.
        bool rested = o.iterations > 0 || now() - roundEnd >= o.roundRest * roundTime;
        if (stage > smoothed && rested) {                                    // scores before and after are not comparable
            smoothed = stage;
            vector<char> om(n);
            for (int i = 0; i < n; i++) om[i] = !cur->included(i);
            double t = now();
            annealed += t - roundEnd;
            if (best > topScore) { topScore = best; topRelations = pr.R; topOmitted = bestOmitted(); }
            rebuild(om, true, true, f < 0.75);
            roundEnd = now();
            roundTime = roundEnd - t;
            printf("  layout round took %.0f s\n", roundTime);
            best = cur->score();
            since.clear();
            lastSaved = -1e300;
        }
        T = typical * o.tStart * std::pow(o.tEnd / o.tStart, f);

        int v = draw();
        if (o.bigMove > 0 && cur->included(v)) {
            int m = cur->beyond(v);
            if (m > o.bigMove && rng.unit() * m > o.bigMove) { it++; skipped++; continue; }
        }
        mv.assign(1, v);
        if (rng.unit() < o.groupProb * (1 - 2 * f)) {
            bool in = cur->included(v);
            if (rng.unit() < 0.5) {                                // a patch and all its neighbours
                for (int k = pr.start[v]; k < pr.start[v + 1]; k++) {
                    int y = pr.adj[k].node;
                    if (cur->included(y) == in && !(o.keepBad && bad[y]) && std::find(mv.begin(), mv.end(), y) == mv.end()) mv.push_back(y);
                }
            } else {                                               // several unrelated patches
                for (int k = 1 + rng.below(4); k > 0; k--) { int y = draw(); if (std::find(mv.begin(), mv.end(), y) == mv.end()) mv.push_back(y); }
            }
        }
        double before = cur->score();
        cur->apply(mv);
        double d = cur->score() - before;
        replaced += (i64)cur->touched.size();
        if (mv.size() == 1 && d != 0) {
            recent[nRecent++ % recent.size()] = std::fabs(d);
            if (nRecent % recent.size() == 0) {
                sorted = recent;
                std::nth_element(sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
                typical = sorted[sorted.size() / 2];
            }
        }
        // a patch that makes no difference is kept
        if (d == 0 ? cur->nOmitted <= cur->sOmitted : d > 0 || rng.unit() < std::exp(d / T)) {
            cur->commit();
            accepted++;
            since.insert(since.end(), mv.begin(), mv.end());
            if (cur->score() > best) { best = cur->score(); since.clear(); }
        } else cur->undo();
        it++;

        if (o.checkEvery > 0 && it % o.checkEvery == 0 && !sameAsRebuilt(pr, o, *cur)) die("incremental score differs from full recomputation");
        if (now() - lastReport >= o.report) {
            elapsed = now() - start;
            report();
            if (best > lastSaved) { writeExcluded(pr, o.out + "/excluded.csv", bestOmitted()); lastSaved = best; }
            lastReport = now();
        }
    }
    annealed += now() - roundEnd;
    report();
    if (!sameAsRebuilt(pr, o, *cur)) die("incremental score differs from full recomputation");
    printf("Incremental score matches full recomputation\n");
    if (it < 2 * (i64)order.size())
        printf("NOTE: only %.1f moves per patch. Expect avoidable overlaps to remain; 2 per patch would need roughly --time-limit %.0f\n",
               (double)it / order.size(), 1.25 * annealed * 2 * order.size() / std::max<i64>(it, 1));

    omitted = bestOmitted();
    if (topScore > best) {                                         // an earlier layout was better
        printf("Going back to an earlier layout with score %.0f (now %.0f)\n", topScore, best);
        best = topScore; omitted = topOmitted; pr.R = topRelations;
        indexRelations(pr);
    }
    rebuild(omitted, false, false, false);
    if (cur->score() != best) die("saved best state does not reproduce its score");
    if (o.smoothRounds > 0 && (o.iterations > 0 || roundTime < 0.1 * o.timeLimit)) rebuild(omitted, true, false, false);
    printTotals("Best:", *cur);
    writeExcluded(pr, o.out + "/excluded.csv", omitted);
    writePoses(pr, o.out + "/poses.csv", *cur);
    printf("Wrote %s/excluded.csv and %s/poses.csv\n", o.out.c_str(), o.out.c_str());
    return 0;
}
