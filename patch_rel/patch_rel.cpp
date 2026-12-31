// patch_rel.cpp
//
// Combines rel.csv (from patch_align) with the size of each patch.
//
// Build:  g++ -O2 -std=c++17 -pthread patch_rel.cpp -o patch_rel
// Usage:  patch_rel DIR rel.csv out.txt [pose.csv (--N piece | --largest L)] [--threads T]
//
// DIR must be the folder of patch_<N>.bin files that rel.csv describes.
// pose.csv has rows of patch,piece,x,y,angle (a header line is allowed; x, y and
// angle are ignored). If it is given, only rows where both patches belong to one
// piece are written. Choose the piece with exactly one of:
//   --N piece      the piece with this number
//   --largest L    the Lth largest piece, by number of patches: 0 is the largest,
//                  1 the second largest, and so on. Pieces of equal size are
//                  taken in order of piece number.
//
// Writes one space-separated row for each row of rel.csv, in the same order:
//
//         patch1 radius1 patch2 a b c d e f
//
// patch1 and patch2 are the first and second columns of rel.csv (M and N), and
// a..f are copied unchanged, so they map patch1's coordinates to patch2's:
//         ux2 = a*ux1 + b*uy1 + c
//         uy2 = d*ux1 + e*uy1 + f
// Rows marked as flipped are included; for those a*e - b*d is -1.
//
// radius1 is the greatest distance of any point of patch1 from (0,0) in its own
// (ux,uy) coordinates.
// Invalid points (non-finite, or 3D position (0,0,0) or (-1,-1,-1)) are ignored,
// as they are in patch_align.
//
// Exit:   0 = complete, 1 = usage/fatal error, 3 = complete, but rows were left
//         out because patch1's file was missing, unreadable or empty

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#pragma pack(push, 1)
typedef struct {
    float ux, uy, vx, vy, vz;
} gridPointStruct;
#pragma pack(pop)
static_assert(sizeof(gridPointStruct) == 20, "gridPointStruct must be 20 bytes");

typedef std::unique_ptr<FILE, int (*)(FILE*)> File;

static std::string readFile(const std::string& path) {
    File f(std::fopen(path.c_str(), "rb"), std::fclose);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string s;
    std::vector<char> buf(1 << 16);
    for (size_t n; (n = std::fread(buf.data(), 1, buf.size(), f.get())) > 0;) s.append(buf.data(), n);
    if (std::ferror(f.get())) throw std::runtime_error("cannot read " + path);
    return s;
}

struct Row { uint64_t p1, p2; std::string_view f1, f2, t[6]; };

static std::vector<Row> parse(const std::string& text) {
    std::vector<Row> rows;
    size_t line = 0;
    for (size_t p = 0; p < text.size();) {
        line++;
        size_t nl = std::min(text.find('\n', p), text.size()), end = nl;
        if (end > p && text[end - 1] == '\r') end--;
        std::string_view s(text.data() + p, end - p);
        p = nl + 1;
        if (s.empty()) continue;
        std::vector<std::string_view> f;
        for (size_t a = 0;;) {
            size_t c = s.find(',', a);
            f.push_back(s.substr(a, c == std::string_view::npos ? c : c - a));
            if (c == std::string_view::npos) break;
            a = c + 1;
        }
        // M,N,score,[overlap,]a,b,c,d,e,f,flipped
        if (f.size() != 10 && f.size() != 11)
            throw std::runtime_error("line " + std::to_string(line) + ": expected 11 columns (or 10, without overlap)");
        for (int i = 0; i < 2; i++)
            if (f[i].empty() || f[i].size() > 18 || f[i].find_first_not_of("0123456789") != std::string_view::npos)
                throw std::runtime_error("line " + std::to_string(line) + ": bad patch number");
        Row r;
        r.p1 = std::stoull(std::string(f[0]));
        r.p2 = std::stoull(std::string(f[1]));
        r.f1 = f[0];
        r.f2 = f[1];
        for (int i = 0; i < 6; i++) r.t[i] = f[f.size() - 7 + i];
        rows.push_back(r);
    }
    return rows;
}

static bool wholeNumber(std::string_view s, long long& v) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) s.remove_suffix(1);
    const std::string t(s.substr(!s.empty() && s[0] == '-'));
    if (t.empty() || t.size() > 18 || t.find_first_not_of("0123456789") != std::string::npos) return false;
    v = std::stoll(t);
    if (s[0] == '-') v = -v;
    return true;
}

typedef std::map<long long, std::unordered_set<uint64_t>> Pieces;  // piece -> its patches

static Pieces readPieces(const std::string& path) {
    const std::string text = readFile(path);
    Pieces pieces;
    size_t line = 0;
    for (size_t p = 0; p < text.size();) {
        line++;
        const size_t nl = std::min(text.find('\n', p), text.size());
        const std::string_view s(text.data() + p, nl - p);
        p = nl + 1;
        if (s.empty() || s == "\r") continue;
        const size_t c = s.find(',');
        long long patch, piece;
        if (c == std::string_view::npos || !wholeNumber(s.substr(0, c), patch) || patch < 0 ||
            !wholeNumber(s.substr(c + 1, s.substr(c + 1).find(',')), piece)) {
            if (line == 1) continue;  // header
            throw std::runtime_error(path + ", line " + std::to_string(line) + ": expected patch,piece,x,y,angle");
        }
        pieces[piece].insert((uint64_t)patch);
    }
    if (pieces.empty()) throw std::runtime_error(path + " contains no pieces");
    return pieces;
}

// The number of the Lth largest piece (0 = largest)
static long long largestPiece(const Pieces& pieces, long long L) {
    if (L >= (long long)pieces.size())
        throw std::runtime_error("--largest " + std::to_string(L) + ": there are only " + std::to_string(pieces.size()) +
                                 " pieces, so the last is --largest " + std::to_string(pieces.size() - 1));
    std::vector<std::pair<size_t, long long>> bySize;
    for (auto& p : pieces) bySize.push_back({p.second.size(), p.first});
    std::sort(bySize.begin(), bySize.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second; });
    return bySize[(size_t)L].second;
}

struct Patch {
    std::string path;       // empty = no such file
    double radius = -1;     // -1 = unknown
};

static void measure(Patch& p) {
    const std::string s = readFile(p.path);
    if (s.size() % sizeof(gridPointStruct)) throw std::runtime_error(p.path + ": size is not a multiple of 20 bytes");
    std::vector<gridPointStruct> g(s.size() / sizeof(gridPointStruct));
    if (!g.empty()) std::memcpy(g.data(), s.data(), s.size());
    g.erase(std::remove_if(g.begin(), g.end(), [](const gridPointStruct& q) {
        return !(std::isfinite(q.ux) && std::isfinite(q.uy) && std::isfinite(q.vx) && std::isfinite(q.vy) && std::isfinite(q.vz)) ||
               (q.vx == q.vy && q.vy == q.vz && (q.vx == 0.f || q.vx == -1.f));
    }), g.end());
    if (g.empty()) throw std::runtime_error(p.path + ": no valid points");
    double r2 = 0;
    for (auto& q : g) r2 = std::max(r2, (double)q.ux * q.ux + (double)q.uy * q.uy);
    p.radius = std::sqrt(r2);
}

int main(int argc, char** argv) {
    try {
        std::vector<std::string> pos;
        bool byNumber = false, bySize = false;
        long long piece = 0, rank = 0;
        unsigned threads = std::max(1u, std::thread::hardware_concurrency());
        for (int i = 1; i < argc; i++) {
            if (!std::strcmp(argv[i], "--threads") && i + 1 < argc) threads = (unsigned)std::max(1, std::min(1024, std::atoi(argv[++i])));
            else if (!std::strcmp(argv[i], "--N")) {
                if (i + 1 >= argc || !wholeNumber(argv[++i], piece)) throw std::runtime_error("--N needs a piece number");
                byNumber = true;
            } else if (!std::strcmp(argv[i], "--largest")) {
                if (i + 1 >= argc || !wholeNumber(argv[++i], rank) || rank < 0)
                    throw std::runtime_error("--largest needs a whole number, 0 or more");
                bySize = true;
            } else if (!std::strncmp(argv[i], "--", 2)) throw std::runtime_error(std::string("bad option ") + argv[i]);
            else pos.push_back(argv[i]);
        }
        if (pos.size() != 3 && pos.size() != 4) {
            std::fprintf(stderr,
                "Usage: %s DIR rel.csv out.txt [pose.csv (--N piece | --largest L)] [--threads T]\n"
                "  DIR         the folder of patch_<N>.bin files that rel.csv describes\n"
                "  out.txt     rows of: patch1 radius1 patch2 a b c d e f\n"
                "  pose.csv    rows of patch,piece,x,y,angle; if given, only rows of rel.csv where\n"
                "              both patches are in the chosen piece are written\n"
                "  --N         choose the piece with this number\n"
                "  --largest   choose the Lth largest piece by number of patches (0 = largest)\n", argv[0]);
            return 1;
        }
        if (byNumber && bySize) throw std::runtime_error("give either --N or --largest, not both");
        if (pos.size() == 4 && !byNumber && !bySize) throw std::runtime_error("pose.csv needs either --N or --largest");
        if (pos.size() == 3 && (byNumber || bySize)) throw std::runtime_error("--N and --largest need pose.csv");

        const std::string text = readFile(pos[1]);
        std::vector<Row> rows = parse(text);
        if (pos.size() == 4) {
            const Pieces pieces = readPieces(pos[3]);
            if (bySize) piece = largestPiece(pieces, rank);
            const auto found = pieces.find(piece);
            if (found == pieces.end())
                throw std::runtime_error("no patches belong to piece " + std::to_string(piece) + " in " + pos[3]);
            const std::unordered_set<uint64_t>& in = found->second;
            const size_t all = rows.size();
            rows.erase(std::remove_if(rows.begin(), rows.end(), [&](const Row& r) {
                return !in.count(r.p1) || !in.count(r.p2); }), rows.end());
            std::fprintf(stderr, "Piece %lld: %zu patches; %zu of %zu relations are within it\n", piece, in.size(), rows.size(), all);
        }

        std::unordered_map<uint64_t, Patch> patches;
        for (auto& r : rows) patches[r.p1];
        for (const auto& e : std::filesystem::directory_iterator(pos[0])) {
            const std::string n = e.path().filename().string();
            if (n.size() < 11 || n.compare(0, 6, "patch_") || n.compare(n.size() - 4, 4, ".bin")) continue;
            const std::string d = n.substr(6, n.size() - 10);
            if (d.size() > 18 || d.find_first_not_of("0123456789") != std::string::npos) continue;
            auto it = patches.find(std::stoull(d));
            if (it == patches.end()) continue;
            if (!it->second.path.empty()) throw std::runtime_error("two files have patch number " + std::to_string(it->first));
            it->second.path = pos[0] + "/" + n;
        }

        std::vector<Patch*> work;
        size_t missing = 0;
        for (auto& p : patches) {
            if (p.second.path.empty()) missing++;
            else work.push_back(&p.second);
        }
        std::atomic<size_t> next{0};
        std::mutex mx;
        auto run = [&] {
            for (size_t i; (i = next++) < work.size();) {
                try { measure(*work[i]); }
                catch (const std::exception& e) {
                    std::lock_guard<std::mutex> lk(mx);
                    std::fprintf(stderr, "Skipping %s\n", e.what());
                }
            }
        };
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < threads; t++) pool.emplace_back(run);
        run();
        for (auto& t : pool) t.join();

        size_t measured = 0;
        for (Patch* p : work) measured += p->radius >= 0;

        std::string out;
        size_t written = 0;
        for (auto& r : rows) {
            const Patch& p = patches.find(r.p1)->second;
            if (p.radius < 0) continue;
            char num[40];
            std::snprintf(num, sizeof num, " %.7g ", p.radius);
            out.append(r.f1).append(num).append(r.f2);
            for (auto& v : r.t) { out += ' '; out.append(v); }
            out += '\n';
            written++;
        }
        File f(std::fopen(pos[2].c_str(), "wb"), std::fclose);
        if (!f) throw std::runtime_error("cannot write " + pos[2]);
        if (std::fwrite(out.data(), 1, out.size(), f.get()) != out.size() || std::fclose(f.release()))
            throw std::runtime_error("error writing " + pos[2]);

        std::fprintf(stderr, "%zu patches measured, %zu of %zu rows written to %s\n", measured, written, rows.size(), pos[2].c_str());
        if (missing) std::fprintf(stderr, "WARNING: %zu patches in rel.csv have no file in %s\n", missing, pos[0].c_str());
        return written == rows.size() ? 0 : 3;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
