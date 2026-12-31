// sample_patches.cpp
//
// Reads every patch_<x>.bin in an input directory, picks N evenly spaced
// grid points from each (see samplePoints), and writes them to
// <output_dir>/sample_<x>.bin in the same binary format.
//
// Patches are processed in parallel by a pool of worker threads. Each patch
// gets its own random generator seeded from (seed, patch number), so for a
// given seed the output is identical regardless of thread count or order.
//
// Build:  g++ -std=c++17 -O2 -pthread -o sample_patches sample_patches.cpp
// Usage:  ./sample_patches <input_dir> <output_dir> <N> [--seed S] [--threads T]
//           --seed S     fixed seed for reproducible output (default: random)
//           --threads T  worker threads (default: all hardware threads)

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <sstream>
#include <regex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

#pragma pack(push, 1)
typedef struct {
    float ux, uy, vx, vy, vz;
} gridPointStruct;
#pragma pack(pop)

static_assert(sizeof(gridPointStruct) == 20, "gridPointStruct must be 20 bytes");

// Thread-safe logging to stderr: builds the whole line first, then writes it
// under a lock so messages from different threads never interleave.
static std::mutex g_logMutex;
template <typename... Args>
static void logErr(const Args&... args)
{
    std::ostringstream os;
    (os << ... << args);
    os << '\n';
    std::lock_guard<std::mutex> lock(g_logMutex);
    std::cerr << os.str();
}

static bool readPatch(const fs::path& path, std::vector<gridPointStruct>& pts)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        logErr("Error: cannot open ", path);
        return false;
    }
    const std::streamsize bytes = in.tellg();
    if (bytes % sizeof(gridPointStruct) != 0) {
        logErr("Warning: ", path, " size (", bytes, " bytes) is not a multiple of ",
               sizeof(gridPointStruct), "; trailing bytes ignored");
    }
    const size_t count = static_cast<size_t>(bytes) / sizeof(gridPointStruct);
    pts.resize(count);
    in.seekg(0);
    if (count > 0 &&
        !in.read(reinterpret_cast<char*>(pts.data()), count * sizeof(gridPointStruct))) {
        logErr("Error: failed reading ", path);
        return false;
    }
    return true;
}

static bool writeSamples(const fs::path& path, const std::vector<gridPointStruct>& pts)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        logErr("Error: cannot create ", path);
        return false;
    }
    if (!pts.empty())
        out.write(reinterpret_cast<const char*>(pts.data()), pts.size() * sizeof(gridPointStruct));
    return static_cast<bool>(out);
}

static inline float dist2(const gridPointStruct& a, const gridPointStruct& b)
{
    const float dx = a.ux - b.ux, dy = a.uy - b.uy;
    return dx * dx + dy * dy;
}

// Pick n distinct grid points spread evenly over the patch, measured in the
// patch's 2D (ux, uy) coordinates.
//
//  1. Farthest-point sampling: start at a random point, then repeatedly add
//     the point farthest from everything chosen so far. This guarantees no
//     two samples bunch up, but tends to over-favour the patch boundary.
//  2. Lloyd relaxation: assign every grid point to its nearest sample, then
//     move each sample to the grid point closest to its cluster's centroid.
//     A few passes even out the density between edge and interior.
//
// Samples are always actual grid points (no interpolation) and are distinct.
// If n >= pts.size(), every point is returned.
static std::vector<gridPointStruct> samplePoints(const std::vector<gridPointStruct>& pts,
                                                 size_t n, std::mt19937_64& rng,
                                                 int lloydIterations = 20)
{
    const size_t M = pts.size();
    const size_t k = std::min(n, M);
    if (k == M) return pts;
    if (k == 0) return {};

    // --- 1. Farthest-point sampling ---
    std::vector<size_t> chosen;
    chosen.reserve(k);
    std::vector<char> taken(M, 0);
    std::vector<float> nearest(M, std::numeric_limits<float>::max());

    size_t next = std::uniform_int_distribution<size_t>(0, M - 1)(rng);
    while (chosen.size() < k) {
        chosen.push_back(next);
        taken[next] = 1;
        float best = -1.0f;
        for (size_t i = 0; i < M; ++i) {
            const float d = dist2(pts[i], pts[next]);
            if (d < nearest[i]) nearest[i] = d;
            if (!taken[i] && nearest[i] > best) { best = nearest[i]; next = i; }
        }
    }

    // --- 2. Lloyd relaxation, snapped to grid points ---
    std::vector<size_t> owner(M);
    std::vector<double> sx(k), sy(k);
    std::vector<size_t> cnt(k);
    for (int iter = 0; iter < lloydIterations; ++iter) {
        std::fill(sx.begin(), sx.end(), 0.0);
        std::fill(sy.begin(), sy.end(), 0.0);
        std::fill(cnt.begin(), cnt.end(), 0);

        // Assign each grid point to its nearest sample.
        for (size_t i = 0; i < M; ++i) {
            float best = std::numeric_limits<float>::max();
            size_t bj = 0;
            for (size_t j = 0; j < k; ++j) {
                const float d = dist2(pts[i], pts[chosen[j]]);
                if (d < best) { best = d; bj = j; }
            }
            owner[i] = bj;
            sx[bj] += pts[i].ux; sy[bj] += pts[i].uy; ++cnt[bj];
        }

        // Move each sample to the free grid point nearest its cluster centroid.
        bool moved = false;
        for (size_t j = 0; j < k; ++j) {
            if (cnt[j] == 0) continue;
            const float cx = static_cast<float>(sx[j] / cnt[j]);
            const float cy = static_cast<float>(sy[j] / cnt[j]);
            size_t bi = chosen[j];
            float best = (pts[bi].ux - cx) * (pts[bi].ux - cx) + (pts[bi].uy - cy) * (pts[bi].uy - cy);
            for (size_t i = 0; i < M; ++i) {
                if (owner[i] != j || taken[i]) continue;
                const float dx = pts[i].ux - cx, dy = pts[i].uy - cy;
                const float d = dx * dx + dy * dy;
                if (d < best) { best = d; bi = i; }
            }
            if (bi != chosen[j]) {
                taken[chosen[j]] = 0;
                taken[bi] = 1;
                chosen[j] = bi;
                moved = true;
            }
        }
        if (!moved) break;
    }

    std::vector<gridPointStruct> out;
    out.reserve(k);
    for (size_t idx : chosen) out.push_back(pts[idx]);
    return out;
}

struct PatchJob {
    fs::path path;
    std::string id;     // the <x> in patch_<x>.bin
};

static void usage(const char* prog)
{
    std::cerr << "Usage: " << prog
              << " <input_dir> <output_dir> <N> [--seed S] [--threads T]\n";
}

int main(int argc, char** argv)
{
    if (argc < 4) { usage(argv[0]); return 1; }

    const fs::path inDir  = argv[1];
    const fs::path outDir = argv[2];

    long long nArg = -1;
    try { nArg = std::stoll(argv[3]); } catch (...) {}
    if (nArg <= 0) {
        std::cerr << "Error: N must be a positive integer\n";
        return 1;
    }
    const size_t N = static_cast<size_t>(nArg);

    uint64_t seed = (static_cast<uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}();
    unsigned threads = std::max(1u, std::thread::hardware_concurrency());

    for (int a = 4; a < argc; ++a) {
        const std::string opt = argv[a];
        if (a + 1 >= argc) { usage(argv[0]); return 1; }
        try {
            if (opt == "--seed")         seed = std::stoull(argv[++a]);
            else if (opt == "--threads") threads = static_cast<unsigned>(std::stoul(argv[++a]));
            else { usage(argv[0]); return 1; }
        } catch (...) {
            std::cerr << "Error: invalid value for " << opt << "\n";
            return 1;
        }
    }
    if (threads == 0) threads = 1;

    if (!fs::is_directory(inDir)) {
        std::cerr << "Error: " << inDir << " is not a directory\n";
        return 1;
    }
    std::error_code ec;
    fs::create_directories(outDir, ec);
    if (ec) {
        std::cerr << "Error: cannot create " << outDir << ": " << ec.message() << "\n";
        return 1;
    }

    // Collect the work list up front.
    const std::regex patchName(R"(patch_(-?\d+)\.bin)");
    std::vector<PatchJob> jobs;
    for (const auto& entry : fs::directory_iterator(inDir)) {
        if (!entry.is_regular_file()) continue;
        const std::string name = entry.path().filename().string();
        std::smatch m;
        if (std::regex_match(name, m, patchName))
            jobs.push_back({entry.path(), m[1].str()});
    }
    if (jobs.empty()) {
        std::cerr << "No patch_<x>.bin files found in " << inDir << "\n";
        return 1;
    }
    threads = std::min<unsigned>(threads, static_cast<unsigned>(jobs.size()));

    std::atomic<size_t> nextJob{0}, processed{0}, failed{0}, shortPatches{0};

    auto worker = [&]() {
        std::vector<gridPointStruct> pts;   // reused buffer per thread
        for (;;) {
            const size_t j = nextJob.fetch_add(1);
            if (j >= jobs.size()) break;
            const PatchJob& job = jobs[j];

            if (!readPatch(job.path, pts)) { ++failed; continue; }

            if (pts.size() < N) {
                logErr("Warning: ", job.path.filename().string(), " has only ", pts.size(),
                       " points (< N = ", N, "); writing all of them");
                ++shortPatches;
            }

            // Per-patch generator: depends only on the seed and the patch id.
            uint64_t idNum = 0;
            for (char c : job.id)   // simple, overflow-safe mix of the id digits
                idNum = idNum * 1000003ULL + static_cast<unsigned char>(c);
            std::seed_seq ss{static_cast<uint32_t>(seed), static_cast<uint32_t>(seed >> 32),
                             static_cast<uint32_t>(idNum), static_cast<uint32_t>(idNum >> 32)};
            std::mt19937_64 rng(ss);

            const auto samples = samplePoints(pts, N, rng);
            if (!writeSamples(outDir / ("sample_" + job.id + ".bin"), samples)) { ++failed; continue; }

            const size_t done = ++processed;
            if (done % 1000 == 0)
                logErr("  ", done, " / ", jobs.size(), " patches done");
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned t = 0; t < threads; ++t) pool.emplace_back(worker);
    for (auto& th : pool) th.join();

    std::cout << "Processed " << processed << " of " << jobs.size() << " patch(es) using "
              << threads << " thread(s)";
    if (shortPatches) std::cout << ", " << shortPatches << " with fewer than N points";
    if (failed)       std::cout << ", " << failed << " failed";
    std::cout << "\n";

    return failed ? 2 : 0;
}
