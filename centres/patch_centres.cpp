// Write the 3D centre of every patch_N.bin in a folder to a CSV file.
//
// Build: g++ -O2 -std=c++17 patch_centres.cpp -o patch_centres
// Usage: patch_centres PATCH_FOLDER OUTPUT.csv
//
// Each patch file is a sequence of 20-byte points: ux,uy,vx,vy,vz (32-bit
// floats, little-endian, read directly on a little-endian machine).
// The centre is the point with ux == uy == 0.
// Each CSV row is: N,vx,vy,vz (no header, sorted by N).

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

struct Point {
    float ux, uy, vx, vy, vz;
};
static_assert(sizeof(Point) == 20, "Point must match the 20-byte file layout");

// If name is patch_N.bin, store N and return true.
bool parsePatchName(std::string_view name, std::uint64_t& n) {
    constexpr std::string_view prefix = "patch_", suffix = ".bin";
    if (name.size() <= prefix.size() + suffix.size() ||
        name.substr(0, prefix.size()) != prefix ||
        name.substr(name.size() - suffix.size()) != suffix)
        return false;
    const char* first = name.data() + prefix.size();
    const char* last = name.data() + name.size() - suffix.size();
    const auto result = std::from_chars(first, last, n);
    return result.ec == std::errc() && result.ptr == last;
}

// Return the point at 2D coords (0, 0). The buffer is reused between calls.
Point findCentre(const fs::path& path, std::vector<Point>& points) {
    const std::uintmax_t bytes = fs::file_size(path);
    if (bytes % sizeof(Point) != 0)
        throw std::runtime_error("size is not a multiple of 20 bytes");

    points.resize(static_cast<std::size_t>(bytes / sizeof(Point)));
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open file");
    if (!in.read(reinterpret_cast<char*>(points.data()),
                 static_cast<std::streamsize>(bytes)))
        throw std::runtime_error("read failed");

    const auto it = std::find_if(points.begin(), points.end(), [](const Point& p) {
        return p.ux == 0.0f && p.uy == 0.0f;  // also matches -0.0
    });
    if (it == points.end()) throw std::runtime_error("no point at (0, 0)");
    return *it;
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " PATCH_FOLDER OUTPUT.csv\n";
        return 2;
    }

    try {
        std::vector<std::pair<std::uint64_t, fs::path>> patches;
        for (const auto& entry : fs::directory_iterator(argv[1])) {
            std::uint64_t n;
            if (parsePatchName(entry.path().filename().string(), n))
                patches.emplace_back(n, entry.path());
        }
        if (patches.empty())
            throw std::runtime_error("no patch_N.bin files found in " + std::string(argv[1]));
        std::sort(patches.begin(), patches.end());

        std::ofstream out(argv[2]);
        if (!out) throw std::runtime_error("cannot write " + std::string(argv[2]));
        // 9 significant digits: enough to recover each 32-bit float exactly
        out.precision(std::numeric_limits<float>::max_digits10);

        std::size_t skipped = 0;
        std::vector<Point> points;
        for (const auto& [n, path] : patches) {
            try {
                const Point c = findCentre(path, points);
                out << n << ',' << c.vx << ',' << c.vy << ',' << c.vz << '\n';
            } catch (const std::exception& e) {
                std::cerr << "Skipped " << path.string() << ": " << e.what() << '\n';
                ++skipped;
            }
        }

        out.close();
        if (!out) throw std::runtime_error("error writing " + std::string(argv[2]));
        std::cerr << "Wrote " << patches.size() - skipped << " centres to " << argv[2];
        if (skipped) std::cerr << " (" << skipped << " skipped)";
        std::cerr << '\n';
        return skipped ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}