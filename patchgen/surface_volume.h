#pragma once

// The surface prediction in memory, together with a record of which parts of it have been visited.
//
// If it is too big for the memory, only part of it is loaded: a window that slides along z. The window
// consists of whole layers. Seeds are only picked in its core, which is all of it apart from OVERLAP_LAYERS
// layers at each end (except at the ends of the volume). That is further than a patch can reach, so patches
// never notice that something is missing. When the window moves on, the cores follow on from each other.
//
// The volume is divided into bricks of 32x32x32 voxels (see patch_engine.h). Only bricks that have surface
// voxels are stored. For every voxel they have three bits:
//   surface : the voxel is part of the surface prediction
//   visited : a patch passes within the visited distance of it
//   open    : it can still be used as a seed. Surface voxels start out open. They stop being so when they are
//             visited, or if a patch that was started near them didn't work out ("tried").
//
// The visited zarr has the same shape as the surface zarr, but always has the same format, whatever the
// surface zarr is like. Its values are VISITED_VALUE, TRIED_VALUE, or 0 for everything else.

#include <atomic>
#include <map>
#include <cstdint>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "patch_engine.h"
#include "patch_point.h"

#define VISITED_VALUE 255
#define TRIED_VALUE 128

// A layer is as thick as a chunk of the visited zarr, so that a chunk is always loaded completely
#define LAYER_SIZE (VISITED_CHUNK_BRICKS*BRICK_SIZE)
#define NUM_LAYERS ((BRICKS_Z+VISITED_CHUNK_BRICKS-1)/VISITED_CHUNK_BRICKS)
// Patches can reach this far from their seed in each direction, plus some more for stretching and for what is marked
#define OVERLAP_LAYERS ((((MAX_GROWTH_STEPS+1)/2+1)*QUADMESH_SIZE*5/4+32+LAYER_SIZE-1)/LAYER_SIZE)
#define VISITED_CHUNK_BRICKS 6      // size of the visited zarr's chunks, in bricks (192 voxels)

// All voxels whose centres are within some distance of a point, as rows of bits, for a point
// anywhere within a voxel (to the nearest 1/8 voxel).
class Ball
{
	public:
		static constexpr float MAX_DISTANCE = 12;
		explicit Ball(float distance);

		struct Row { int dy, dz, dx; uint32_t bits; };   // bit i: voxel dx+i
		const std::vector<Row> &Rows(const Vec3 &p) const;
		const float distance;
	private:
		static constexpr int Q = 8;
		std::vector<Row> rows[Q*Q*Q];
};

class SurfaceVolume
{
	public:
		// The visited zarr doesn't have to exist
		SurfaceVolume(const std::string &surfaceZarr, const std::string &visitedZarr);

		// ---- Window ----
		// Move the window, so that its core starts at a layer. Loads as many layers as fit into maxBytes, and keeps
		// those that are loaded already. The caller must have called SaveVisited. Returns false if there
		// isn't enough memory for even one layer in the core, or if 'stop' became true.
		// The zarr is read with zarr_1.cpp, using this many threads. Each uses a ZARR_1 structure while it is loading
		// (573MB for chunks of 192x192x192). Exits if there is an error.
		// zarr_1.cpp writes a message to stdout for nearly every chunk.
		bool MoveWindow(int coreStart, size_t maxBytes, int numThreads, const std::atomic<bool> &stop);
		int CoreStart(void) const { return coreStart; }
		int CoreEnd(void) const { return coreEnd; }                            // first layer after the core
		int LoadedStart(void) const { return layers.empty() ? 0 : layers.begin()->first; }
		int LoadedEnd(void) const { return layers.empty() ? 0 : layers.rbegin()->first+1; }
		static size_t ReaderBytes(void);                                       // memory used by each thread while loading

		// Totals for some layers, including those that are no longer loaded
		struct Totals
		{
			size_t surface = 0, visited = 0, open = 0;
		};
		Totals GetTotals(int firstLayer, int endLayer) const;

		// ---- Voxels ----
		int NumBricks(void) const { return (int)pageOfBrick.size(); }          // that aren't empty
		const unsigned char *BrickVoxels(int page) const;                      // NULL if it is empty or not loaded
		bool IsSurface(int x, int y, int z) const;
		size_t SurfaceVoxels(void) const { return coreSurface; }               // in the core
		size_t MemoryBytes(void) const { return (size_t)NumBricks()*sizeof(Brick); }
		size_t MemoryBytesPerLayer(void) const;                                // the largest that is loaded

		// ---- Visited voxels. These can all be called from several threads ----
		enum MarkType { VISITED, TRIED };
		// Mark the surface voxels that are close to a patch's mesh, including the areas between its points
		void MarkMesh(const std::vector<patchPoint> &points, const Ball &ball, MarkType type);
		size_t VisitedVoxels(void) const { return coreVisited; }               // in the core
		size_t NewlyVisitedVoxels(void) const { return newlyVisited; }         // by all calls of MarkMesh, anywhere
		size_t OpenVoxels(void);                                               // in the core
		// Choose a random open voxel in the core: each has the same chance. Returns false if there are none left.
		bool PickOpenVoxel(std::mt19937_64 &random, int &x, int &y, int &z);

		// How much of the surface around a voxel has been visited, 0-1
		float VisitedFraction(int x, int y, int z, const Ball &ball) const;

		// ---- Visited zarr ----
		// Writes the chunks that have changed
		bool SaveVisited(int numThreads);

		// ---- Orientation ----
		// Work out which way the surface faces near a voxel, from the vector field. The normal can point either way.
		enum NormalResult
		{
			NORMAL_OK,
			NORMAL_NO_EDGES,    // everything around it is surface, so there is no vector field
			NORMAL_UNCLEAR      // the vector field has no clear direction
		};
		NormalResult Normal(int x, int y, int z, Vec3 &normal) const;

	private:
		static constexpr int WORDS = BRICK_BYTES/4;
		struct Brick
		{
			uint32_t surface[WORDS];
			std::atomic<uint32_t> visited[WORDS];
			std::atomic<uint32_t> open[WORDS];
		};

		// A chunk of the visited zarr
		struct ChunkInfo
		{
			int cz,cy,cx;
			std::vector<int> bricks;
			std::atomic<bool> changed{false};   // visited or tried voxels have changed since the zarr was read or written
		};

		// 32 voxels, starting at x,y,z: bit i is set if x+i is surface
		uint32_t SurfaceRow(int x, int y, int z) const;
		void ChangeOpenCount(const std::vector<std::pair<int,int>> &changes);   // brick, difference

		struct Layer
		{
			std::vector<std::unique_ptr<Brick[]>> storage;
			std::vector<std::pair<int,Brick *>> bricks;    // page, data
			std::vector<std::unique_ptr<ChunkInfo>> chunks;
			int firstBrick = 0;                            // number of its first brick in the tables
		};
		class Loader;
		void AddLayer(int number, Loader &loader);
		void LoadVisited(Layer &layer, int numThreads);
		static Totals CountLayer(const Layer &layer);
		void MakeTables(void);

		const std::string surfaceZarr,visitedZarr;
		std::map<int,Layer> layers;                        // those that are loaded
		std::vector<Totals> unloadedTotals;                // of layers that were loaded before
		int coreStart = 0, coreEnd = 0;

		// Tables of everything that is loaded
		std::vector<ChunkInfo *> chunks;                   // those that have any surface
		std::vector<int> brickOfPage;                      // -1 if empty or not loaded
		std::vector<int> pageOfBrick;
		std::vector<Brick *> brick;
		std::vector<int> chunkOfBrick;
		std::vector<char> isCore;                          // for each brick
		size_t coreSurface = 0;
		std::atomic<size_t> coreVisited{0},newlyVisited{0};

		// Number of open voxels per brick of the core, as a binary indexed tree
		std::mutex openMutex;
		std::vector<int64_t> openTree;
		int64_t openTotal = 0;
		int treeTop = 1;

		std::vector<float> sorted;                         // table for the vector field
};
