#pragma once

// Reads the surface zarr with several threads and cuts it into bricks for PatchEngine.
//
// zarr_1.cpp can't be used from several threads efficiently, because the simple blosc2 functions
// that it calls hold a global lock. This reads the same chunk files with a separate blosc2 context
// for every thread. Chunks are kept in memory in packed form, so that most of them only have to be read
// and decompressed once. The chunk size and type come from zarr_1.h, and the first chunk that is loaded
// is compared with what zarr_1.cpp makes of it, so if a regenerated zarr_1 differs in some way that
// this doesn't know about, the program stops instead of using the wrong data.

#include <condition_variable>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

class VolumeCache
{
	public:
		struct Brick
		{
			int page;                                    // see patch_engine.h
			bool packed;                                 // 1 bit per voxel if all voxels are 0 or 255, otherwise 1 byte
			std::shared_ptr<const unsigned char> voxels; // null if the brick is empty
		};

		// maxBytes: memory for chunks
		VolumeCache(const std::string &zarrName, int numThreads, size_t maxBytes);
		~VolumeCache();
		VolumeCache(const VolumeCache &) = delete;
		VolumeCache &operator=(const VolumeCache &) = delete;

		// Load a brick in the background. Urgent ones go first.
		void Request(int page, bool urgent);
		// Fetch bricks that have been loaded
		void TakeLoaded(std::vector<Brick> &out);
		// Wait until there is something for TakeLoaded, for at most this long
		void WaitForLoaded(int milliseconds);

		// Value of one voxel. Waits for the chunk to be loaded. If given, chunkPacked is set to whether
		// all of the chunk's voxels are 0 or 255.
		unsigned char Voxel(int x, int y, int z, bool *chunkPacked = NULL);

		struct Stats
		{
			unsigned long long chunksLoaded = 0, bricksCut = 0;
			size_t bytes = 0;            // in memory now
			double loadSeconds = 0;      // total of all threads
			int numThreads = 0;
		};
		Stats GetStats(void);

	private:
		// A chunk, cut into bricks. Null if the chunk has no file.
		struct Bricks
		{
			std::vector<int> offset;                 // of each brick in data, or -1 if it is empty
			std::vector<char> packed;
			std::vector<unsigned char> data;
		};
		typedef std::shared_ptr<const Bricks> ChunkData;
		struct Chunk
		{
			bool loaded = false;
			ChunkData data;
			std::list<long long>::iterator lruPos;
			std::vector<int> waiting;                // bricks to cut out once it has been loaded
		};

		void Run(void);
		ChunkData LoadChunk(int cz, int cy, int cx);
		void CheckAgainstZarr1(int cz, int cy, int cx, const std::vector<unsigned char> &data);
		static ChunkData PackChunk(const std::vector<unsigned char> &voxels);
		static Brick GetBrick(int page, const ChunkData &data);

		const std::string name;
		const size_t maxBytes;

		std::mutex m;
		std::condition_variable work, loadedCv, chunkCv;
		std::deque<int> urgentQueue, queue;
		std::vector<Brick> loaded;
		std::unordered_map<long long, Chunk> chunks;
		std::list<long long> lru;                    // loaded chunks, most recently used first
		Stats stats;
		bool stopping = false;

		std::once_flag checked;
		std::vector<std::thread> threads;
};
