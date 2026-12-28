// patchgen - standalone patch generator, extracted from the g and r commands of simpaper10.cpp
//
//   patchgen g [numPatches] [slots] [spacing]   start from the seed point in parameters.h (output folder must be unused)
//   patchgen r [numPatches] [slots] [spacing]   continue from the patches, surface and boundary already in the output folder
//
// slots is the maximum number of patches that grow at the same time, and spacing how far apart their seeds must be.
//
// Every patch that reaches MIN_PATCH_ITERS growth steps is kept, in the orientation it was generated.
// There is no alignment here: a later stage has to deal with flipped and bad patches.
//
// Everything happens at the same time:
//   main thread     drives the GPU, which grows all patches together (patch_engine.h). A patch that has
//                   finished is replaced immediately, without waiting for the others
//   bookkeeper      adds finished patches to surface.bp and boundary.bp, and picks new seeds. All BigPatch
//                   work is done by this one thread, because it isn't thread-safe
//   writer          saves patches
//   background save writes the changes to surface.bp and boundary.bp to disk
//   loader threads  read the surface zarr (volume_cache.h)

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include "parameters.h"

#include "bigpatch.h"
#include "erasepoints.h"
#include "patch_engine.h"
#include "volume_cache.h"

// Number of patches that grow at the same time, unless given on the command line. More slots use the GPU
// better, as long as there are enough seeds that are far enough apart. If there isn't enough
// GPU memory for the voxels around them, the number of slots that are used is reduced automatically.
#define DEFAULT_SLOTS 64

// Relaxation iterations per round. After each round the CPU replaces finished patches and sends voxels.
#define TICKS_PER_ROUND 32

// Seeds of patches that grow at the same time must be at least this far apart, unless given on the command
// line. Patches can't overlap if this is 600 or more. With less, more of them can grow at the same time,
// but those that are neighbours may cover some of the same surface.
#define DEFAULT_SPACING 600

// Maximum number of points of surface.bp kept in memory. Each point costs roughly 24-48 bytes, so
// 150M points is about 4-7GB. Lower it to save memory: the excess is kept on disk and re-read when needed.
#define SURFACE_CACHE_MAX_POINTS ((size_t)150000000)

// Memory for the surface zarr. Voxels are kept as 1 bit each, so this is enough for thousands of chunks.
#define VOLUME_CACHE_BYTES ((size_t)4*1024*1024*1024)

// Start saving surface.bp and boundary.bp this often, in the background, provided that the previous save has
// finished. After a crash, r continues from the last save that was completed.
#ifndef SAVE_INTERVAL_SECONDS
#define SAVE_INTERVAL_SECONDS 20
#endif

// Bookkeeping waits if this many patches are queued for writing, so that a slow disk can't use up memory
#define MAX_QUEUED_PATCHES 64

#define PATCHES_DIR  OUTPUT_DIR "/patches"
#define SURFACE_DIR  OUTPUT_DIR "/surface.bp"
#define BOUNDARY_DIR OUTPUT_DIR "/boundary.bp"

namespace fs = std::filesystem;

typedef std::chrono::steady_clock Clock;
static double SecondsSince(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now()-t0).count(); }

#ifdef _WIN32
static LONG WINAPI CrashFilter(EXCEPTION_POINTERS *p)
{
    void *addr = p->ExceptionRecord->ExceptionAddress;
    char mod[MAX_PATH] = "?";
    HMODULE hm = NULL;
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                           GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, (LPCSTR)addr, &hm))
        GetModuleFileNameA(hm, mod, MAX_PATH);
    fprintf(stderr, "CRASH code=0x%08lX addr=%p module=%s\n",
            p->ExceptionRecord->ExceptionCode, addr, mod);
    return EXCEPTION_EXECUTE_HANDLER;
}
#endif

// ---------------------------------------------------------------------------------------------
// Saving patches
// ---------------------------------------------------------------------------------------------

// Writes the same file as Patch::Write, but detects write errors (e.g. disk full), and writes to a
// temporary name first so that a crash can't leave a partly written patch_N.bin behind.
static bool WritePatchFile(const Patch &patch, int patchNum, std::string &error)
{
	const std::string name = std::string(PATCHES_DIR) + "/patch_" + std::to_string(patchNum) + ".bin";
	const std::string tmpName = name + ".tmp";

	const std::vector<patchPoint> &points = patch.Points();   // in grid order, as Patch::Write
	std::vector<gridPointStruct> out(points.size());
	for(size_t i = 0; i<points.size(); i++)
	{
		out[i].x = points[i].x;
		out[i].y = points[i].y;
		out[i].px = points[i].v.x;
		out[i].py = points[i].v.y;
		out[i].pz = points[i].v.z;
	}

	FILE *fo = fopen(tmpName.c_str(),"wb");
	if (!fo)
	{
		error = "unable to open " + tmpName;
		return false;
	}

	bool ok = fwrite(out.data(),sizeof(gridPointStruct),out.size(),fo) == out.size();
	ok = (fclose(fo) == 0) && ok;
	if (!ok)
	{
		error = "error writing " + tmpName + " (disk full?)";
		return false;
	}

	std::error_code ec;
	fs::rename(tmpName,name,ec);
	if (ec)
	{
		error = "unable to rename " + tmpName + ": " + ec.message();
		return false;
	}

	return true;
}

// Background thread that writes patches to disk and then frees them.
class PatchWriter
{
	public:
		PatchWriter() : stopping(false), failed(false), added(0), written(0), worker(&PatchWriter::Run,this) {}

		~PatchWriter()
		{
			{
				std::lock_guard<std::mutex> lock(m);
				stopping = true;
			}
			workReady.notify_all();
			worker.join();
		}

		PatchWriter(const PatchWriter &) = delete;
		PatchWriter &operator=(const PatchWriter &) = delete;

		// Hand over a patch. Waits if the queue is full. Returns false if writing has failed.
		bool Add(Patch &&patch, int patchNum)
		{
			std::unique_lock<std::mutex> lock(m);
			workDone.wait(lock,[this]{ return failed || queue.size() < MAX_QUEUED_PATCHES; });
			if (failed) return false;
			queue.emplace_back(patchNum,std::move(patch));
			added++;
			workReady.notify_one();
			return true;
		}

		// Number of patches handed over so far
		int NumAdded(void)
		{
			std::lock_guard<std::mutex> lock(m);
			return added;
		}

		// Wait until this many patches are on disk. Returns false if writing has failed.
		bool WaitUntilWritten(int count)
		{
			std::unique_lock<std::mutex> lock(m);
			workDone.wait(lock,[&]{ return failed || written>=count; });
			return written>=count;
		}

	private:
		void Run(void)
		{
			std::unique_lock<std::mutex> lock(m);
			while(true)
			{
				workReady.wait(lock,[this]{ return stopping || !queue.empty(); });
				if (failed || queue.empty())
					return;   // stopping, and nothing more to write

				std::string error;
				bool ok;
				{
					std::pair<int,Patch> item = std::move(queue.front());
					queue.pop_front();
					lock.unlock();
					ok = WritePatchFile(item.second,item.first,error);
				}   // the patch is freed here
				lock.lock();

				if (ok)
					written++;
				else
				{
					fprintf(stderr,"ERROR saving patch: %s\n",error.c_str());
					failed = true;
				}
				workDone.notify_all();
				if (failed)
					return;
			}
		}

		std::mutex m;
		std::condition_variable workReady,workDone;
		std::deque<std::pair<int,Patch>> queue;
		bool stopping,failed;
		int added,written;
		std::thread worker;   // must be last, so that everything above exists before the thread starts
};

// ---------------------------------------------------------------------------------------------
// Output folder
// ---------------------------------------------------------------------------------------------

// Highest N for which patches/patch_N.bin exists, or -1 if there are none. Doesn't open any files.
static int HighestPatchNumber(void)
{
	int highest = -1;
	std::error_code ec;

	for(fs::directory_iterator it(PATCHES_DIR,ec), end; !ec && it != end; it.increment(ec))
	{
		const std::string file = it->path().filename().string();
		int n = -1;
		if (sscanf(file.c_str(),"patch_%d.bin",&n)==1 && n>highest && file=="patch_"+std::to_string(n)+".bin")
			highest = n;
	}

	return highest;
}

static bool ContainsFiles(const std::string &dir)
{
	std::error_code ec;
	for(fs::directory_iterator it(dir,ec), end; !ec && it != end; it.increment(ec))
	{
		std::error_code ec2;
		if (it->is_regular_file(ec2))
			return true;
	}
	return false;
}

static bool CreateOutputFolders(void)
{
	for(const char *dir : {PATCHES_DIR, SURFACE_DIR "/surface", BOUNDARY_DIR "/surface"})
	{
		std::error_code ec;
		fs::create_directories(dir,ec);
		if (!fs::is_directory(dir))
		{
			fprintf(stderr,"ERROR: unable to create folder %s: %s\n",dir,ec.message().c_str());
			return false;
		}
	}
	return true;
}

// ---------------------------------------------------------------------------------------------
// Communication between the main thread and the bookkeeper
// ---------------------------------------------------------------------------------------------

struct Seed
{
	int patchNum;
	float x[9];     // position, and the directions of the two axes
};

struct GrownPatch
{
	int patchNum;
	int steps;                        // number of growth steps
	std::vector<patchPoint> points;
	std::vector<patchPoint> boundary; // points added by the last growth step, where they were added
};

struct Exchange
{
	std::mutex m;
	std::condition_variable seedReady,patchReady;
	std::deque<Seed> seeds;           // bookkeeper -> main thread
	std::deque<GrownPatch> grown;     // main thread -> bookkeeper
	bool noMoreSeeds = false;         // set by the bookkeeper when it has finished
	bool stop = false;                // set by the main thread if there was an error
};

// ---------------------------------------------------------------------------------------------
// Bookkeeper
// ---------------------------------------------------------------------------------------------

// Which cells of 64x64x64 voxels (the chunks of a BigPatch) are entirely too close to a patch that is growing
class BlockedCells
{
	public:
		explicit BlockedCells(float spacing_) : spacing(spacing_), count((size_t)NX*NY*NZ,0) {}

		void Add(const float *x)    { Change(x,1); }
		void Remove(const float *x) { Change(x,-1); }
		bool IsBlocked(const chunkIndex &ci) const
		{
			const int x = std::get<0>(ci), y = std::get<1>(ci), z = std::get<2>(ci);
			return x>=0 && y>=0 && z>=0 && x<NX && y<NY && z<NZ && count[((size_t)z*NY+y)*NX+x]>0;
		}

	private:
		static constexpr int CELL = 64;   // as PATCH_CHUNK_SIZE in bigpatch.cpp
		static constexpr int NX = (VOL_OFFSET_X+VOL_SIZE_X)/CELL+1, NY = (VOL_OFFSET_Y+VOL_SIZE_Y)/CELL+1, NZ = (VOL_OFFSET_Z+VOL_SIZE_Z)/CELL+1;

		// Distance from v to the furthest edge of cell c, in one dimension
		static float Furthest(float v, int c) { return std::max(std::fabs(v-(float)(c*CELL)),std::fabs(v-(float)((c+1)*CELL))); }

		void Change(const float *x, int by)
		{
			const float limit = spacing-1;    // to be on the safe side with rounding
			if (limit<=0) return;
			const int n[3] = {NX,NY,NZ};
			int lo[3],hi[3];
			for(int k = 0; k<3; k++)
			{
				lo[k] = std::max((int)((x[k]-limit)/CELL)-1,0);
				hi[k] = std::min((int)((x[k]+limit)/CELL)+1,n[k]-1);
			}
			for(int cz = lo[2]; cz<=hi[2]; cz++)
			for(int cy = lo[1]; cy<=hi[1]; cy++)
			{
				const float dz = Furthest(x[2],cz), dy = Furthest(x[1],cy);
				if (dz*dz+dy*dy>=limit*limit) continue;
				for(int cx = lo[0]; cx<=hi[0]; cx++)
				{
					const float dx = Furthest(x[0],cx);
					if (dx*dx+dy*dy+dz*dz<limit*limit)
						count[((size_t)cz*NY+cy)*NX+cx] += (short)by;
				}
			}
		}

		const float spacing;
		std::vector<short> count;
};

class Bookkeeper
{
	public:
		Bookkeeper(Exchange &exchange_, int startingPatch_, int numPatches, size_t maxGrowing_, float spacing_) :
			exchange(exchange_), startingPatch(startingPatch_), nextPatch(startingPatch_), endPatch(startingPatch_+numPatches),
			maxGrowing(maxGrowing_), spacing(spacing_), blocked(spacing_), random(RANDOM_SEED+(unsigned)startingPatch_) {}

		int kept = 0, rejected = 0;
		double busySeconds = 0;           // adding patches and picking seeds
		double saveDelay = 0;             // time that this thread was held up by saving
		double saveSeconds = 0;           // total time of all saves
		double finalSaveSeconds = 0;
		int numSaves = 0;
		size_t surfaceChunksBefore = 0, surfaceChunksAfter = 0;

		// Runs until all patches are done. Returns false if there was an error.
		bool Run(void)
		{
			bp = OpenBigPatch(SURFACE_DIR);
			SetBigPatchCacheLimit(bp,SURFACE_CACHE_MAX_POINTS);
			bpb = OpenBigPatch(BOUNDARY_DIR);

			surfaceChunksBefore = PatchChunkList(bp).size();

			const bool ok = Work();

			NoMoreSeeds();
			return ok;
		}

	private:
		enum PickResult { PICKED, NOT_NOW, NONE_LEFT };

		void NoMoreSeeds(void)
		{
			{
				std::lock_guard<std::mutex> lock(exchange.m);
				exchange.noMoreSeeds = true;
			}
			exchange.seedReady.notify_all();
		}

		bool Work(void)
		{
			auto writeFailed = []()
			{
				// surface.bp and boundary.bp stay as they were at the last save (deliberately not closed,
				// because that would save them, including patches that didn't reach the disk)
				fprintf(stderr,"Stopped because a patch could not be saved. Fix the problem, then use r to continue from the last save.\n");
				return false;
			};

			bool saved = false;

			while(true)
			{
				const Clock::time_point t0 = Clock::now();
				PickSeeds();
				busySeconds += SecondsSince(t0);

				if (growing.empty())
					break;

				GrownPatch patch;
				{
					std::unique_lock<std::mutex> lock(exchange.m);
					exchange.patchReady.wait(lock,[this]{ return exchange.stop || !exchange.grown.empty(); });
					if (exchange.stop)
						break;
					patch = std::move(exchange.grown.front());
					exchange.grown.pop_front();
				}

				const Clock::time_point t1 = Clock::now();
				blocked.Remove(growing[patch.patchNum].x);
				growing.erase(patch.patchNum);

				if (patch.steps < MIN_PATCH_ITERS)
				{
					printf("Patch %d: %d growth steps, rejected\n",patch.patchNum,patch.steps);
					rejected++;
					if (patch.patchNum==0)
					{
						fprintf(stderr,"ERROR: not enough growth steps (%d) on first seed\n",patch.steps);
						return false;   // nothing has been added or saved yet
					}
				}
				else
				{
					printf("Patch %d: %d growth steps\n",patch.patchNum,patch.steps);
					if (!Keep(patch))
						return writeFailed();
				}
				busySeconds += SecondsSince(t1);

				// The first patch is saved immediately, so that r has something to continue from
				const Clock::time_point t2 = Clock::now();
				if (!saved)
				{
					StartSave();
					if (!FinishSave())
						return writeFailed();
					saved = true;
				}
				else if (SecondsSince(saveStarted)>SAVE_INTERVAL_SECONDS && !SaveRunning())
				{
					if (!FinishSave())
						return writeFailed();
					StartSave();
				}
				saveDelay += SecondsSince(t2);
			}

			if (startingPatch>0 && nextPatch==startingPatch && startingPatch<endPatch)
				fprintf(stderr,"ERROR: no seed could be found in %s, so there is nothing to continue from\n",BOUNDARY_DIR);
			else if (nextPatch<endPatch && !exchange.stop)
				printf("::::: ENDING - No seeds left :::::\n");

			NoMoreSeeds();   // the main thread doesn't have to wait for the save
			surfaceChunksAfter = PatchChunkList(bp).size();
			printf("Saving surface and boundary\n");
			fflush(stdout);
			const Clock::time_point t3 = Clock::now();
			if (!FinishSave())
				return writeFailed();
			StartSave();
			if (!FinishSave())
				return writeFailed();
			finalSaveSeconds = SecondsSince(t3);
			CloseBigPatch(bpb);
			CloseBigPatch(bp);
			return nextPatch>startingPatch || startingPatch==endPatch;
		}

		bool Keep(GrownPatch &grown)
		{
			Patch patch,boundary;
			patch.BuildFromPoints(grown.points,grown.patchNum);
			patch.SetPatchNum(grown.patchNum);
			boundary.BuildFromPoints(grown.boundary,0);

			if (grown.patchNum != 0)
			{
				// Given the new patch, which points from the current boundary should we delete?
				ErasePoints(bpb,patch,0,CURRENT_BOUNDARY_ERASE_DISTANCE);
				// ... and which points of its own boundary are already covered by the surface?
				ErasePoints(bp,boundary,1,NEW_BOUNDARY_ERASE_DISTANCE);
			}

			if (!boundary.Empty())
				AddToBigPatch(bpb,boundary,grown.patchNum);
			AddToBigPatch(bp,patch,grown.patchNum);

			kept++;
			return writer.Add(std::move(patch),grown.patchNum);
		}

		// Start saving surface.bp and boundary.bp as they are now, in the background.
		// Only one save can be running, so FinishSave has to be called first.
		void StartSave(void)
		{
			saveStarted = Clock::now();
			numSaves++;
			BigPatchSave *surface = PrepareSave(bp);
			BigPatchSave *boundary = PrepareSave(bpb);
			const int numPatches = writer.NumAdded();
			save = std::async(std::launch::async,[=]
			{
				// Every patch that they refer to has to be safely on disk before they are.
				// The surface goes first: boundary points are useless as seeds if their patch is missing from the surface.
				if (!writer.WaitUntilWritten(numPatches))
				{
					AbandonSave(surface);
					AbandonSave(boundary);
					return false;
				}
				const Clock::time_point t0 = Clock::now();
				WriteSave(surface);
				WriteSave(boundary);
				saveSeconds += SecondsSince(t0);   // only read after this has finished
				return true;
			});
		}

		bool SaveRunning(void)
		{
			return save.valid() && save.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
		}

		// Wait for the save that is running, if any. Returns false if it failed.
		bool FinishSave(void)
		{
			return !save.valid() || save.get();
		}

		// Keep enough patches growing
		void PickSeeds(void)
		{
			while(nextPatch<endPatch && growing.size()<maxGrowing)
			{
				Seed seed;
				seed.patchNum = nextPatch;

				if (nextPatch==0)
				{
					const float first[9] = {
					  SEED_X,SEED_Y,SEED_Z,
					  SEED_AXIS1_X,SEED_AXIS1_Y,SEED_AXIS1_Z,
					  SEED_AXIS2_X,SEED_AXIS2_Y,SEED_AXIS2_Z};
					std::copy(first,first+9,seed.x);
				}
				else if (PickSeed(seed) != PICKED)
					return;

				nextPatch++;
				growing[seed.patchNum] = seed;
				blocked.Add(seed.x);
				{
					std::lock_guard<std::mutex> lock(exchange.m);
					exchange.seeds.push_back(seed);
				}
				exchange.seedReady.notify_one();
			}
		}

		// Choose a random point of the boundary, that is far enough from all patches that are growing, as the next
		// seed, and erase it from the boundary
		PickResult PickSeed(Seed &seed)
		{
			// Try some random ones first. This nearly always works if there are plenty of possibilities.
			for(int tries = 0; tries<30 && !PatchChunkList(bpb).empty(); tries++)
			{
				const std::vector<chunkIndex> &list = PatchChunkList(bpb);
				const chunkIndex ci = list[random()%list.size()];
				if (!blocked.IsBlocked(ci) && TryChunk(ci,seed))
					return PICKED;
			}

			// Otherwise go through all chunks that could have a suitable point, in random order
			candidates.clear();
			for(const chunkIndex &ci : PatchChunkList(bpb))
				if (!blocked.IsBlocked(ci))
					candidates.push_back(ci);
			while(!candidates.empty())
			{
				const size_t i = random()%candidates.size();
				if (TryChunk(candidates[i],seed))
					return PICKED;
				candidates[i] = candidates.back();
				candidates.pop_back();
			}
			return growing.empty() ? NONE_LEFT : NOT_NOW;
		}

		// Look for a seed in one chunk of the boundary, starting at a random point
		bool TryChunk(const chunkIndex ci, Seed &seed)
		{
			const std::vector<gridPoint> *points = PeekPatchPoints(bpb,ci);
			size_t i = points ? random()%points->size() : 0;
			for(size_t left = points ? points->size() : 0; left>0; left--, i++)
			{
				const gridPoint p = (*points)[i%points->size()];
				const float x = std::get<2>(p), y = std::get<3>(p), z = std::get<4>(p);

				bool tooClose = false;
				for(auto &g : growing)
					if (Distance(x,y,z,g.second.x[0],g.second.x[1],g.second.x[2]) < spacing)
					{
						tooClose = true;
						break;
					}
				if (tooClose)
					continue;   // leave it for later

				// Erase the selected point regardless of whether we're going to use it, so that we don't select bad seeds again
				const bool ok = MakeSeed(p,neighbours,seed);
				ErasePoints(bpb,x,y,z,0,CURRENT_BOUNDARY_ERASE_DISTANCE);
				if (ok)
					return true;
				points = PeekPatchPoints(bpb,ci);   // it has changed
				if (!points)
					return false;
				left = points->size()+1;
			}
			return false;
		}

		// Work out the orientation of a seed from its neighbours in the surface. Returns false if it can't be used.
		bool MakeSeed(const gridPoint &p, std::vector<gridPoint> &neighbours, Seed &seed)
		{
			const float x = std::get<2>(p), y = std::get<3>(p), z = std::get<4>(p);

			// Not near the edge of the volume
			if (!(x-VOL_OFFSET_X>8 && x-VOL_OFFSET_X<VOL_SIZE_X-8 &&
			      y-VOL_OFFSET_Y>8 && y-VOL_OFFSET_Y<VOL_SIZE_Y-8 &&
			      z-VOL_OFFSET_Z>8 && z-VOL_OFFSET_Z<VOL_SIZE_Z-8))
				return false;

			neighbours.clear();
			neighbours.push_back(p);
			FindBigPatchPointNeighbours(bp,p,neighbours);

			// If it only has one neighbour, look for neighbours of this neighbour
			if (neighbours.size()==2)
			{
				const gridPoint singleNeighbour = neighbours[1];
				neighbours.clear();
				neighbours.push_back(singleNeighbour);
				FindBigPatchPointNeighbours(bp,singleNeighbour,neighbours);
			}

			// The neighbour[0] point should have neighbours in two different axis directions
			// (opposite directions are no good either). If not, don't use this point
			int axis1 = 0;
			for(int k = 2; k<=3 && k<(int)neighbours.size() && !axis1; k++)
			{
				const float dx01 = std::get<0>(neighbours[0])-std::get<0>(neighbours[1]);
				const float dy01 = std::get<1>(neighbours[0])-std::get<1>(neighbours[1]);
				const float dx02 = std::get<0>(neighbours[0])-std::get<0>(neighbours[k]);
				const float dy02 = std::get<1>(neighbours[0])-std::get<1>(neighbours[k]);
				if (std::fabs(DotProduct(dx01,dy01,dx02,dy02))<0.01)
					axis1 = k;
			}
			if (!axis1)
				return false;

			seed.x[0] = x; seed.x[1] = y; seed.x[2] = z;
			for(int a = 0; a<2; a++)
			{
				const gridPoint &n = neighbours[a==0 ? 1 : axis1];
				const Vec3 v = Vec3(std::get<2>(neighbours[0])-std::get<2>(n),
				                    std::get<3>(neighbours[0])-std::get<3>(n),
				                    std::get<4>(neighbours[0])-std::get<4>(n)).normalized();
				seed.x[3+3*a] = v.x; seed.x[4+3*a] = v.y; seed.x[5+3*a] = v.z;
			}
			return true;
		}

		Exchange &exchange;
		const int startingPatch;
		int nextPatch;
		const int endPatch;
		const size_t maxGrowing;
		const float spacing;
		BlockedCells blocked;
		std::mt19937 random;              // rand() only goes up to 32767 on Windows, too few for large boundaries
		std::map<int,Seed> growing;       // every patch whose result hasn't been dealt with yet
		BigPatch *bp = NULL, *bpb = NULL;
		std::vector<gridPoint> neighbours;
		std::vector<chunkIndex> candidates;
		PatchWriter writer;
		Clock::time_point saveStarted;
		std::future<bool> save;           // must be after writer, which it uses
};

// ---------------------------------------------------------------------------------------------
// GPU
// ---------------------------------------------------------------------------------------------

class Grower
{
	public:
		Grower(Exchange &exchange_, int numSlots_) :
			exchange(exchange_), numSlots(numSlots_), slotLimit(numSlots_), lowestLimit(numSlots_),
			volume(SURFACE_ZARR,LoaderThreads(),VOLUME_CACHE_BYTES), packed(IsPacked(volume)),
			engine(numSlots_,TICKS_PER_ROUND,packed), requested(NUM_PAGES,0)
		{
			for(int i = numSlots-1; i>=0; i--)
				freeSlots.push_back(i);
		}

		// Grow patches until the bookkeeper has no more seeds
		void Run(void)
		{
			started = lastReport = Clock::now();
			while(true)
			{
				TakeSeeds();
				StartPatches();
				SendBricks();

				if (unfinished==0 && waiting.empty())
				{
					while(engine.RoundsInFlight()>0)
						CollectRound();
					const Clock::time_point t0 = Clock::now();
					std::unique_lock<std::mutex> lock(exchange.m);
					exchange.seedReady.wait(lock,[this]{ return !exchange.seeds.empty() || exchange.noMoreSeeds; });
					idleSeconds += SecondsSince(t0);
					if (exchange.seeds.empty())
						return;
					continue;
				}

				// Two rounds are in flight, so that the GPU has something to do while the results
				// of the previous round are dealt with here
				engine.Submit();
				growingSum += unfinished;
				growingRounds++;
				if (engine.RoundsInFlight()==2)
					CollectRound();

				if (SecondsSince(lastReport)>10)
					Report();
			}
		}

		void PrintStats(void)
		{
			const PatchEngine::Stats &s = engine.GetStats();
			const VolumeCache::Stats v = volume.GetStats();
			printf("GPU: %d slots, %.1f patches growing on average; %llu rounds; %.0fMB used\n",
			       numSlots,growingRounds ? (double)growingSum/growingRounds : 0.0,s.rounds,s.deviceBytes/1048576.0);
			printf("  patches waiting for voxels %.0f%% of the time\n",s.slotRounds ? 100.0*s.voxelWaits/s.slotRounds : 0.0);
			printf("  main thread: waited for GPU %.1fs, giving work to GPU %.1fs, nothing to do %.1fs\n",s.waitSeconds,s.submitSeconds,idleSeconds);
			printf("Voxels: %llu zarr chunks loaded by %d threads, taking %.1fs each; %.0fMB in memory\n",
			       v.chunksLoaded,v.numThreads,v.loadSeconds/v.numThreads,v.bytes/1048576.0);
			printf("  %llu bricks sent to GPU, %llu evicted (space for %d); %llu vector fields, cache emptied %llu times\n",
			       s.bricksSent,s.bricksEvicted,s.poolBricks,s.vfComputed,s.tableFlushes);
			if (lowestLimit<numSlots)
				printf("The GPU doesn't have enough memory for the voxels of %d patches: only %d were grown at the same time for a while\n",numSlots,lowestLimit);
		}

	private:
		// Look at the part of the volume that the first seed is in
		static bool IsPacked(VolumeCache &volume)
		{
			bool p;
			volume.Voxel((int)SEED_X,(int)SEED_Y,(int)SEED_Z,&p);
			if (!p)
				printf("The surface zarr has values other than 0 and 255. This is slower and uses more memory.\n");
			return p;
		}

		static int LoaderThreads(void)
		{
			return std::min(std::max((int)std::thread::hardware_concurrency()-3,2),24);
		}

		void TakeSeeds(void)
		{
			std::deque<Seed> newSeeds;
			{
				std::lock_guard<std::mutex> lock(exchange.m);
				newSeeds.swap(exchange.seeds);
			}
			for(const Seed &s : newSeeds)
			{
				// Only the seed point from parameters.h can be wrong: others were on the surface when they were added
				if (s.patchNum==0 && volume.Voxel((int)s.x[0],(int)s.x[1],(int)s.x[2]) != 255)
				{
					printf("Seed point is not a surface point\n");
					GrownPatch g;
					g.patchNum = s.patchNum;
					g.steps = 0;
					HandOver(std::move(g));
					continue;
				}

				// Load the voxels around it now, so that they are there by the time it gets a slot
				const int r = QUADMESH_SIZE+6;
				for(int bz = ((int)s.x[2]-r+VOL_OFFSET_Z)/BRICK_SIZE; bz<=((int)s.x[2]+r+VOL_OFFSET_Z)/BRICK_SIZE; bz++)
				for(int by = ((int)s.x[1]-r+VOL_OFFSET_Y)/BRICK_SIZE; by<=((int)s.x[1]+r+VOL_OFFSET_Y)/BRICK_SIZE; by++)
				for(int bx = ((int)s.x[0]-r+VOL_OFFSET_X)/BRICK_SIZE; bx<=((int)s.x[0]+r+VOL_OFFSET_X)/BRICK_SIZE; bx++)
					if (bx>=0 && by>=0 && bz>=0 && bx<BRICKS_X && by<BRICKS_Y && bz<BRICKS_Z)
						RequestBrick((bz*BRICKS_Y+by)*BRICKS_X+bx,false);
				waiting.push_back(s);
			}
		}

		void StartPatches(void)
		{
			// If voxels that are still in use have to make way for others, too many patches are growing for the
			// memory that the GPU has. Use fewer slots, then slowly try more again.
			const unsigned long long inUse = engine.GetStats().bricksEvictedInUse;
			if (inUse != lastInUse)
			{
				slotLimit = std::max(1,std::min(slotLimit,unfinished)*3/4);
				lowestLimit = std::min(lowestLimit,slotLimit);
				lastInUse = inUse;
				quietRounds = 0;
			}
			else if (slotLimit<numSlots && ++quietRounds>=200)
			{
				slotLimit++;
				quietRounds = 0;
			}

			while(!waiting.empty() && !freeSlots.empty() && unfinished<slotLimit)
			{
				const Seed s = waiting.front();
				waiting.pop_front();

				// The centre, (0,1), (0,-1), (1,0), (-1,0)
				float pos[5][3];
				for(int k = 0; k<3; k++)
				{
					pos[0][k] = s.x[k];
					pos[1][k] = s.x[k]+QUADMESH_SIZE*s.x[3+k];
					pos[2][k] = s.x[k]-QUADMESH_SIZE*s.x[3+k];
					pos[3][k] = s.x[k]+QUADMESH_SIZE*s.x[6+k];
					pos[4][k] = s.x[k]-QUADMESH_SIZE*s.x[6+k];
				}
				engine.StartSlot(freeSlots.back(),s.patchNum,pos);
				freeSlots.pop_back();
				unfinished++;
			}
		}

		void RequestBrick(int page, bool urgent)
		{
			const char level = urgent ? 2 : 1;
			if (engine.HasBrick(page) || requested[page]>=level) return;
			requested[page] = level;
			volume.Request(page,urgent);
		}

		void SendBricks(void)
		{
			volume.TakeLoaded(toSend);
			size_t n = 0;
			for(; n<toSend.size(); n++)
			{
				const VolumeCache::Brick &b = toSend[n];
				const unsigned char *voxels = b.voxels.get();
				if (voxels && b.packed != packed)
				{
					if (packed)
						throw std::runtime_error("The surface zarr has values other than 0 and 255, but not around the seed point in parameters.h, "
						                         "so this wasn't expected. Make Grower::IsPacked in patchgen.cpp return false.");
					expanded.resize(BRICK_VOXELS);
					for(int i = 0; i<BRICK_VOXELS; i++)
						expanded[i] = ((voxels[i/8]>>(i%8))&1) ? 255 : 0;
					voxels = expanded.data();
				}
				if (!engine.SendBrick(b.page,voxels))
					break;
				requested[b.page] = 0;
			}
			toSend.erase(toSend.begin(),toSend.begin()+n);
		}

		void CollectRound(void)
		{
			engine.Collect(freed,finished,wanted,nearby);

			for(int slot : freed)
				freeSlots.push_back(slot);
			for(int page : wanted)
				RequestBrick(page,true);
			for(int page : nearby)
				RequestBrick(page,false);

			for(const FinishedSheet &f : finished)
			{
				GrownPatch g;
				g.patchNum = f.tag;
				g.steps = f.state.growth;
				if (g.steps>=MIN_PATCH_ITERS)
				{
					g.points.reserve(f.state.points);
					for(int x = 0; x<SHEET_SIZE; x++)
					for(int y = 0; y<SHEET_SIZE; y++)
					{
						const int cell = x*SHEET_SIZE+y;
						if (!f.birth[cell]) continue;
						const Vec4f &p = f.pos[cell];
						g.points.push_back(patchPoint((float)(x-SHEET_SIZE/2),(float)(y-SHEET_SIZE/2),p.x,p.y,p.z));
						if (f.state.lastBirth>0 && f.birth[cell]==f.state.lastBirth)
						{
							const Vec4f &b = f.birthPos[cell];
							g.boundary.push_back(patchPoint((float)(x-SHEET_SIZE/2),(float)(y-SHEET_SIZE/2),b.x,b.y,b.z));
						}
					}
				}
				HandOver(std::move(g));
				unfinished--;
			}
		}

		void HandOver(GrownPatch &&g)
		{
			finishedCount++;
			{
				std::lock_guard<std::mutex> lock(exchange.m);
				exchange.grown.push_back(std::move(g));
			}
			exchange.patchReady.notify_one();
		}

		void Report(void)
		{
			size_t backlog;
			{
				std::lock_guard<std::mutex> lock(exchange.m);
				backlog = exchange.grown.size();
			}
			printf("---- %d patches in %.0fs, %.1f per second lately. Growing %d of %d, %d seeds ready, %d waiting for bookkeeping\n",
			       finishedCount,SecondsSince(started),(finishedCount-lastCount)/SecondsSince(lastReport),
			       unfinished,numSlots,(int)waiting.size(),(int)backlog);
			fflush(stdout);
			lastReport = Clock::now();
			lastCount = finishedCount;
		}

		Exchange &exchange;
		const int numSlots;
		int slotLimit, lowestLimit;       // slots that may be used at the moment
		int quietRounds = 0;
		unsigned long long lastInUse = 0;
		VolumeCache volume;
		const bool packed;                // whether voxels are sent as 1 bit each
		PatchEngine engine;
		std::vector<unsigned char> expanded;

		std::vector<int> freeSlots;
		std::deque<Seed> waiting;         // seeds that don't have a slot yet
		int unfinished = 0;               // patches started whose sheets haven't arrived yet
		std::vector<char> requested;      // per brick: 1 = has been requested from volume, 2 = urgently
		std::vector<VolumeCache::Brick> toSend;

		std::vector<int> freed,wanted,nearby;
		std::vector<FinishedSheet> finished;

		int finishedCount = 0, lastCount = 0;
		unsigned long long growingSum = 0, growingRounds = 0;
		double idleSeconds = 0;
		Clock::time_point started,lastReport;
};

// startingPatch is 0 for a new run. Returns false if there was an error.
static bool GeneratePatches(int startingPatch, int numPatches, int numSlots, int spacing)
{
	const Clock::time_point t0 = Clock::now();
	Exchange exchange;
	std::unique_ptr<Grower> grower;
	try
	{
		grower = std::make_unique<Grower>(exchange,numSlots);
	}
	catch(const std::exception &e)
	{
		fprintf(stderr,"ERROR: unable to use the GPU: %s\n",e.what());
		return false;
	}

	// A few more seeds than slots, so that there is always one ready when a slot becomes free
	Bookkeeper bookkeeper(exchange,startingPatch,numPatches,(size_t)numSlots+numSlots/4+2,(float)spacing);
	bool ok = false, failed = false;
	std::thread bookkeeperThread([&]{ ok = bookkeeper.Run(); });

	try
	{
		grower->Run();
	}
	catch(const std::exception &e)
	{
		fprintf(stderr,"ERROR: %s\nStopping. Use r to continue.\n",e.what());
		failed = true;
		{
			std::lock_guard<std::mutex> lock(exchange.m);
			exchange.stop = true;
		}
		exchange.patchReady.notify_all();
	}
	bookkeeperThread.join();

	const double seconds = SecondsSince(t0);
	grower->PrintStats();
	printf("Bookkeeping %.1fs; %d saves took %.1fs in the background, held things up for %.1fs, and %.1fs at the end\n",
	       bookkeeper.busySeconds,bookkeeper.numSaves,bookkeeper.saveSeconds,bookkeeper.saveDelay,bookkeeper.finalSaveSeconds);
	printf("Surface: %d new chunks of 64x64x64 voxels, now %d\n",(int)bookkeeper.surfaceChunksAfter-(int)bookkeeper.surfaceChunksBefore,
	       (int)bookkeeper.surfaceChunksAfter);
	printf("Kept %d patches, rejected %d. %.1fs, %.2f patches per second\n",bookkeeper.kept,bookkeeper.rejected,
	       seconds,(bookkeeper.kept+bookkeeper.rejected)/seconds);
	return ok && !failed;
}

// ---------------------------------------------------------------------------------------------

static int Usage(const char *program)
{
	fprintf(stderr,"Usage: %s g|r [numPatches] [slots] [spacing]\n",program);
	fprintf(stderr,"g - start a new run from the seed in parameters.h\n");
	fprintf(stderr,"r - continue from the existing patches, surface and boundary\n");
	fprintf(stderr,"numPatches defaults to 100\n");
	fprintf(stderr,"slots is the number of patches that grow at the same time, %d by default\n",DEFAULT_SLOTS);
	fprintf(stderr,"spacing is how far apart their seeds must be, %d by default\n",DEFAULT_SPACING);
	return 1;
}

static bool ParseNumber(const char *text, long lowest, long highest, int &value)
{
	char *end;
	const long n = strtol(text,&end,10);
	if (*text==0 || *end!=0 || n<lowest || n>highest)
		return false;
	value = (int)n;
	return true;
}

int main(int argc, char *argv[])
{
#ifdef _WIN32
	SetUnhandledExceptionFilter(CrashFilter);
#endif

	if (argc<2 || argc>5)
		return Usage(argv[0]);

	const std::string mode(argv[1]);
	if (mode!="g" && mode!="r")
		return Usage(argv[0]);

	int numPatches = 100, numSlots = DEFAULT_SLOTS, spacing = DEFAULT_SPACING;
	if ((argc>=3 && !ParseNumber(argv[2],0,100000000,numPatches)) || (argc>=4 && !ParseNumber(argv[3],1,1024,numSlots)) ||
	    (argc==5 && !ParseNumber(argv[4],100,100000,spacing)))
		return Usage(argv[0]);

	printf("Output dir is %s\n",OUTPUT_DIR);
	fflush(stdout);

	const int highest = HighestPatchNumber();

	if (mode=="g")
	{
		if (highest>=0 || ContainsFiles(SURFACE_DIR "/surface") || ContainsFiles(BOUNDARY_DIR "/surface"))
		{
			fprintf(stderr,"WARNING: %s already contains patches, surface or boundary data. Nothing has been changed.\n",OUTPUT_DIR);
			fprintf(stderr,"Use r to continue that run, or empty the folder (or change OUTPUT_DIR) to start a new one.\n");
			return 1;
		}
	}
	else
	{
		if (highest<0)
		{
			fprintf(stderr,"ERROR: there are no patches in %s to continue from. Use g to start a new run.\n",PATCHES_DIR);
			return 1;
		}
		printf("Continuing after patch %d\n",highest);
	}

	if (!CreateOutputFolders())
		return 1;

	if (!GeneratePatches(highest+1,numPatches,numSlots,spacing))
		return 1;

	printf("Done\n");
	return 0;
}
