// patchgen - grows patches from random points of a surface prediction until all of it has been visited
//
//   patchgen g [numPatches] [slots] [distance] [spacing] [memory]   start a new run (output folder must be unused)
//   patchgen r [numPatches] [slots] [distance] [spacing] [memory]   continue the run in the output folder
//
// See Usage() for the parameters, and README.md for a description.
//
// If the surface doesn't fit into memory, the volume is divided into sections along z, which are done one after
// the other (see surface_volume.h).
//
// Within a section, everything happens at the same time:
//   main thread   drives the GPU, which grows all patches together (patch_engine.h). A patch that has
//                 finished is replaced immediately, without waiting for the others
//   seeders       pick random surface voxels that haven't been visited, and work out how to orient them
//   workers       save finished patches, and mark the surface near them as visited (surface_volume.h)

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#endif

#include "parameters.h"

#include "patch_engine.h"
#include "patch_point.h"
#include "surface_volume.h"

// Number of patches that grow at the same time, unless given on the command line. If there isn't enough
// GPU memory for the voxels around them, the number of slots that are used is reduced automatically.
#define DEFAULT_SLOTS 256

// Surface voxels this close to a patch are visited, unless given on the command line
#define DEFAULT_DISTANCE 3

// Seeds of patches that grow at the same time must be at least this far apart, unless given on the command
// line. This is to avoid growing several patches over the same area before it has been marked as visited.
#define DEFAULT_SPACING 500

// Relaxation iterations per round. After each round the CPU replaces finished patches and sends voxels.
#define TICKS_PER_ROUND 32

// What isn't used for seeds any more when a patch is rejected:
// - everything this close to its seed
#define TRIED_DISTANCE 10
// - the part of the patch around its seed, up to this fraction of the way to its edge. The rest can still be
//   used, because a patch that starts there may turn out better.
#define TRIED_FRACTION 0.5f

// A voxel isn't used as a seed if more than this fraction of the surface within this distance of it has been
// visited. Otherwise, a whole patch would be grown for every sliver that is left over next to other patches,
// and most of the time would be spent on the last few percent. Use a fraction of 1 to visit absolutely everything.
#define SURROUNDINGS_DISTANCE 8
#define MAX_VISITED_FRACTION 0.6f

// How much is skipped where there is nothing but surface all around a voxel, so that it can't be oriented
#define SOLID_DISTANCE 4

#define PATCHES_DIR  OUTPUT_DIR "/patches"
#define VISITED_ZARR OUTPUT_DIR "/visited.zarr"
// Messages from zarr_1.cpp
#define ZARR_LOG_FILE OUTPUT_DIR "/zarr_messages.txt"
// If there is more than one section, don't use fewer patches than this for a section, so that a short run doesn't
// have to load the whole volume
#define MIN_SECTION_PATCHES 20000

// Contains a patch number N and a layer L (see surface_volume.h). All patches before N are included in the visited
// zarr. The next run starts at layer L.
#define VISITED_COUNT_FILE OUTPUT_DIR "/visited_patches.txt"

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

// Set by Ctrl-C: no more patches are started, those that are growing are finished, and everything is saved
static std::atomic<bool> interrupted(false);
static void Interrupt(int)
{
	interrupted = true;
	std::signal(SIGINT,SIG_DFL);   // a second Ctrl-C stops the program immediately
}

// ---------------------------------------------------------------------------------------------
// Patch files
// ---------------------------------------------------------------------------------------------

// Writes to a temporary name first, so that a crash can't leave a partly written patch_N.bin behind
static bool WritePatchFile(const std::vector<patchPoint> &points, int patchNum, std::string &error)
{
	const std::string name = std::string(PATCHES_DIR) + "/patch_" + std::to_string(patchNum) + ".bin";
	const std::string tmpName = name + ".tmp";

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

static bool ReadPatchFile(int patchNum, std::vector<patchPoint> &points)
{
	points.clear();
	FILE *fi = fopen((std::string(PATCHES_DIR)+"/patch_"+std::to_string(patchNum)+".bin").c_str(),"rb");
	if (!fi)
		return false;
	gridPointStruct p;
	while(fread(&p,sizeof(p),1,fi)==1)
		if (std::fabs(p.x)<SHEET_SIZE/2 && std::fabs(p.y)<SHEET_SIZE/2)
			points.push_back(patchPoint(p.x,p.y,p.px,p.py,p.pz));
	fclose(fi);
	return true;
}

// Numbers of all patches patches/patch_N.bin, in order. Doesn't open any files.
static std::vector<int> PatchNumbers(void)
{
	std::vector<int> numbers;
	std::error_code ec;

	for(fs::directory_iterator it(PATCHES_DIR,ec), end; !ec && it != end; it.increment(ec))
	{
		const std::string file = it->path().filename().string();
		int n = -1;
		if (sscanf(file.c_str(),"patch_%d.bin",&n)==1 && n>=0 && file=="patch_"+std::to_string(n)+".bin")
			numbers.push_back(n);
	}

	std::sort(numbers.begin(),numbers.end());
	return numbers;
}

// ---------------------------------------------------------------------------------------------
// What the threads share
// ---------------------------------------------------------------------------------------------

struct Seed
{
	int patchNum;
	float x[9];     // position, and the directions of the mesh's y and x axes
};

struct GrownPatch
{
	int patchNum;
	int steps;                        // number of growth steps
	std::vector<patchPoint> points;   // in order of x, then y
};

struct Shared
{
	std::mutex m;
	std::condition_variable seedReady,patchReady,patchDone;
	std::deque<Seed> seeds;           // seeder -> main thread
	std::deque<GrownPatch> grown;     // main thread -> workers
	std::map<int,Seed> growing;       // every patch that hasn't been dealt with completely yet
	bool noMoreSeeds = false;         // set by the seeder when it has finished
	bool allGrown = false;            // set by the main thread when it has finished
	std::atomic<bool> error{false};   // stop as soon as possible

	std::atomic<int> kept{0},rejected{0};
	int nextPatch = 0;

	void Stop(void)
	{
		error = true;
		std::lock_guard<std::mutex> lock(m);
		seedReady.notify_all();
		patchReady.notify_all();
		patchDone.notify_all();
	}
};

// ---------------------------------------------------------------------------------------------
// Seeds
// ---------------------------------------------------------------------------------------------

class Seeder
{
	public:
		Seeder(Shared &shared_, SurfaceVolume &volume_, int numPatches_, size_t maxGrowing_, float spacing_, const Ball &near_) :
			shared(shared_), volume(volume_), numPatches(numPatches_), maxGrowing(maxGrowing_), spacing(spacing_), nearSeed(near_),
			solid(SOLID_DISTANCE), surroundings(SURROUNDINGS_DISTANCE), firstPatch(shared_.nextPatch) {}

		// Numbers of voxels that weren't used, because
		std::atomic<int> mostlyVisited{0};     // it wasn't worth it
		std::atomic<int> noEdges{0};           // there is nothing but surface around it
		std::atomic<int> unclear{0};           // the surface around it has no clear direction
		bool finishedAll = false;              // there is nothing left to visit
		int NumStarted(void) const { return started; }   // when it has finished

		// Uses several threads. Returns when there are no more seeds.
		void Run(int numThreads)
		{
			std::vector<std::thread> threads;
			for(int i = 0; i<numThreads; i++)
				threads.emplace_back([this,i]{ Work(i); });
			for(std::thread &t : threads)
				t.join();

			std::lock_guard<std::mutex> lock(shared.m);
			shared.noMoreSeeds = true;
			shared.seedReady.notify_all();
		}

	private:
		enum Result { PICKED, NOT_NOW, NONE_LEFT };

		void Work(int threadNum)
		{
			std::seed_seq seq{(unsigned)RANDOM_SEED,(unsigned)firstPatch,(unsigned)threadNum};
			std::mt19937_64 random(seq);
			std::vector<Vec3> positions;

			std::unique_lock<std::mutex> lock(shared.m);
			while(!shared.error && !interrupted && (numPatches==0 || started<numPatches))
			{
				// 'picking' is the number of threads that are looking for a seed at the moment
				if (shared.growing.size()+picking>=maxGrowing || (numPatches>0 && started+(int)picking>=numPatches))
				{
					// (With a time limit to notice Ctrl-C)
					shared.patchDone.wait_for(lock,std::chrono::milliseconds(200));
					continue;
				}

				positions.clear();
				for(auto &g : shared.growing)
					positions.push_back(Vec3(g.second.x[0],g.second.x[1],g.second.x[2]));
				picking++;
				lock.unlock();

				Seed seed;
				const Result result = Pick(random,positions,seed);

				lock.lock();
				picking--;

				if (result==NONE_LEFT && shared.growing.empty())
				{
					// (If another thread has just picked the very last one, it will still use it)
					finishedAll = true;
					break;
				}
				if (result != PICKED)
				{
					// What is left is close to patches that are growing. Try again when one of them has finished.
					shared.patchDone.wait_for(lock,std::chrono::milliseconds(50));
					continue;
				}

				// Another thread may have picked one near it in the meantime. If so, leave it for later.
				bool tooClose = false;
				for(auto &g : shared.growing)
					tooClose = tooClose || (Vec3(seed.x[0],seed.x[1],seed.x[2])-Vec3(g.second.x[0],g.second.x[1],g.second.x[2])).lengthSquared()<spacing*spacing;
				if (tooClose)
					continue;

				seed.patchNum = shared.nextPatch++;
				started++;
				shared.growing[seed.patchNum] = seed;
				shared.seeds.push_back(seed);
				shared.seedReady.notify_one();
			}
			// Other threads may be waiting to see if this one found a seed
			shared.patchDone.notify_all();
		}

		// positions: seeds of the patches that are growing
		Result Pick(std::mt19937_64 &random, const std::vector<Vec3> &positions, Seed &seed)
		{
			for(int tries = 0; tries<2000 && !shared.error && !interrupted; tries++)
			{
				int x,y,z;
				if (!volume.PickOpenVoxel(random,x,y,z))
					return NONE_LEFT;
				const Vec3 p(x+0.5f,y+0.5f,z+0.5f);

				bool tooClose = false;
				for(const Vec3 &g : positions)
					if ((p-g).lengthSquared()<spacing*spacing)
					{
						tooClose = true;
						break;
					}
				if (tooClose)
					continue;

				// There can be very many voxels that can't be used, but there are fewer every time, so these
				// don't count as tries
				const std::vector<patchPoint> here = {patchPoint(0,0,p.x,p.y,p.z)};
				if (MAX_VISITED_FRACTION<1 && volume.VisitedFraction(x,y,z,surroundings)>MAX_VISITED_FRACTION)
				{
					volume.MarkMesh(here,nearSeed,SurfaceVolume::TRIED);
					mostlyVisited++;
					tries--;
					continue;
				}

				Vec3 normal;
				const SurfaceVolume::NormalResult result = volume.Normal(x,y,z,normal);
				if (result != SurfaceVolume::NORMAL_OK)
				{
					const bool isSolid = result==SurfaceVolume::NORMAL_NO_EDGES;
					volume.MarkMesh(here,isSolid ? solid : nearSeed,SurfaceVolume::TRIED);
					(isSolid ? noEdges : unclear)++;
					tries--;
					continue;
				}
				Orient(p,normal,seed);
				return PICKED;
			}
			return NOT_NOW;
		}

		// The mesh is perpendicular to the normal. Its x axis is as close as possible to the z axis of the volume, so
		// that patches are rotated similarly. The normal could point either way: choose the one that points
		// away from the central axis of the volume, so that most patches aren't flipped relative to each other.
		static void Orient(const Vec3 &p, Vec3 n, Seed &seed)
		{
			const Vec3 outwards(p.x-(VOL_OFFSET_X+VOL_SIZE_X/2),p.y-(VOL_OFFSET_Y+VOL_SIZE_Y/2),0);
			if (Vec3::dot(n,outwards)<0)
				n = n*-1.0f;

			// Where the sheet is horizontal, use the volume's x axis instead
			const Vec3 up = std::fabs(n.z)<0.95f ? Vec3(0,0,1) : Vec3(1,0,0);
			const Vec3 xAxis = (up-n*Vec3::dot(up,n)).normalized();
			const Vec3 yAxis = Vec3::cross(n,xAxis);

			seed.x[0] = p.x; seed.x[1] = p.y; seed.x[2] = p.z;
			seed.x[3] = yAxis.x; seed.x[4] = yAxis.y; seed.x[5] = yAxis.z;
			seed.x[6] = xAxis.x; seed.x[7] = xAxis.y; seed.x[8] = xAxis.z;
		}

		Shared &shared;
		SurfaceVolume &volume;
		const int numPatches;             // 0 = no limit
		const size_t maxGrowing;
		const float spacing;
		const Ball &nearSeed;
		const Ball solid,surroundings;
		const int firstPatch;

		// These are protected by shared.m
		int started = 0;                  // number of patches started in this run
		size_t picking = 0;
};

// ---------------------------------------------------------------------------------------------
// Workers
// ---------------------------------------------------------------------------------------------

// Measures how far the surface extends to either side of patches, to find out if the visited distance is
// big enough. If it isn't, parts of the surface that are covered by a patch are left unvisited.
class ThicknessCheck
{
	public:
		ThicknessCheck() { for(auto &c : counts) c = 0; }

		void Add(const SurfaceVolume &volume, const std::vector<patchPoint> &points)
		{
			// A few points of each patch are enough. Consecutive points are neighbours in the mesh's y direction.
			for(size_t i = 20; i+140<points.size(); i += 97)
			{
				const patchPoint &p = points[i], &q = points[i+1];
				if (q.x != p.x || q.y != p.y+1) continue;
				// Find the neighbour in the x direction
				const patchPoint *r = NULL;
				for(size_t j = i+1; j<points.size() && points[j].x<=p.x+1; j++)
					if (points[j].x==p.x+1 && points[j].y==p.y)
						r = &points[j];
				if (!r) continue;
				const Vec3 n = Vec3::cross(q.v-p.v,r->v-p.v).normalized();

				int furthest = 0;
				for(int side = -1; side<=1; side += 2)
					for(int k = 0; k<MAX; k++)
					{
						const Vec3 v = p.v+n*(side*(k*0.5f));
						if (!volume.IsSurface((int)std::floor(v.x),(int)std::floor(v.y),(int)std::floor(v.z)))
							break;
						furthest = std::max(furthest,k);
					}
				counts[furthest]++;
			}
		}

		void Report(float distance)
		{
			long long total = 0, over = 0;
			for(int k = 0; k<MAX; k++)
			{
				total += counts[k];
				if (k*0.5f>distance) over += counts[k];
			}
			if (total<100) return;
			long long sum = 0;
			int k = 0;
			for(; k<MAX; k++)
			{
				sum += counts[k];
				if (sum*100>=total*95) break;
			}
			printf("Thickness: the surface extends further than the visited distance (%g) from patches in %.1f%% of places. %g would be enough for 95%%\n",
			       distance,100.0*over/total,std::ceil(k*0.5f));
			if (over*20>total)
				printf("  The surface that is left over at the sides will be used for more patches. Consider using a larger distance.\n");
		}

	private:
		static constexpr int MAX = 24;   // steps of half a voxel
		std::atomic<long long> counts[MAX];
};

class Worker
{
	public:
		Worker(Shared &shared_, SurfaceVolume &volume_, const Ball &visited_, const Ball &tried_, const Ball &near_, ThicknessCheck &thickness_) :
			shared(shared_), volume(volume_), visited(visited_), tried(tried_), nearSeed(near_), thickness(thickness_) {}

		void Run(void)
		{
			std::unique_lock<std::mutex> lock(shared.m);
			while(true)
			{
				shared.patchReady.wait(lock,[this]{ return shared.error || shared.allGrown || !shared.grown.empty(); });
				if (shared.error || shared.grown.empty())
					return;
				GrownPatch patch = std::move(shared.grown.front());
				shared.grown.pop_front();
				const Seed seed = shared.growing[patch.patchNum];
				lock.unlock();

				const bool ok = Process(patch,seed);

				lock.lock();
				shared.growing.erase(patch.patchNum);
				shared.patchDone.notify_all();
				if (!ok)
				{
					lock.unlock();
					shared.Stop();
					return;
				}
			}
		}

	private:
		bool Process(const GrownPatch &patch, const Seed &seed)
		{
			const std::vector<patchPoint> start = {patchPoint(0,0,seed.x[0],seed.x[1],seed.x[2])};

			if (patch.steps>=MIN_PATCH_ITERS)
			{
				// Save it first, so that nothing is ever marked as visited by a patch that doesn't exist
				std::string error;
				if (!WritePatchFile(patch.points,patch.patchNum,error))
				{
					fprintf(stderr,"ERROR saving patch: %s\n",error.c_str());
					return false;
				}
				volume.MarkMesh(patch.points,visited,SurfaceVolume::VISITED);
				// Usually already visited, but the patch may have moved away from its seed
				volume.MarkMesh(start,nearSeed,SurfaceVolume::TRIED);
				thickness.Add(volume,patch.points);
				shared.kept++;
			}
			else
			{
				float extent = 0;
				for(const patchPoint &p : patch.points)
					extent = std::max(extent,std::max(std::fabs(p.x),std::fabs(p.y)));
				std::vector<patchPoint> inner;
				for(const patchPoint &p : patch.points)
					if (std::max(std::fabs(p.x),std::fabs(p.y))<=extent*TRIED_FRACTION)
						inner.push_back(p);
				volume.MarkMesh(inner,visited,SurfaceVolume::TRIED);
				volume.MarkMesh(start,tried,SurfaceVolume::TRIED);
				shared.rejected++;
			}
			return true;
		}

		Shared &shared;
		SurfaceVolume &volume;
		const Ball &visited,&tried,&nearSeed;
		ThicknessCheck &thickness;
};

// ---------------------------------------------------------------------------------------------
// GPU
// ---------------------------------------------------------------------------------------------

// Totals for all sections
struct GpuStats
{
	int numSlots = 0, lowestLimit = INT_MAX, poolBricks = 0, numBricks = 0;
	unsigned long long growingSum = 0, growingRounds = 0, slotRounds = 0, voxelWaits = 0, bricksSent = 0, bricksEvicted = 0, vfComputed = 0;
	double idleSeconds = 0, waitSeconds = 0, submitSeconds = 0;
	size_t deviceBytes = 0;

	void Print(void) const
	{
		printf("GPU: %d slots, %.1f patches growing on average; %llu rounds; %.0fMB used\n",
		       numSlots,growingRounds ? (double)growingSum/growingRounds : 0.0,growingRounds,deviceBytes/1048576.0);
		printf("  patches waiting for voxels %.0f%% of the time\n",slotRounds ? 100.0*voxelWaits/slotRounds : 0.0);
		printf("  main thread: waited for GPU %.1fs, giving work to GPU %.1fs, waiting for seeds %.1fs\n",waitSeconds,submitSeconds,idleSeconds);
		printf("  %llu bricks sent to GPU, %llu evicted (space for %d of %d); %llu vector fields\n",
		       bricksSent,bricksEvicted,poolBricks,numBricks,vfComputed);
		if (lowestLimit<numSlots)
			printf("The GPU doesn't have enough memory for the voxels of %d patches: only %d were grown at the same time for a while\n",numSlots,lowestLimit);
	}
};

class Grower
{
	public:
		Grower(Shared &shared_, SurfaceVolume &volume_, int numSlots_) :
			shared(shared_), volume(volume_), numSlots(numSlots_), slotLimit(numSlots_), lowestLimit(numSlots_),
			engine(numSlots_,TICKS_PER_ROUND,volume_.NumBricks()), requested(NUM_PAGES,0)
		{
			std::vector<char> empty(NUM_PAGES);
			for(int i = 0; i<NUM_PAGES; i++)
				empty[i] = volume.BrickVoxels(i)==NULL;
			engine.SetEmptyBricks(empty);

			for(int i = numSlots-1; i>=0; i--)
				freeSlots.push_back(i);
		}

		// Grow patches until the seeder has no more seeds
		void Run(void)
		{
			started = lastReport = Clock::now();
			while(!shared.error)
			{
				TakeSeeds();
				StartPatches();
				SendBricks();

				if (unfinished==0 && waiting.empty())
				{
					while(engine.RoundsInFlight()>0)
						CollectRound();
					const Clock::time_point t0 = Clock::now();
					std::unique_lock<std::mutex> lock(shared.m);
					shared.seedReady.wait(lock,[this]{ return shared.error || !shared.seeds.empty() || shared.noMoreSeeds; });
					idleSeconds += SecondsSince(t0);
					if (shared.seeds.empty())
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

		void AddStats(GpuStats &total)
		{
			const PatchEngine::Stats &s = engine.GetStats();
			total.numSlots = numSlots;
			total.lowestLimit = std::min(total.lowestLimit,lowestLimit);
			total.growingSum += growingSum;
			total.growingRounds += growingRounds;
			total.idleSeconds += idleSeconds;
			total.waitSeconds += s.waitSeconds;
			total.submitSeconds += s.submitSeconds;
			total.slotRounds += s.slotRounds;
			total.voxelWaits += s.voxelWaits;
			total.bricksSent += s.bricksSent;
			total.bricksEvicted += s.bricksEvicted;
			total.vfComputed += s.vfComputed;
			total.poolBricks = std::max(total.poolBricks,s.poolBricks);
			total.numBricks = std::max(total.numBricks,volume.NumBricks());
			total.deviceBytes = std::max(total.deviceBytes,s.deviceBytes);
		}

	private:
		void TakeSeeds(void)
		{
			std::deque<Seed> newSeeds;
			{
				std::lock_guard<std::mutex> lock(shared.m);
				newSeeds.swap(shared.seeds);
			}
			for(const Seed &s : newSeeds)
			{
				// Send the voxels around it, so that it can start straight away
				const int r = QUADMESH_SIZE+20;
				for(int bz = ((int)s.x[2]-r)/BRICK_SIZE; bz<=((int)s.x[2]+r)/BRICK_SIZE; bz++)
				for(int by = ((int)s.x[1]-r)/BRICK_SIZE; by<=((int)s.x[1]+r)/BRICK_SIZE; by++)
				for(int bx = ((int)s.x[0]-r)/BRICK_SIZE; bx<=((int)s.x[0]+r)/BRICK_SIZE; bx++)
					if (bx<BRICKS_X && by<BRICKS_Y && bz<BRICKS_Z)
						RequestBrick((bz*BRICKS_Y+by)*BRICKS_X+bx);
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

		void RequestBrick(int page)
		{
			if (engine.HasBrick(page) || requested[page]) return;
			requested[page] = 1;
			toSend.push_back(page);
		}

		void SendBricks(void)
		{
			while(!toSend.empty() && engine.SendBrick(toSend.front(),volume.BrickVoxels(toSend.front())))
			{
				requested[toSend.front()] = 0;
				toSend.pop_front();
			}
		}

		void CollectRound(void)
		{
			engine.Collect(freed,finished,wanted,nearby);

			for(int slot : freed)
				freeSlots.push_back(slot);
			for(int page : wanted)
				RequestBrick(page);
			for(int page : nearby)
				RequestBrick(page);

			for(const FinishedSheet &f : finished)
			{
				GrownPatch g;
				g.patchNum = f.tag;
				g.steps = f.state.growth;
				g.points.reserve(f.state.points);
				for(int x = 0; x<SHEET_SIZE; x++)
				for(int y = 0; y<SHEET_SIZE; y++)
				{
					const int cell = x*SHEET_SIZE+y;
					if (!f.birth[cell]) continue;
					const Vec4f &p = f.pos[cell];
					g.points.push_back(patchPoint((float)(x-SHEET_SIZE/2),(float)(y-SHEET_SIZE/2),p.x,p.y,p.z));
				}
				{
					std::lock_guard<std::mutex> lock(shared.m);
					shared.grown.push_back(std::move(g));
				}
				shared.patchReady.notify_one();
				unfinished--;
			}
		}

		void Report(void)
		{
			size_t backlog;
			{
				std::lock_guard<std::mutex> lock(shared.m);
				backlog = shared.grown.size();
			}
			const int kept = shared.kept, done = kept+shared.rejected;
			printf("---- %d patches in %.0fs (%d kept), %.1f per second lately. Growing %d of %d, %d seeds ready, %d waiting to be saved. Visited %.2f%%\n",
			       done,SecondsSince(started),kept,(done-lastCount)/SecondsSince(lastReport),
			       unfinished,numSlots,(int)waiting.size(),(int)backlog,100.0*volume.VisitedVoxels()/volume.SurfaceVoxels());
			fflush(stdout);
			lastReport = Clock::now();
			lastCount = done;
		}

		Shared &shared;
		SurfaceVolume &volume;
		const int numSlots;
		int slotLimit, lowestLimit;       // slots that may be used at the moment
		int quietRounds = 0;
		unsigned long long lastInUse = 0;
		PatchEngine engine;

		std::vector<int> freeSlots;
		std::deque<Seed> waiting;         // seeds that don't have a slot yet
		int unfinished = 0;               // patches started whose sheets haven't arrived yet
		std::vector<char> requested;      // per brick: is in toSend
		std::deque<int> toSend;

		std::vector<int> freed,wanted,nearby;
		std::vector<FinishedSheet> finished;

		int lastCount = 0;
		unsigned long long growingSum = 0, growingRounds = 0;
		double idleSeconds = 0;
		Clock::time_point started,lastReport;
};

// ---------------------------------------------------------------------------------------------
// Main program
// ---------------------------------------------------------------------------------------------

struct Options
{
	int numPatches = 1000;
	int slots = DEFAULT_SLOTS;
	float distance = DEFAULT_DISTANCE;
	float spacing = DEFAULT_SPACING;
	double memory = 0;     // GB for the surface; 0 = depends on how much is free
};

static int NumThreads(int reserve, int highest)
{
	return std::min(std::max((int)std::thread::hardware_concurrency()-reserve,2),highest);
}

// While this exists, everything written to stdout goes to a file
class RedirectStdout
{
	public:
		RedirectStdout(const char *fileName, bool append) : saved(-1)
		{
			fflush(stdout);
			FILE *f = fopen(fileName,append ? "a" : "w");
			if (!f) return;
#ifdef _WIN32
			saved = _dup(_fileno(stdout));
			if (saved>=0) _dup2(_fileno(f),_fileno(stdout));
#else
			saved = dup(fileno(stdout));
			if (saved>=0) dup2(fileno(f),fileno(stdout));
#endif
			fclose(f);
		}
		~RedirectStdout()
		{
			if (saved<0) return;
			fflush(stdout);
#ifdef _WIN32
			_dup2(saved,_fileno(stdout));
			_close(saved);
#else
			dup2(saved,fileno(stdout));
			close(saved);
#endif
		}
		RedirectStdout(const RedirectStdout &) = delete;
		RedirectStdout &operator=(const RedirectStdout &) = delete;
	private:
		int saved;
};

// Physical memory that isn't being used, in bytes
static double FreeMemory(void)
{
#ifdef _WIN32
	MEMORYSTATUSEX status;
	status.dwLength = sizeof(status);
	return GlobalMemoryStatusEx(&status) ? (double)status.ullAvailPhys : 0;
#else
	double kb = 0;
	if (FILE *f = fopen("/proc/meminfo","r"))
	{
		char line[256];
		while(fgets(line,sizeof(line),f))
			if (sscanf(line,"MemAvailable: %lf",&kb)==1)
				break;
		fclose(f);
	}
	return kb*1024;
#endif
}

// Patches that were saved, but aren't included in the visited zarr, because the program didn't finish normally
class MissingPatches
{
	public:
		explicit MissingPatches(const std::vector<int> &numbers)
		{
			for(int n : numbers)
				patches.push_back({n,false,0,0});
		}
		bool Empty(void) const { return patches.empty(); }

		// Mark everything near them as visited, as far as it is loaded
		bool Mark(SurfaceVolume &volume, const Ball &ball)
		{
			if (patches.empty())
				return true;
			printf("Marking the surface near patches that aren't in the visited zarr yet (%d)\n",(int)patches.size());
			fflush(stdout);

			const float lo = (float)volume.LoadedStart()*LAYER_SIZE-REACH, hi = (float)volume.LoadedEnd()*LAYER_SIZE+REACH;
			std::atomic<size_t> next(0);
			std::atomic<bool> ok(true);
			std::vector<std::thread> threads;
			for(int t = NumThreads(0,16); t>0; t--)
				threads.emplace_back([&]
				{
					std::vector<patchPoint> points;
					for(size_t i = next++; i<patches.size() && ok; i = next++)
					{
						Entry &e = patches[i];
						if (e.known && (e.zMax<lo || e.zMin>hi))
							continue;
						if (!ReadPatchFile(e.number,points))
						{
							fprintf(stderr,"ERROR: unable to read patch %d\n",e.number);
							ok = false;
							return;
						}
						e.known = true;
						e.zMin = 1e9f;
						e.zMax = -1e9f;
						for(const patchPoint &p : points)
						{
							e.zMin = std::min(e.zMin,p.v.z);
							e.zMax = std::max(e.zMax,p.v.z);
						}
						volume.MarkMesh(points,ball,SurfaceVolume::VISITED);
					}
				});
			for(std::thread &t : threads)
				t.join();
			return ok;
		}

		// Call this after the visited zarr has been saved: forget patches that don't go beyond what is loaded
		void Saved(const SurfaceVolume &volume)
		{
			const float hi = (float)volume.LoadedEnd()*LAYER_SIZE-REACH;
			const bool all = volume.LoadedEnd()==NUM_LAYERS;
			patches.erase(std::remove_if(patches.begin(),patches.end(),[&](const Entry &e) { return all || (e.known && e.zMax<hi); }),patches.end());
		}

	private:
		static constexpr float REACH = Ball::MAX_DISTANCE+2;
		struct Entry
		{
			int number;
			bool known;        // whether zMin and zMax are
			float zMin,zMax;
		};
		std::vector<Entry> patches;
};

// Contents of VISITED_COUNT_FILE
struct Progress
{
	int included = 0;          // all patches before this are included in the visited zarr
	int layer = 0;             // where to start

	void Read(void)
	{
		if (FILE *fi = fopen(VISITED_COUNT_FILE,"r"))
		{
			if (fscanf(fi,"%d",&included) != 1) included = 0;
			else if (fscanf(fi,"%d",&layer) != 1) layer = 0;
			if (layer<0 || layer>=NUM_LAYERS) layer = 0;
			fclose(fi);
		}
	}

	bool Write(void) const
	{
		const std::string tmpName = std::string(VISITED_COUNT_FILE)+".tmp";
		FILE *fo = fopen(tmpName.c_str(),"w");
		if (!fo)
			return false;
		const bool ok = fprintf(fo,"%d\n%d\n",included,layer)>0;
		std::error_code ec;
		if (fclose(fo)!=0 || !ok)
			return false;
		fs::rename(tmpName,VISITED_COUNT_FILE,ec);
		return !ec;
	}
};

// Totals for the whole run
struct RunStats
{
	GpuStats gpu;
	ThicknessCheck thickness;
	int kept = 0, rejected = 0, mostlyVisited = 0, noEdges = 0, unclear = 0;
	size_t newlyVisited = 0;
	double loadSeconds = 0, growSeconds = 0, saveSeconds = 0;
};

struct SectionResult
{
	bool error = false;
	bool nothingLeft = false;
	int started = 0;           // number of patches
};

// Grow patches from seeds in the core of the volume's window
static SectionResult GrowSection(SurfaceVolume &volume, const Options &options, int numPatches, int &nextPatch, RunStats &stats)
{
	SectionResult result;
	const Ball visited(options.distance),tried(TRIED_DISTANCE),nearSeed(2);
	Shared shared;
	shared.nextPatch = nextPatch;

	std::unique_ptr<Grower> grower;
	try
	{
		grower = std::make_unique<Grower>(shared,volume,options.slots);
	}
	catch(const std::exception &e)
	{
		fprintf(stderr,"ERROR: unable to use the GPU: %s\n",e.what());
		result.error = true;
		return result;
	}

	const Clock::time_point t0 = Clock::now();

	// A few more seeds than slots, so that there is always one ready when a slot becomes free
	Seeder seeder(shared,volume,numPatches,(size_t)options.slots+options.slots/4+2,options.spacing,nearSeed);
	std::thread seederThread([&]{ seeder.Run(std::min(NumThreads(0,24)/3+1,8)); });

	Worker worker(shared,volume,visited,tried,nearSeed,stats.thickness);
	std::vector<std::thread> workers;
	for(int i = NumThreads(3,12); i>0; i--)
		workers.emplace_back([&]{ worker.Run(); });

	try
	{
		grower->Run();
	}
	catch(const std::exception &e)
	{
		fprintf(stderr,"ERROR: %s\n",e.what());
		shared.Stop();
	}
	{
		std::lock_guard<std::mutex> lock(shared.m);
		shared.allGrown = true;
	}
	shared.patchReady.notify_all();
	for(std::thread &t : workers)
		t.join();
	seederThread.join();

	stats.growSeconds += SecondsSince(t0);
	stats.kept += shared.kept;
	stats.rejected += shared.rejected;
	stats.mostlyVisited += seeder.mostlyVisited;
	stats.noEdges += seeder.noEdges;
	stats.unclear += seeder.unclear;
	grower->AddStats(stats.gpu);

	nextPatch = shared.nextPatch;
	result.error = shared.error;
	result.nothingLeft = seeder.finishedAll;
	result.started = seeder.NumStarted();
	return result;
}

// Returns false if there was an error
static bool GeneratePatches(const Options &options, const std::vector<int> &existing)
{
	std::signal(SIGINT,Interrupt);

	Progress progress;
	if (!existing.empty())
		progress.Read();
	MissingPatches missing(std::vector<int>(std::lower_bound(existing.begin(),existing.end(),progress.included),existing.end()));
	int nextPatch = existing.empty() ? 0 : std::max(existing.back()+1,progress.included);
	if (!existing.empty())
		printf("Continuing with patch %d\n",nextPatch);

	const int loaderThreads = NumThreads(0,8);
	size_t memory = (size_t)(options.memory*1024*1024*1024);
	if (memory==0)
	{
		// Leave some for zarr_1 while it is loading, everything else in this program, and other programs
		const double free = FreeMemory();
		const double use = free*0.85-(double)SurfaceVolume::ReaderBytes()*loaderThreads-2.0*1024*1024*1024;
		if (free==0)
		{
			fprintf(stderr,"ERROR: unable to find out how much memory is free. Please specify how much to use\n");
			return false;
		}
		memory = use>0 ? (size_t)use : 0;
	}
	printf("Using up to %.1fGB of memory for the surface\n",memory/1073741824.0);
	fflush(stdout);

	SurfaceVolume volume(SURFACE_ZARR,VISITED_ZARR);
	RunStats stats;
	const int startLayer = progress.layer;
	int doneLayer = startLayer;            // sections that were worked on go up to here
	int remaining = options.numPatches;    // if there is a limit
	int sections = 0;
	bool error = false, nothingLeft = true, outOfPatches = false;

	for(int layer = startLayer; layer<NUM_LAYERS && !interrupted && !error && !outOfPatches; )
	{
		const Clock::time_point t0 = Clock::now();
		bool loaded;
		{
			// zarr_1.cpp has something to say about nearly every chunk
			RedirectStdout redirect(ZARR_LOG_FILE,sections>0);
			loaded = volume.MoveWindow(layer,memory,loaderThreads,interrupted);
		}
		if (interrupted)
			break;
		if (!loaded)
		{
			fprintf(stderr,"ERROR: there isn't enough memory. At least %d layers of %d voxels have to fit, and one takes about %.1fGB here\n",
			        2*OVERLAP_LAYERS+1,LAYER_SIZE,volume.LoadedEnd()>volume.LoadedStart() ? volume.MemoryBytesPerLayer()/1073741824.0 : 0.0);
			error = true;
			break;
		}
		const int end = volume.CoreEnd();
		const bool only = layer==0 && end==NUM_LAYERS, last = end==NUM_LAYERS;
		sections++;

		stats.loadSeconds += SecondsSince(t0);
		if (!only)
			printf("======== Section %d: z = %d to %d ========\n",sections,layer*LAYER_SIZE,std::min(end*LAYER_SIZE,VOL_OFFSET_Z+VOL_SIZE_Z));
		printf("Loaded surface in %.1fs: %.1f million voxels in %d bricks, using %.0fMB\n",
		       SecondsSince(t0),volume.SurfaceVoxels()/1e6,volume.NumBricks(),volume.MemoryBytes()/1048576.0);
		fflush(stdout);
		if (only && volume.SurfaceVoxels()==0)
		{
			fprintf(stderr,"ERROR: no surface was found in %s. Is zarr_1 the right version for it? See %s\n",SURFACE_ZARR,ZARR_LOG_FILE);
			return false;
		}

		const Clock::time_point t1 = Clock::now();
		if (!missing.Mark(volume,Ball(options.distance)))
			return false;
		stats.loadSeconds += SecondsSince(t1);
		if (volume.VisitedVoxels()>0)
			printf("Visited so far: %.2f%%\n",100.0*volume.VisitedVoxels()/volume.SurfaceVoxels());
		const size_t before = volume.NewlyVisitedVoxels();

		// This section's share of the patches
		int share = 0, use = 0;
		if (options.numPatches>0)
		{
			share = last ? remaining : (int)std::ceil((double)remaining*(end-layer)/(NUM_LAYERS-layer));
			use = std::max(share,std::min(remaining,MIN_SECTION_PATCHES));
			if (!only)
				printf("Using up to %d of the %d patches that are left\n",use,remaining);
		}
		fflush(stdout);

		SectionResult result;
		if (volume.SurfaceVoxels()>0)
			result = GrowSection(volume,options,use,nextPatch,stats);
		else
			result.nothingLeft = true;
		stats.newlyVisited += volume.NewlyVisitedVoxels()-before;
		remaining -= result.started;
		error = result.error;
		nothingLeft = nothingLeft && result.nothingLeft;
		doneLayer = end;

		// The section is finished if it had its share. Otherwise, such as after a short run that only did part of
		// the first section, continue with it next time.
		const bool finished = !error && !interrupted &&
			(result.nothingLeft || (options.numPatches>0 && result.started>=use && (use==share || remaining>0)));
		if (options.numPatches>0 && remaining<=0)
			outOfPatches = true;

		// After an error, there may be patches that were saved but not marked, so they have to be marked next time
		if (!error)
		{
			printf("Saving visited zarr\n");
			fflush(stdout);
			const Clock::time_point t2 = Clock::now();
			bool saved = volume.SaveVisited(NumThreads(0,16));
			if (saved)
			{
				// If this is interrupted, the zarr can include some patches that the count doesn't. That does no harm:
				// they are marked again next time.
				missing.Saved(volume);
				if (missing.Empty())
					progress.included = nextPatch;
				if (finished)
					progress.layer = last ? 0 : end;
				else
					progress.layer = layer;
				saved = progress.Write();
			}
			if (!saved)
			{
				fprintf(stderr,"ERROR: unable to write %s (disk full?)\n",VISITED_ZARR);
				error = true;
			}
			stats.saveSeconds += SecondsSince(t2);
			if (!only)
				printf("Visited %.2f%% of this section%s\n",100.0*volume.VisitedVoxels()/std::max(volume.SurfaceVoxels(),(size_t)1),
				       result.nothingLeft ? ". There is nothing left to visit in it" : "");
			fflush(stdout);
		}
		layer = end;
	}

	if (error)
		fprintf(stderr,"Patches that have been saved are not affected. Fix the problem, then use r to continue.\n");
	if (sections==0)
	{
		if (interrupted)
			printf("Stopped by Ctrl-C\n");
		return !error;
	}

	stats.gpu.Print();
	printf("Seeds: skipped %d places because the surface around them had mostly been visited, %d because there is nothing but surface\n"
	       "  around them, and %d because it has no clear direction\n",stats.mostlyVisited,stats.noEdges,stats.unclear);
	stats.thickness.Report(options.distance);

	const SurfaceVolume::Totals totals = volume.GetTotals(startLayer,doneLayer);
	const double percent = 100.0/std::max(totals.surface,(size_t)1);
	if (startLayer>0 || doneLayer<NUM_LAYERS)
		printf("Between z = %d and %d:\n",startLayer*LAYER_SIZE,std::min(doneLayer*LAYER_SIZE,VOL_OFFSET_Z+VOL_SIZE_Z));
	printf("Visited %.2f%% of the surface, of which %.2f%% in this run. %.2f%% can still be used for seeds\n",
	       percent*totals.visited,std::min(percent*stats.newlyVisited,percent*totals.visited),percent*totals.open);
	if (interrupted)
		printf("Stopped by Ctrl-C. Use r to continue\n");
	else if (nothingLeft && !error && startLayer==0 && doneLayer==NUM_LAYERS)
		printf("There is nothing left to visit\n");
	if (progress.layer>0)
		printf("r will continue from z = %d\n",progress.layer*LAYER_SIZE);
	else if (startLayer>0 && !error)
		printf("This was the last part of the volume. r will start from the beginning again\n");
	printf("Kept %d patches, rejected %d. %.1fs, %.2f patches per second. Loading took another %.1fs, and saving the visited zarr %.1fs\n",
	       stats.kept,stats.rejected,stats.growSeconds,(stats.kept+stats.rejected)/std::max(stats.growSeconds,0.001),stats.loadSeconds,stats.saveSeconds);
	return !error;
}

static int Usage(const char *program)
{
	fprintf(stderr,"Usage: %s g|r [numPatches] [slots] [distance] [spacing] [memory]\n",program);
	fprintf(stderr,"g - start a new run\n");
	fprintf(stderr,"r - continue the run in the output folder\n");
	fprintf(stderr,"numPatches - number of patches to try, including those that are rejected. 0 = until there is nothing left to visit. Default 1000\n");
	fprintf(stderr,"slots      - number of patches that grow at the same time, 1-1024. Default %d\n",DEFAULT_SLOTS);
	fprintf(stderr,"distance   - surface this close to a patch, in voxels, counts as visited, 1-%g. Default %d\n",Ball::MAX_DISTANCE,DEFAULT_DISTANCE);
	fprintf(stderr,"spacing    - how far apart the seeds of patches that grow at the same time must be. Default %d\n",DEFAULT_SPACING);
	fprintf(stderr,"memory     - GB of memory to use for the surface. Default 0 = depends on how much is free\n");
	return 1;
}

static bool ParseNumber(const char *text, double lowest, double highest, bool integer, double &value)
{
	char *end;
	value = strtod(text,&end);
	return *text!=0 && *end==0 && value>=lowest && value<=highest && (!integer || value==std::floor(value));
}

int main(int argc, char *argv[])
{
#ifdef _WIN32
	SetUnhandledExceptionFilter(CrashFilter);
#endif

	const std::string mode(argc>1 ? argv[1] : "");
	if (argc>7 || (mode!="g" && mode!="r"))
		return Usage(argv[0]);

	Options options;
	double v[5] = {(double)options.numPatches,(double)options.slots,options.distance,options.spacing,options.memory};
	const double lowest[5] = {0,1,1,0,0}, highest[5] = {1e8,1024,Ball::MAX_DISTANCE,1e5,1e5};
	for(int i = 0; i<argc-2; i++)
		if (!ParseNumber(argv[i+2],lowest[i],highest[i],i<2,v[i]))
			return Usage(argv[0]);
	options.numPatches = (int)v[0];
	options.slots = (int)v[1];
	options.distance = (float)v[2];
	options.spacing = (float)v[3];
	options.memory = v[4];

	printf("Output dir is %s\n",OUTPUT_DIR);
	fflush(stdout);

	const std::vector<int> existing = PatchNumbers();
	std::error_code ec;

	if (mode=="g")
	{
		if (!existing.empty() || fs::exists(VISITED_ZARR,ec) || fs::exists(VISITED_COUNT_FILE,ec))
		{
			fprintf(stderr,"WARNING: %s already contains patches or a visited zarr. Nothing has been changed.\n",OUTPUT_DIR);
			fprintf(stderr,"Use r to continue that run, or empty the folder (or change OUTPUT_DIR) to start a new one.\n");
			return 1;
		}
	}
	else if (existing.empty())
	{
		fprintf(stderr,"ERROR: there are no patches in %s to continue from. Use g to start a new run.\n",PATCHES_DIR);
		return 1;
	}

	fs::create_directories(PATCHES_DIR,ec);
	if (!fs::is_directory(PATCHES_DIR,ec))
	{
		fprintf(stderr,"ERROR: unable to create folder %s\n",PATCHES_DIR);
		return 1;
	}

	if (!GeneratePatches(options,existing))
		return 1;

	printf("Done\n");
	return 0;
}
