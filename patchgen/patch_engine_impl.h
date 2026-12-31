#pragma once

// PatchEngine, apart from the few lines that differ between the GPU and CPU builds. Included by
// patch_engine_cuda.cu and patch_engine_cpu.cpp, which define struct Backend first:
//
//   void *DeviceAlloc(size_t), void *HostAlloc(size_t)      throw std::runtime_error on failure
//   void DeviceFree(void*), void HostFree(void*)
//   size_t DeviceBytesFree()
//   void Upload/Download(dst,src,bytes), Fill(dst,byte,bytes)    in order, don't wait
//   void Mark(int i), Wait(int i)                           wait until everything before Mark(i) is done
//   Run<F>(blocks, f), RunVf<F>(blocks, f)

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <unordered_map>

#include "patch_kernels.h"
#include "calcvectorfield.h"

struct PatchEngine::Impl
{
	static constexpr int DEPTH = 2;                 // rounds in flight
	static constexpr int MAX_UPDATES = 65536;
	static constexpr int MAX_BRICKS_PER_ROUND = 4096;
	static constexpr int EVICT_BRICKS = 4096;       // number to remove at a time when the pool is full
	static constexpr int TABLE_LOG2 = 22;           // vector field cache: 4M entries, 100MB
	static constexpr int MAX_VF_BATCH = 8192;
	static constexpr int TILES_PER_SHEET = (SHEET_SIZE / pe::TILE_X + 2) * (SHEET_SIZE / pe::TILE_Y + 2);

	Backend backend;
	pe::Dev d{};
	std::vector<void *> deviceMemory, hostMemory;
	Stats stats;

	const int numSlots, ticksPerRound;
	int poolBricks = 0;

	// Everything the device reports after a round is in one buffer:
	// [Globals][SlotState x numSlots][requests][touched]
	unsigned char *dMeta = nullptr;
	size_t offSlots = 0, offRequests = 0, offTouched = 0, metaBytes = 0;

	pe::Tile *dTiles = nullptr;
	pe::SeedStart *dStarts = nullptr;
	pe::PageUpdate *dUpdates = nullptr;
	unsigned char *dUpload = nullptr;
	int *dDest = nullptr;

	struct Sheet { int tag; SlotState state; };

	// Host buffers of one round
	struct Round
	{
		unsigned char *meta;
		pe::Tile *tiles;
		pe::SeedStart *starts;
		pe::PageUpdate *updates;
		unsigned char *upload;
		int *dest;
		short *birth;            // sheets of finished patches
		Vec4f *pos;
		std::vector<Sheet> sheets;
	};
	Round rounds[DEPTH];
	long long submitted = 0, collected = 0;     // number of rounds

	// Input for the next round
	std::vector<pe::SeedStart> starts;
	int numUpload = 0;
	std::vector<pe::PageUpdate> updates;
	std::unordered_map<int, int> updateOfPage;

	// Host's view of the slots
	struct HostSlot
	{
		bool running = false;
		int tag = 0;
		long long startRound = 0;   // first round the current patch is part of
		long long seenRound = 0;    // round that x0..y1 belong to
		int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
	};
	std::vector<HostSlot> slots;
	std::vector<int> lastAttempt;               // number of attempts at growth steps, which goes up quickly if voxels are missing
	std::vector<std::pair<int, Sheet>> toFetch;    // slot, info

	// Host's view of the bricks
	std::vector<int> poolIndexOfPage;           // -1 = not on the device, 0 = empty
	std::vector<int> pageOfPool;
	std::vector<long long> lastUsed;
	std::vector<char> neighboursReported;
	std::vector<int> freeBricks;
	int evictHand = 0;

	unsigned int vfBatch = 256;
	unsigned int lastResolved = 0;
	long long tableFlushRound = 0;
	bool flushTable = false;

	template <class T> T *Device(size_t n)
	{
		void *p = backend.DeviceAlloc(n * sizeof(T));
		deviceMemory.push_back(p);
		stats.deviceBytes += n * sizeof(T);
		return static_cast<T *>(p);
	}
	template <class T> T *Host(size_t n)
	{
		void *p = backend.HostAlloc(n * sizeof(T));
		hostMemory.push_back(p);
		return static_cast<T *>(p);
	}

	Round &NextRound() { return rounds[submitted % DEPTH]; }

	Impl(int numSlots_, int ticksPerRound_, int maxBricks) : numSlots(numSlots_), ticksPerRound(ticksPerRound_)
	{
		try { Allocate(maxBricks); }
		catch (...) { Release(); throw; }
	}
	~Impl() { Release(); }

	void Release()
	{
		backend.Finish();
		for (void *p : deviceMemory) backend.DeviceFree(p);
		for (void *p : hostMemory) backend.HostFree(p);
		deviceMemory.clear();
		hostMemory.clear();
	}

	void Allocate(int maxBricks)
	{
		const size_t cells = (size_t)numSlots * SHEET_CELLS;

		d.numSlots = numSlots;
		d.birth = Device<short>(cells);
		d.cand = Device<int>(cells);
		d.candList = Device<int>(cells);
		d.pos[0] = Device<Vec4f>(cells);
		d.pos[1] = Device<Vec4f>(cells);
		d.vel = Device<Vec4f>(cells);
		d.vf = Device<Vec4f>(cells);
		d.candPos = Device<Vec4f>(cells);

		d.page = Device<int>(NUM_PAGES);
		backend.Fill(d.page, 0xFF, (size_t)NUM_PAGES * sizeof(int));   // PAGE_ABSENT

		// A cell can only be in the queue once, plus those that are being put back
		size_t q = 1;
		while (q < cells + MAX_VF_BATCH) q *= 2;
		d.queue = Device<pe::Miss>(q);
		d.queueMask = (unsigned int)(q - 1);

		const size_t tableSize = (size_t)1 << TABLE_LOG2;
		d.table.keys = Device<unsigned long long>(tableSize);
		d.table.vals = Device<Vec4f>(tableSize);
		d.table.mask = (unsigned int)(tableSize - 1);
		d.table.shift = 64 - TABLE_LOG2;
		backend.Fill(d.table.keys, 0xFF, tableSize * sizeof(unsigned long long));

		dTiles = Device<pe::Tile>((size_t)numSlots * TILES_PER_SHEET);
		dStarts = Device<pe::SeedStart>(numSlots);
		dUpdates = Device<pe::PageUpdate>(MAX_UPDATES);
		dUpload = Device<unsigned char>((size_t)MAX_BRICKS_PER_ROUND * BRICK_BYTES);
		dDest = Device<int>(MAX_BRICKS_PER_ROUND);

		// Tables for the vector field
		{
			static_assert(SORTED_DIST_SIZE == VFC_NSORT && sizeof(smoothingKernel) == VFC_NWIN * sizeof(float), "vf_core.h doesn't match calcvectorfield.h");
			float sorted[SORTED_DIST_SIZE][7];
			MakeSortedDistances(sorted);
			const size_t nSorted = VFC_NSORT * 7;
			float *h = Host<float>(nSorted + VFC_NWIN + 1);
			float *dv = Device<float>(nSorted + VFC_NWIN + 1);
			memcpy(h, &sorted[0][0], nSorted * sizeof(float));
			memcpy(h + nSorted, &smoothingKernel[0][0][0], VFC_NWIN * sizeof(float));
			backend.Upload(dv, h, (nSorted + VFC_NWIN) * sizeof(float));
			d.sorted = dv;
			d.kern = dv + nSorted;
		}
		for (int x = 0; x < 3; x++)
		for (int y = 0; y < 3; y++)
			d.expected[x * 3 + y] = (float)(QUADMESH_SIZE * std::sqrt((double)((x - 1) * (x - 1) + (y - 1) * (y - 1))));

		// The more bricks fit, the fewer have to be sent more than once. Leave some memory for other programs.
		const size_t fit = (size_t)((double)backend.DeviceBytesFree() * 0.6) / BRICK_BYTES;
		poolBricks = (int)(std::min)({ fit, (size_t)Backend::MAX_POOL_BRICKS, (size_t)(std::max)(maxBricks, 1023) + 1 }) / 8 * 8;
		if (poolBricks < 1024) throw std::runtime_error("not enough GPU memory");
		d.pool = Device<unsigned char>((size_t)poolBricks * BRICK_BYTES);
		backend.Fill(d.pool, 0, BRICK_BYTES);                         // brick 0 is the empty brick
		stats.poolBricks = poolBricks;

		offSlots = sizeof(pe::Globals);
		offRequests = offSlots + sizeof(SlotState) * numSlots;
		offTouched = offRequests + sizeof(int) * pe::MAX_REQUESTS;
		metaBytes = offTouched + poolBricks;
		dMeta = Device<unsigned char>(metaBytes);
		backend.Fill(dMeta, 0, metaBytes);
		d.g = reinterpret_cast<pe::Globals *>(dMeta);
		d.slots = reinterpret_cast<SlotState *>(dMeta + offSlots);
		d.requests = reinterpret_cast<int *>(dMeta + offRequests);
		d.touched = dMeta + offTouched;

		for (Round &r : rounds)
		{
			r.meta = Host<unsigned char>(metaBytes);
			r.tiles = Host<pe::Tile>((size_t)numSlots * TILES_PER_SHEET);
			r.starts = Host<pe::SeedStart>(numSlots);
			r.updates = Host<pe::PageUpdate>(MAX_UPDATES);
			r.upload = Host<unsigned char>((size_t)MAX_BRICKS_PER_ROUND * BRICK_BYTES);
			r.dest = Host<int>(MAX_BRICKS_PER_ROUND);
			r.birth = Host<short>(cells);
			r.pos = Host<Vec4f>(cells);
		}

		slots.resize(numSlots);
		lastAttempt.assign(numSlots, 0);
		poolIndexOfPage.assign(NUM_PAGES, -1);
		pageOfPool.assign(poolBricks, -1);
		lastUsed.assign(poolBricks, -1);
		neighboursReported.assign(poolBricks, 0);
		for (int i = poolBricks - 1; i > 0; i--) freeBricks.push_back(i);
		backend.Finish();
	}

	void SetPage(int page, int value)
	{
		poolIndexOfPage[page] = value;
		// Updates are applied in parallel, so there can only be one for each page
		auto ins = updateOfPage.emplace(page, (int)updates.size());
		if (ins.second) updates.push_back({ page, value });
		else updates[ins.first->second].value = value;
	}

	// Free some bricks that haven't been used for a long time. Goes round the pool, looking for bricks that
	// haven't been used for many rounds; if it can't find enough, it settles for fewer rounds.
	void EvictBricks()
	{
		int n = 0;
		for (int age = 256; age > 0 && n < EVICT_BRICKS; age /= 4)
		{
			for (int k = 1; k < poolBricks && n < EVICT_BRICKS; k++)
			{
				if (++evictHand >= poolBricks) evictHand = 1;
				const int i = evictHand;
				if (pageOfPool[i] < 0 || lastUsed[i] > submitted - age) continue;   // age is never 0: keep those sent in this round
				if (lastUsed[i] >= collected - 4) stats.bricksEvictedInUse++;
				SetPage(pageOfPool[i], pe::PAGE_ABSENT);
				pageOfPool[i] = -1;
				freeBricks.push_back(i);
				n++;
			}
		}
		stats.bricksEvicted += n;
	}

	void SetEmptyBricks(const std::vector<char> &empty)
	{
		int *h = Host<int>(NUM_PAGES);
		for (int i = 0; i < NUM_PAGES; i++)
			h[i] = poolIndexOfPage[i] = empty[i] ? 0 : pe::PAGE_ABSENT;
		backend.Upload(d.page, h, (size_t)NUM_PAGES * sizeof(int));
		backend.Finish();
		hostMemory.pop_back();
		backend.HostFree(h);
	}

	bool SendBrick(int page, const unsigned char *voxels)
	{
		if (poolIndexOfPage[page] >= 0) return true;
		if (updates.size() + EVICT_BRICKS + 1 > (size_t)MAX_UPDATES) return false;
		if (numUpload == MAX_BRICKS_PER_ROUND) return false;
		if (freeBricks.empty()) EvictBricks();
		if (freeBricks.empty()) return false;

		const int i = freeBricks.back();
		freeBricks.pop_back();
		Round &r = NextRound();
		memcpy(r.upload + (size_t)numUpload * BRICK_BYTES, voxels, BRICK_BYTES);
		r.dest[numUpload++] = i;
		pageOfPool[i] = page;
		lastUsed[i] = submitted;
		neighboursReported[i] = 0;
		SetPage(page, i);
		stats.bricksSent++;
		return true;
	}

	void StartSlot(int slot, int tag, const float pos[5][3])
	{
		HostSlot &h = slots[slot];
		if (h.running) throw std::runtime_error("PatchEngine::StartSlot: slot is in use");
		pe::SeedStart st;
		st.slot = slot;
		memcpy(st.pos, pos, sizeof(st.pos));
		starts.push_back(st);
		h.running = true;
		h.tag = tag;
		lastAttempt[slot] = 0;
		h.startRound = submitted;
		h.seenRound = submitted - 1;
		h.x0 = h.y0 = SHEET_SIZE / 2 - 1;
		h.x1 = h.y1 = SHEET_SIZE / 2 + 1;
	}

	// The part of each running sheet that can be active by the end of the next round
	int BuildTiles(pe::Tile *tiles)
	{
		int n = 0;
		for (int i = 0; i < numSlots; i++)
		{
			const HostSlot &h = slots[i];
			if (!h.running) continue;
			// A growth step takes at least MIN_RELAX_ITERATIONS+1 ticks and extends the active region by one cell
			const int perRound = ticksPerRound / (MIN_RELAX_ITERATIONS + 1) + 1;
			const int margin = 1 + (int)(submitted - h.seenRound) * perRound;
			const int x0 = (std::max)(h.x0 - margin, 0), x1 = (std::min)(h.x1 + margin, SHEET_SIZE - 1);
			const int y0 = (std::max)(h.y0 - margin, 0), y1 = (std::min)(h.y1 + margin, SHEET_SIZE - 1);
			for (int x = x0; x <= x1; x += pe::TILE_X)
			for (int y = y0; y <= y1; y += pe::TILE_Y)
				tiles[n++] = { (short)i, (short)x, (short)y };
		}
		return n;
	}

	static int BlocksFor(size_t threads) { return (int)((threads + pe::TILE_THREADS - 1) / pe::TILE_THREADS); }

	void Submit()
	{
		if (submitted - collected >= DEPTH) throw std::runtime_error("PatchEngine::Submit: too many rounds in flight");
		const auto t0 = std::chrono::steady_clock::now();
		Round &r = NextRound();

		// Fetch finished sheets, before their slots are used again
		r.sheets.clear();
		for (size_t k = 0; k < toFetch.size(); k++)
		{
			const size_t from = (size_t)toFetch[k].first * SHEET_CELLS, to = k * SHEET_CELLS;
			const Sheet &sh = toFetch[k].second;
			backend.Download(r.birth + to, d.birth + from, SHEET_CELLS * sizeof(short));
			backend.Download(r.pos + to, d.pos[sh.state.parity] + from, SHEET_CELLS * sizeof(Vec4f));
			r.sheets.push_back(sh);
		}
		toFetch.clear();

		if (numUpload > 0)
		{
			backend.Upload(dUpload, r.upload, (size_t)numUpload * BRICK_BYTES);
			backend.Upload(dDest, r.dest, numUpload * sizeof(int));
			backend.Run(numUpload, pe::PlaceBricks{ d, reinterpret_cast<const Vec4f *>(dUpload), dDest });
		}
		if (!updates.empty())
		{
			memcpy(r.updates, updates.data(), updates.size() * sizeof(pe::PageUpdate));
			backend.Upload(dUpdates, r.updates, updates.size() * sizeof(pe::PageUpdate));
			backend.Run(BlocksFor(updates.size()), pe::UpdatePages{ d, dUpdates, (int)updates.size() });
		}
		if (flushTable)
		{
			// Only affects speed: anything still needed is worked out again
			backend.Fill(d.table.keys, 0xFF, ((size_t)1 << TABLE_LOG2) * sizeof(unsigned long long));
			backend.Fill(&d.g->inserted, 0, sizeof(unsigned int));
			tableFlushRound = submitted;
			flushTable = false;
			stats.tableFlushes++;
		}
		if (!starts.empty())
		{
			memcpy(r.starts, starts.data(), starts.size() * sizeof(pe::SeedStart));
			backend.Upload(dStarts, r.starts, starts.size() * sizeof(pe::SeedStart));
			backend.Run((int)starts.size() * pe::ClearSheets::BLOCKS_PER_SHEET, pe::ClearSheets{ d, dStarts });
			backend.Run(BlocksFor(starts.size()), pe::StartSlots{ d, dStarts, (int)starts.size() });
		}
		numUpload = 0;
		updates.clear();
		updateOfPage.clear();
		starts.clear();

		const int numTiles = BuildTiles(r.tiles);
		if (numTiles > 0)
		{
			backend.Upload(dTiles, r.tiles, numTiles * sizeof(pe::Tile));
			const int controlBlocks = BlocksFor((size_t)numSlots + 1);
			for (int tick = 1; tick <= ticksPerRound; tick++)
			{
				const bool grow = tick % pe::GROW_EVERY == 0;
				backend.Run(numTiles, pe::Relax{ d, dTiles });
				backend.Run(controlBlocks, pe::Control{ d, !grow, vfBatch });
				if (grow)
				{
					backend.Run(numTiles, pe::Propose{ d, dTiles });
					backend.Run(numTiles, pe::RejectClose{ d, dTiles });
					backend.Run(numTiles, pe::Accept{ d, dTiles });
					backend.Run(controlBlocks, pe::ControlGrow{ d, vfBatch });
				}
				backend.RunVf((int)vfBatch, pe::ResolveMisses{ d });
			}
		}

		backend.Download(r.meta, dMeta, metaBytes);
		backend.Fill(&d.g->maxQueue, 0, sizeof(unsigned int));
		backend.Fill(&d.g->numRequests, 0, sizeof(unsigned int));
		backend.Fill(d.touched, 0, poolBricks);
		backend.Mark((int)(submitted % DEPTH));
		submitted++;
		stats.rounds++;
		stats.slotTicks += (unsigned long long)numSlots * ticksPerRound;
		stats.submitSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	}

	void Collect(std::vector<int> &freed, std::vector<FinishedSheet> &finished, std::vector<int> &wanted, std::vector<int> &nearby)
	{
		freed.clear();
		finished.clear();
		wanted.clear();
		nearby.clear();
		if (submitted == collected) return;

		const long long round = collected;
		const int k = (int)(round % DEPTH);
		const auto t0 = std::chrono::steady_clock::now();
		backend.Wait(k);
		stats.waitSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		collected++;

		const Round &r = rounds[k];
		const pe::Globals &g = *reinterpret_cast<const pe::Globals *>(r.meta);
		const SlotState *st = reinterpret_cast<const SlotState *>(r.meta + offSlots);
		const int *req = reinterpret_cast<const int *>(r.meta + offRequests);
		const unsigned char *touched = r.meta + offTouched;

		for (size_t i = 0; i < r.sheets.size(); i++)
		{
			FinishedSheet f;
			f.tag = r.sheets[i].tag;
			f.state = r.sheets[i].state;
			f.birth = r.birth + i * SHEET_CELLS;
			f.pos = r.pos + i * SHEET_CELLS;
			finished.push_back(f);
		}

		for (int i = 0; i < numSlots; i++)
		{
			HostSlot &h = slots[i];
			if (!h.running || round < h.startRound) continue;   // this round knew nothing about the current patch
			h.seenRound = round;
			h.x0 = st[i].x0; h.y0 = st[i].y0; h.x1 = st[i].x1; h.y1 = st[i].y1;
			// By now the only things left in the vector field queue are those whose voxels are missing (or
			// those that didn't fit, which is rare)
			stats.slotRounds++;
			if (st[i].pending > 0 || st[i].attempt > lastAttempt[i] + ticksPerRound / (MIN_RELAX_ITERATIONS + 1) + 1) stats.voxelWaits++;
			lastAttempt[i] = st[i].attempt;

			// Points can still be in the vector field queue, which would confuse the next patch in this slot
			if (st[i].state == SLOT_DONE && st[i].pending == 0)
			{
				h.running = false;
				toFetch.push_back({ i, { h.tag, st[i] } });
				freed.push_back(i);
				stats.busySlotTicks += st[i].ticks;
			}
		}

		wanted.assign(req, req + (std::min)(g.numRequests, (unsigned int)pe::MAX_REQUESTS));
		for (int i = 1; i < poolBricks; i++)
		{
			if (i % 8 == 0)
			{
				// Most are 0: skip 8 at a time
				unsigned long long any;
				memcpy(&any, touched + i, 8);
				if (!any)
				{
					i += 7;
					continue;
				}
			}
			if (!touched[i] || pageOfPool[i] < 0) continue;
			lastUsed[i] = (std::max)(lastUsed[i], round);
			if (neighboursReported[i]) continue;
			neighboursReported[i] = 1;
			const int page = pageOfPool[i];
			const int bx = page % BRICKS_X, by = (page / BRICKS_X) % BRICKS_Y, bz = page / (BRICKS_X * BRICKS_Y);
			if (bx > 0) nearby.push_back(page - 1);
			if (bx < BRICKS_X - 1) nearby.push_back(page + 1);
			if (by > 0) nearby.push_back(page - BRICKS_X);
			if (by < BRICKS_Y - 1) nearby.push_back(page + BRICKS_X);
			if (bz > 0) nearby.push_back(page - BRICKS_X * BRICKS_Y);
			if (bz < BRICKS_Z - 1) nearby.push_back(page + BRICKS_X * BRICKS_Y);
		}

		// Launch about as many vector field blocks per tick as there is work for
		const unsigned int target = (std::min)(g.maxQueue + g.maxQueue / 4 + 64, (unsigned int)MAX_VF_BATCH);
		vfBatch = target > vfBatch ? target : (vfBatch * 3 + target) / 4;

		stats.vfComputed += (unsigned int)(g.resolved - lastResolved);
		lastResolved = g.resolved;
		// The cache works well up to about half full
		if (round >= tableFlushRound && g.inserted > ((1u << TABLE_LOG2) / 5) * 2) flushTable = true;
	}
};

PatchEngine::PatchEngine(int numSlots, int ticksPerRound, int maxBricks) : impl(new Impl(numSlots, ticksPerRound, maxBricks)) {}
PatchEngine::~PatchEngine() = default;
void PatchEngine::SetEmptyBricks(const std::vector<char> &empty) { impl->SetEmptyBricks(empty); }
void PatchEngine::StartSlot(int slot, int tag, const float pos[5][3]) { impl->StartSlot(slot, tag, pos); }
bool PatchEngine::SendBrick(int page, const unsigned char *voxels) { return impl->SendBrick(page, voxels); }
bool PatchEngine::HasBrick(int page) const { return impl->poolIndexOfPage[page] >= 0; }
void PatchEngine::Submit(void) { impl->Submit(); }
int  PatchEngine::RoundsInFlight(void) const { return (int)(impl->submitted - impl->collected); }
void PatchEngine::Collect(std::vector<int> &freed, std::vector<FinishedSheet> &finished, std::vector<int> &wanted, std::vector<int> &nearby)
{
	impl->Collect(freed, finished, wanted, nearby);
}
const PatchEngine::Stats &PatchEngine::GetStats(void) const { return impl->stats; }
