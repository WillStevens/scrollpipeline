#pragma once

// Grows many patches at the same time.
//
// Each patch occupies a "slot". All slots advance together, one relaxation iteration ("tick") at a
// time, in GPU jobs that are shared by all of them. Each slot decides on the device when it has
// converged, when to add points and when to stop, so the host is not involved in single iterations.
// The host submits rounds of many ticks and, between rounds, replaces finished patches with new
// ones and sends the surface voxels ("bricks") that the slots have asked for. A slot that needs
// voxels that have not arrived yet simply waits, without holding up the others.
//
// The calculation is the same as in the original PatchGenerator, in the same order.
//
// No CUDA types in here. patch_engine_cuda.cu is the GPU build of the engine, patch_engine_cpu.cpp
// a slow single-threaded build of the same code, for testing. Link one or the other.

#include <cstddef>
#include <memory>
#include <vector>

#include "parameters.h"

// Same layout as CUDA's float4.
struct alignas(16) Vec4f
{
	float x, y, z, w;
};

#define SHEET_SIZE (MAX_GROWTH_STEPS+5)
#define SHEET_CELLS (SHEET_SIZE*SHEET_SIZE)      // cell = x*SHEET_SIZE + y

#define BRICK_SIZE 32                            // the surface volume is sent in bricks of 32x32x32 voxels
#define BRICK_VOXELS (BRICK_SIZE*BRICK_SIZE*BRICK_SIZE)

// If all voxels are 0 or 255, bricks are packed to 1 bit per voxel, which is much faster. Bit x%8 of byte
// ((z*32+y)*32+x)/8 is set if the voxel is 255. Otherwise there is 1 byte per voxel.
#define PACKED_BRICK_BYTES (BRICK_VOXELS/8)

// Number of bricks in each direction. page = (bz*BRICKS_Y + by)*BRICKS_X + bx
#define BRICKS_X ((VOL_OFFSET_X+VOL_SIZE_X+BRICK_SIZE-1)/BRICK_SIZE)
#define BRICKS_Y ((VOL_OFFSET_Y+VOL_SIZE_Y+BRICK_SIZE-1)/BRICK_SIZE)
#define BRICKS_Z ((VOL_OFFSET_Z+VOL_SIZE_Z+BRICK_SIZE-1)/BRICK_SIZE)
#define NUM_PAGES (BRICKS_X*BRICKS_Y*BRICKS_Z)

enum { SLOT_IDLE, SLOT_RELAX, SLOT_GROW, SLOT_DONE };

// State of one slot, kept on the device and copied to the host after every round
struct SlotState
{
	int state;
	int pending;             // points whose vector field has not been worked out yet: the slot waits for them
	int newMiss;             // ... added during the current tick
	int parity;              // which of the two position buffers is current
	int j;                   // relaxation iteration
	int growth;              // growth step. When done: the number of growth steps
	unsigned int maxBits;    // float bits of the largest squared force
	int totAdded;
	int nCand, nNew;         // candidate / accepted points of the current growth step
	int stress, fault;       // high stress found / voxels missing in the current growth step
	int attempt;             // marks candidates of the current attempt at a growth step
	int lastBirth;           // birth value of the points added by the last growth step
	int x0, y0, x1, y1;      // bounding box of the active cells
	unsigned int ticks;      // relaxation iterations done
	unsigned int points;     // number of active points
};

// Contents of the sheet of a finished patch. Only valid until the next Submit().
struct FinishedSheet
{
	int tag;                 // as given to StartSlot
	SlotState state;
	const short *birth;      // 0 = no point here, 1 = seed, g+2 = added in growth step g
	const Vec4f *pos;        // final positions
	const Vec4f *birthPos;   // positions at the time the points were added (not set for the seed points)
};

class PatchEngine
{
	public:
		// Throws std::runtime_error if the GPU can't be used or doesn't have enough memory
		// packed: whether bricks have 1 bit per voxel or 1 byte
		PatchEngine(int numSlots, int ticksPerRound, bool packed);
		~PatchEngine();
		PatchEngine(const PatchEngine &) = delete;
		PatchEngine &operator=(const PatchEngine &) = delete;

		// ---- Things to include in the next round ----

		// Start a patch in a free slot, from 5 points: the centre, (0,1), (0,-1), (1,0), (-1,0)
		void StartSlot(int slot, int tag, const float pos[5][3]);
		// Send a brick of voxels, in the format given to the constructor; nullptr if it is completely empty.
		// Returns false if no more fit in this round.
		bool SendBrick(int page, const unsigned char *voxels);
		bool HasBrick(int page) const;

		// ---- Rounds ----

		// Submit a round. Doesn't wait for the device.
		void Submit(void);
		int  RoundsInFlight(void) const;
		// Wait for the oldest round in flight. Fills in:
		//   freed    : slots whose patch has finished growing, so that they can be started again.
		//              Its sheet follows with the result of the next round that is submitted
		//   finished : sheets of patches that have finished
		//   wanted   : bricks that slots are waiting for (may contain ones that have been sent since)
		//   nearby   : bricks that are likely to be needed soon (may contain bricks already sent)
		void Collect(std::vector<int> &freed, std::vector<FinishedSheet> &finished, std::vector<int> &wanted, std::vector<int> &nearby);

		struct Stats
		{
			unsigned long long rounds = 0, slotTicks = 0, busySlotTicks = 0;
			unsigned long long slotRounds = 0, voxelWaits = 0;   // slots in use at the end of each round, and those waiting for voxels
			unsigned long long bricksSent = 0, bricksEvicted = 0, bricksEvictedInUse = 0, vfComputed = 0, tableFlushes = 0;
			size_t deviceBytes = 0;
			int poolBricks = 0;
			double waitSeconds = 0;       // host waiting for the device
			double submitSeconds = 0;     // host giving work to the device
		};
		const Stats &GetStats(void) const;

	private:
		struct Impl;
		std::unique_ptr<Impl> impl;
};
