#pragma once

// The device side of PatchEngine. Everything here is written per thread, so that the same code runs
// on the GPU and, one thread at a time, in the CPU build. Each struct is one kernel: operator() is
// called for every thread of every block. Kernels rely on nothing but atomics to work together,
// except ResolveMisses, which has phases with a barrier in between.
//
// One tick:
//   Relax            forces + move, for every slot that isn't waiting for anything
//   Control          per slot: converged? -> grow, otherwise next iteration
//   every GROW_EVERY ticks: Propose, RejectClose, Accept, ControlGrow     (one growth step)
//   ResolveMisses    vector field of points that moved to a voxel that isn't in the cache

#include <cmath>
#include <cstring>

#include "patch_engine.h"
#include "vf_core.h"
#include "vf_table.h"

#ifdef __CUDACC__
#define KFN __device__ __forceinline__
#else
#define KFN inline
#endif

namespace pe
{

constexpr int S = SHEET_SIZE;
constexpr int MARGIN = 8;              // Don't try to fill near the edges of the volume
constexpr int TILE_X = 8, TILE_Y = 32; // one block of threads handles a tile of cells
constexpr int TILE_THREADS = TILE_X*TILE_Y;
constexpr int VF_THREADS = 128;
constexpr int GROW_EVERY = 4;          // MIN_RELAX_ITERATIONS+1 = 16 is a multiple of this
constexpr int MAX_REQUESTS = 8192;     // brick requests per round

constexpr int PAGE_ABSENT = -1, PAGE_REQUESTED = -2;   // otherwise the index in the pool; 0 = the empty brick

struct Tile { short slot, x, y; };
struct Miss { int x, y, z, slot, cell; };
struct SeedStart { int slot; float pos[5][3]; };

struct Globals
{
	unsigned int head, end, tail;   // vector field queue: [head,end) are being resolved, [end,tail) are waiting
	unsigned int maxQueue;          // longest queue seen this round
	unsigned int inserted;          // entries put in the vector field cache since it was last emptied
	unsigned int resolved;          // total number of vector fields computed
	unsigned int numRequests;
	unsigned int pad;
};

// Pointers to device memory. Copied into every kernel.
struct Dev
{
	int numSlots;
	SlotState *slots;
	Globals *g;
	int *requests;
	unsigned char *touched;         // per pool brick: used this round

	// Sheets, numSlots*SHEET_CELLS each
	short *birth;
	int *cand;                      // attempt number, if this cell is a candidate for a new point
	int *candList;
	Vec4f *pos[2];
	Vec4f *vel, *vf, *candPos;

	int *page;                      // brick table, NUM_PAGES
	unsigned char *pool;            // bricks
	int brickBytes;                 // PACKED_BRICK_BYTES or BRICK_VOXELS

	Miss *queue;
	unsigned int queueMask;
	VfTable table;
	const float *sorted, *kern;
	float expected[9];
};

// ---- Atomics ----

#ifdef __CUDA_ARCH__
KFN int          AtomicAdd(int *p, int v)                          { return atomicAdd(p, v); }
KFN unsigned int AtomicAdd(unsigned int *p, unsigned int v)        { return atomicAdd(p, v); }
KFN void         AtomicMin(int *p, int v)                          { atomicMin(p, v); }
KFN void         AtomicMax(int *p, int v)                          { atomicMax(p, v); }
KFN int          AtomicCas(int *p, int expected, int v)            { return atomicCAS(p, expected, v); }
KFN unsigned int FloatBits(float f)                                { return __float_as_uint(f); }
KFN float        BitsFloat(unsigned int u)                         { return __uint_as_float(u); }
// Every thread of the block must call this, with the same p
KFN void AtomicMaxOfBlock(unsigned int *p, float v)
{
	for (int o = 16; o > 0; o >>= 1)
		v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
	if ((threadIdx.x & 31) == 0 && v > 0.0f)
		atomicMax(p, __float_as_uint(v));
}
#else
inline int          AtomicAdd(int *p, int v)                       { int o = *p; *p += v; return o; }
inline unsigned int AtomicAdd(unsigned int *p, unsigned int v)     { unsigned int o = *p; *p += v; return o; }
inline void         AtomicMin(int *p, int v)                       { if (v < *p) *p = v; }
inline void         AtomicMax(int *p, int v)                       { if (v > *p) *p = v; }
inline int          AtomicCas(int *p, int expected, int v)         { int o = *p; if (o == expected) *p = v; return o; }
inline unsigned int FloatBits(float f)                             { unsigned int u; memcpy(&u, &f, 4); return u; }
inline float        BitsFloat(unsigned int u)                      { float f; memcpy(&f, &u, 4); return f; }
inline void AtomicMaxOfBlock(unsigned int *p, float v)             { if (v > 0.0f && FloatBits(v) > *p) *p = FloatBits(v); }
#endif

// ---- Helpers ----

// Index of a page's brick in the pool, or a negative value if it isn't here (in which case it is
// asked for). Pages outside the volume are empty.
KFN int FindBrick(const Dev &d, int bx, int by, int bz)
{
	if (bx < 0 || by < 0 || bz < 0 || bx >= BRICKS_X || by >= BRICKS_Y || bz >= BRICKS_Z) return 0;

	int *entry = d.page + ((size_t)bz * BRICKS_Y + by) * BRICKS_X + bx;
	const int e = *entry;
	if (e >= 0) return e;

	if (e == PAGE_ABSENT && AtomicCas(entry, PAGE_ABSENT, PAGE_REQUESTED) == PAGE_ABSENT)
	{
		const unsigned int n = AtomicAdd(&d.g->numRequests, 1u);
		if (n < (unsigned int)MAX_REQUESTS)
			d.requests[n] = (int)(entry - d.page);
		else
			*entry = PAGE_ABSENT;   // list full: ask again next time
	}
	return PAGE_ABSENT;
}

// Value of voxel o of a brick
KFN unsigned char GetVoxel(const Dev &d, int brick, int o)
{
	const unsigned char *data = d.pool + (size_t)brick * d.brickBytes;
	if (d.brickBytes == BRICK_VOXELS) return data[o];
	return ((data[o >> 3] >> (o & 7)) & 1) ? 255 : 0;
}

KFN bool InVolume(int x, int y, int z)
{
	return x - VOL_OFFSET_X >= 0 && x - VOL_OFFSET_X < VOL_SIZE_X &&
	       y - VOL_OFFSET_Y >= 0 && y - VOL_OFFSET_Y < VOL_SIZE_Y &&
	       z - VOL_OFFSET_Z >= 0 && z - VOL_OFFSET_Z < VOL_SIZE_Z;
}

// Set the vector field of a point that has just arrived in voxel (x,y,z), or queue it
KFN void SetVectorField(const Dev &d, int slot, int cell, int x, int y, int z)
{
	Vec4f v;
	v.x = v.y = v.z = v.w = 0.0f;       // zero outside the volume
	if (!InVolume(x, y, z) || VfLookup(d.table, VfKey(x, y, z), v))
	{
		d.vf[(size_t)slot * SHEET_CELLS + cell] = v;
		return;
	}
	Miss m;
	m.x = x; m.y = y; m.z = z; m.slot = slot; m.cell = cell;
	d.queue[AtomicAdd(&d.g->tail, 1u) & d.queueMask] = m;
	AtomicAdd(&d.slots[slot].newMiss, 1);
}

KFN bool Active(const short *birth, int x, int y)
{
	return x >= 0 && x < S && y >= 0 && y < S && birth[x * S + y] != 0;
}

// The 8 neighbours, in the order the original code adds up their forces
KFN int NeighbourX(int k) { return k < 3 ? -1 : (k < 5 ? 0 : 1); }
KFN int NeighbourY(int k) { return k < 3 ? k - 1 : (k == 3 ? -1 : (k == 4 ? 1 : k - 6)); }

// ---- Kernels ----

// Forces and movement. Reads one position buffer and writes the other. Threads: tiles
struct Relax
{
	Dev d;
	const Tile *tiles;

	KFN void operator()(int b, int t) const
	{
		const Tile tl = tiles[b];
		SlotState &s = d.slots[tl.slot];
		const int x = tl.x + t / TILE_Y, y = tl.y + t % TILE_Y;
		float mag = 0.0f;

		if (x < S && y < S && s.state == SLOT_RELAX && s.pending == 0)
		{
			const size_t base = (size_t)tl.slot * SHEET_CELLS;
			const int cell = x * S + y;
			const short *birth = d.birth + base;

			if (birth[cell] != 0)
			{
				// Active cells are never on the edge of the sheet (see Propose), so no range checks
				const Vec4f *pos = d.pos[s.parity] + base;
				const Vec4f p = pos[cell];
				const Vec4f f = d.vf[base + cell];
				float ax = f.x, ay = f.y, az = f.z;

				for (int k = 0; k < 8; k++)
				{
					const int dx = NeighbourX(k), dy = NeighbourY(k);
					const int n = cell + dx * S + dy;
					if (birth[n] != 0)
					{
						const Vec4f q = pos[n];
						float ex = p.x - q.x, ey = p.y - q.y, ez = p.z - q.z;
						const float len = sqrtf(ex * ex + ey * ey + ez * ez);
						ex /= len; ey /= len; ez /= len;
						const float force = d.expected[(dx + 1) * 3 + dy + 1] - len;
						ax += ex * force; ay += ey * force; az += ez * force;
					}
				}
				const float spring = (float)SPRING_FORCE_CONSTANT, friction = (float)FRICTION_CONSTANT;
				ax *= spring; ay *= spring; az *= spring;
				mag = ax * ax + ay * ay + az * az;

				Vec4f v = d.vel[base + cell];
				v.x = v.x * friction + ax;
				v.y = v.y * friction + ay;
				v.z = v.z * friction + az;
				d.vel[base + cell] = v;

				Vec4f n;
				n.x = p.x + v.x; n.y = p.y + v.y; n.z = p.z + v.z; n.w = 0.0f;
				d.pos[s.parity ^ 1][base + cell] = n;

				const int nx = (int)n.x, ny = (int)n.y, nz = (int)n.z;
				if ((int)p.x != nx || (int)p.y != ny || (int)p.z != nz)
					SetVectorField(d, tl.slot, cell, nx, ny, nz);
			}
		}
		AtomicMaxOfBlock(&s.maxBits, mag);
	}
};

KFN void NextQueueBatch(const Dev &d, unsigned int maxBatch)
{
	Globals &g = *d.g;
	g.head = g.end;
	const unsigned int waiting = g.tail - g.head;
	if (waiting > g.maxQueue) g.maxQueue = waiting;
	g.end = g.head + (waiting < maxBatch ? waiting : maxBatch);
}

// One thread per slot, plus one (index numSlots) for the queue.
struct Control
{
	Dev d;
	bool nextBatch;         // false if a growth step follows in the same tick, which adds to the queue
	unsigned int maxBatch;  // must be the number of blocks of the next ResolveMisses

	KFN void operator()(int b, int t) const
	{
		const int i = b * TILE_THREADS + t;
		if (i == d.numSlots && nextBatch) NextQueueBatch(d, maxBatch);
		if (i >= d.numSlots) return;

		SlotState &s = d.slots[i];
		if (s.state != SLOT_RELAX || s.pending != 0) return;

		// The slot has done an iteration in this tick
		const float force = sqrtf(BitsFloat(s.maxBits));
		s.maxBits = 0;
		s.parity ^= 1;
		s.pending = s.newMiss;
		s.newMiss = 0;
		s.ticks++;

		if (((double)force > RELAX_FORCE_THRESHHOLD && s.j < MAX_RELAX_ITERATIONS) || s.j < MIN_RELAX_ITERATIONS)
			s.j++;
		else
		{
			s.state = SLOT_GROW;
			s.attempt++;
			s.nCand = s.nNew = s.stress = s.fault = 0;
		}
	}
};

// Growth, part 1: look for high stress, and propose new points. Threads: tiles
struct Propose
{
	Dev d;
	const Tile *tiles;

	KFN bool HighStress(const short *birth, const Vec4f *pos, int cell) const
	{
		const Vec4f p = pos[cell];
		float total = 0.0f;
		int num = 0;
		for (int k = 0; k < 8; k++)
		{
			const int dx = NeighbourX(k), dy = NeighbourY(k);
			const int n = cell + dx * S + dy;
			if (birth[n] != 0)
			{
				const Vec4f q = pos[n];
				const float ex = p.x - q.x, ey = p.y - q.y, ez = p.z - q.z;
				const float force = d.expected[(dx + 1) * 3 + dy + 1] - sqrtf(ex * ex + ey * ey + ez * ez);
				total += force * force;
				num++;
			}
		}
		return (double)(total / (float)num) > HIGH_STRESS_THRESHHOLD;   // no neighbours: NaN, so false
	}

	// Position for a new point at x,y, extrapolated from its neighbours (PatchGenerator::TryToFill)
	KFN bool TryToFill(const short *birth, const Vec4f *pos, int x, int y, Vec4f &r) const
	{
		for (int i = 0; i < 4; i++)
		{
			// Same order as dirVectorLookup: (1,0) (0,1) (-1,0) (0,-1)
			const int xd = i == 0 ? 1 : (i == 2 ? -1 : 0);
			const int yd = i == 1 ? 1 : (i == 3 ? -1 : 0);

			const int xo1 = x + xd, yo1 = y + yd;              // adjacent point
			if (!Active(birth, xo1, yo1)) continue;
			const int xo2 = x + 2 * xd, yo2 = y + 2 * yd;      // point beyond that
			const int xc1 = x + xd - yd, yc1 = y + xd + yd;    // points either side of the adjacent point
			const int xd1 = x + xd + yd, yd1 = y + yd - xd;
			const int xa1 = x - yd, ya1 = y + xd;              // at right angles to the adjacent point
			if (!Active(birth, xc1, yc1)) continue;

			const Vec4f a = pos[xo1 * S + yo1];
			if (Active(birth, xo2, yo2) && Active(birth, xd1, yd1))
			{
				const Vec4f b = pos[xo2 * S + yo2];
				r.x = 2.0f * a.x - b.x; r.y = 2.0f * a.y - b.y; r.z = 2.0f * a.z - b.z;
				return true;
			}
			if (Active(birth, xa1, ya1))
			{
				// Extend from the corner through the midpoint
				const Vec4f b = pos[xa1 * S + ya1];
				const Vec4f c = pos[xc1 * S + yc1];
				r.x = 2.0f * ((a.x + b.x) / 2.0f) - c.x;
				r.y = 2.0f * ((a.y + b.y) / 2.0f) - c.y;
				r.z = 2.0f * ((a.z + b.z) / 2.0f) - c.z;
				return true;
			}
		}
		return false;
	}

	KFN void operator()(int b, int t) const
	{
		const Tile tl = tiles[b];
		SlotState &s = d.slots[tl.slot];
		const int x = tl.x + t / TILE_Y, y = tl.y + t % TILE_Y;
		// Cells on the edge of the sheet are never used, so that active cells always have 8 neighbours
		if (x < 1 || y < 1 || x >= S - 1 || y >= S - 1 || s.state != SLOT_GROW) return;

		const size_t base = (size_t)tl.slot * SHEET_CELLS;
		const int cell = x * S + y;
		const short *birth = d.birth + base;
		const Vec4f *pos = d.pos[s.parity] + base;

		if (birth[cell] != 0)
		{
			if (HighStress(birth, pos, cell)) s.stress = 1;
			return;
		}

		Vec4f r;
		if (!TryToFill(birth, pos, x, y, r)) return;
		r.w = 0.0f;

		const int px = (int)r.x, py = (int)r.y, pz = (int)r.z;
		if (!(px - VOL_OFFSET_X >= MARGIN && px - VOL_OFFSET_X < VOL_SIZE_X - MARGIN &&
		      py - VOL_OFFSET_Y >= MARGIN && py - VOL_OFFSET_Y < VOL_SIZE_Y - MARGIN &&
		      pz - VOL_OFFSET_Z >= MARGIN && pz - VOL_OFFSET_Z < VOL_SIZE_Z - MARGIN)) return;

		// Must be a surface voxel
		const int brick = FindBrick(d, px / BRICK_SIZE, py / BRICK_SIZE, pz / BRICK_SIZE);
		if (brick < 0)
		{
			s.fault = 1;   // the whole growth step is tried again once the voxels are here
			return;
		}
		const int o = ((pz % BRICK_SIZE) * BRICK_SIZE + py % BRICK_SIZE) * BRICK_SIZE + px % BRICK_SIZE;
		if (GetVoxel(d, brick, o) != 255) return;

		d.candPos[base + cell] = r;
		d.cand[base + cell] = s.attempt;
		d.candList[base + AtomicAdd(&s.nCand, 1)] = cell;
	}
};

// Growth, part 2: reject candidates that are too close to an existing point. Threads: tiles
struct RejectClose
{
	Dev d;
	const Tile *tiles;

	KFN void operator()(int b, int t) const
	{
		const Tile tl = tiles[b];
		const SlotState &s = d.slots[tl.slot];
		const int x = tl.x + t / TILE_Y, y = tl.y + t % TILE_Y;
		if (x >= S || y >= S || s.state != SLOT_GROW || s.stress || s.fault) return;

		const size_t base = (size_t)tl.slot * SHEET_CELLS;
		const int cell = x * S + y;
		if (d.birth[base + cell] == 0) return;

		const Vec4f p = d.pos[s.parity][base + cell];
		const int n = s.nCand;
		for (int k = 0; k < n; k++)
		{
			const int c = d.candList[base + k];
			const Vec4f q = d.candPos[base + c];
			const float ex = q.x - p.x, ey = q.y - p.y, ez = q.z - p.z;
			if (sqrtf(ex * ex + ey * ey + ez * ez) <= 2.0f)
				d.cand[base + c] = 0;
		}
	}
};

// Growth, part 3: turn the remaining candidates into points. Threads: tiles
struct Accept
{
	Dev d;
	const Tile *tiles;

	KFN void operator()(int b, int t) const
	{
		const Tile tl = tiles[b];
		SlotState &s = d.slots[tl.slot];
		const int x = tl.x + t / TILE_Y, y = tl.y + t % TILE_Y;
		if (x >= S || y >= S || s.state != SLOT_GROW || s.stress || s.fault) return;

		const int cell = x * S + y;
		const size_t i = (size_t)tl.slot * SHEET_CELLS + cell;
		if (d.birth[i] != 0 || d.cand[i] != s.attempt) return;

		const Vec4f p = d.candPos[i];
		Vec4f zero;
		zero.x = zero.y = zero.z = zero.w = 0.0f;
		d.birth[i] = (short)(s.growth + 2);
		d.pos[s.parity][i] = p;
		d.vel[i] = zero;
		SetVectorField(d, tl.slot, cell, (int)p.x, (int)p.y, (int)p.z);
		AtomicAdd(&s.nNew, 1);
		AtomicMin(&s.x0, x); AtomicMax(&s.x1, x);
		AtomicMin(&s.y0, y); AtomicMax(&s.y1, y);
	}
};

// Growth, part 4: decide what each growing slot does next. Threads as Control.
struct ControlGrow
{
	Dev d;
	unsigned int maxBatch;

	KFN void operator()(int b, int t) const
	{
		const int i = b * TILE_THREADS + t;
		if (i == d.numSlots) NextQueueBatch(d, maxBatch);
		if (i >= d.numSlots) return;

		SlotState &s = d.slots[i];
		if (s.state != SLOT_GROW) return;

		if (s.stress)
			s.state = SLOT_DONE;
		else if (s.fault)
		{
			// Voxels were missing: nothing has been added. Try again.
			s.attempt++;
			s.nCand = s.fault = 0;
		}
		else
		{
			s.pending += s.newMiss;
			s.newMiss = 0;
			s.totAdded += s.nNew;
			s.points += s.nNew;
			s.lastBirth = s.growth + 2;
			if (s.totAdded < 10 && s.growth == 10)
				s.state = SLOT_DONE;             // too few points added
			else
			{
				s.growth++;
				s.j = 0;
				s.state = s.growth == MAX_GROWTH_STEPS ? SLOT_DONE : SLOT_RELAX;
			}
		}
	}
};

// Work out the smoothed vector field for queue entries [head,end), one block of threads per entry.
struct ResolveMisses
{
	Dev d;

	struct Shared
	{
		int brick[8];
		unsigned char blk[VFC_BLK3];
		float vfs[VFC_NWIN * 3];
	};

	KFN bool Get(int b, Miss &m) const
	{
		const Globals &g = *d.g;
		if ((unsigned int)b >= g.end - g.head) return false;
		m = d.queue[(g.head + (unsigned int)b) & d.queueMask];
		return true;
	}

	// Find the (up to) 8 bricks that the 9x9x9 block of voxels around the point is in
	KFN void Phase0(Shared &sh, int b, int t) const
	{
		Miss m;
		if (t >= 8 || !Get(b, m)) return;
		const int x = m.x - 4 + VOL_OFFSET_X, y = m.y - 4 + VOL_OFFSET_Y, z = m.z - 4 + VOL_OFFSET_Z;
		const int bx = (t & 1) ? (x + 8) >> 5 : x >> 5;
		const int by = (t & 2) ? (y + 8) >> 5 : y >> 5;
		const int bz = (t & 4) ? (z + 8) >> 5 : z >> 5;
		const int brick = FindBrick(d, bx, by, bz);
		if (brick > 0) d.touched[brick] = 1;
		sh.brick[t] = brick;
	}

	KFN bool Ready(const Shared &sh) const
	{
		int worst = 0;
		for (int i = 0; i < 8; i++) worst = sh.brick[i] < worst ? sh.brick[i] : worst;
		return worst >= 0;
	}

	KFN void Phase1(Shared &sh, int b, int t) const
	{
		Miss m;
		if (!Get(b, m) || !Ready(sh)) return;
		const int x0 = m.x - 4 + VOL_OFFSET_X, y0 = m.y - 4 + VOL_OFFSET_Y, z0 = m.z - 4 + VOL_OFFSET_Z;
		for (int i = t; i < VFC_BLK3; i += VF_THREADS)
		{
			const int x = x0 + i % 9, y = y0 + (i / 9) % 9, z = z0 + i / 81;
			const int which = ((x >> 5) != (x0 >> 5) ? 1 : 0) | ((y >> 5) != (y0 >> 5) ? 2 : 0) | ((z >> 5) != (z0 >> 5) ? 4 : 0);
			const int o = ((z & 31) * BRICK_SIZE + (y & 31)) * BRICK_SIZE + (x & 31);
			sh.blk[i] = GetVoxel(d, sh.brick[which], o);
		}
	}

	KFN void Phase2(Shared &sh, int b, int t) const
	{
		Miss m;
		if (t >= VFC_NWIN || !Get(b, m) || !Ready(sh)) return;
		VfVoxel(sh.blk, t % 5 + 2, (t / 5) % 5 + 2, t / 25 + 2, d.sorted, sh.vfs + t * 3);
	}

	KFN void Phase3(Shared &sh, int b, int t) const
	{
		Miss m;
		if (t != 0 || !Get(b, m)) return;
		if (!Ready(sh))
		{
			// Back to the end of the queue. The slot goes on waiting.
			d.queue[AtomicAdd(&d.g->tail, 1u) & d.queueMask] = m;
			return;
		}
		float r[3];
		VfSmooth(sh.vfs, d.kern, r);
		const float scale = (float)VECTORFIELD_CONSTANT;
		Vec4f v;
		v.x = r[0] * scale; v.y = r[1] * scale; v.z = r[2] * scale; v.w = 0.0f;
		d.vf[(size_t)m.slot * SHEET_CELLS + m.cell] = v;
		VfInsert(d.table, VfKey(m.x, m.y, m.z), v);
		AtomicAdd(&d.g->inserted, 1u);
		AtomicAdd(&d.g->resolved, 1u);
		AtomicAdd(&d.slots[m.slot].pending, -1);
	}
};
static_assert(BRICK_SIZE == 32, "ResolveMisses uses shifts by 5");

// ---- Kernels that run between rounds ----

// Empty the sheets of slots that are about to start. One block per 256 cells.
struct ClearSheets
{
	Dev d;
	const SeedStart *starts;

	static constexpr int BLOCKS_PER_SHEET = (SHEET_CELLS + TILE_THREADS - 1) / TILE_THREADS;
	KFN void operator()(int b, int t) const
	{
		const int cell = (b % BLOCKS_PER_SHEET) * TILE_THREADS + t;
		if (cell >= SHEET_CELLS) return;
		const size_t i = (size_t)starts[b / BLOCKS_PER_SHEET].slot * SHEET_CELLS + cell;
		d.birth[i] = 0;
		d.cand[i] = 0;
	}
};

// One thread per slot that starts
struct StartSlots
{
	Dev d;
	const SeedStart *starts;
	int n;

	KFN void operator()(int b, int t) const
	{
		const int k = b * TILE_THREADS + t;
		if (k >= n) return;
		const SeedStart &st = starts[k];
		SlotState &s = d.slots[st.slot];
		const int M = S / 2;

		s.parity = 0;
		s.newMiss = 0;
		for (int i = 0; i < 5; i++)
		{
			const int x = M + (i == 3 ? 1 : (i == 4 ? -1 : 0));
			const int y = M + (i == 1 ? 1 : (i == 2 ? -1 : 0));
			const int cell = x * S + y;
			const size_t c = (size_t)st.slot * SHEET_CELLS + cell;
			Vec4f p, zero;
			p.x = st.pos[i][0]; p.y = st.pos[i][1]; p.z = st.pos[i][2]; p.w = 0.0f;
			zero.x = zero.y = zero.z = zero.w = 0.0f;
			d.birth[c] = 1;
			d.pos[0][c] = p;
			d.vel[c] = zero;
			SetVectorField(d, st.slot, cell, (int)p.x, (int)p.y, (int)p.z);
		}
		s.pending = s.newMiss;
		s.newMiss = 0;
		s.j = s.growth = s.totAdded = s.nCand = s.nNew = s.stress = s.fault = s.attempt = s.lastBirth = 0;
		s.maxBits = 0;
		s.ticks = 0;
		s.points = 5;
		s.x0 = s.y0 = M - 1;
		s.x1 = s.y1 = M + 1;
		s.state = SLOT_RELAX;
	}
};

struct PageUpdate { int page, value; };

struct UpdatePages
{
	Dev d;
	const PageUpdate *updates;
	int n;

	KFN void operator()(int b, int t) const
	{
		const int i = b * TILE_THREADS + t;
		if (i < n) d.page[updates[i].page] = updates[i].value;
	}
};

// Copy bricks from the upload buffer to their places in the pool. 16 bytes per thread, so that a block
// handles 4096 bytes: 1 block per packed brick, otherwise 8.
struct PlaceBricks
{
	Dev d;
	const Vec4f *upload;
	const int *dest;
	KFN void operator()(int b, int t) const
	{
		const int blocks = d.brickBytes / (TILE_THREADS * 16);
		const int brick = b / blocks, o = (b % blocks) * TILE_THREADS + t;
		reinterpret_cast<Vec4f *>(d.pool + (size_t)dest[brick] * d.brickBytes)[o] =
			upload[(size_t)brick * (d.brickBytes / 16) + o];
	}
};
static_assert(TILE_THREADS * 16 == PACKED_BRICK_BYTES, "PlaceBricks layout");

} // namespace pe
