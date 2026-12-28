#pragma once

// Device-resident cache of smoothed vector-field values, keyed by integer voxel position.
//
// Open addressing with bounded linear probing (VF_PROBES slots). The same code runs on the GPU
// (lookups in the relaxation kernel, inserts in the apply kernel) and on the host (unit test).
//
//  * Lookups and inserts never run in the same kernel, so a lookup can never see a slot whose
//    key has been claimed but whose value has not been written yet.
//  * Entries are never deleted or evicted, only dropped: if all VF_PROBES slots for a key are
//    taken by other keys, the insert is silently skipped and that voxel simply misses next time
//    (the host resolves it again). The table is flushed as a whole by PatchEngine when it fills up.
//    Never evicting means a slot's key/value pair can never be torn by two writers.
//  * The key of a voxel is a pure function of its position and the vector field is a pure
//    function of the key, so identical keys inserted twice always carry identical values.

#include "patch_engine.h"           // Vec4f
#include "vf_core.h"                // VF_HD

#define VF_EMPTY_KEY 0xFFFFFFFFFFFFFFFFull
#define VF_PROBES    16

// Same value as the host's (px<<32)+(py<<16)+pz for non-negative voxel coordinates below 65536.
VF_HD inline unsigned long long VfKey(int px, int py, int pz)
{
	return ((unsigned long long)(unsigned int)px << 32) +
	       ((unsigned long long)(unsigned int)py << 16) +
	       (unsigned long long)(unsigned int)pz;
}

struct VfTable
{
	unsigned long long *keys;   // VF_EMPTY_KEY = free slot
	Vec4f *vals;                // x,y,z = vector field (already multiplied by VECTORFIELD_CONSTANT)
	unsigned int mask;          // size - 1 (size is a power of two)
	unsigned int shift;         // 64 - log2(size)
};

VF_HD inline unsigned int VfHash(unsigned long long key, unsigned int shift)
{
	return (unsigned int)((key * 0x9E3779B97F4A7C15ull) >> shift);   // Fibonacci hashing
}

#ifdef __CUDA_ARCH__
#define VF_CAS64(addr, cmp, val) atomicCAS((addr), (cmp), (val))
#else
// Host stand-in (single threaded, used by the unit test)
inline unsigned long long VfCasHost(unsigned long long *addr, unsigned long long cmp, unsigned long long val)
{
	const unsigned long long old = *addr;
	if (old == cmp) *addr = val;
	return old;
}
#define VF_CAS64(addr, cmp, val) VfCasHost((addr), (cmp), (val))
#endif

// Returns true and fills out if the key is present.
VF_HD inline bool VfLookup(const VfTable &t, unsigned long long key, Vec4f &out)
{
	if (key == VF_EMPTY_KEY) return false;

	const unsigned int h = VfHash(key, t.shift);
	for (int p = 0; p < VF_PROBES; p++)
	{
		const unsigned int idx = (h + (unsigned int)p) & t.mask;
		const unsigned long long k = t.keys[idx];
		if (k == key)
		{
			out = t.vals[idx];
			return true;
		}
		if (k == VF_EMPTY_KEY) return false;   // chains are never broken, so the key is absent
	}
	return false;
}

// Returns true if the entry was stored (or was already there); false if it had to be dropped.
VF_HD inline bool VfInsert(const VfTable &t, unsigned long long key, const Vec4f &v)
{
	if (key == VF_EMPTY_KEY) return false;

	const unsigned int h = VfHash(key, t.shift);
	for (int p = 0; p < VF_PROBES; p++)
	{
		const unsigned int idx = (h + (unsigned int)p) & t.mask;
		const unsigned long long old = VF_CAS64(&t.keys[idx], VF_EMPTY_KEY, key);
		if (old == VF_EMPTY_KEY || old == key)
		{
			t.vals[idx] = v;
			return true;
		}
	}
	return false;
}
