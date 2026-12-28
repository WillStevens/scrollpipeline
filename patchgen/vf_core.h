#pragma once

// Core of VectorFieldCalculator::GetSmoothedVectorFieldInt8, written so that the same code
// runs on the GPU (patch_generator_cuda.cu) and on the host (tests / reference).
//
// Input is the 9x9x9 block of surface-volume voxels centred on the query point, stored
// as blk[(z*9 + y)*9 + x] with the query point at block coordinate (4,4,4). The smoothing
// window (+-2) and the vector-field radius (VF_RAD = 2) together need exactly this block.
//
// Valid only for query points whose whole block is inside the volume (no reflection at the
// volume edge); the caller falls back to the original CPU code otherwise.
//
// All float operations are done in the same order as the original so that the results are
// bit-identical (build with -fmad=false for nvcc, -ffp-contract=off for gcc).

#ifdef __CUDACC__
#define VF_HD __host__ __device__
#else
#define VF_HD
#endif

#define VFC_BLK    9
#define VFC_BLK3   729
#define VFC_NSORT  124     // SORTED_DIST_SIZE: (2*VF_RAD+1)^3 - 1
#define VFC_WIN    5       // 2*SMOOTH_WINDOW+1
#define VFC_NWIN   125

// Equivalent of VectorFieldCalculator::GetVectorField for the voxel at block coords (cx,cy,cz).
// sorted = VectorFieldCalculator::sortedDistances flattened ([124][7]).
VF_HD inline void VfVoxel(const unsigned char *blk, int cx, int cy, int cz, const float *sorted, float out[3])
{
	const unsigned char found = blk[(cz * VFC_BLK + cy) * VFC_BLK + cx];

	float rx = 0.0f, ry = 0.0f, rz = 0.0f;   // result; stays 0 if no differing neighbour is found
	float vx = 0.0f, vy = 0.0f, vz = 0.0f;   // accumulator for the current shell
	int minCount = 0;
	float lastDist = 0.0f;
	int i = 0;

	for (; i < VFC_NSORT; i++)
	{
		const float *s = sorted + i * 7;
		const int ox = (int)s[1], oy = (int)s[2], oz = (int)s[3];

		if (blk[((cz + oz) * VFC_BLK + (cy + oy)) * VFC_BLK + (cx + ox)] != found)
		{
			if (s[0] != lastDist)
			{
				if (minCount > 0)
				{
					const float sign = (found == 0) ? 1.0f : -1.0f;
					rx = (vx / minCount) * sign;
					ry = (vy / minCount) * sign;
					rz = (vz / minCount) * sign;
					break;
				}
				vx = vy = vz = 0.0f;
				lastDist = s[0];
			}
			vx += s[4];
			vy += s[5];
			vz += s[6];
			minCount += 1;
		}
	}

	if (i == VFC_NSORT && minCount > 0)
	{
		const float sign = (found == 0) ? 1.0f : -1.0f;
		rx = (vx / minCount) * sign;
		ry = (vy / minCount) * sign;
		rz = (vz / minCount) * sign;
	}

	out[0] = rx; out[1] = ry; out[2] = rz;
}

// Weighted sum of the 125 per-voxel vectors (vfs[idx*3+c], idx = (dz*5+dy)*5+dx), in the same
// order as the original zo/yo/xo loops, then the x127 Int8 scaling.
// kern = the 5x5x5 smoothing kernel flattened in [dz][dy][dx] order.
VF_HD inline void VfSmooth(const float *vfs, const float *kern, float out[3])
{
	float vx = 0.0f, vy = 0.0f, vz = 0.0f;
	for (int idx = 0; idx < VFC_NWIN; idx++)
	{
		const float k = kern[idx];
		vx += k * vfs[idx * 3 + 0];
		vy += k * vfs[idx * 3 + 1];
		vz += k * vfs[idx * 3 + 2];
	}
	out[0] = vx * 127.0f; out[1] = vy * 127.0f; out[2] = vz * 127.0f;
}

// Whole computation on one thread (host reference; the GPU kernel spreads the voxels over threads).
VF_HD inline void VfSmoothedBlock(const unsigned char *blk, const float *sorted, const float *kern, float out[3])
{
	float vfs[VFC_NWIN * 3];
	for (int dz = 0; dz < VFC_WIN; dz++)
	for (int dy = 0; dy < VFC_WIN; dy++)
	for (int dx = 0; dx < VFC_WIN; dx++)
		VfVoxel(blk, dx + 2, dy + 2, dz + 2, sorted, vfs + ((dz * VFC_WIN + dy) * VFC_WIN + dx) * 3);
	VfSmooth(vfs, kern, out);
}
