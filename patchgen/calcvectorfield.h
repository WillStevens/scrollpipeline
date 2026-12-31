#pragma once

// Tables used to calculate the vector field that pulls patches towards the surface.
// The calculation itself is in vf_core.h.

#define VF_RAD 2
#define SORTED_DIST_SIZE ((VF_RAD*2+1)*(VF_RAD*2+1)*(VF_RAD*2+1)-1)

// Gaussian used to smooth the vector field
extern const float smoothingKernel[5][5][5];

// All voxels within VF_RAD of a voxel in each direction, nearest first.
// Each has: distance, offset x,y,z, direction x,y,z
void MakeSortedDistances(float sortedDistances[SORTED_DIST_SIZE][7]);
