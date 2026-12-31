#pragma once

#include "vec3.h"

// A point of a patch's mesh: its coordinates within the patch, and its position in the volume
struct patchPoint {
	float x, y;
	Vec3 v;

	constexpr patchPoint() : x(0), y(0) {}
	constexpr patchPoint(float x_, float y_, float vx_, float vy_, float vz_) : x(x_), y(y_), v(vx_,vy_,vz_) {}
};

// The same, as stored in patch_N.bin
#pragma pack(push, 1)
typedef struct {
	float x, y, px, py, pz;
} gridPointStruct;
#pragma pack(pop)
