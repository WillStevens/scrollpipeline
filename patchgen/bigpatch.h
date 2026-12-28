#pragma once
/*
This implements a way of representing surfaces that makes it efficient to check for overlap and
do alignment of patch and surface.

A surface is represented as a collection of patches, without bothering about removing patch intersections (because rendering will deal with that).

Each patch is a list of:
qx,qy,vx,vy,vz

where qx,qy are the floating point quadmesh coords within the patch and
vx,vy,vz are floating point scroll voxel coords.

A surface is a collection of patches represented as a list of:
qx,qy,vx,vy,vz,pid

For convenvience, points are added and compressed one patch at a time, but when using the data this cannot be assumed - points and patches
could be in any order within a chunk. For example, the boundary tracking routines will sometimes rewrite an entire chunk as a single
compressed block containing all patches within that chunk.

Where pid is the id of the patch that the point belongs to and qx,qy are the patch-local quadmesh coordinates

The list is stored in a compressed chunked format, chunked on the vx,vy,vz coords,
compressed using blosc2.

*/

#include <tuple>
#include <vector>

#include "common_types.h"

typedef std::tuple<int,int,int> chunkIndex;
typedef std::tuple<int,int> indexChunkIndex;
typedef std::tuple<float,float,float,float,float,int> gridPoint;

#pragma pack(push, 1)
typedef struct {
	float qx,qy;
	float vx,vy,vz;
	int patch;
} binaryGridPoint;
#pragma pack(pop)


struct BigPatchCache; // in-memory caches, defined in bigpatch.cpp

typedef struct
{
    int locationRootLength;
    char *location;
    struct BigPatchCache *cache;

    // Performance diagnosis counters (reported by CloseBigPatch)
    unsigned long long fopenCount;      // total fopen calls (reads + writes)
    unsigned long long readOpens;       // fopen calls in ReadPatchPoints
    unsigned long long readOpenFails;   // ... of which failed (chunk file didn't exist)
    unsigned long long writeOpens;      // fopen calls in WritePatchPoints
    unsigned long long dirListings;     // GetAllPatchChunks calls
    unsigned long long removes;         // EraseChunk calls
    double readOpenSeconds;             // time inside fopen in ReadPatchPoints (incl. failures)
    double readCloseSeconds;            // time inside fclose in ReadPatchPoints
    double writeOpenSeconds;            // time inside fopen in WritePatchPoints
    double writeCloseSeconds;           // time inside fclose in WritePatchPoints
    double readTotalSeconds;            // total time in ReadPatchPoints
    double writeTotalSeconds;           // total time in WritePatchPoints
    double decompressSeconds;           // time in blosc2_decompress
    double compressSeconds;             // time in blosc2_compress
    double dirListSeconds;              // total time in GetAllPatchChunks
    double removeSeconds;               // total time in EraseChunk
} BigPatch;

BigPatch *OpenBigPatch(const char *location);
// Writes any changes held in memory to disk, then frees the BigPatch
void CloseBigPatch(BigPatch *z);
// Writes any changes held in memory to disk. Writes and erases are kept in memory until this is called
// (or CloseBigPatch, or the chunk is evicted from the cache), so call it before anything else reads the files.
void FlushBigPatch(BigPatch *z);
// Sets how many points this BigPatch may keep in memory (default BIGPATCH_CACHE_MAX_POINTS, 32M points).
// Each point costs roughly 24-48 bytes. If CloseBigPatch reports evictions, raise this if you have the memory.
void SetBigPatchCacheLimit(BigPatch *z, size_t maxPoints);
chunkIndex GetChunkIndex(float x, float y, float z);
std::vector<chunkIndex> GetAllPatchChunks(BigPatch *z);
void EraseChunk(BigPatch *z,chunkIndex ci);
// TODO - this could be done more efficiently by passing in the binary data as a parameter rather than using a vector
// This will be done later after the function is confirmed working correctly
void WritePatchPoints(BigPatch *z, chunkIndex ci, const std::vector<gridPoint> &gridPoints);
void ReadPatchPoints(BigPatch *z, chunkIndex ci, std::vector<gridPoint> &gridPoints);
// Saving in the background. PrepareSave copies everything that has changed since the last save, and must
// be called by the thread that uses the BigPatch. WriteSave writes it to disk, and can be called by any
// other thread while the BigPatch is being changed further. Every PrepareSave must be followed by either
// WriteSave or AbandonSave (after which the files no longer match the BigPatch, so it mustn't be used again).
struct BigPatchSave;
BigPatchSave *PrepareSave(BigPatch *z);
void WriteSave(BigPatchSave *save);
void AbandonSave(BigPatchSave *save);
// Like GetAllPatchChunks, without making a copy. Only valid until the BigPatch is changed.
const std::vector<chunkIndex> &PatchChunkList(BigPatch *z);
// Access to a chunk's points without copying them. Returns NULL if there are none. Only valid until the next call for this BigPatch.
const std::vector<gridPoint> *PeekPatchPoints(BigPatch *z, chunkIndex ci);
// Remove the points of a chunk for which erase[i] is set (same order as PeekPatchPoints), keeping the others in order
void ErasePatchPoints(BigPatch *z, chunkIndex ci, const std::vector<char> &erase);
/* Pick a random point by first picking a random chunk, then a random point within that chunk */
/* Not every point has an equal chance of being picked, because this doesn't take account of number of points in a chunk */
/* But for some purposes this doesn't matter */
/* This function was written for select a new seed from a boundary */
/* rn1,rn2 are randomly generated numbers to use for selecting the point */
bool SelectRandomPoint(BigPatch *z, unsigned rn1, unsigned rn2, gridPoint &ret);
void AddToBigPatch(BigPatch *z, Patch &p,int patchNum);
void FindBigPatchPointNeighbours(BigPatch *z, gridPoint p,std::vector<gridPoint> &neighbours);

