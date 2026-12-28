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

CACHING (write-back)
--------------------
To avoid opening files over and over, each BigPatch keeps its chunks in memory:

1. A record of which chunks currently have data (built by one directory scan in OpenBigPatch, then kept
   up to date by WritePatchPoints and EraseChunk). Reads of chunks with no data don't touch the filesystem.
2. The list of chunks used by GetAllPatchChunks and SelectRandomPoint, updated in place as chunks are
   added or removed. It is in no particular order, so SelectRandomPoint picks a different chunk than the
   original code for the same random numbers (with the same distribution).
3. Decoded chunk contents. WritePatchPoints and EraseChunk change only this in-memory copy. Changes are
   written to disk by FlushBigPatch and CloseBigPatch, or when the cache is over its limit (see
   SetBigPatchCacheLimit) and the least recently used chunk is evicted. Erased chunks' files are deleted
   at flush time.

Writing a changed chunk to disk:
- If the chunk only had points added since it was last on disk, just the new points are appended as one
  new record (as the original code did for every write).
- If the chunk was erased and recreated, or is new, or its file has built up many records, the whole
  file is rewritten as a single record.
Readers see exactly the same points in the same order either way.

This assumes all access to a BigPatch folder goes through these functions, and that only one BigPatch
has a given folder open at a time. Anything else that reads the chunk files must wait until
FlushBigPatch or CloseBigPatch has been called.
*/
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <blosc2.h>

#include <tuple>
#include <vector>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <list>
#include <algorithm>
#include <string>
#include <set>
#include <filesystem>
#include <cstdio>
#include <chrono>
#include <future>

#include "bigpatch.h"

// Default maximum number of decoded points kept in memory, per BigPatch (see SetBigPatchCacheLimit).
// Each point takes 24 bytes plus vector slack, so 32M points is roughly 0.8-1.5GB.
#ifndef BIGPATCH_CACHE_MAX_POINTS
#define BIGPATCH_CACHE_MAX_POINTS ((size_t)32*1024*1024)
#endif

// A file with more records than this is rewritten as a single record the next time it is saved
// (or at the next flush, if it was only read), because every record costs time to decompress.
#define BIGPATCH_COMPACT_RECORDS 16

// Seconds since an arbitrary fixed point, for timing
static inline double NowSeconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

#define PATCH_CHUNK_SIZE 64
#define INDEX_CHUNK_SIZE 32

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------------------------
// Cache structures
// ---------------------------------------------------------------------------------------------

struct ChunkIndexHash
{
    size_t operator()(const chunkIndex &c) const
    {
        return ((size_t)(unsigned)std::get<0>(c) * 73856093u) ^
               ((size_t)(unsigned)std::get<1>(c) * 19349663u) ^
               ((size_t)(unsigned)std::get<2>(c) * 83492791u);
    }
};

struct CachedChunk
{
    std::vector<gridPoint> points;
    std::list<chunkIndex>::iterator lruPos;
    size_t pointsOnDisk = 0;     // points[0..pointsOnDisk) are already in the file
    unsigned recordsOnDisk = 0;  // number of records in the file
    bool needsRewrite = false;   // file must be rewritten from scratch (new, recreated or to be compacted)

    bool Dirty() const { return needsRewrite || points.size() > pointsOnDisk; }
};

struct BigPatchCache
{
    size_t maxPoints = BIGPATCH_CACHE_MAX_POINTS;

    // Chunks that currently have data (in memory and/or on disk). The value is the chunk's position in
    // 'listed', or NOT_LISTED for chunks with negative indices (which the original never listed).
    static constexpr size_t NOT_LISTED = (size_t)-1;
    std::unordered_map<chunkIndex, size_t, ChunkIndexHash> present;

    // Chunks returned by GetAllPatchChunks / chosen from by SelectRandomPoint, in no particular order.
    // Kept up to date in constant time per change (removal swaps the last entry into the gap).
    std::vector<chunkIndex> listed;

    // Chunk files that physically exist on disk right now
    std::unordered_set<chunkIndex, ChunkIndexHash> filesOnDisk;

    // Files to delete at the next flush (chunk erased since its file was written)
    std::unordered_set<chunkIndex, ChunkIndexHash> pendingDeletes;


    // Decoded chunk contents, with least-recently-used order (front = most recently used)
    // Invariant: a chunk that is present but not in 'chunks' has an up-to-date file on disk.
    std::unordered_map<chunkIndex, CachedChunk, ChunkIndexHash> chunks;
    std::list<chunkIndex> lru;
    size_t cachedPoints = 0;

    // Valid once PrepareSave has been called. Ready when that save has been written (or abandoned).
    std::shared_future<void> saving;

    // Statistics
    unsigned long long readHits = 0;          // chunk reads served from memory
    unsigned long long readMissingSkipped = 0;// chunk reads for chunks with no data
    unsigned long long readFromDisk = 0;      // chunk reads that had to load the file
    unsigned long long neighbourSearches = 0; // FindBigPatchPointNeighbours calls
    unsigned long long writeCalls = 0;        // WritePatchPoints calls
    unsigned long long writeLoads = 0;        // ... that had to load an existing file first
    unsigned long long eraseCalls = 0;        // EraseChunk calls
    unsigned long long filesRewritten = 0;    // chunk files written from scratch
    unsigned long long filesAppended = 0;     // chunk files that had new points appended
    unsigned long long filesWrittenOnEvict = 0; // ... of the above, because the chunk was evicted
    unsigned long long filesRemoved = 0;      // chunk files deleted
    unsigned long long pointsLoaded = 0;      // points decoded from files
    unsigned long long recordsLoaded = 0;     // records decoded from files
    unsigned long long pointsWritten = 0;     // points compressed and written to files
    unsigned long long flushes = 0;
    unsigned long long evictions = 0;
    size_t peakCachedPoints = 0;
    size_t largestChunkPoints = 0;
    double initialScanSeconds = 0;
    double flushSeconds = 0;                  // total time in FlushBigPatch
    double fileRemoveSeconds = 0;             // time deleting files (inside flushes)
    double neighbourSeconds = 0;              // total time in FindBigPatchPointNeighbours
    size_t initialChunkFiles = 0;
};

// Sets z->location to the full path of chunk ci and returns a pointer to the file-name part
static const char *SetChunkPath(BigPatch *z, chunkIndex ci)
{
    sprintf(z->location + z->locationRootLength, "/surface/%d.%d.%d", std::get<2>(ci), std::get<1>(ci), std::get<0>(ci));
    return z->location + z->locationRootLength + 9; // skip "/surface/"
}

static std::string ChunkFileName(chunkIndex ci)
{
    char buf[64];
    snprintf(buf, sizeof(buf), "%d.%d.%d", std::get<2>(ci), std::get<1>(ci), std::get<0>(ci));
    return buf;
}

static bool IsPresent(BigPatchCache *c, chunkIndex ci)
{
    return c->present.count(ci) != 0;
}

static void MarkPresent(BigPatchCache *c, chunkIndex ci)
{
    // The original directory parser rejected names containing '-', so chunks with negative
    // indices were never listed. Kept the same here.
    bool listable = std::get<0>(ci) >= 0 && std::get<1>(ci) >= 0 && std::get<2>(ci) >= 0;

    auto res = c->present.emplace(ci, BigPatchCache::NOT_LISTED);
    if (res.second && listable)
    {
        res.first->second = c->listed.size();
        c->listed.push_back(ci);
    }
}

static void MarkNotPresent(BigPatchCache *c, chunkIndex ci)
{
    auto it = c->present.find(ci);
    if (it == c->present.end())
        return;

    size_t pos = it->second;
    c->present.erase(it);

    if (pos != BigPatchCache::NOT_LISTED)
    {
        // Move the last listed chunk into the gap
        chunkIndex last = c->listed.back();
        c->listed[pos] = last;
        c->listed.pop_back();
        if (pos < c->listed.size())
            c->present[last] = pos;
    }
}

static void NoteSizes(BigPatchCache *c, const CachedChunk &cc)
{
    if (c->cachedPoints > c->peakCachedPoints)
        c->peakCachedPoints = c->cachedPoints;
    if (cc.points.size() > c->largestChunkPoints)
        c->largestChunkPoints = cc.points.size();
}

// ---------------------------------------------------------------------------------------------
// Low level file access
// ---------------------------------------------------------------------------------------------

// Write points[first..end) to a file as one record, either appending or replacing the file.
// Uses nothing but its parameters, so that several files can be written at once.
// 'exists' says whether there is a file already.
static void WriteRecordFile(const std::string &finalName, const std::vector<gridPoint> &gridPoints, size_t first, bool append, bool exists)
{
	const size_t count = gridPoints.size() - first;
	std::vector<binaryGridPoint> bGridPoints(count);
	for(size_t k = 0; k < count; k++)
	{
		const gridPoint &gp = gridPoints[first+k];
		bGridPoints[k].qx = std::get<0>(gp);
		bGridPoints[k].qy = std::get<1>(gp);
		bGridPoints[k].vx = std::get<2>(gp);
		bGridPoints[k].vy = std::get<3>(gp);
		bGridPoints[k].vz = std::get<4>(gp);
		bGridPoints[k].patch = std::get<5>(gp);
	}

	// With a context of its own, because blosc2_compress holds a global lock
	const size_t bytes = sizeof(binaryGridPoint)*count;
	std::vector<uint8_t> record(sizeof(uint32_t)+sizeof(int)+bytes+BLOSC2_MAX_OVERHEAD);
	// (not BLOSC2_CPARAMS_DEFAULTS, which can be a variable that can't be imported from a Windows DLL)
	blosc2_cparams params;
	memset(&params,0,sizeof(params));
	params.splitmode = BLOSC_FORWARD_COMPAT_SPLIT;
	params.filters[BLOSC2_MAX_FILTERS-1] = BLOSC_SHUFFLE;
	params.compcode = BLOSC_ZSTD;
	params.clevel = 3;
	params.typesize = sizeof(binaryGridPoint);
	params.nthreads = 1;
	blosc2_context *ctx = blosc2_create_cctx(params);
	int compressed_len = ctx ? blosc2_compress_ctx(ctx,bGridPoints.data(),(int)bytes,record.data()+sizeof(uint32_t)+sizeof(int),(int)(bytes+BLOSC2_MAX_OVERHEAD)) : -1;
	if (ctx) blosc2_free_ctx(ctx);
	if (compressed_len <= 0)
	{
		fprintf(stderr,"Compression error in " __FILE__ "\n");
		exit(-1);
	}
	const uint32_t numPoints = (uint32_t)count;
	memcpy(record.data(),&numPoints,sizeof(uint32_t));
	memcpy(record.data()+sizeof(uint32_t),&compressed_len,sizeof(int));
	const size_t recordBytes = sizeof(uint32_t)+sizeof(int)+compressed_len;

	// When replacing a file, write to a temporary name and rename it afterwards, so that a crash
	// can't destroy the existing contents (ScanChunkFiles ignores the temporary name). A new file is
	// written directly, which is quicker: if there is a crash, incomplete records are ignored.
	const bool replace = !append && exists;
	const std::string writeName = replace ? finalName + ".tmp" : finalName;
	FILE *f = fopen(writeName.c_str(), append ? "ab" : "wb");
	bool ok = f != NULL;
	if (f)
	{
		ok = fwrite(record.data(),1,recordBytes,f) == recordBytes;
		ok = fclose(f) == 0 && ok;
	}
	if (ok && replace)
	{
		std::error_code ec;
		fs::rename(writeName, finalName, ec);
		ok = !ec;
	}
	if (!ok)
	{
		fprintf(stderr,"Error writing %s (disk full?)\n",writeName.c_str());
		exit(-1);
	}
}

// Read and decode every record in chunk ci's file. Returns false if the file can't be opened.
static bool ReadChunkFile(BigPatch *z, chunkIndex ci, std::vector<gridPoint> &gridPoints, unsigned &records)
{
	BigPatchCache *c = z->cache;
	SetChunkPath(z, ci);
	records = 0;

	z->fopenCount++;
	z->readOpens++;
	double t0 = NowSeconds();
	FILE *f = fopen(z->location,"rb");
	z->readOpenSeconds += NowSeconds() - t0;

	if (!f)
	{
		z->readOpenFails++;
		//printf("Failed to open chunk: %s\n",z->location);
		return false;
	}

	uint32_t numPoints;
	int compressed_len;
	bool truncated = false;
	// Keep going until we fail to read the first item of the record : the number of points
	while(true)
	{
		const size_t got = fread(&numPoints,1,sizeof(uint32_t),f);
		if (got<sizeof(uint32_t))
		{
			truncated = got>0;
			break;
		}
		if (fread(&compressed_len,1,sizeof(int),f)<sizeof(int))
		{
			truncated = true;
			break;
		}

		binaryGridPoint *bGridPoints = (binaryGridPoint *)malloc(sizeof(binaryGridPoint)*numPoints);
		uint8_t *compressedData = (uint8_t *)malloc(sizeof(binaryGridPoint)*numPoints+BLOSC2_MAX_OVERHEAD);

		if (fread(compressedData,1,compressed_len,f)<(size_t)compressed_len)
		{
			free(compressedData);
			free(bGridPoints);
			truncated = true;
			break;
		}

		t0 = NowSeconds();
		blosc1_set_compressor("zstd");
		int decompressed_size = blosc2_decompress(compressedData, compressed_len, bGridPoints, sizeof(binaryGridPoint)*numPoints);
		z->decompressSeconds += NowSeconds() - t0;
        if (decompressed_size < 0) {
		    fprintf(stderr,"Decompression error in " __FILE__);
            exit(-1);
        }

		size_t currentGridPointsSize = gridPoints.size();
		gridPoints.resize(currentGridPointsSize+numPoints);

		for(unsigned i = 0; i<numPoints; i++)
		{
			gridPoints[currentGridPointsSize+i] = gridPoint(bGridPoints[i].qx, bGridPoints[i].qy,
			                                                bGridPoints[i].vx, bGridPoints[i].vy, bGridPoints[i].vz,
			                                                bGridPoints[i].patch);
		}

		free(compressedData);
		free(bGridPoints);
		records++;
	}

    t0 = NowSeconds();
    fclose(f);
    z->readCloseSeconds += NowSeconds() - t0;

	c->recordsLoaded += records;
	c->pointsLoaded += gridPoints.size();

	if (truncated)
	{
		// A crash while appending leaves an incomplete last record. Keep the complete ones, and report
		// enough records to make AccessChunk mark the file to be rewritten, which removes the damage.
		fprintf(stderr,"Warning: ignoring incomplete last record in %s\n",z->location);
		if (records < BIGPATCH_COMPACT_RECORDS)
			records = BIGPATCH_COMPACT_RECORDS;
	}
	return true;
}

// ---------------------------------------------------------------------------------------------
// Cache management
// ---------------------------------------------------------------------------------------------

static bool SaveByAppending(const CachedChunk &cc)
{
    return !(cc.needsRewrite || cc.pointsOnDisk == 0 || cc.recordsOnDisk >= BIGPATCH_COMPACT_RECORDS);
}

// Update the records after a changed chunk's file has been written
static void NoteSaved(BigPatch *z, chunkIndex ci, CachedChunk &cc)
{
    BigPatchCache *c = z->cache;

    if (SaveByAppending(cc))
    {
        cc.recordsOnDisk++;
        c->filesAppended++;
        c->pointsWritten += cc.points.size() - cc.pointsOnDisk;
    }
    else
    {
        cc.recordsOnDisk = 1;
        c->filesRewritten++;
        c->pointsWritten += cc.points.size();
        c->pendingDeletes.erase(ci); // the file has just been replaced, so it no longer needs deleting
    }
    c->filesOnDisk.insert(ci);
    z->fopenCount++;
    z->writeOpens++;

    cc.pointsOnDisk = cc.points.size();
    cc.needsRewrite = false;
}

// Bring the chunk's file up to date with its in-memory copy
static void SaveChunk(BigPatch *z, chunkIndex ci, CachedChunk &cc)
{
    if (!cc.Dirty())
        return;

    SetChunkPath(z, ci);
    const bool append = SaveByAppending(cc);
    WriteRecordFile(z->location, cc.points, append ? cc.pointsOnDisk : 0, append, z->cache->filesOnDisk.count(ci) != 0);
    NoteSaved(z, ci, cc);
}

static void TouchChunk(BigPatchCache *c, CachedChunk &cc)
{
    c->lru.splice(c->lru.begin(), c->lru, cc.lruPos);
}

static void WaitForSave(BigPatchCache *c)
{
    if (c->saving.valid())
        c->saving.wait();
}

static void EvictIfNeeded(BigPatch *z)
{
    BigPatchCache *c = z->cache;

    // A chunk that has been evicted may be read from disk again, so its file has to be up to date
    if (c->cachedPoints > c->maxPoints)
        WaitForSave(c);

    // Never evict the most recently used chunk (the one just added or touched)
    while (c->cachedPoints > c->maxPoints && c->lru.size() > 1)
    {
        chunkIndex victim = c->lru.back();
        auto it = c->chunks.find(victim);

        if (it->second.Dirty())
        {
            // Save changes before dropping it from memory
            SaveChunk(z, victim, it->second);
            c->filesWrittenOnEvict++;
        }

        c->cachedPoints -= it->second.points.size();
        c->chunks.erase(it);
        c->lru.pop_back();
        c->evictions++;
    }
}

// Add a chunk to the cache as most recently used. Returns a reference that stays valid until the chunk is removed.
static CachedChunk &InsertCachedChunk(BigPatchCache *c, chunkIndex ci, std::vector<gridPoint> &&points)
{
    c->lru.push_front(ci);
    CachedChunk &cc = c->chunks[ci];
    cc.points = std::move(points);
    cc.lruPos = c->lru.begin();
    cc.pointsOnDisk = 0;
    cc.recordsOnDisk = 0;
    cc.needsRewrite = false;
    c->cachedPoints += cc.points.size();
    NoteSizes(c, cc);
    return cc;
}

// Remove a chunk from the cache, discarding any unsaved changes
static void DropCachedChunk(BigPatchCache *c, chunkIndex ci)
{
    auto it = c->chunks.find(ci);
    if (it == c->chunks.end())
        return;
    c->cachedPoints -= it->second.points.size();
    c->lru.erase(it->second.lruPos);
    c->chunks.erase(it);
}

// Find a present chunk in the cache, loading it from disk if needed. Returns nullptr if the chunk has no data.
// Updates read statistics. Callers must call EvictIfNeeded once they've finished with the chunk.
static CachedChunk *AccessChunk(BigPatch *z, chunkIndex ci, bool forWrite)
{
    BigPatchCache *c = z->cache;

    auto it = c->chunks.find(ci);
    if (it != c->chunks.end())
    {
        TouchChunk(c, it->second);
        if (!forWrite) c->readHits++;
        return &it->second;
    }

    if (!IsPresent(c, ci))
    {
        if (!forWrite) c->readMissingSkipped++;
        return nullptr;
    }

    std::vector<gridPoint> pts;
    unsigned records;
    ReadChunkFile(z, ci, pts, records);
    if (forWrite) c->writeLoads++; else c->readFromDisk++;

    if (pts.empty())
    {
        // The file was damaged by a crash before its first record was complete, so there is nothing in it
        MarkNotPresent(c, ci);
        if (c->filesOnDisk.count(ci))
            c->pendingDeletes.insert(ci);
        return nullptr;
    }

    CachedChunk &cc = InsertCachedChunk(c, ci, std::move(pts));
    cc.pointsOnDisk = cc.points.size();
    cc.recordsOnDisk = records;
    // Files with many records are slow to load; rewrite them as one record at the next save
    if (records >= BIGPATCH_COMPACT_RECORDS)
        cc.needsRewrite = true;
    return &cc;
}

// Scan the surface folder once to find which chunk files exist
static void ScanChunkFiles(BigPatch *z)
{
    BigPatchCache *c = z->cache;
    double t0 = NowSeconds();

    sprintf(z->location + z->locationRootLength, "/surface");

    std::error_code ec;
    fs::path dir(z->location);

    if (fs::is_directory(dir, ec))
    {
        for (const fs::directory_entry &ent : fs::directory_iterator(dir, ec))
        {
            if (!ent.is_regular_file(ec))
                continue;

            std::string file = ent.path().filename().string();

            // Accept only names of exactly the form this code writes ("z.y.x", possibly negative),
            // since those are the only names ReadPatchPoints/WritePatchPoints can open
            int a, b, d, n = -1;
            if (sscanf(file.c_str(), "%d.%d.%d%n", &a, &b, &d, &n) != 3 || n != (int)file.length())
                continue;

            chunkIndex ci(d, b, a);
            if (file != ChunkFileName(ci))
                continue;

            c->filesOnDisk.insert(ci);
            if (ent.file_size(ec) == 0 && !ec)
                c->pendingDeletes.insert(ci);   // left behind by a crash
            else
                MarkPresent(c, ci);
        }
    }

    c->initialChunkFiles = c->present.size();
    c->initialScanSeconds = NowSeconds() - t0;
}

// ---------------------------------------------------------------------------------------------

BigPatch *OpenBigPatch(const char *location)
{
	BigPatch *z = (BigPatch *)malloc(sizeof(BigPatch));

	z->locationRootLength = strlen(location);

	z->location = (char *)malloc(z->locationRootLength + 1 + 100);

    strcpy(z->location,location);

    z->fopenCount = 0;
    z->readOpens = 0;
    z->readOpenFails = 0;
    z->writeOpens = 0;
    z->dirListings = 0;
    z->removes = 0;
    z->readOpenSeconds = 0;
    z->readCloseSeconds = 0;
    z->writeOpenSeconds = 0;
    z->writeCloseSeconds = 0;
    z->readTotalSeconds = 0;
    z->writeTotalSeconds = 0;
    z->decompressSeconds = 0;
    z->compressSeconds = 0;
    z->dirListSeconds = 0;
    z->removeSeconds = 0;

    z->cache = new BigPatchCache();
    ScanChunkFiles(z);

    return z;
}

void SetBigPatchCacheLimit(BigPatch *z, size_t maxPoints)
{
    z->cache->maxPoints = maxPoints;
    EvictIfNeeded(z);
}

// Everything needed to bring the files up to date with a BigPatch at one point in time
struct BigPatchSave
{
    struct Item
    {
        std::string fileName;
        std::vector<gridPoint> points;
        bool append, exists;
    };
    std::vector<Item> items;
    std::vector<std::string> deletes;
    std::promise<void> done;
};

BigPatchSave *PrepareSave(BigPatch *z)
{
    BigPatchCache *c = z->cache;
    WaitForSave(c);   // saves have to be written one after the other

    double tStart = NowSeconds();
    BigPatchSave *save = new BigPatchSave;
    const std::string dir = std::string(z->location, z->locationRootLength) + "/surface/";

    for (auto &item : c->chunks)
    {
        CachedChunk &cc = item.second;
        if (!cc.Dirty())
            continue;
        const bool append = SaveByAppending(cc);
        save->items.push_back({ dir + ChunkFileName(item.first),
                                std::vector<gridPoint>(cc.points.begin() + (append ? cc.pointsOnDisk : 0), cc.points.end()),
                                append, c->filesOnDisk.count(item.first) != 0 });
        NoteSaved(z, item.first, cc);
    }

    // Files of chunks that were erased (and not written again since)
    for (const chunkIndex &ci : c->pendingDeletes)
    {
        save->deletes.push_back(dir + ChunkFileName(ci));
        c->filesOnDisk.erase(ci);
        c->filesRemoved++;
    }
    c->pendingDeletes.clear();

    c->saving = save->done.get_future().share();
    c->flushes++;
    c->flushSeconds += NowSeconds() - tStart;
    return save;
}

void WriteSave(BigPatchSave *save)
{
    // Creating files doesn't get faster with more threads than this
    #pragma omp parallel for schedule(dynamic) num_threads(8)
    for (int i = 0; i < (int)save->items.size(); i++)
    {
        BigPatchSave::Item &item = save->items[i];
        WriteRecordFile(item.fileName, item.points, 0, item.append, item.exists);
        std::vector<gridPoint>().swap(item.points);
    }

    for (const std::string &fileName : save->deletes)
        remove(fileName.c_str());

    save->done.set_value();
    delete save;
}

void AbandonSave(BigPatchSave *save)
{
    delete save;
}

void FlushBigPatch(BigPatch *z)
{
    BigPatchSave *save = PrepareSave(z);
    double tStart = NowSeconds();
    WriteSave(save);
    z->cache->flushSeconds += NowSeconds() - tStart;
}

void CloseBigPatch(BigPatch *z)
{
	FlushBigPatch(z);

	BigPatchCache *c = z->cache;

	printf("BigPatch %.*s\n", z->locationRootLength, z->location);
	printf("  Initial scan: %zu chunk files, %.3fs\n", c->initialChunkFiles, c->initialScanSeconds);
	printf("  fopen calls total:   %llu\n", z->fopenCount);
	printf("  Chunk reads: %llu from memory, %llu skipped (no data), %llu loaded from disk\n",
	       c->readHits, c->readMissingSkipped, c->readFromDisk);
	printf("  ReadPatchPoints: %.3fs;  FindBigPatchPointNeighbours: %llu calls, %.3fs\n",
	       z->readTotalSeconds, c->neighbourSearches, c->neighbourSeconds);
	printf("  WritePatchPoints: %llu calls (%llu had to load the chunk from disk first); %.3fs\n",
	       c->writeCalls, c->writeLoads, z->writeTotalSeconds);
	printf("  EraseChunk:       %llu calls; %.3fs\n", c->eraseCalls, z->removeSeconds);
	printf("  Chunk list requests: %llu, %.3fs\n", z->dirListings, z->dirListSeconds);
	printf("  Flushes: %llu, %.3fs (not including those written in the background)\n", c->flushes, c->flushSeconds);
	printf("  Disk activity:\n");
	printf("    files read:    %llu (%llu failed), %llu records, %llu points  fopen %.3fs  fclose %.3fs  decompress %.3fs\n",
	       z->readOpens, z->readOpenFails, c->recordsLoaded, c->pointsLoaded,
	       z->readOpenSeconds, z->readCloseSeconds, z->decompressSeconds);
	printf("    files written: %llu rewritten + %llu appended (%llu on eviction), %llu points\n",
	       c->filesRewritten, c->filesAppended, c->filesWrittenOnEvict, c->pointsWritten);
	printf("    files deleted: %llu, %.3fs\n", c->filesRemoved, c->fileRemoveSeconds);
	printf("  Cache: %zu chunks / %zu points, peak %zu points, largest chunk %zu points, %llu evictions (limit %zu points)\n",
	       c->chunks.size(), c->cachedPoints, c->peakCachedPoints, c->largestChunkPoints, c->evictions, c->maxPoints);
	printf("  Total time in BigPatch functions: %.3fs\n",
	       c->initialScanSeconds + z->readTotalSeconds + c->neighbourSeconds + z->writeTotalSeconds +
	       z->dirListSeconds + z->removeSeconds + c->flushSeconds);

	delete c;
	free(z->location);
	free(z);
}

chunkIndex GetChunkIndex(float x, float y, float z)
{
	return chunkIndex(((int)x)/PATCH_CHUNK_SIZE,((int)y)/PATCH_CHUNK_SIZE,((int)z/PATCH_CHUNK_SIZE));
}

std::vector<chunkIndex> GetAllPatchChunks(BigPatch *z)
{
    double t0 = NowSeconds();
    BigPatchCache *c = z->cache;

    // Kept from the original in case other code relies on z->location afterwards
    sprintf(z->location + z->locationRootLength, "/surface");

    // Chunks come back in no particular order (the original returned them in directory order)
    std::vector<chunkIndex> ret = c->listed;

    z->dirListings++;
    z->dirListSeconds += NowSeconds() - t0;
    return ret;
}

void EraseChunk(BigPatch *z,chunkIndex ci)
{
    double t0 = NowSeconds();
    BigPatchCache *c = z->cache;

    // Kept from the original in case other code relies on z->location afterwards
    SetChunkPath(z, ci);

    DropCachedChunk(c, ci);
    MarkNotPresent(c, ci);

    // The file itself is deleted at the next flush
    if (c->filesOnDisk.count(ci))
        c->pendingDeletes.insert(ci);

    c->eraseCalls++;
	z->removes++;
	z->removeSeconds += NowSeconds() - t0;
}

// TODO - this could be done more efficiently by passing in the binary data as a parameter rather than using a vector
// This will be done later after the function is confirmed working correctly
void WritePatchPoints(BigPatch *z, chunkIndex ci, const std::vector<gridPoint> &gridPoints)
{
    double tStart = NowSeconds();
    BigPatchCache *c = z->cache;

    // Kept from the original in case other code relies on z->location afterwards
    SetChunkPath(z, ci);

    CachedChunk *cc = AccessChunk(z, ci, true);

    if (cc)
    {
        // Existing chunk: append, just as the original appended a record to the file
        cc->points.insert(cc->points.end(), gridPoints.begin(), gridPoints.end());
        c->cachedPoints += gridPoints.size();
        NoteSizes(c, *cc);
    }
    else
    {
        // New chunk (possibly replacing an erased one whose old file is still on disk)
        cc = &InsertCachedChunk(c, ci, std::vector<gridPoint>(gridPoints));
        cc->needsRewrite = true;
        MarkPresent(c, ci);
    }

    c->writeCalls++;

    EvictIfNeeded(z);

	z->writeTotalSeconds += NowSeconds() - tStart;
}

void ReadPatchPoints(BigPatch *z, chunkIndex ci, std::vector<gridPoint> &gridPoints)
{
    double tStart = NowSeconds();

    // Kept from the original in case other code relies on z->location afterwards
    SetChunkPath(z, ci);

    CachedChunk *cc = AccessChunk(z, ci, false);
    if (cc)
    {
        gridPoints.insert(gridPoints.end(), cc->points.begin(), cc->points.end());
        EvictIfNeeded(z);
    }

	z->readTotalSeconds += NowSeconds() - tStart;
}

const std::vector<chunkIndex> &PatchChunkList(BigPatch *z)
{
    return z->cache->listed;
}

const std::vector<gridPoint> *PeekPatchPoints(BigPatch *z, chunkIndex ci)
{
    CachedChunk *cc = AccessChunk(z, ci, false);
    if (cc)
        EvictIfNeeded(z);   // never evicts the chunk that has just been accessed
    return cc ? &cc->points : nullptr;
}

void ErasePatchPoints(BigPatch *z, chunkIndex ci, const std::vector<char> &erase)
{
    BigPatchCache *c = z->cache;
    CachedChunk *cc = AccessChunk(z, ci, false);
    if (!cc)
        return;

    size_t kept = 0;
    for (size_t i = 0; i < cc->points.size(); i++)
        if (!erase[i])
            cc->points[kept++] = cc->points[i];

    if (kept == cc->points.size())
        return;
    if (kept == 0)
    {
        EraseChunk(z, ci);
        return;
    }
    c->cachedPoints -= cc->points.size() - kept;
    cc->points.resize(kept);
    cc->needsRewrite = true;
}

/* Pick a random point by first picking a random chunk, then a random point within that chunk */
/* Not every point has an equal chance of being picked, because this doesn't take account of number of points in a chunk */
/* But for some purposes this doesn't matter */
/* This function was written for select a new seed from a boundary */
/* rn1,rn2 are randomly generated numbers to use for selecting the point */
bool SelectRandomPoint(BigPatch *z, unsigned rn1, unsigned rn2, gridPoint &ret)
{
	// Picks from the in-memory chunk list and the cached chunk directly, without copying either.
	// Same distribution as before (uniform over chunks, then over points in the chunk), but a given
	// rn1 no longer maps to the same chunk as in the original, since the list is in a different order.
	double t0 = NowSeconds();
	BigPatchCache *c = z->cache;
	size_t n = c->listed.size();
	z->dirListings++;
	z->dirListSeconds += NowSeconds() - t0;

	if (n==0) return false;

	chunkIndex ci = c->listed[rn1%n];
	SetChunkPath(z, ci); // kept: the original left z->location pointing at the chosen chunk

	double tRead = NowSeconds();
	CachedChunk *cc = AccessChunk(z, ci, false);
	size_t np = cc ? cc->points.size() : 0;

	if (np==0)
	{
		printf("Fatal error : number of points in bigpatch chunk was zero\n");
		exit(-1);
	}

	ret = cc->points[rn2%np];
	EvictIfNeeded(z);
	z->readTotalSeconds += NowSeconds() - tRead;

	return true;
}

void AddToBigPatch(BigPatch *bp, Patch &p,int patchNum)
{
  std::map<chunkIndex,std::vector<gridPoint>> chunkedPoints;

  for (const patchPoint &pt : p.Points())
  {
	  chunkIndex ci = GetChunkIndex(pt.v.x,pt.v.y,pt.v.z);

	  if (chunkedPoints.count(ci)==0)
	  {
		  chunkedPoints[ci] = std::vector<gridPoint>();
	  }

	  // Bug tracing
	  /*
	  if (patchNum==347 && (pi.p->x==31 || pi.p->x==32) && (pi.p->y==47 || pi.p->y==48))
	  {
		  printf("Adding to bigpatch:%d %f,%f %f,%f,%f\n",patchNum,pi.p->x,pi.p->y,pi.p->v.x,pi.p->v.y,pi.p->v.z);
	  }
	  else if (patchNum>347)
	  {
	 	  exit(-1);
	  }
	  */
	  chunkedPoints[ci].push_back(gridPoint(pt.x,pt.y,pt.v.x,pt.v.y,pt.v.z,patchNum));
  }

  for(auto const &item : chunkedPoints)
  {
      WritePatchPoints(bp,item.first,item.second);
  }
}

void FindBigPatchPointNeighbours(BigPatch *z, gridPoint p,std::vector<gridPoint> &neighbours)
{
	double tStart = NowSeconds();
	chunkIndex ci = GetChunkIndex(std::get<2>(p),std::get<3>(p),std::get<4>(p));

	float xp = std::get<0>(p);
	float yp = std::get<1>(p);
	int patch = std::get<5>(p);

	// Scan each neighbouring chunk's points in place, rather than copying them all into one list first.
	// The neighbours found, and their order, are the same as before.
	for(int xo=std::get<0>(ci)-1; xo<=std::get<0>(ci)+1; xo++)
	for(int yo=std::get<1>(ci)-1; yo<=std::get<1>(ci)+1; yo++)
	for(int zo=std::get<2>(ci)-1; zo<=std::get<2>(ci)+1; zo++)
	{
		chunkIndex nci(xo,yo,zo);
		SetChunkPath(z, nci); // kept: the original left z->location pointing at the last chunk read

		CachedChunk *cc = AccessChunk(z, nci, false);
		if (!cc)
			continue;

		for(const auto &gp : cc->points)
		{
			if (std::get<5>(gp)==patch)
			{
				float xgp = std::get<0>(gp);
				float ygp = std::get<1>(gp);

				float d = Distance(xp,yp,xgp,ygp);

				//printf("Testing:%f,%f,%f,%f  -  %f,%f,%f,%d: %f\n",xp,yp,xgp,ygp,std::get<2>(gp),std::get<3>(gp),std::get<4>(gp),std::get<5>(gp),d);

				if (d>0.99 && d<1.01)
				{
					neighbours.push_back(gp);
					//printf("Neighbour:%f,%f,%f\n",std::get<2>(gp),std::get<3>(gp),std::get<4>(gp));
				}
			}
		}

		EvictIfNeeded(z);
	}

	z->cache->neighbourSearches++;
	z->cache->neighbourSeconds += NowSeconds() - tStart;
}
