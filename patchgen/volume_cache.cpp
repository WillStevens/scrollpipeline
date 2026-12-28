#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <type_traits>

#include <emmintrin.h>

#include "volume_cache.h"
#include "patch_engine.h"
#include "zarr_1.h"

// Chunk dimensions, in the order z, y, x
typedef std::remove_reference<decltype(((ZARR_1 *)0)->buffers[0])>::type ZarrBuffer;
static const int CHUNK_Z = (int)std::extent<ZarrBuffer,0>::value;
static const int CHUNK_Y = (int)std::extent<ZarrBuffer,1>::value;
static const int CHUNK_X = (int)std::extent<ZarrBuffer,2>::value;
static const size_t CHUNK_BYTES = sizeof(ZarrBuffer);

static_assert(sizeof(ZARRType_1)==1,"The surface zarr must have 1 byte per voxel");
static_assert(std::extent<ZarrBuffer,0>::value%BRICK_SIZE==0 && std::extent<ZarrBuffer,1>::value%BRICK_SIZE==0 &&
              std::extent<ZarrBuffer,2>::value%BRICK_SIZE==0,"The zarr's chunk size must be a multiple of BRICK_SIZE");

static long long ChunkKey(int cz, int cy, int cx)
{
	return ((long long)cz<<42) | ((long long)cy<<21) | (long long)cx;
}

static void PageToBrick(int page, int &bz, int &by, int &bx)
{
	bx = page%BRICKS_X;
	by = (page/BRICKS_X)%BRICKS_Y;
	bz = page/(BRICKS_X*BRICKS_Y);
}

VolumeCache::VolumeCache(const std::string &zarrName, int numThreads, size_t maxBytes_) : name(zarrName), maxBytes(maxBytes_)
{
	stats.numThreads = numThreads;
	for(int i = 0; i<numThreads; i++)
		threads.emplace_back(&VolumeCache::Run,this);
}

VolumeCache::~VolumeCache()
{
	{
		std::lock_guard<std::mutex> lock(m);
		stopping = true;
	}
	work.notify_all();
	for(std::thread &t : threads)
		t.join();
}

void VolumeCache::Request(int page, bool urgent)
{
	{
		std::lock_guard<std::mutex> lock(m);
		(urgent ? urgentQueue : queue).push_back(page);
	}
	work.notify_one();
}

void VolumeCache::TakeLoaded(std::vector<Brick> &out)
{
	std::lock_guard<std::mutex> lock(m);
	for(Brick &b : loaded)
		out.push_back(std::move(b));
	loaded.clear();
}

void VolumeCache::WaitForLoaded(int milliseconds)
{
	std::unique_lock<std::mutex> lock(m);
	loadedCv.wait_for(lock,std::chrono::milliseconds(milliseconds),[this]{ return !loaded.empty(); });
}

VolumeCache::Stats VolumeCache::GetStats(void)
{
	std::lock_guard<std::mutex> lock(m);
	return stats;
}

void VolumeCache::Run(void)
{
	std::unique_lock<std::mutex> lock(m);
	while(true)
	{
		work.wait(lock,[this]{ return stopping || !queue.empty() || !urgentQueue.empty(); });
		if (stopping)
			return;

		std::deque<int> &q = urgentQueue.empty() ? queue : urgentQueue;
		const int page = q.front();
		q.pop_front();

		int bz,by,bx;
		PageToBrick(page,bz,by,bx);
		const int cz = bz*BRICK_SIZE/CHUNK_Z, cy = by*BRICK_SIZE/CHUNK_Y, cx = bx*BRICK_SIZE/CHUNK_X;
		const long long key = ChunkKey(cz,cy,cx);

		auto it = chunks.find(key);
		if (it != chunks.end())
		{
			if (!it->second.loaded)
			{
				// Another thread is loading this chunk, and will cut out this brick afterwards
				it->second.waiting.push_back(page);
				continue;
			}
			lru.splice(lru.begin(),lru,it->second.lruPos);
			loaded.push_back(GetBrick(page,it->second.data));
			stats.bricksCut++;
			loadedCv.notify_one();
			continue;
		}

		chunks[key];   // marks it as being loaded
		lock.unlock();
		const auto t0 = std::chrono::steady_clock::now();
		ChunkData data = LoadChunk(cz,cy,cx);
		const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
		lock.lock();

		Chunk &c = chunks[key];
		c.loaded = true;
		c.data = data;
		lru.push_front(key);
		c.lruPos = lru.begin();
		stats.chunksLoaded++;
		stats.loadSeconds += seconds;
		if (data)
			stats.bytes += data->data.size();

		loaded.push_back(GetBrick(page,data));
		for(int p : c.waiting)
			loaded.push_back(GetBrick(p,data));
		stats.bricksCut += 1+c.waiting.size();
		std::vector<int>().swap(c.waiting);

		while(stats.bytes>maxBytes && lru.size()>1)
		{
			auto oldest = chunks.find(lru.back());
			if (oldest->second.data)
				stats.bytes -= oldest->second.data->data.size();
			chunks.erase(oldest);
			lru.pop_back();
		}
		loadedCv.notify_one();
		chunkCv.notify_all();
	}
}

VolumeCache::ChunkData VolumeCache::LoadChunk(int cz, int cy, int cx)
{
	const std::string fileName = name+"/"+std::to_string(cz)+"/"+std::to_string(cy)+"/"+std::to_string(cx);

	FILE *f = fopen(fileName.c_str(),"rb");
	if (!f)
		return nullptr;   // chunks without a file are empty

	fseek(f,0,SEEK_END);
	const long size = ftell(f);
	fseek(f,0,SEEK_SET);
	std::vector<unsigned char> compressed(size>0 ? size : 0);
	const bool readOk = size>0 && fread(compressed.data(),1,size,f)==(size_t)size;
	fclose(f);

	// Reused by each thread
	static thread_local std::vector<unsigned char> voxels;
	voxels.resize(CHUNK_BYTES);
	int decompressed = -1;
	if (readOk)
	{
		// (not BLOSC2_DPARAMS_DEFAULTS, which can be a variable that can't be imported from a Windows DLL)
		blosc2_dparams params;
		memset(&params,0,sizeof(params));
		params.nthreads = 1;
		blosc2_context *ctx = blosc2_create_dctx(params);
		if (ctx)
		{
			decompressed = blosc2_decompress_ctx(ctx,compressed.data(),(int)size,voxels.data(),(int)CHUNK_BYTES);
			blosc2_free_ctx(ctx);
		}
	}
	if (decompressed != (int)CHUNK_BYTES)
	{
		fprintf(stderr,"ERROR: unable to read zarr chunk %s\n",fileName.c_str());
		exit(1);
	}

	std::call_once(checked,[&]{ CheckAgainstZarr1(cz,cy,cx,voxels); });
	return PackChunk(voxels);
}

void VolumeCache::CheckAgainstZarr1(int cz, int cy, int cx, const std::vector<unsigned char> &data)
{
	ZARR_1 *z = ZARROpen_1(name.c_str());
	if (!z)
	{
		fprintf(stderr,"ERROR: not enough memory to open %s\n",name.c_str());
		exit(1);
	}
	bool same = true;
	std::vector<unsigned char> row(CHUNK_X);
	for(int i = 0; i<CHUNK_Z && same; i++)
	for(int j = 0; j<CHUNK_Y && same; j++)
	{
		ZARRReadN_1(z,cz*CHUNK_Z+i,cy*CHUNK_Y+j,cx*CHUNK_X,CHUNK_X,row.data());
		same = memcmp(row.data(),data.data()+((size_t)i*CHUNK_Y+j)*CHUNK_X,CHUNK_X)==0;
	}
	ZARRClose_1(z);
	if (!same)
	{
		fprintf(stderr,"ERROR: volume_cache.cpp and zarr_1.cpp read %s differently. Has zarr_1 been regenerated for another format?\n",name.c_str());
		exit(1);
	}
}

// Cut a chunk into bricks, packing them if possible
VolumeCache::ChunkData VolumeCache::PackChunk(const std::vector<unsigned char> &voxels)
{
	const int nz = CHUNK_Z/BRICK_SIZE, ny = CHUNK_Y/BRICK_SIZE, nx = CHUNK_X/BRICK_SIZE;
	auto out = std::make_shared<Bricks>();
	out->offset.assign(nz*ny*nx,-1);
	out->packed.assign(nz*ny*nx,1);

	std::vector<unsigned char> &data = out->data;
	data.reserve(CHUNK_BYTES/8);
	unsigned char bits[PACKED_BRICK_BYTES];
	const __m128i zero = _mm_setzero_si128(), full = _mm_set1_epi8((char)0xFF);

	for(int b = 0; b<nz*ny*nx; b++)
	{
		const unsigned char *from = voxels.data()+
			(((size_t)(b/(ny*nx))*CHUNK_Y+(b/nx)%ny)*CHUNK_X+b%nx)*BRICK_SIZE;
		__m128i any = zero, binary = full;
		unsigned char *to = bits;
		for(int z = 0; z<BRICK_SIZE; z++)
		for(int y = 0; y<BRICK_SIZE; y++)
		{
			const unsigned char *row = from+((size_t)z*CHUNK_Y+y)*CHUNK_X;
			for(int x = 0; x<BRICK_SIZE; x += 16, to += 2)
			{
				const __m128i v = _mm_loadu_si128((const __m128i *)(row+x));
				any = _mm_or_si128(any,v);
				binary = _mm_and_si128(binary,_mm_or_si128(_mm_cmpeq_epi8(v,zero),_mm_cmpeq_epi8(v,full)));
				const int mask = _mm_movemask_epi8(v);
				to[0] = (unsigned char)mask;
				to[1] = (unsigned char)(mask>>8);
			}
		}

		if (_mm_movemask_epi8(_mm_cmpeq_epi8(any,zero))==0xFFFF)
			continue;   // empty

		out->offset[b] = (int)data.size();
		if (_mm_movemask_epi8(binary)==0xFFFF)
			data.insert(data.end(),bits,bits+PACKED_BRICK_BYTES);
		else
		{
			out->packed[b] = 0;
			for(int z = 0; z<BRICK_SIZE; z++)
			for(int y = 0; y<BRICK_SIZE; y++)
			{
				const unsigned char *row = from+((size_t)z*CHUNK_Y+y)*CHUNK_X;
				data.insert(data.end(),row,row+BRICK_SIZE);
			}
		}
	}
	data.shrink_to_fit();
	return out;
}

static int BrickInChunk(int bz, int by, int bx)
{
	const int nz = CHUNK_Z/BRICK_SIZE, ny = CHUNK_Y/BRICK_SIZE, nx = CHUNK_X/BRICK_SIZE;
	return ((bz%nz)*ny+by%ny)*nx+bx%nx;
}

VolumeCache::Brick VolumeCache::GetBrick(int page, const ChunkData &data)
{
	Brick out;
	out.page = page;
	out.packed = true;
	if (data)
	{
		int bz,by,bx;
		PageToBrick(page,bz,by,bx);
		const int b = BrickInChunk(bz,by,bx);
		out.packed = data->packed[b] != 0;
		// Points into the chunk's data, and keeps it in memory for as long as it is needed
		if (data->offset[b]>=0)
			out.voxels = std::shared_ptr<const unsigned char>(data,data->data.data()+data->offset[b]);
	}
	return out;
}

unsigned char VolumeCache::Voxel(int x, int y, int z, bool *chunkPacked)
{
	if (chunkPacked)
		*chunkPacked = true;
	if (x<0 || y<0 || z<0 || x>=BRICKS_X*BRICK_SIZE || y>=BRICKS_Y*BRICK_SIZE || z>=BRICKS_Z*BRICK_SIZE)
		return 0;

	const long long key = ChunkKey(z/CHUNK_Z,y/CHUNK_Y,x/CHUNK_X);
	const int page = ((z/BRICK_SIZE)*BRICKS_Y+y/BRICK_SIZE)*BRICKS_X+x/BRICK_SIZE;

	std::unique_lock<std::mutex> lock(m);
	while(true)
	{
		auto it = chunks.find(key);
		if (it != chunks.end() && it->second.loaded)
		{
			const ChunkData &data = it->second.data;
			if (!data)
				return 0;
			if (chunkPacked)
				for(char p : data->packed)
					*chunkPacked = *chunkPacked && p;
			const int b = BrickInChunk(z/BRICK_SIZE,y/BRICK_SIZE,x/BRICK_SIZE);
			if (data->offset[b]<0)
				return 0;
			const unsigned char *voxels = data->data.data()+data->offset[b];
			const int o = ((z%BRICK_SIZE)*BRICK_SIZE+y%BRICK_SIZE)*BRICK_SIZE+x%BRICK_SIZE;
			return data->packed[b] ? (((voxels[o/8]>>(o%8))&1) ? 255 : 0) : voxels[o];
		}
		if (it == chunks.end())
		{
			// The brick will be needed soon anyway
			urgentQueue.push_back(page);
			work.notify_one();
		}
		chunkCv.wait_for(lock,std::chrono::milliseconds(50));
	}
}
