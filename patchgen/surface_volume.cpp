// zarr_1.h includes blosc2.h, which includes windows.h on Windows. Without this, windows.h defines macros
// called min and max, which break std::min and std::max. It has to come before all includes.
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <thread>
#include <type_traits>

#include <emmintrin.h>

#include "surface_volume.h"
#include "calcvectorfield.h"
#include "vf_core.h"
#include "zarr_1.h"

namespace fs = std::filesystem;

static void Fail(const std::string &message)
{
	fprintf(stderr,"ERROR: %s\n",message.c_str());
	exit(1);
}

// Bit i of the result is set if v[i]==value, for 32 voxels
static uint32_t RowEquals(const unsigned char *v, unsigned char value)
{
	const __m128i want = _mm_set1_epi8((char)value);
	const uint32_t lo = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)v),want));
	const uint32_t hi = (uint32_t)_mm_movemask_epi8(_mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(v+16)),want));
	return lo|(hi<<16);
}

// ---------------------------------------------------------------------------------------------
// Reading the surface zarr
// ---------------------------------------------------------------------------------------------

// All reading is done by zarr_1.cpp, using nothing but ZARROpen_1, ZARRReadN_1 and ZARRClose_1, so that it goes
// on working if zarr_1 is regenerated for a zarr with other chunks, compression, file names or data type.
// zarr_1.h is only used to find out the size of the chunks, because it is quickest to read whole chunks.

typedef std::remove_reference<decltype(((ZARR_1 *)0)->buffers)>::type ZarrBuffers;   // [buffer][z][y][x]
static const int SOURCE_CHUNK_Z = (int)std::extent<ZarrBuffers,1>::value;
static const int SOURCE_CHUNK_Y = (int)std::extent<ZarrBuffers,2>::value;
static const int SOURCE_CHUNK_X = (int)std::extent<ZarrBuffers,3>::value;

// The surface is read in blocks: the same as chunks if possible, otherwise the next larger size that consists of whole bricks
static constexpr int WholeBricks(int n) { return (n+BRICK_SIZE-1)/BRICK_SIZE; }
static const int BLOCK_BRICKS_Z = WholeBricks(SOURCE_CHUNK_Z), BLOCK_BRICKS_Y = WholeBricks(SOURCE_CHUNK_Y), BLOCK_BRICKS_X = WholeBricks(SOURCE_CHUNK_X);

class SurfaceReader
{
	public:
		explicit SurfaceReader(const std::string &name_) : name(name_), zarr(NULL) {}
		~SurfaceReader()
		{
			// Doesn't write anything, because nothing was changed
			if (zarr) ZARRClose_1(zarr);
		}
		SurfaceReader(const SurfaceReader &) = delete;
		SurfaceReader &operator=(const SurfaceReader &) = delete;

		// Read a block of nz*ny*nx bricks, starting at brick bz0,by0,bx0, and pack them to 1 bit per voxel.
		// bits has WORDS_PER_BRICK words per brick, in the order z,y,x. any is set to whether each brick has any surface.
		void ReadBlock(int bz0, int by0, int bx0, int nz, int ny, int nx, std::vector<uint32_t> &bits, std::vector<char> &any)
		{
			if (!zarr)
				zarr = ZARROpen_1(name.c_str());

			bits.resize((size_t)nz*ny*nx*WORDS_PER_BRICK);
			any.assign((size_t)nz*ny*nx,0);
			row.resize((size_t)nx*BRICK_SIZE);

			const int x0 = bx0*BRICK_SIZE;
			for(int z = 0; z<nz*BRICK_SIZE; z++)
			for(int y = 0; y<ny*BRICK_SIZE; y++)
			{
				// Read a whole row at once. ZARRReadN_1 can't go beyond the end of a chunk.
				for(int x = 0; x<nx*BRICK_SIZE; )
				{
					const int n = std::min(nx*BRICK_SIZE-x,SOURCE_CHUNK_X-(x0+x)%SOURCE_CHUNK_X);
					ZARRReadN_1(zarr,bz0*BRICK_SIZE+z,by0*BRICK_SIZE+y,x0+x,n,row.data()+x);
					x += n;
				}
				for(int b = 0; b<nx; b++)
				{
					uint32_t other;
					const uint32_t set = Pack(row.data()+b*BRICK_SIZE,other);
					if (other)
						Fail("the surface zarr must only have the values 0 and 255, but there are others near x,y,z = "+
						     std::to_string(x0+b*BRICK_SIZE)+","+std::to_string(by0*BRICK_SIZE+y)+","+std::to_string(bz0*BRICK_SIZE+z));
					const size_t brick = ((size_t)(z/BRICK_SIZE)*ny+y/BRICK_SIZE)*nx+b;
					bits[brick*WORDS_PER_BRICK+(z%BRICK_SIZE)*BRICK_SIZE+y%BRICK_SIZE] = set;
					if (set) any[brick] = 1;
				}
			}
		}

		static constexpr int WORDS_PER_BRICK = BRICK_BYTES/4;

	private:
		// 32 voxels to bits: which are 255, and which are neither 0 nor 255. The fast version is for 1 byte per voxel.
		static uint32_t Pack(const unsigned char *v, uint32_t &other)
		{
			const uint32_t set = RowEquals(v,255);
			other = ~(set|RowEquals(v,0));
			return set;
		}
		template <class T> static uint32_t Pack(const T *v, uint32_t &other)
		{
			uint32_t set = 0;
			other = 0;
			for(int x = 0; x<BRICK_SIZE; x++)
			{
				set |= (uint32_t)(v[x]==255)<<x;
				other |= (uint32_t)(v[x]!=255 && v[x]!=0)<<x;
			}
			return set;
		}

		const std::string name;
		std::vector<ZARRType_1> row;
		ZARR_1 *zarr;
};

// ---------------------------------------------------------------------------------------------
// Chunks of the visited zarr
// ---------------------------------------------------------------------------------------------

// These have nothing to do with zarr_1: the visited zarr always has the same format, whatever the surface zarr is like

static const int CHUNK = VISITED_CHUNK_BRICKS*BRICK_SIZE;
static const size_t CHUNK_BYTES = (size_t)CHUNK*CHUNK*CHUNK;

static std::string ChunkFile(const std::string &zarr, int cz, int cy, int cx)
{
	return zarr+"/"+std::to_string(cz)+"/"+std::to_string(cy)+"/"+std::to_string(cx);
}

// Returns false if there is no file, which means that the chunk is empty. Exits if it can't be read.
static bool ReadChunk(const std::string &fileName, std::vector<unsigned char> &voxels)
{
	FILE *f = fopen(fileName.c_str(),"rb");
	if (!f)
		return false;

	fseek(f,0,SEEK_END);
	const long size = ftell(f);
	fseek(f,0,SEEK_SET);
	std::vector<unsigned char> compressed(size>0 ? size : 0);
	const bool readOk = size>0 && fread(compressed.data(),1,size,f)==(size_t)size;
	fclose(f);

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
		Fail("unable to read zarr chunk "+fileName);
	return true;
}

static bool WriteChunk(const std::string &fileName, const std::vector<unsigned char> &voxels)
{
	std::vector<unsigned char> compressed(CHUNK_BYTES+BLOSC2_MAX_OVERHEAD);
	blosc2_cparams params;
	memset(&params,0,sizeof(params));
	params.compcode = BLOSC_ZSTD;
	params.clevel = 1;
	params.typesize = 1;
	params.nthreads = 1;
	params.splitmode = BLOSC_FORWARD_COMPAT_SPLIT;
	params.filters[BLOSC2_MAX_FILTERS-1] = BLOSC_SHUFFLE;
	blosc2_context *ctx = blosc2_create_cctx(params);
	const int size = ctx ? blosc2_compress_ctx(ctx,voxels.data(),(int)CHUNK_BYTES,compressed.data(),(int)compressed.size()) : -1;
	if (ctx) blosc2_free_ctx(ctx);
	if (size<=0)
		return false;

	// Use a temporary name, so that a crash can't leave an incomplete chunk behind
	const std::string tmpName = fileName+".tmp";
	FILE *f = fopen(tmpName.c_str(),"wb");
	if (!f)
		return false;
	bool ok = fwrite(compressed.data(),1,size,f)==(size_t)size;
	ok = fclose(f)==0 && ok;
	std::error_code ec;
	if (ok)
		fs::rename(tmpName,fileName,ec);
	return ok && !ec;
}

static bool WriteMetadata(const std::string &zarr)
{
	FILE *f = fopen((zarr+"/.zarray").c_str(),"w");
	if (!f)
		return false;
	const bool ok = fprintf(f,"{\n  \"zarr_format\": 2,\n  \"shape\": [%d, %d, %d],\n  \"chunks\": [%d, %d, %d],\n  \"dtype\": \"|u1\",\n"
	                          "  \"compressor\": {\"id\": \"blosc\", \"cname\": \"zstd\", \"clevel\": 1, \"shuffle\": 1, \"blocksize\": 0},\n"
	                          "  \"fill_value\": 0,\n  \"filters\": null,\n  \"order\": \"C\",\n  \"dimension_separator\": \"/\"\n}\n",
	                        VOL_OFFSET_Z+VOL_SIZE_Z,VOL_OFFSET_Y+VOL_SIZE_Y,VOL_OFFSET_X+VOL_SIZE_X,CHUNK,CHUNK,CHUNK)>0;
	return fclose(f)==0 && ok;
}

// Call f(i) for i = 0..n-1, using several threads
static void ParallelFor(int n, int numThreads, const std::function<void(int)> &f)
{
	std::atomic<int> next(0);
	std::vector<std::thread> threads;
	for(int t = 0; t<numThreads; t++)
		threads.emplace_back([&]
		{
			for(int i = next++; i<n; i = next++)
				f(i);
		});
	for(std::thread &t : threads)
		t.join();
}

// Start of row z,y of a brick in a chunk of the visited zarr
static size_t RowInChunk(int page, int z, int y)
{
	const int bz = page/(BRICKS_X*BRICKS_Y), by = (page/BRICKS_X)%BRICKS_Y, bx = page%BRICKS_X;
	return ((size_t)((bz%VISITED_CHUNK_BRICKS)*BRICK_SIZE+z)*CHUNK+((by%VISITED_CHUNK_BRICKS)*BRICK_SIZE+y))*CHUNK+(bx%VISITED_CHUNK_BRICKS)*BRICK_SIZE;
}

static int CountBits(uint32_t v)
{
	v -= (v>>1)&0x55555555u;
	v = (v&0x33333333u)+((v>>2)&0x33333333u);
	return (int)((((v+(v>>4))&0x0F0F0F0Fu)*0x01010101u)>>24);
}

// ---------------------------------------------------------------------------------------------
// Ball
// ---------------------------------------------------------------------------------------------

Ball::Ball(float distance_) : distance(distance_)
{
	const int r = (int)std::ceil(distance)+1;
	for(int q = 0; q<Q*Q*Q; q++)
	{
		const float fx = (q%Q+0.5f)/Q, fy = ((q/Q)%Q+0.5f)/Q, fz = (q/(Q*Q)+0.5f)/Q;
		for(int dz = -r; dz<=r; dz++)
		for(int dy = -r; dy<=r; dy++)
		{
			Row row = {dy,dz,-r,0};
			for(int dx = -r; dx<=r; dx++)
			{
				const float x = dx+0.5f-fx, y = dy+0.5f-fy, z = dz+0.5f-fz;
				if (x*x+y*y+z*z<=distance*distance)
					row.bits |= 1u<<(dx+r);
			}
			if (row.bits)
				rows[q].push_back(row);
		}
	}
}

const std::vector<Ball::Row> &Ball::Rows(const Vec3 &p) const
{
	const int qx = std::min((int)((p.x-std::floor(p.x))*Q),Q-1);
	const int qy = std::min((int)((p.y-std::floor(p.y))*Q),Q-1);
	const int qz = std::min((int)((p.z-std::floor(p.z))*Q),Q-1);
	return rows[(qz*Q+qy)*Q+qx];
}

// ---------------------------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------------------------

static_assert((long long)BRICKS_X*BRICKS_Y*BRICKS_Z<2147483647LL,"The volume is too big");
static_assert(VOL_OFFSET_X+VOL_SIZE_X<=65535 && VOL_OFFSET_Y+VOL_SIZE_Y<=65535 && VOL_OFFSET_Z+VOL_SIZE_Z<=65535,"Coordinates can't be more than 65535");

SurfaceVolume::SurfaceVolume(const std::string &surfaceZarr_, const std::string &visitedZarr_) :
	surfaceZarr(surfaceZarr_), visitedZarr(visitedZarr_), unloadedTotals(NUM_LAYERS), brickOfPage(NUM_PAGES,-1)
{
	blosc2_init();   // so that threads don't try to do this at the same time
	sorted.resize(SORTED_DIST_SIZE*7);
	MakeSortedDistances(reinterpret_cast<float (*)[7]>(sorted.data()));
}

size_t SurfaceVolume::ReaderBytes(void)
{
	return sizeof(ZARR_1);
}

// Reads bricks with several threads. Each has its own SurfaceReader, which is kept for the next layers.
class SurfaceVolume::Loader
{
	public:
		Loader(const std::string &surfaceZarr, int numThreads)
		{
			for(int i = 0; i<numThreads; i++)
				readers.push_back(std::make_unique<SurfaceReader>(surfaceZarr));
		}
		std::vector<std::unique_ptr<SurfaceReader>> readers;
};

void SurfaceVolume::AddLayer(int number, Loader &loader)
{
	// Everything to read: blocks, cut off where the layer ends
	struct Block
	{
		int bz,by,bx,nz,ny,nx;
		std::unique_ptr<Brick[]> bricks;
		std::vector<int> pages;
	};
	std::vector<Block> blocks;
	const int z0 = number*VISITED_CHUNK_BRICKS, z1 = std::min(z0+VISITED_CHUNK_BRICKS,BRICKS_Z);
	for(int bz = z0; bz<z1; bz = (bz/BLOCK_BRICKS_Z+1)*BLOCK_BRICKS_Z)
	for(int by = 0; by<BRICKS_Y; by += BLOCK_BRICKS_Y)
	for(int bx = 0; bx<BRICKS_X; bx += BLOCK_BRICKS_X)
	{
		Block b;
		b.bz = bz; b.by = by; b.bx = bx;
		b.nz = std::min((bz/BLOCK_BRICKS_Z+1)*BLOCK_BRICKS_Z,z1)-bz;
		b.ny = std::min(BLOCK_BRICKS_Y,BRICKS_Y-by);
		b.nx = std::min(BLOCK_BRICKS_X,BRICKS_X-bx);
		blocks.push_back(std::move(b));
	}

	std::atomic<int> next(0);
	auto work = [&](SurfaceReader &reader)
	{
		std::vector<uint32_t> bits;
		std::vector<char> any;
		for(int i = next++; i<(int)blocks.size(); i = next++)
		{
			Block &block = blocks[i];
			reader.ReadBlock(block.bz,block.by,block.bx,block.nz,block.ny,block.nx,bits,any);
			std::vector<int> source;
			for(int b = 0; b<block.nz*block.ny*block.nx; b++)
				if (any[b])
				{
					block.pages.push_back(((block.bz+b/(block.ny*block.nx))*BRICKS_Y+block.by+(b/block.nx)%block.ny)*BRICKS_X+block.bx+b%block.nx);
					source.push_back(b);
				}
			if (source.empty()) continue;

			block.bricks.reset(new Brick[source.size()]);
			for(size_t k = 0; k<source.size(); k++)
			{
				Brick &b = block.bricks[k];
				const int page = block.pages[k];
				const int bz = page/(BRICKS_X*BRICKS_Y), by = (page/BRICKS_X)%BRICKS_Y, bx = page%BRICKS_X;
				for(int w = 0; w<WORDS; w++)
				{
					const uint32_t set = bits[(size_t)source[k]*WORDS+w];
					b.surface[w] = set;
					b.visited[w].store(0,std::memory_order_relaxed);

					// Patches can't be started near the edges of the volume
					const int margin = 9;
					const int z = bz*BRICK_SIZE+w/BRICK_SIZE-VOL_OFFSET_Z, y = by*BRICK_SIZE+w%BRICK_SIZE-VOL_OFFSET_Y, x0 = bx*BRICK_SIZE-VOL_OFFSET_X;
					uint32_t open = 0;
					if (z>=margin && z<VOL_SIZE_Z-margin && y>=margin && y<VOL_SIZE_Y-margin)
					{
						open = set;
						if (x0<margin || x0+BRICK_SIZE>VOL_SIZE_X-margin)
							for(int x = 0; x<BRICK_SIZE; x++)
								if (x0+x<margin || x0+x>=VOL_SIZE_X-margin)
									open &= ~(1u<<x);
					}
					b.open[w].store(open,std::memory_order_relaxed);
				}
			}
		}
	};
	std::vector<std::thread> threads;
	for(auto &reader : loader.readers)
		threads.emplace_back(work,std::ref(*reader));
	for(std::thread &t : threads)
		t.join();

	Layer &layer = layers[number];
	std::map<std::pair<int,int>,ChunkInfo *> chunkAt;
	for(Block &block : blocks)
	{
		if (block.pages.empty()) continue;
		for(size_t k = 0; k<block.pages.size(); k++)
		{
			// Which chunk of the visited zarr is it in?
			const int page = block.pages[k];
			const int cy = (page/BRICKS_X)%BRICKS_Y/VISITED_CHUNK_BRICKS, cx = page%BRICKS_X/VISITED_CHUNK_BRICKS;
			ChunkInfo *&c = chunkAt[{cy,cx}];
			if (!c)
			{
				layer.chunks.push_back(std::make_unique<ChunkInfo>());
				c = layer.chunks.back().get();
				c->cz = number; c->cy = cy; c->cx = cx;
			}
			c->bricks.push_back((int)layer.bricks.size());   // MakeTables turns this into a number for all layers
			layer.bricks.push_back({page,&block.bricks[k]});
		}
		layer.storage.push_back(std::move(block.bricks));
	}
	layer.firstBrick = 0;
	LoadVisited(layer,(int)loader.readers.size());
}

SurfaceVolume::Totals SurfaceVolume::CountLayer(const Layer &layer)
{
	Totals t;
	for(auto &b : layer.bricks)
		for(int w = 0; w<WORDS; w++)
		{
			t.surface += CountBits(b.second->surface[w]);
			t.visited += CountBits(b.second->visited[w].load(std::memory_order_relaxed));
			t.open += CountBits(b.second->open[w].load(std::memory_order_relaxed));
		}
	return t;
}

SurfaceVolume::Totals SurfaceVolume::GetTotals(int firstLayer, int endLayer) const
{
	Totals total;
	for(int i = firstLayer; i<endLayer; i++)
	{
		const auto found = layers.find(i);
		const Totals t = found==layers.end() ? unloadedTotals[i] : CountLayer(found->second);
		total.surface += t.surface;
		total.visited += t.visited;
		total.open += t.open;
	}
	return total;
}

size_t SurfaceVolume::MemoryBytesPerLayer(void) const
{
	size_t largest = 0;
	for(auto &l : layers)
		largest = std::max(largest,l.second.bricks.size()*sizeof(Brick));
	return largest;
}

bool SurfaceVolume::MoveWindow(int coreStart_, size_t maxBytes, int numThreads, const std::atomic<bool> &stop)
{
	const int first = std::max(coreStart_-OVERLAP_LAYERS,0);

	// Forget the layers that are no longer needed
	while(!layers.empty() && layers.begin()->first<first)
	{
		Layer &layer = layers.begin()->second;
		unloadedTotals[layers.begin()->first] = CountLayer(layer);
		for(auto &b : layer.bricks)
			brickOfPage[b.first] = -1;
		layers.erase(layers.begin());
	}

	size_t bytes = 0, largest = 0;
	for(auto &l : layers)
	{
		const size_t b = l.second.bricks.size()*sizeof(Brick);
		bytes += b;
		largest = std::max(largest,b);
	}

	int next = layers.empty() ? first : LoadedEnd();
	{
		Loader loader(surfaceZarr,numThreads);
		for(; next<NUM_LAYERS && !stop; next++)
		{
			// The next layer will probably be about as big as the others
			if (bytes+largest+largest/10>maxBytes)
				break;
			AddLayer(next,loader);
			const size_t b = layers[next].bricks.size()*sizeof(Brick);
			bytes += b;
			largest = std::max(largest,b);
			if ((next+1)%10==0 || next+1==NUM_LAYERS)
				fprintf(stderr,"Loading surface: z = %d of %d\n",std::min((next+1)*LAYER_SIZE,VOL_OFFSET_Z+VOL_SIZE_Z),VOL_OFFSET_Z+VOL_SIZE_Z);   // stdout may be going to a file
		}
	}

	coreStart = coreStart_;
	coreEnd = next==NUM_LAYERS ? NUM_LAYERS : next-OVERLAP_LAYERS;
	if (stop || coreEnd<=coreStart)
	{
		coreEnd = coreStart;
		return false;
	}
	MakeTables();
	return true;
}

void SurfaceVolume::MakeTables(void)
{
	chunks.clear();
	pageOfBrick.clear();
	brick.clear();
	chunkOfBrick.clear();
	isCore.clear();
	coreSurface = 0;
	size_t visited = 0;

	std::vector<int64_t> open;
	for(auto &l : layers)
	{
		Layer &layer = l.second;
		const bool core = l.first>=coreStart && l.first<coreEnd;
		const int firstBrick = (int)brick.size();
		for(auto &b : layer.bricks)
		{
			int64_t n = 0;
			if (core)
				for(int w = 0; w<WORDS; w++)
				{
					coreSurface += CountBits(b.second->surface[w]);
					visited += CountBits(b.second->visited[w].load(std::memory_order_relaxed));
					n += CountBits(b.second->open[w].load(std::memory_order_relaxed));
				}
			brickOfPage[b.first] = (int)brick.size();
			pageOfBrick.push_back(b.first);
			brick.push_back(b.second);
			isCore.push_back(core);
			open.push_back(n);
		}
		chunkOfBrick.resize(brick.size());
		for(auto &c : layer.chunks)
		{
			for(int &b : c->bricks)
			{
				b += firstBrick-layer.firstBrick;
				chunkOfBrick[b] = (int)chunks.size();
			}
			chunks.push_back(c.get());
		}
		layer.firstBrick = firstBrick;
	}
	coreVisited = visited;

	std::lock_guard<std::mutex> lock(openMutex);
	openTotal = 0;
	openTree.assign(brick.size()+1,0);
	for(size_t i = 1; i<openTree.size(); i++)
	{
		openTotal += open[i-1];
		openTree[i] += open[i-1];
		const size_t parent = i+(i&(~i+1));
		if (parent<openTree.size())
			openTree[parent] += openTree[i];
	}
	treeTop = 1;
	while(treeTop*2<=(int)brick.size())
		treeTop *= 2;
}

const unsigned char *SurfaceVolume::BrickVoxels(int page) const
{
	const int b = brickOfPage[page];
	return b<0 ? NULL : reinterpret_cast<const unsigned char *>(brick[b]->surface);
}

bool SurfaceVolume::IsSurface(int x, int y, int z) const
{
	if (x<0 || y<0 || z<0 || x>=BRICKS_X*BRICK_SIZE || y>=BRICKS_Y*BRICK_SIZE || z>=BRICKS_Z*BRICK_SIZE)
		return false;
	const int b = brickOfPage[((z/BRICK_SIZE)*BRICKS_Y+y/BRICK_SIZE)*BRICKS_X+x/BRICK_SIZE];
	return b>=0 && ((brick[b]->surface[(z%BRICK_SIZE)*BRICK_SIZE+y%BRICK_SIZE]>>(x%BRICK_SIZE))&1);
}

// ---------------------------------------------------------------------------------------------
// Open voxels
// ---------------------------------------------------------------------------------------------

void SurfaceVolume::ChangeOpenCount(const std::vector<std::pair<int,int>> &changes)
{
	std::lock_guard<std::mutex> lock(openMutex);
	for(auto &c : changes)
	{
		if (!isCore[c.first]) continue;
		openTotal += c.second;
		for(int i = c.first+1; i<(int)openTree.size(); i += i&-i)
			openTree[i] += c.second;
	}
}

size_t SurfaceVolume::OpenVoxels(void)
{
	std::lock_guard<std::mutex> lock(openMutex);
	return (size_t)openTotal;
}

bool SurfaceVolume::PickOpenVoxel(std::mt19937_64 &random, int &x, int &y, int &z)
{
	while(true)
	{
		int b = 0;
		int64_t n;
		{
			std::lock_guard<std::mutex> lock(openMutex);
			if (openTotal<=0)
				return false;
			// Find the brick that has open voxel number n
			n = (int64_t)(random()%(uint64_t)openTotal);
			for(int step = treeTop; step; step /= 2)
				if (b+step<(int)openTree.size() && openTree[b+step]<=n)
				{
					b += step;
					n -= openTree[b];
				}
		}
		if (b>=(int)brick.size())
			continue;

		for(int w = 0; w<WORDS; w++)
		{
			uint32_t bits = brick[b]->open[w].load(std::memory_order_relaxed);
			const int c = CountBits(bits);
			if (n>=c)
			{
				n -= c;
				continue;
			}
			for(; n>0; n--)
				bits &= bits-1;
			int bit = 0;
			while(!((bits>>bit)&1))
				bit++;
			const int page = pageOfBrick[b];
			x = (page%BRICKS_X)*BRICK_SIZE+bit;
			y = ((page/BRICKS_X)%BRICKS_Y)*BRICK_SIZE+w%BRICK_SIZE;
			z = page/(BRICKS_X*BRICKS_Y)*BRICK_SIZE+w/BRICK_SIZE;
			return true;
		}
		// Another thread has just marked voxels in this brick, but hasn't updated the count yet: try again
		std::this_thread::yield();
	}
}

float SurfaceVolume::VisitedFraction(int x, int y, int z, const Ball &ball) const
{
	int total = 0, visited = 0;
	auto add = [&](int bx, int vy, int vz, uint32_t row)
	{
		if (!row || bx<0 || vy<0 || vz<0 || bx>=BRICKS_X || vy>=BRICKS_Y*BRICK_SIZE || vz>=BRICKS_Z*BRICK_SIZE) return;
		const int b = brickOfPage[((vz>>5)*BRICKS_Y+(vy>>5))*BRICKS_X+bx];
		if (b<0) return;
		const int w = (vz&31)*BRICK_SIZE+(vy&31);
		total += CountBits(brick[b]->surface[w]&row);
		visited += CountBits(brick[b]->visited[w].load(std::memory_order_relaxed)&row);
	};
	for(const Ball::Row &r : ball.Rows(Vec3(x+0.5f,y+0.5f,z+0.5f)))
	{
		const int vx = x+r.dx, shift = vx&31;
		add(vx>>5,y+r.dy,z+r.dz,r.bits<<shift);
		if (shift) add((vx>>5)+1,y+r.dy,z+r.dz,r.bits>>(32-shift));
	}
	return total ? (float)visited/total : 0;
}

// ---------------------------------------------------------------------------------------------
// Marking
// ---------------------------------------------------------------------------------------------

void SurfaceVolume::MarkMesh(const std::vector<patchPoint> &points, const Ball &ball, MarkType type)
{
	if (points.empty()) return;

	// The bricks that the patch could affect
	const float reach = ball.distance+1;
	float lo[3] = {1e9f,1e9f,1e9f}, hi[3] = {-1e9f,-1e9f,-1e9f};
	for(const patchPoint &p : points)
	{
		const float v[3] = {p.v.x,p.v.y,p.v.z};
		for(int k = 0; k<3; k++)
		{
			lo[k] = std::min(lo[k],v[k]-reach);
			hi[k] = std::max(hi[k],v[k]+reach);
		}
	}
	const int limit[3] = {BRICKS_X,BRICKS_Y,BRICKS_Z};
	int first[3],n[3];
	for(int k = 0; k<3; k++)
	{
		first[k] = std::max((int)std::floor(lo[k]/BRICK_SIZE),0);
		n[k] = std::min((int)std::floor(hi[k]/BRICK_SIZE),limit[k]-1)-first[k]+1;
		if (n[k]<=0) return;
	}

	// Collect everything in a copy that belongs to this thread, and combine it with the shared data at the end
	enum { UNKNOWN = -1, EMPTY = -2 };
	static thread_local std::vector<int> localIndex;
	static thread_local std::vector<uint32_t> bits;
	static thread_local std::vector<int> bricks;
	localIndex.assign((size_t)n[0]*n[1]*n[2],UNKNOWN);
	bits.clear();
	bricks.clear();

	auto indexOf = [&](int bx, int by, int bz) -> int
	{
		const int ix = bx-first[0], iy = by-first[1], iz = bz-first[2];
		if (ix<0 || iy<0 || iz<0 || ix>=n[0] || iy>=n[1] || iz>=n[2]) return EMPTY;
		int &l = localIndex[((size_t)iz*n[1]+iy)*n[0]+ix];
		if (l==UNKNOWN)
		{
			const int b = brickOfPage[(bz*BRICKS_Y+by)*BRICKS_X+bx];
			if (b<0)
				l = EMPTY;
			else
			{
				l = (int)bricks.size();
				bricks.push_back(b);
				bits.resize(bits.size()+WORDS,0);
			}
		}
		return l;
	};

	const int radius = (int)std::ceil(ball.distance)+1;
	auto addBall = [&](const Vec3 &p)
	{
		if (!(p.x>-1e6f && p.x<1e6f && p.y>-1e6f && p.y<1e6f && p.z>-1e6f && p.z<1e6f)) return;
		const int x = (int)std::floor(p.x), y = (int)std::floor(p.y), z = (int)std::floor(p.z);
		// A ball is smaller than a brick, so it touches no more than 2 bricks in each direction. Look them up
		// first (which can move 'bits'), then get the pointers.
		const int bx0 = (x-radius)>>5, by0 = (y-radius)>>5, bz0 = (z-radius)>>5;
		int index[8];
		for(int k = 0; k<8; k++)
		{
			const int bx = bx0+(k&1), by = by0+((k>>1)&1), bz = bz0+(k>>2);
			const bool used = bx<=(x+radius)>>5 && by<=(y+radius)>>5 && bz<=(z+radius)>>5;
			index[k] = used ? indexOf(bx,by,bz) : EMPTY;
		}
		uint32_t *to[8];
		bool any = false;
		for(int k = 0; k<8; k++)
		{
			to[k] = index[k]==EMPTY ? NULL : bits.data()+(size_t)index[k]*WORDS;
			any = any || to[k];
		}
		if (!any) return;

		for(const Ball::Row &r : ball.Rows(p))
		{
			const int vx = x+r.dx, vy = y+r.dy, vz = z+r.dz;
			const int shift = vx&31, w = (vz&31)*BRICK_SIZE+(vy&31);
			const int k = ((vz>>5)-bz0)*4+((vy>>5)-by0)*2+((vx>>5)-bx0);
			if (to[k])
				to[k][w] |= r.bits<<shift;
			const uint32_t rest = shift ? r.bits>>(32-shift) : 0;
			if (rest && to[k+1])
				to[k+1][w] |= rest;
		}
	};

	// The mesh, with extra points in between so that they are no more than about 1.5 voxels apart
	static thread_local std::vector<const Vec3 *> grid;
	grid.assign((SHEET_SIZE+1)*(SHEET_SIZE+1),NULL);
	auto cell = [&](const patchPoint &p) { return ((int)p.x+SHEET_SIZE/2)*(SHEET_SIZE+1)+(int)p.y+SHEET_SIZE/2; };
	for(const patchPoint &p : points)
		grid[cell(p)] = &p.v;
	const int parts = std::max((int)std::ceil(QUADMESH_SIZE/1.5f),1);
	for(const patchPoint &p : points)
	{
		const Vec3 *x1 = grid[cell(p)+SHEET_SIZE+1], *y1 = grid[cell(p)+1], *xy1 = grid[cell(p)+SHEET_SIZE+2];
		const bool full = x1 && y1 && xy1;
		for(int i = 0; i<parts; i++)
		for(int j = 0; j<parts; j++)
		{
			const float u = (float)i/parts, v = (float)j/parts;
			if (i && j)
			{
				if (full)
					addBall((p.v*(1-u)+*x1*u)*(1-v)+(*y1*(1-u)+*xy1*u)*v);
			}
			else if (i)
			{
				if (x1) addBall(p.v*(1-u)+*x1*u);
			}
			else if (j)
			{
				if (y1) addBall(p.v*(1-v)+*y1*v);
			}
			else
				addBall(p.v);
		}
	}

	std::vector<std::pair<int,int>> changes;
	size_t addedCore = 0, addedAll = 0;
	for(size_t l = 0; l<bricks.size(); l++)
	{
		Brick &b = *brick[bricks[l]];
		int closed = 0, added = 0;
		for(int w = 0; w<WORDS; w++)
		{
			const uint32_t mark = bits[l*WORDS+w]&b.surface[w];
			if (!mark) continue;
			if (type==VISITED && (mark&~b.visited[w].load(std::memory_order_relaxed)))
				added += CountBits(mark&~b.visited[w].fetch_or(mark,std::memory_order_relaxed));
			if (mark&b.open[w].load(std::memory_order_relaxed))
				closed += CountBits(mark&b.open[w].fetch_and(~mark,std::memory_order_relaxed));
		}
		if (closed)
			changes.push_back({bricks[l],-closed});
		addedAll += added;
		if (isCore[bricks[l]])
			addedCore += added;
		if (closed || added)
			chunks[chunkOfBrick[bricks[l]]]->changed = true;
	}
	newlyVisited += addedAll;
	coreVisited += addedCore;
	ChangeOpenCount(changes);
}

// ---------------------------------------------------------------------------------------------
// Visited zarr
// ---------------------------------------------------------------------------------------------

// Called before the layer is included in the tables
void SurfaceVolume::LoadVisited(Layer &layer, int numThreads)
{
	ParallelFor((int)layer.chunks.size(),numThreads,[&](int i)
	{
		static thread_local std::vector<unsigned char> voxels;
		const ChunkInfo &c = *layer.chunks[i];
		if (!ReadChunk(ChunkFile(visitedZarr,c.cz,c.cy,c.cx),voxels))
			return;

		for(int number : c.bricks)
		{
			Brick &b = *layer.bricks[number].second;
			for(int w = 0; w<WORDS; w++)
			{
				const unsigned char *row = voxels.data()+RowInChunk(layer.bricks[number].first,w/BRICK_SIZE,w%BRICK_SIZE);
				const uint32_t v = RowEquals(row,VISITED_VALUE)&b.surface[w];
				b.visited[w].fetch_or(v,std::memory_order_relaxed);
				b.open[w].fetch_and(~(v|RowEquals(row,TRIED_VALUE)),std::memory_order_relaxed);
			}
		}
	});
}

bool SurfaceVolume::SaveVisited(int numThreads)
{
	std::error_code ec;
	fs::create_directories(visitedZarr,ec);
	if (!WriteMetadata(visitedZarr))
		return false;

	std::atomic<bool> ok(true);
	ParallelFor((int)chunks.size(),numThreads,[&](int i)
	{
		static thread_local std::vector<unsigned char> voxels;
		ChunkInfo &c = *chunks[i];
		if (!ok || !c.changed.exchange(false))
			return;

		voxels.assign(CHUNK_BYTES,0);
		for(int number : c.bricks)
		{
			Brick &b = *brick[number];
			for(int w = 0; w<WORDS; w++)
			{
				const uint32_t v = b.visited[w].load();
				const uint32_t tried = b.surface[w]&~v&~b.open[w].load();
				if (!(v|tried)) continue;
				unsigned char *row = voxels.data()+RowInChunk(pageOfBrick[number],w/BRICK_SIZE,w%BRICK_SIZE);
				for(int x = 0; x<BRICK_SIZE; x++)
					row[x] = ((v>>x)&1) ? VISITED_VALUE : (((tried>>x)&1) ? TRIED_VALUE : 0);
			}
		}

		std::error_code ec2;
		fs::create_directories(visitedZarr+"/"+std::to_string(c.cz)+"/"+std::to_string(c.cy),ec2);
		if (!WriteChunk(ChunkFile(visitedZarr,c.cz,c.cy,c.cx),voxels))
		{
			c.changed = true;
			ok = false;
		}
	});
	return ok;
}

// ---------------------------------------------------------------------------------------------
// Orientation
// ---------------------------------------------------------------------------------------------

// Largest eigenvalue of a symmetric matrix and its eigenvector, by Jacobi's method
static float LargestEigenvector(double a[3][3], Vec3 &out)
{
	double v[3][3] = {{1,0,0},{0,1,0},{0,0,1}};
	for(int sweep = 0; sweep<20; sweep++)
		for(int p = 0; p<2; p++)
		for(int q = p+1; q<3; q++)
		{
			if (std::fabs(a[p][q])<1e-12) continue;
			const double theta = 0.5*std::atan2(2*a[p][q],a[q][q]-a[p][p]);
			const double c = std::cos(theta), s = std::sin(theta);
			for(int k = 0; k<3; k++)
			{
				const double kp = a[k][p], kq = a[k][q];
				a[k][p] = c*kp-s*kq;
				a[k][q] = s*kp+c*kq;
			}
			for(int k = 0; k<3; k++)
			{
				const double pk = a[p][k], qk = a[q][k];
				a[p][k] = c*pk-s*qk;
				a[q][k] = s*pk+c*qk;
				const double vp = v[k][p], vq = v[k][q];
				v[k][p] = c*vp-s*vq;
				v[k][q] = s*vp+c*vq;
			}
		}
	int best = 0;
	for(int k = 1; k<3; k++)
		if (a[k][k]>a[best][best])
			best = k;
	out = Vec3((float)v[0][best],(float)v[1][best],(float)v[2][best]);
	return (float)a[best][best];
}

uint32_t SurfaceVolume::SurfaceRow(int x, int y, int z) const
{
	if (y<0 || z<0 || y>=BRICKS_Y*BRICK_SIZE || z>=BRICKS_Z*BRICK_SIZE)
		return 0;
	const int page = ((z>>5)*BRICKS_Y+(y>>5))*BRICKS_X, w = (z&31)*BRICK_SIZE+(y&31), bx = x>>5, shift = x&31;
	auto word = [&](int b) { return b>=0 && b<BRICKS_X && brickOfPage[page+b]>=0 ? brick[brickOfPage[page+b]]->surface[w] : 0u; };
	return shift ? (word(bx)>>shift)|(word(bx+1)<<(32-shift)) : word(bx);
}

SurfaceVolume::NormalResult SurfaceVolume::Normal(int x, int y, int z, Vec3 &normal) const
{
	// The vector field points towards the middle of the sheet from both sides, and vanishes in the middle, so
	// it can't be used at the voxel itself. Instead, look at all vectors in the neighbourhood, and find the
	// line that they are closest to, regardless of which way along it they point.
	static const int OFFSETS[7][3] = {{0,0,0},{4,0,0},{-4,0,0},{0,4,0},{0,-4,0},{0,0,4},{0,0,-4}};
	double sum[3][3] = {{0,0,0},{0,0,0},{0,0,0}};

	for(const int *o : OFFSETS)
	{
		unsigned char block[VFC_BLK3];
		uint32_t all = 0x1FF, any = 0;
		for(int i = 0; i<81; i++)
		{
			const uint32_t row = SurfaceRow(x+o[0]-4,y+o[1]+i%9-4,z+o[2]+i/9-4)&0x1FF;
			all &= row;
			any |= row;
			for(int k = 0; k<9; k++)
				block[i*9+k] = ((row>>k)&1) ? 255 : 0;
		}
		if (all==0x1FF || !any)
			continue;    // all voxels are the same, so all vectors are 0. These would take longest to work out.

		for(int i = 0; i<VFC_NWIN; i++)
		{
			float v[3];
			VfVoxel(block,i%5+2,(i/5)%5+2,i/25+2,sorted.data(),v);
			for(int j = 0; j<3; j++)
			for(int k = 0; k<3; k++)
				sum[j][k] += (double)v[j]*v[k];
		}
	}

	const double total = sum[0][0]+sum[1][1]+sum[2][2];
	if (total<1)
		return NORMAL_NO_EDGES;
	// If the vectors had no preferred direction this would be a third of the total
	return LargestEigenvector(sum,normal)>0.5*total ? NORMAL_OK : NORMAL_UNCLEAR;
}
