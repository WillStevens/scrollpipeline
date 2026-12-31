/*
  bad_patches - find patches whose 2D alignments are inconsistent with their 3D volume positions.

  Standalone version of the 'c' command of simpaper10.

  Usage: bad_patches <patch dir> <rel.csv> <badpatches.csv> <badpatchscores.csv>

  Inputs:
    <patch dir>  directory containing patch_<N>.bin files (packed float records: x,y,px,py,pz)
    <rel.csv>    rows of M,N,score,overlap,a,b,c,d,e,f,flipped (score and overlap are ignored)
                 (a b c / d e f) is the transform from patch M's x,y coords to patch N's

  Outputs:
    <badpatches.csv>       one bad patch number per line
    <badpatchscores.csv>   first patch, last patch, max distance - one row per sequence scored

  Build (needs parameters.h and vec3.h):
    cl  /O2 /std:c++17 /EHsc /W4 bad_patches.cpp
    g++ -O2 -std=c++17 -pthread -o bad_patches bad_patches.cpp
*/

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "parameters.h"
#include "vec3.h"

namespace fs = std::filesystem;

// Sequences of 2 patches up to this many patches are tested, one round per length
#define MAX_SEQUENCE_LENGTH 5

// Max number of threads used to load patches (more than the number of cores can help, because threads wait for the disk)
#define MAX_LOAD_THREADS 16

// Must be large enough for 2*(max radius)*(1+max patch sequence length). Points outside are ignored.
#define R_ARRAY_SIZE 1000

// Note: negative numbers are truncated towards zero (-3.7 -> -3), not rounded. Kept so that scores match simpaper10.
static inline int Round(float x)
{
	return (x-(int)x)<0.5 ? (int)x : (int)x+1;
}

// ------------------------------------------------------------
// Affine transforms
// ------------------------------------------------------------

/* a,b,c,d,e,f are the coeffs of the transform
   (Yx) = ( a b c ) (Xx)
   (Yy)   ( d e f ) (Xy)
   (1)    ( 0 0 1 ) (1)
*/
struct AffineTx
{
	float a=1, b=0, c=0, d=0, e=1, f=0;
};

static AffineTx Multiply(const AffineTx &m, const AffineTx &n)
{
	return AffineTx{m.a*n.a+m.b*n.d, m.a*n.b+m.b*n.e, m.a*n.c+m.b*n.f+m.c,
	                m.d*n.a+m.e*n.d, m.d*n.b+m.e*n.e, m.d*n.c+m.e*n.f+m.f};
}

// Only valid for a rotation + translation (same formula as AffineTxInverse in common_types.cpp)
static AffineTx Inverse(const AffineTx &t)
{
	return AffineTx{t.a, -t.b, -t.c*t.a+t.f*t.b,
	                -t.d, t.e, -t.f*t.a-t.c*t.b};
}

static bool IsRotation(const AffineTx &t)
{
	const float tol = 0.02f;
	return std::fabs(t.a-t.e)<tol && std::fabs(t.b+t.d)<tol && std::fabs(t.a*t.e-t.b*t.d-1.0f)<tol;
}

// ------------------------------------------------------------
// Patches
// ------------------------------------------------------------

struct PatchPoint
{
	float x, y;    // position within the patch
	Vec3 v;        // position in the volume
	Vec3 normal;   // zero if there weren't enough neighbours to calculate it
};

typedef std::vector<PatchPoint> Patch;   // points in order of x, then y
typedef std::map<int,Patch> PatchMap;

// Working memory for loading patches, reused from one patch to the next. One per thread.
struct LoadBuffers
{
	std::vector<float> data;
	std::vector<const PatchPoint*> grid;
};

static void CalcNormals(Patch &patch, std::vector<const PatchPoint*> &grid)
{
	if (patch.empty())
		return;

	int minx=(int)patch[0].x, maxx=minx, miny=(int)patch[0].y, maxy=miny;
	for(const PatchPoint &p : patch)
	{
		minx = std::min(minx,(int)p.x); maxx = std::max(maxx,(int)p.x);
		miny = std::min(miny,(int)p.y); maxy = std::max(maxy,(int)p.y);
	}

	const int w = maxx-minx+1, h = maxy-miny+1;
	grid.assign((size_t)w*h,nullptr);
	for(const PatchPoint &p : patch)
		grid[(size_t)((int)p.x-minx)*h+((int)p.y-miny)] = &p;

	auto at = [&](int x, int y) -> const PatchPoint*
	{
		return (x>=0 && x<w && y>=0 && y<h) ? grid[(size_t)x*h+y] : nullptr;
	};

	for(PatchPoint &p : patch)
	{
		const int x = (int)p.x-minx, y = (int)p.y-miny;
		const PatchPoint *left = at(x-1,y), *right = at(x+1,y), *down = at(x,y-1), *up = at(x,y+1);

		// Need at least one neighbour in each direction. If one of a pair is missing, use the point itself instead.
		if ((left || right) && (down || up))
		{
			const PatchPoint *centre = at(x,y);
			Vec3 v1 = (right?right:centre)->v - (left?left:centre)->v;
			Vec3 v2 = (up?up:centre)->v - (down?down:centre)->v;
			p.normal = Vec3::cross(v1,v2).normalized();
		}
	}
}

static bool ReadPatch(const fs::path &fileName, size_t bytes, Patch &patch, LoadBuffers &buffers)
{
	std::ifstream is(fileName,std::ios::binary);
	if (!is)
		return false;

	const size_t recordSize = 5*sizeof(float);
	if (bytes%recordSize)
		fprintf(stderr,"Warning: size of %s is not a multiple of %d bytes, trailing bytes ignored\n",fileName.string().c_str(),(int)recordSize);

	const size_t n = bytes/recordSize;
	std::vector<float> &data = buffers.data;
	if (data.size()<n*5)
		data.resize(n*5);
	if (n>0 && !is.read((char*)data.data(),(std::streamsize)(n*recordSize)))
		return false;

	patch.reserve(n);
	for(size_t i = 0; i<n; i++)
	{
		const float *r = &data[i*5];
		patch.push_back(PatchPoint{r[0],r[1],Vec3(r[2],r[3],r[4]),Vec3()});
	}

	// Patches are normally written in this order already, so checking first avoids most of the sorting
	auto gridOrder = [](const PatchPoint &p, const PatchPoint &q)
	{
		return p.x<q.x || (p.x==q.x && p.y<q.y);
	};
	if (!std::is_sorted(patch.begin(),patch.end(),gridOrder))
		std::sort(patch.begin(),patch.end(),gridOrder);

	CalcNormals(patch,buffers.grid);
	return true;
}

// Get N from a file name of the form patch_<N>.bin
static bool PatchNumFromFileName(const std::string &name, int &patchNum)
{
	const std::string prefix("patch_"), suffix(".bin");
	if (name.size()<=prefix.size()+suffix.size() || name.compare(0,prefix.size(),prefix)!=0 ||
	    name.compare(name.size()-suffix.size(),suffix.size(),suffix)!=0)
		return false;

	const std::string digits = name.substr(prefix.size(),name.size()-prefix.size()-suffix.size());
	if (digits.size()>9 || digits.find_first_not_of("0123456789")!=std::string::npos)
		return false;

	patchNum = atoi(digits.c_str());
	return true;
}

// ------------------------------------------------------------
// Alignments
// ------------------------------------------------------------

struct Alignment
{
	int patch;      // the patch that is aligned to
	AffineTx tx;    // transform to that patch's coords
	bool flipped;
};

typedef std::map<int,std::vector<Alignment>> AlignmentMap;

static bool ParseInt(const std::string &s, int &i)
{
	char *end;
	i = (int)strtol(s.c_str(),&end,10);
	return end!=s.c_str() && s.find_first_not_of(" \t",end-s.c_str())==std::string::npos;
}

static bool ParseFloat(const std::string &s, float &f)
{
	char *end;
	f = strtof(s.c_str(),&end);
	return end!=s.c_str() && s.find_first_not_of(" \t",end-s.c_str())==std::string::npos && std::isfinite(f);
}

static bool LoadAlignments(const fs::path &relFile, AlignmentMap &am)
{
	std::ifstream is(relFile);
	if (!is)
	{
		fprintf(stderr,"Error: could not open %s\n",relFile.string().c_str());
		return false;
	}

	std::string line;
	int lineNo = 0, rows = 0, nonRotations = 0;

	while(std::getline(is,line))
	{
		lineNo++;
		if (!line.empty() && line.back()=='\r')
			line.pop_back();
		if (line.empty())
			continue;

		std::vector<std::string> field;
		std::stringstream ss(line);
		std::string value;
		while(std::getline(ss,value,','))
			field.push_back(value);

		// M,N,score,overlap,a,b,c,d,e,f,flipped
		int m,flipped;
		Alignment al;
		if (field.size()!=11 ||
		    !ParseInt(field[0],m) || !ParseInt(field[1],al.patch) ||
		    !ParseFloat(field[4],al.tx.a) || !ParseFloat(field[5],al.tx.b) || !ParseFloat(field[6],al.tx.c) ||
		    !ParseFloat(field[7],al.tx.d) || !ParseFloat(field[8],al.tx.e) || !ParseFloat(field[9],al.tx.f) ||
		    !ParseInt(field[10],flipped) || (flipped!=0 && flipped!=1))
		{
			if (lineNo==1 && field.size()==11 && !ParseInt(field[0],m))
				continue;   // header row

			fprintf(stderr,"Error: %s line %d is not of the form M,N,score,overlap,a,b,c,d,e,f,flipped:\n%s\n",relFile.string().c_str(),lineNo,line.c_str());
			return false;
		}

		al.flipped = (flipped==1);
		if (!al.flipped && !IsRotation(al.tx))
			nonRotations++;

		am[m].push_back(al);
		rows++;
	}

	printf("Loaded %d alignments\n",rows);
	if (nonRotations>0)
		fprintf(stderr,"Warning: %d unflipped alignments are not a rotation + translation, so their inverses will be inaccurate\n",nonRotations);
	return true;
}

// For each alignment M->N add the inverse alignment N->M, so that every alignment can be followed in both directions.
// If the file already has N->M (with the same flipped value) then that is used instead.
static void AugmentAlignmentMap(AlignmentMap &am)
{
	const AlignmentMap original = am;

	for(const auto &a : original)
	{
		for(const Alignment &al : a.second)
		{
			auto back = original.find(al.patch);
			if (back!=original.end() &&
			    std::any_of(back->second.begin(),back->second.end(),[&](const Alignment &b) {return b.patch==a.first && b.flipped==al.flipped;}))
				continue;

			am[al.patch].push_back(Alignment{a.first,Inverse(al.tx),al.flipped});
		}
	}
}

// Load the patches that appear in am. Any others can't be part of a sequence, so they are skipped.
static bool LoadPatches(const fs::path &patchDir, const AlignmentMap &am, PatchMap &patches)
{
	struct File
	{
		int patchNum;
		fs::path path;
		size_t bytes;
		Patch *patch;
	};
	std::vector<File> files;
	int skipped = 0;

	std::error_code ec;
	fs::directory_iterator dir(patchDir,ec);
	if (ec)
	{
		fprintf(stderr,"Error: could not open patch directory %s\n",patchDir.string().c_str());
		return false;
	}

	for(const fs::directory_entry &ent : dir)
	{
		int patchNum;
		if (!PatchNumFromFileName(ent.path().filename().string(),patchNum))
			continue;
		if (!am.count(patchNum))
		{
			skipped++;
			continue;
		}

		const size_t bytes = (size_t)ent.file_size(ec);
		if (ec)
		{
			fprintf(stderr,"Error: could not get the size of %s\n",ent.path().string().c_str());
			return false;
		}

		// Create the map entries here, so that the threads only touch their own patches and never the map
		auto inserted = patches.emplace(patchNum,Patch());
		if (!inserted.second)
		{
			fprintf(stderr,"Error: more than one file for patch %d in %s\n",patchNum,patchDir.string().c_str());
			return false;
		}
		files.push_back(File{patchNum,ent.path(),bytes,&inserted.first->second});
	}

	if (files.empty())
	{
		fprintf(stderr,"Error: no patch_<N>.bin files found in %s for the patches in the rel file\n",patchDir.string().c_str());
		return false;
	}

	std::atomic<size_t> nextFile(0);
	std::atomic<bool> failed(false);

	auto worker = [&]()
	{
		LoadBuffers buffers;
		size_t i;
		while(!failed && (i = nextFile++)<files.size())
		{
			if (i%1000==0)
				printf("Loading patches (%d/%d)\n",(int)i,(int)files.size());

			if (!ReadPatch(files[i].path,files[i].bytes,*files[i].patch,buffers))
			{
				fprintf(stderr,"Error: could not read %s\n",files[i].path.string().c_str());
				failed = true;
			}
		}
	};

	const unsigned cores = std::max(1u,std::thread::hardware_concurrency());
	const size_t numThreads = std::min({(size_t)cores*2,(size_t)MAX_LOAD_THREADS,files.size()});
	std::vector<std::thread> threads;
	for(size_t t = 1; t<numThreads; t++)
		threads.emplace_back(worker);
	worker();
	for(std::thread &t : threads)
		t.join();

	if (failed)
		return false;

	printf("Loaded %d patches, skipped %d that have no alignments\n",(int)patches.size(),skipped);
	return true;
}

// ------------------------------------------------------------
// Bad patch finder
// ------------------------------------------------------------

typedef std::vector<std::tuple<int,int,float>> ScoreList;   // first patch, last patch, max distance

class BadPatchFinder
{
	public:
		BadPatchFinder(const PatchMap &patches_, const AlignmentMap &am_) : patches(patches_), am(am_), rendered((size_t)R_ARRAY_SIZE*R_ARRAY_SIZE) {}

		// Score all sequences of the given length that contain no known bad patches, by looking for distance mismatch
		// between the first and last members of the sequence. Adds to badPatches and scores.
		void FindBadPatches(int length);

		std::set<int> badPatches;
		ScoreList scores;

	private:
		struct Cell
		{
			Vec3 pos,normal;
		};

		struct Edge
		{
			int next;
			AffineTx tx;   // transform from next's coords to the current patch's coords
		};

		static Cell *CellAt(std::vector<Cell> &cells, float x, float y);
		void Render(int patchNum, const Patch &patch);
		float MaxDistance(const Patch &patch, const AffineTx &tx);
		void BuildEdges(void);
		void Search(int cur, const AffineTx &tx);
		void MarkBadPatches(void);

		const PatchMap &patches;
		const AlignmentMap &am;

		std::vector<Cell> rendered;                      // the first patch of the current sequence
		bool isRendered = false;

		std::unordered_map<int,std::vector<Edge>> edges;
		int length = 0;
		std::vector<int> seq;                            // the current sequence
		std::list<std::vector<int>> badSequences;
};

// Returns NULL if the point is outside the render grid
BadPatchFinder::Cell *BadPatchFinder::CellAt(std::vector<Cell> &cells, float x, float y)
{
	const int rx = Round(x)+R_ARRAY_SIZE/2;
	const int ry = Round(y)+R_ARRAY_SIZE/2;

	if (rx<0 || rx>=R_ARRAY_SIZE || ry<0 || ry>=R_ARRAY_SIZE)
		return nullptr;
	return &cells[(size_t)rx*R_ARRAY_SIZE+ry];
}

void BadPatchFinder::Render(int patchNum, const Patch &patch)
{
	std::fill(rendered.begin(),rendered.end(),Cell());

	for(const PatchPoint &p : patch)
	{
		Cell *cell = CellAt(rendered,p.x,p.y);
		if (!cell)
			continue;

		// pos.x==0 means 'empty'
		if (cell->pos.x!=0)
		{
			fprintf(stderr,"Error: patch %d has more than one point at %f,%f\n",patchNum,p.x,p.y);
			exit(-1);
		}
		cell->pos = p.v;
		cell->normal = p.normal;
	}
}

// Max distance, measured along the normals, between the patch (after transforming it) and the rendered patch
float BadPatchFinder::MaxDistance(const Patch &patch, const AffineTx &tx)
{
	float maxDistance = 0.0f;

	for(const PatchPoint &p : patch)
	{
		const Cell *cell = CellAt(rendered,tx.a*p.x+tx.b*p.y+tx.c,tx.d*p.x+tx.e*p.y+tx.f);
		if (!cell || cell->pos.x==0)
			continue;

		// A missing normal is zero, which gives a distance of zero, so one normal is enough to work out a distance.
		// Use the worst of the two.
		const Vec3 diff = cell->pos-p.v;
		const float distance1 = std::fabs(Vec3::dot(diff,cell->normal));
		const float distance2 = std::fabs(Vec3::dot(diff,p.normal));
		const float distance = distance1>distance2 ? distance1 : distance2;

		if (distance>maxDistance)
			maxDistance = distance;
	}

	return maxDistance;
}

// Work out which steps from one patch to the next a sequence can take
void BadPatchFinder::BuildEdges(void)
{
	edges.clear();

	for(const auto &a : am)
	{
		const int cur = a.first;

		for(const Alignment &al : a.second)
		{
			const int next = al.patch;
			if (al.flipped || badPatches.count(next) || !patches.count(next))
				continue;

			// The transform comes from next's alignment back to cur
			const Alignment *back = nullptr;
			auto it = am.find(next);
			if (it!=am.end())
			{
				for(const Alignment &b : it->second)
				{
					if (b.patch!=cur || b.flipped)
						continue;
					if (back)
					{
						fprintf(stderr,"Warning: patches %d and %d are aligned more than once, using the first alignment\n",next,cur);
						break;
					}
					back = &b;
				}
			}

			// AugmentAlignmentMap guarantees that back is found
			if (back)
				edges[cur].push_back(Edge{next,back->tx});
		}
	}
}

// Depth first search for sequences that extend the current one. tx transforms cur's coords to the first patch's coords.
void BadPatchFinder::Search(int cur, const AffineTx &tx)
{
	if ((int)seq.size()==length)
	{
		const int first = seq.front(), last = seq.back();

		// Each sequence is found in both directions, only score one of them
		if (first>=last)
			return;

		if (!isRendered)
		{
			Render(first,patches.at(first));
			isRendered = true;
		}

		const float distance = MaxDistance(patches.at(last),tx);
		scores.emplace_back(first,last,distance);
		if (distance>BP_MAX_XYZ_DISTANCE*(length-1))
			badSequences.push_back(seq);
		return;
	}

	auto it = edges.find(cur);
	if (it==edges.end())
		return;

	for(const Edge &e : it->second)
	{
		if (std::find(seq.begin(),seq.end(),e.next)!=seq.end())
			continue;

		seq.push_back(e.next);
		Search(e.next,Multiply(tx,e.tx));
		seq.pop_back();
	}
}

// Greedily mark the patch that appears in the most bad sequences as bad, remove those sequences, repeat
void BadPatchFinder::MarkBadPatches(void)
{
	while(!badSequences.empty())
	{
		std::unordered_map<int,int> freqCount;
		int highestFreq = -1, highestPatch = -1;

		// Ties go to whichever patch reaches the highest count first
		for(const auto &s : badSequences)
		{
			for(int p : s)
			{
				const int f = ++freqCount[p];
				if (f>highestFreq)
				{
					highestFreq = f;
					highestPatch = p;
				}
			}
		}

		printf("Bad patch found:%d\n",highestPatch);
		badPatches.insert(highestPatch);

		badSequences.remove_if([&](const std::vector<int> &s) {return std::find(s.begin(),s.end(),highestPatch)!=s.end();});
	}
}

void BadPatchFinder::FindBadPatches(int length_)
{
	length = length_;
	BuildEdges();

	const size_t scoresBefore = scores.size();
	int startNo = 0;

	for(const auto &p : patches)
	{
		startNo++;
		if (badPatches.count(p.first))
			continue;

		printf("Start patch %d (%d/%d), %lld sequences scored so far\n",p.first,startNo,(int)patches.size(),(long long)(scores.size()-scoresBefore));

		isRendered = false;
		seq.assign(1,p.first);
		Search(p.first,AffineTx());
	}

	printf("Scored %lld sequences, %d over threshold\n",(long long)(scores.size()-scoresBefore),(int)badSequences.size());
	MarkBadPatches();
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

static bool SameFile(const char *a, const char *b)
{
	std::error_code ec1,ec2;
	const fs::path pa = fs::weakly_canonical(a,ec1), pb = fs::weakly_canonical(b,ec2);
	return !ec1 && !ec2 && pa==pb;
}

// Check that a file can be written without destroying its current contents
static bool CanWrite(const char *fileName)
{
	std::ofstream os(fileName,std::ios::app);
	if (!os)
		fprintf(stderr,"Error: could not open %s for writing\n",fileName);
	return (bool)os;
}

int main(int argc, char *argv[])
{
	if (argc!=5)
	{
		fprintf(stderr,"Usage: %s <patch dir> <rel.csv> <badpatches.csv> <badpatchscores.csv>\n",argv[0]);
		fprintf(stderr,"  <patch dir>           input: directory containing patch_<N>.bin files\n");
		fprintf(stderr,"  <rel.csv>             input: rows of M,N,score,overlap,a,b,c,d,e,f,flipped\n");
		fprintf(stderr,"  <badpatches.csv>      output: list of bad patches\n");
		fprintf(stderr,"  <badpatchscores.csv>  output: rows of first patch,last patch,distance\n");
		return 1;
	}

	const char *patchDir = argv[1], *relFile = argv[2], *badPatchesFile = argv[3], *scoresFile = argv[4];

	if (SameFile(relFile,badPatchesFile) || SameFile(relFile,scoresFile) || SameFile(badPatchesFile,scoresFile))
	{
		fprintf(stderr,"Error: the rel, bad patches and bad patch scores files must all be different\n");
		return 1;
	}

	PatchMap patches;
	AlignmentMap am;

	printf("Loading patches and relationships...\n");
	if (!LoadAlignments(relFile,am))
		return 1;
	AugmentAlignmentMap(am);
	if (!LoadPatches(patchDir,am,patches))
		return 1;

	int missing = 0;
	for(const auto &a : am)
		if (!patches.count(a.first))
			missing++;
	if (missing>0)
		fprintf(stderr,"Warning: %d patches in %s have no patch file and will be ignored\n",missing,relFile);

	// Find out about unwritable outputs now rather than after a long search
	if (!CanWrite(badPatchesFile) || !CanWrite(scoresFile))
		return 1;

	printf("Finding bad patches...\n");
	BadPatchFinder bpf(patches,am);
	std::vector<std::vector<int>> rounds;

	for(int length = 2; length<=MAX_SEQUENCE_LENGTH; length++)
	{
		const std::set<int> before = bpf.badPatches;
		bpf.FindBadPatches(length);

		rounds.emplace_back();
		std::set_difference(bpf.badPatches.begin(),bpf.badPatches.end(),before.begin(),before.end(),std::back_inserter(rounds.back()));
	}

	for(size_t r = 0; r<rounds.size(); r++)
	{
		printf("Round %d bad patches\n",(int)r+1);
		for(int p : rounds[r])
			printf("%d\n",p);
	}

	bool ok = true;
	{
		std::ofstream os(badPatchesFile);
		for(int p : bpf.badPatches)
			os << p << '\n';
		os.close();
		ok = ok && os;
	}
	{
		std::ofstream os(scoresFile);
		for(const auto &s : bpf.scores)
			os << std::get<0>(s) << "," << std::get<1>(s) << "," << std::get<2>(s) << '\n';
		os.close();
		ok = ok && os;
	}
	if (!ok)
	{
		fprintf(stderr,"Error: failed to write the output files\n");
		return 1;
	}

	printf("Finished\n");
	return 0;
}