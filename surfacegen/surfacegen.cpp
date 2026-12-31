/*
	surfacegen - combine positioned patches into a single flattened surface

	This is the "f" command of simpaper10 as a standalone program. The only other file it needs is vec3.h.

	Usage: surfacegen <positions.csv> <patch-dir> <output.bin> [patches to colour...]

	positions.csv      one row per patch: patchnum,x,y,angle (angle in radians). A header row is allowed.
	                   Only the patches listed here are used.
	patch-dir          directory containing patch_<patchnum>.bin
	output.bin         the surface. Colours are written next to it, as <output>_colours.csv
	patches to colour  patch numbers to be coloured. The rest are white, apart from the red hue
	                   that shows how far apart overlapping patches are

	Build: g++ -std=c++17 -O2 -o surfacegen surfacegen.cpp
*/

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cmath>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

#include "vec3.h"

namespace fs = std::filesystem;

// Only affects which patch's colour is chosen where several coloured patches overlap
#define COLOUR_RANDOM_SEED 1

// Size of the x,y chunks used to look up which patches could be at a point
#define PATCH_INDEX_SCALE 16

// Layout of a point in a patch .bin file
#pragma pack(push, 1)
struct gridPointStruct
{
	float x, y, px, py, pz;
};
#pragma pack(pop)

struct patchPoint
{
	float x, y;
	Vec3 v;
};

struct PatchPosition
{
	float x, y, sa, ca;   // sa,ca are sin and cos of the angle
};

typedef std::map<int,PatchPosition> PatchPositionMap;

// Cut down version of Patch from common_types.h
class Patch
{
	public:
		Patch(void) {}

		// grid points into points, so copying is not allowed
		Patch(const Patch &) = delete;
		Patch &operator=(const Patch &) = delete;

		bool Read(const fs::path &fileName);
		const std::vector<patchPoint> &Points(void) const {return points;}

		static void TransformPoint(const PatchPosition &pos, float x, float y, float &xo, float &yo);
		bool FindGlobalXY(const PatchPosition &pos, float x, float y, Vec3 &v, Vec3 &normal, float &weight) const;

	private:
		// The point at patch coords x,y, or NULL if there isn't one
		const patchPoint *At(int x, int y) const
		{
			if (x<minux || x>maxux || y<minuy || y>maxuy)
				return NULL;
			return grid[(size_t)(x-minux)*(maxuy-minuy+1)+(y-minuy)];
		}
		bool GetNormal(int x, int y, Vec3 &v) const;

		std::vector<patchPoint> points;         // in grid order (x, then y)
		std::vector<const patchPoint*> grid;    // pointers into points (NULL = empty cell)
		int minux=0,maxux=-1,minuy=0,maxuy=-1;
		int radius=0;
};

bool Patch::Read(const fs::path &fileName)
{
	std::error_code ec;
	const uintmax_t bytes = fs::file_size(fileName,ec);
	if (ec)
		return false;

	if (bytes % sizeof(gridPointStruct))
		fprintf(stderr,"Warning: size of %s is not a multiple of %d bytes; trailing bytes ignored\n",fileName.string().c_str(),(int)sizeof(gridPointStruct));

	std::vector<gridPointStruct> pts(bytes/sizeof(gridPointStruct));
	std::ifstream is(fileName,std::ios::binary);
	if (!is.read((char *)pts.data(),pts.size()*sizeof(gridPointStruct)))
		return false;

	if (pts.empty())
		return true;

	points.reserve(pts.size());
	for(const auto &pt : pts)
		points.push_back({pt.x,pt.y,Vec3(pt.px,pt.py,pt.pz)});

	std::sort(points.begin(),points.end(),[](const patchPoint &a, const patchPoint &b)
		{return a.x < b.x || (a.x == b.x && a.y < b.y);});

	minux = maxux = points[0].x;
	minuy = maxuy = points[0].y;
	for(const auto &pt : points)
	{
		minux = std::min(minux,(int)pt.x);
		maxux = std::max(maxux,(int)pt.x);
		minuy = std::min(minuy,(int)pt.y);
		maxuy = std::max(maxuy,(int)pt.y);
	}

	// Estimate the radius from the extents
	radius = std::max(std::max(abs(minux),maxux),std::max(abs(minuy),maxuy));

	const size_t H = maxuy-minuy+1;
	grid.assign((size_t)(maxux-minux+1)*H,NULL);
	for(const auto &pt : points)
		grid[(size_t)((int)pt.x-minux)*H+((int)pt.y-minuy)] = &pt;

	return true;
}

void Patch::TransformPoint(const PatchPosition &pos, float x, float y, float &xo, float &yo)
{
	xo = x*pos.ca-y*pos.sa+pos.x;
	yo = y*pos.ca+x*pos.sa+pos.y;
}

// Needs at least one neighbour in each axis direction. Uses the neighbours on both sides where they exist
bool Patch::GetNormal(int x, int y, Vec3 &v) const
{
	const patchPoint *c = At(x,y);
	if (!c)
		return false;

	const patchPoint *x0 = At(x-1,y), *x1 = At(x+1,y);
	const patchPoint *y0 = At(x,y-1), *y1 = At(x,y+1);

	if ((!x0 && !x1) || (!y0 && !y1))
		return false;

	Vec3 v1 = (x1 ? x1 : c)->v - (x0 ? x0 : c)->v;
	Vec3 v2 = (y1 ? y1 : c)->v - (y0 ? y0 : c)->v;
	v = Vec3::cross(v1,v2).normalized();

	return true;
}

/* Given global x,y coordinates, find the volume coord of the point in this patch that corresponds to that */
/* Also find the normal and weight */
bool Patch::FindGlobalXY(const PatchPosition &pos, float x, float y, Vec3 &v, Vec3 &normal, float &weight) const
{
	// Inverse transform x,y using the patch position
	float xd = (x-pos.x)*pos.ca+(y-pos.y)*pos.sa;
	float yd = -(x-pos.x)*pos.sa+(y-pos.y)*pos.ca;

	int p1x = (int)xd, p1y = (int)yd;
	if (xd<0) p1x -= 1;
	if (yd<0) p1y -= 1;

	const patchPoint *corners[4] = {At(p1x,p1y),At(p1x+1,p1y),At(p1x,p1y+1),At(p1x+1,p1y+1)};
	if (!corners[0] || !corners[1] || !corners[2] || !corners[3])
		return false;

	// Always succeeds, because every corner has two neighbours perpendicular to it
	Vec3 normals[4];
	GetNormal(p1x,p1y,normals[0]);
	GetNormal(p1x+1,p1y,normals[1]);
	GetNormal(p1x,p1y+1,normals[2]);
	GetNormal(p1x+1,p1y+1,normals[3]);

	// bilinear interpolation of the position and the normal
	float xf = xd-p1x;
	float yf = yd-p1y;

	Vec3 i0 = corners[0]->v + (corners[1]->v-corners[0]->v)*xf;
	Vec3 i1 = corners[2]->v + (corners[3]->v-corners[2]->v)*xf;
	v = i0 + (i1-i0)*yf;

	Vec3 n0 = normals[0] + (normals[1]-normals[0])*xf;
	Vec3 n1 = normals[2] + (normals[3]-normals[2])*xf;
	normal = n0 + (n1-n0)*yf;

	// Weight depends on xd,yd and radius : centre = 1.0, boundary = 0.0, linear ramp in between
	// TODO - Could improve on this - it doesn't take account of patch holes, nor the fact that in an octagon the
	// vertices are at radius distance from centre, but points along the edges aren't. This means that there will
	// be step changes in weighting. Better to have a smooth function.
	weight = 1-sqrt(xd*xd+yd*yd)/radius;
	if (weight<0.0) weight=0.0;
	else if (weight>1.0) weight=1.0;

	return true;
}

void PatchNumberToColour(int c, int &r, int &g, int &b)
{
	r = 255-80*(c%3)-(c/105)%79;
	g = 255-40*((3*c)%5)-(c/105)%37;
	b = 255-26*((5*c)%7)-(c/105)%23;
}

bool ParseInt(const std::string &s, int &i)
{
	char *end;
	long l = strtol(s.c_str(),&end,10);
	i = (int)l;
	return end!=s.c_str() && *end==0 && l==i;
}

bool ParseFloat(const std::string &s, float &f)
{
	char *end;
	f = strtof(s.c_str(),&end);
	return end!=s.c_str() && *end==0 && std::isfinite(f);
}

// Rows are patchnum,x,y,angle
bool ReadPositions(const fs::path &fileName, PatchPositionMap &positions)
{
	std::ifstream is(fileName);
	if (!is)
	{
		fprintf(stderr,"Error: could not open %s\n",fileName.string().c_str());
		return false;
	}

	positions.clear();

	std::string line;
	bool first = true;
	for(int lineNum = 1; std::getline(is,line); lineNum++)
	{
		line.erase(std::remove_if(line.begin(),line.end(),[](unsigned char c) {return isspace(c);}),line.end());
		if (line.compare(0,3,"\xEF\xBB\xBF")==0)   // byte order mark, added by some spreadsheets
			line.erase(0,3);
		if (line.empty())
			continue;

		std::vector<std::string> fields(1);
		for(char c : line)
		{
			if (c==',')
				fields.emplace_back();
			else
				fields.back() += c;
		}

		int patchNum;
		float x,y,angle;
		if (fields.size()==4 && ParseInt(fields[0],patchNum) && ParseFloat(fields[1],x) && ParseFloat(fields[2],y) && ParseFloat(fields[3],angle))
		{
			positions[patchNum] = {x,y,(float)sin(angle),(float)cos(angle)};
		}
		else if (!(first && fields.size()==4 && isalpha((unsigned char)line[0])))   // allow a header
		{
			fprintf(stderr,"Error: %s line %d: expected patchnum,x,y,angle\n",fileName.string().c_str(),lineNum);
			return false;
		}
		first = false;
	}

	if (positions.empty())
	{
		fprintf(stderr,"Error: no patches listed in %s\n",fileName.string().c_str());
		return false;
	}

	return true;
}

// Load the patches listed in positions
void LoadPatches(const fs::path &patchDir, const PatchPositionMap &positions, std::map<int,Patch> &patches)
{
	int i = 0;
	for(const auto &pp : positions)
	{
		const int patchNum = pp.first;
		if (i++ % 100 == 0)
		{
			printf("Loading %d\n",patchNum);
			fflush(stdout);
		}

		fs::path fileName = patchDir / ("patch_" + std::to_string(patchNum) + ".bin");
		if (!patches[patchNum].Read(fileName))
		{
			fprintf(stderr,"Warning: could not read %s, leaving it out\n",fileName.string().c_str());
			patches.erase(patchNum);
		}
	}
}

// The integer coords c for which (int)((float)c/PATCH_INDEX_SCALE)==chunk. That rounds towards zero, so chunk 0 is double width
void ChunkRange(int chunk, int &cmin, int &cmax)
{
	cmin = chunk*PATCH_INDEX_SCALE - (chunk<=0 ? PATCH_INDEX_SCALE-1 : 0);
	cmax = chunk*PATCH_INDEX_SCALE + (chunk>=0 ? PATCH_INDEX_SCALE-1 : 0);
}

// Work out the surface, and a colour for each point of it.
// Points are produced in grid order (x, then y). Returns the area covered.
float GenerateSurface(const std::map<int,Patch> &patches, const PatchPositionMap &positions,
                      const std::set<int> &patchesToColour,
                      std::vector<patchPoint> &points, std::vector<std::tuple<int,int,int>> &colours)
{
	struct PlacedPatch
	{
		const Patch *patch;
		PatchPosition position;
	};
	std::map<int,PlacedPatch> placed;
	for(const auto &pp : positions)
	{
		auto it = patches.find(pp.first);
		if (it!=patches.end())
			placed[pp.first] = {&it->second,pp.second};
	}

	// Which patches could be in each x,y chunk?
	std::map<std::pair<int,int>,std::set<int>> patchIndex;

	// also work out xmin,xmax,ymin,ymax;
	float xmin=0,ymin=0,xmax=0,ymax=0;
	bool first = true;

	for(const auto &pl : placed)
	{
		for(const patchPoint &pt : pl.second.patch->Points())
		{
			float x,y;
			Patch::TransformPoint(pl.second.position,pt.x,pt.y,x,y);

			if (x<xmin || first) xmin=x;
			if (y<ymin || first) ymin=y;
			if (x>xmax || first) xmax=x;
			if (y>ymax || first) ymax=y;
			first = false;

			int xi = x/PATCH_INDEX_SCALE;
			int yi = y/PATCH_INDEX_SCALE;

			for(int xo = xi-1; xo <= xi+1; xo++)
			for(int yo = yi-1; yo <= yi+1; yo++)
				patchIndex[{xo,yo}].insert(pl.first);
		}
	}

	if (first)
		return 0;

	struct Contribution
	{
		int patchNum;
		Vec3 v,normal;
	};

	printf("Patches cover x from %.0f to %.0f, y from %.0f to %.0f\n",xmin,xmax,ymin,ymax);

	float score = 0;
	size_t chunksDone = 0;
	int lastPercent = -1;

	// Only visit chunks that have patches in them, so that empty space (e.g. around a patch
	// positioned a long way from the others) costs nothing.
	// patchIndex is in order of x chunk, then y chunk. Take one column of chunks at a time.
	for(auto column = patchIndex.begin(); column!=patchIndex.end(); )
	{
		const int xChunk = column->first.first;
		const auto columnEnd = patchIndex.upper_bound({xChunk,INT_MAX});

		int percent = (int)(100*chunksDone/patchIndex.size());
		if (percent/5 != lastPercent/5 || lastPercent==-1)
		{
			printf("Generating surface: %d%%\n",percent);
			fflush(stdout);
			lastPercent = percent;
		}
		chunksDone += std::distance(column,columnEnd);

		int xFrom,xTo;
		ChunkRange(xChunk,xFrom,xTo);

		/* Use integer coords to avoid truncation problems causing missing bands */
		for(int xi = xFrom; xi<=xTo; xi++)
		for(auto chunk = column; chunk!=columnEnd; ++chunk)
		{
			int yFrom,yTo;
			ChunkRange(chunk->first.second,yFrom,yTo);

			for(int yi = yFrom; yi<=yTo; yi++)
			{
				const float x = xi, y = yi;

				std::vector<Contribution> contributions;
				Vec3 totalV;
				float totalWeight = 0.0;

				for(int i : chunk->second)
				{
					const PlacedPatch &pl = placed[i];
					Vec3 v,normal;
					float weight = 0.0;

					if (pl.patch->FindGlobalXY(pl.position,x,y,v,normal,weight) && weight>0.0)
					{
						totalV += v*weight;
						totalWeight += weight;
						contributions.push_back({i,v,normal});
					}
				}

				if (contributions.empty())
					continue;

				score += 1.0;

				// Look for the largest distance between pairs of contributions, in the direction of normals
				float maxDistance = 0;
				for(size_t i = 0; i<contributions.size(); i++)
				for(size_t j = i+1; j<contributions.size(); j++)
				{
					Vec3 d = contributions[i].v - contributions[j].v;
					float distancei = fabs(Vec3::dot(contributions[i].normal,d));
					float distancej = fabs(Vec3::dot(contributions[j].normal,d));
					float distance = distancei>distancej ? distancei : distancej;

					if (distance > maxDistance)
						maxDistance = distance;
				}

				points.push_back({x,y,totalV/totalWeight});

				int r=255,g=255,b=255;

				std::vector<int> colourableContribs;
				for(const auto &c : contributions)
				{
					if (patchesToColour.count(c.patchNum)!=0)
						colourableContribs.push_back(c.patchNum);
				}

				if (colourableContribs.size()>0)
					PatchNumberToColour(colourableContribs[rand()%colourableContribs.size()],r,g,b);

				// Use a red hue to indicate thickness
				r = std::min(r+(int)maxDistance*4,255);
				g = std::max(g-(int)maxDistance*4,0);
				b = std::max(b-(int)maxDistance*4,0);

				colours.push_back({r,g,b});
			}
		}
		column = columnEnd;
	}

	return score;
}

bool WriteSurface(const fs::path &outputName, const std::vector<patchPoint> &points, const std::vector<std::tuple<int,int,int>> &colours)
{
	{
		std::ofstream os(outputName,std::ios::binary);
		for(const auto &pt : points)
		{
			gridPointStruct p = {pt.x,pt.y,pt.v.x,pt.v.y,pt.v.z};
			os.write((const char *)&p,sizeof(p));
		}
		os.close();
		if (!os)
		{
			fprintf(stderr,"Error: could not write %s\n",outputName.string().c_str());
			return false;
		}
	}

	{
		// e.g. surface.bin -> surface_colours.csv
		fs::path coloursName = outputName;
		coloursName.replace_filename(outputName.stem().string() + "_colours.csv");

		std::ofstream os(coloursName);
		for(const auto &c : colours)
			os << std::get<0>(c) << "," << std::get<1>(c) << "," << std::get<2>(c) << "\n";
		os.close();
		if (!os)
		{
			fprintf(stderr,"Error: could not write %s\n",coloursName.string().c_str());
			return false;
		}
	}

	return true;
}

int main(int argc, char *argv[])
{
	std::set<int> patchesToColour;
	bool argsOk = argc>=4;

	for(int i = 4; i<argc && argsOk; i++)
	{
		int patchNum;
		argsOk = ParseInt(argv[i],patchNum);
		patchesToColour.insert(patchNum);
	}

	if (!argsOk)
	{
		fprintf(stderr,"Usage: %s <positions.csv> <patch-dir> <output.bin> [patches to colour...]\n",argv[0]);
		return 1;
	}

	const fs::path positionsName(argv[1]), patchDir(argv[2]), outputName(argv[3]);

	// Find out about a bad output directory now rather than after generating the surface
	if (outputName.has_parent_path() && !fs::is_directory(outputName.parent_path()))
	{
		fprintf(stderr,"Error: directory %s does not exist\n",outputName.parent_path().string().c_str());
		return 1;
	}

	srand(COLOUR_RANDOM_SEED);

	PatchPositionMap positions;
	std::map<int,Patch> patches;

	if (!ReadPositions(positionsName,positions))
		return 1;

	printf("Loading patches...\n");
	LoadPatches(patchDir,positions,patches);
	if (patches.empty())
	{
		fprintf(stderr,"Error: none of the patches could be read from %s\n",patchDir.string().c_str());
		return 1;
	}

	std::vector<patchPoint> points;
	std::vector<std::tuple<int,int,int>> colours;
	float score = GenerateSurface(patches,positions,patchesToColour,points,colours);

	printf("Writing surface\n");
	if (!WriteSurface(outputName,points,colours))
		return 1;

	printf("Score=%f\n",score);
	printf("Done\n");
	return 0;
}