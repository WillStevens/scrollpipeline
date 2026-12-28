#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>

#include "bigpatch.h"
#include "erasepoints.h"

// Finds out quickly whether any of a set of points is within a given distance.
//
// The points are sorted into cells of a grid that covers their bounding box. The cells are at least as
// big as the radius, so only the 27 cells around a position have to be searched, and cells that have
// no points around them are marked, so that most positions are dismissed immediately.
class NearbyPoints
{
	public:
		NearbyPoints(const std::vector<patchPoint> &points, float radius_) : radius(radius_)
		{
			cell = (std::max)(radius,8.0f);
			float lo[3] = {0,0,0}, hi[3] = {0,0,0};
			bool first = true;
			for(const patchPoint &p : points)
			{
				const float v[3] = {p.v.x,p.v.y,p.v.z};
				for(int k = 0; k<3; k++)
				{
					if (first || v[k]<lo[k]) lo[k] = v[k];
					if (first || v[k]>hi[k]) hi[k] = v[k];
				}
				first = false;
			}
			for(int k = 0; k<3; k++)
			{
				origin[k] = lo[k]-1.5f*cell;    // leaves a border of one empty cell on every side
				n[k] = (int)((hi[k]-origin[k])/cell)+2;
			}

			const size_t total = (size_t)n[0]*n[1]*n[2];
			start.assign(total+1,0);
			nearAny.assign(total,0);
			sorted.resize(points.size());

			for(const patchPoint &p : points)
				start[Index(p.v)+1]++;
			for(size_t i = 0; i<total; i++)
			{
				if (start[i+1])
				{
					const int z = (int)(i%n[2]), y = (int)((i/n[2])%n[1]), x = (int)(i/((size_t)n[1]*n[2]));
					for(int xo = x-1; xo<=x+1; xo++)
					for(int yo = y-1; yo<=y+1; yo++)
					for(int zo = z-1; zo<=z+1; zo++)
						nearAny[((size_t)xo*n[1]+yo)*n[2]+zo] = 1;
				}
				start[i+1] += start[i];
			}
			std::vector<int> next(start.begin(),start.end()-1);
			for(const patchPoint &p : points)
				sorted[next[Index(p.v)]++] = p.v;
		}

		// Is any of the points closer to this position than the radius?
		bool AnyNear(float x, float y, float z) const
		{
			const float fx = (x-origin[0])/cell, fy = (y-origin[1])/cell, fz = (z-origin[2])/cell;
			if (!(fx>=0 && fy>=0 && fz>=0 && fx<n[0] && fy<n[1] && fz<n[2]))
				return false;
			const int cx = (int)fx, cy = (int)fy, cz = (int)fz;
			if (!nearAny[((size_t)cx*n[1]+cy)*n[2]+cz])
				return false;

			for(int xo = (std::max)(cx-1,0); xo<=(std::min)(cx+1,n[0]-1); xo++)
			for(int yo = (std::max)(cy-1,0); yo<=(std::min)(cy+1,n[1]-1); yo++)
			{
				const size_t row = ((size_t)xo*n[1]+yo)*n[2];
				const int from = start[row+(std::max)(cz-1,0)], to = start[row+(std::min)(cz+1,n[2]-1)+1];
				for(int i = from; i<to; i++)
					if (Distance(x,y,z,sorted[i].x,sorted[i].y,sorted[i].z)<radius)
						return true;
			}
			return false;
		}

	private:
		size_t Index(const Vec3 &v) const
		{
			return ((size_t)(int)((v.x-origin[0])/cell)*n[1]+(int)((v.y-origin[1])/cell))*n[2]+(int)((v.z-origin[2])/cell);
		}

		float radius,cell,origin[3];
		int n[3];
		std::vector<int> start;
		std::vector<char> nearAny;
		std::vector<Vec3> sorted;
};

// Every chunk that has positions within radius of any of the points, once each
static std::vector<chunkIndex> ChunksAround(const std::vector<patchPoint> &points, float radius)
{
	std::vector<chunkIndex> chunks;
	chunkIndex last(INT_MIN,0,0);
	for(const patchPoint &p : points)
	{
		const chunkIndex a = GetChunkIndex(p.v.x-radius,p.v.y-radius,p.v.z-radius);
		const chunkIndex b = GetChunkIndex(p.v.x+radius,p.v.y+radius,p.v.z+radius);
		if (a==b && a==last) continue;   // most points are in the same chunk as the previous one
		last = a==b ? a : chunkIndex(INT_MIN,0,0);
		for(int x = std::get<0>(a); x<=std::get<0>(b); x++)
		for(int y = std::get<1>(a); y<=std::get<1>(b); y++)
		for(int z = std::get<2>(a); z<=std::get<2>(b); z++)
			chunks.push_back(chunkIndex(x,y,z));
	}
	std::sort(chunks.begin(),chunks.end());
	chunks.erase(std::unique(chunks.begin(),chunks.end()),chunks.end());
	return chunks;
}

static void EraseFromBigPatch(BigPatch *bp, const std::vector<patchPoint> &points, float radius)
{
	if (points.empty()) return;

	const NearbyPoints nearby(points,radius);
	std::vector<char> erase;
	for(const chunkIndex &ci : ChunksAround(points,radius))
	{
		const std::vector<gridPoint> *gps = PeekPatchPoints(bp,ci);
		if (!gps) continue;

		erase.assign(gps->size(),0);
		bool any = false;
		for(size_t i = 0; i<gps->size(); i++)
		{
			const gridPoint &gp = (*gps)[i];
			if (nearby.AnyNear(std::get<2>(gp),std::get<3>(gp),std::get<4>(gp)))
				erase[i] = any = true;
		}
		if (any)
			ErasePatchPoints(bp,ci,erase);
	}
}

static void EraseFromPatch(BigPatch *bp, Patch &patch, float radius)
{
	if (patch.Points().empty()) return;

	// Sort the surface points that could matter into the grid of positions around the patch's points,
	// then look up each of the patch's points among them
	const NearbyPoints around(patch.Points(),radius);
	std::vector<patchPoint> close;
	for(const chunkIndex &ci : ChunksAround(patch.Points(),radius))
	{
		const std::vector<gridPoint> *gps = PeekPatchPoints(bp,ci);
		if (!gps) continue;
		for(const gridPoint &gp : *gps)
			if (around.AnyNear(std::get<2>(gp),std::get<3>(gp),std::get<4>(gp)))
				close.push_back(patchPoint(0,0,std::get<2>(gp),std::get<3>(gp),std::get<4>(gp)));
	}
	if (close.empty()) return;

	const NearbyPoints surface(close,radius);
	std::vector<patchPoint> kept;
	for(const patchPoint &p : patch.Points())
		if (!surface.AnyNear(p.v.x,p.v.y,p.v.z))
			kept.push_back(p);

	const int patchNum = patch.patchNum;
	patch.Clear();
	patch.BuildFromPoints(kept,patchNum);   // does nothing if there are 0 points
}

// Either erase bp0 points that are in p1, or erase p1 points that are in bp0. 'which' indicates which patch points should be erased from (0 or 1). 'radius' is the radius used for erasure.
int ErasePoints(BigPatch *bp0, Patch &p1, int which, float radius)
{
	if (which==0)
		EraseFromBigPatch(bp0,p1.Points(),radius);
	else
		EraseFromPatch(bp0,p1,radius);
	return 0;
}

int ErasePoints(BigPatch *bp0, float x, float y, float z, int which, float radius)
{
	Patch p;
	std::vector<patchPoint> pts;
	pts.push_back(patchPoint(0,0,x,y,z));
	p.BuildFromPoints(pts,0);
	return ErasePoints(bp0,p,which,radius);
}
