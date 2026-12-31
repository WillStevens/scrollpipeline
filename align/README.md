# patch_align

Finds every pair of overlapping surface patches in a folder, and works out the 2D transform that lines up each pair. It can also flip patches so that they face a consistent way, and write the result to a new folder.

A patch is a piece of surface in a 3D volume. Each point has 2D coordinates on the patch (`ux,uy`) and a 3D position in the volume (`vx,vy,vz`). Two patches overlap where their surfaces coincide in 3D.

It is designed for very large sets of patches: almost all pairs are ruled out without opening their files.

## Build

Needs a C++17 compiler. There are no other dependencies.

```
g++ -O3 -std=c++17 -fopenmp-simd -pthread patch_align.cpp -o patch_align
```

On Linux, adding `-march=native` may make it slightly faster. There is no benefit on Windows (Cygwin or MinGW), where the program turns AVX off to avoid a [GCC bug](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=54412) that can cause crashes.

## Usage

```
patch_align DIR threshold rel.csv [OUTDIR] [options]
```

| Argument | Meaning |
|---|---|
| `DIR` | Folder of `patch_<N>.bin` files. Never modified |
| `threshold` | Greatest 3D distance between two surfaces that count as overlapping, in volume units |
| `rel.csv` | Output file of relations between patches |
| `OUTDIR` | Optional. Choose which patches to flip, and write all patches here (see [Flipping](#flipping)) |

| Option | Meaning |
|---|---|
| `--uvtol X` | Alignment error at which a point scores 0, in volume units (default: `threshold`) |
| `--minscore S` | Only write pairs scoring more than `S` (default: 0) |
| `--svg` | Write `a`–`f` in SVG/canvas order (see [Transform](#transform)) |
| `--effort X` | Search `X` times as hard for the best flips (default: 1) |
| `--threads T` | Number of threads (default: all cores) |
| `--mem GB` | Memory for loaded patches (default: 4) |

Find the relations only:

```
./patch_align patches 4 rel.csv
```

Find the relations, then write a consistently flipped set of patches:

```
./patch_align patches 4 rel.csv patches_flipped
```

### Choosing the threshold

Keep `threshold` smaller than the gap between neighbouring sheets. If it is larger, points can be matched to the wrong sheet, which lowers the score.

If patches are distorted by flattening, a rotation and translation cannot fit everywhere. If large overlaps get low scores, try a larger `--uvtol`.

## Output

`rel.csv` has one row for each overlapping pair, with no header:

```
M,N,score,overlap,a,b,c,d,e,f,flipped
```

For example:

```
43,4,0.755648,717.191,-0.0779474291,-0.996957471,544.285422,-0.996957471,0.0779474291,1187.35967,1
```

| Column | Meaning |
|---|---|
| `M`, `N` | The two patch numbers. **`M`, the larger number, comes first** |
| `score` | Quality of the alignment, from 0 (none) to 1 (perfect) |
| `overlap` | Area of surface the patches share, in square volume units |
| `a`–`f` | Transform from M's 2D coordinates to N's |
| `flipped` | 1 if M only aligns with N when it is mirrored, otherwise 0 |

Each pair appears once. Pairs that do not overlap have no row. Without `OUTDIR`, rows are in no particular order; with it, they are sorted by `M`, then `N`.

### Transform

```
uxN = a*uxM + b*uyM + c
uyN = d*uxM + e*uyM + f
```

If `flipped` is 1, the mirroring is already included in `a`–`f`, so the same formulas apply. In that case `a*e - b*d` is -1 instead of +1.

With `--svg`, the order is instead:

```
uxN = a*uxM + c*uyM + e
uyN = b*uxM + d*uyM + f
```

### Score

The score is the average of `max(0, 1 - (r/tol)^2)` over the matched points. `r` is how far apart the transform leaves a matched pair, measured along the surface in volume units, and `tol` is `--uvtol`.

A high score does not mean a large overlap. Very small overlaps can score close to 1 while their rotation is slightly off, so check `overlap` as well.

## Flipping

Some patches may be mirrored relative to their neighbours. With `OUTDIR`, the program chooses which patches to flip so that as few relations as possible are flips. It then writes every readable patch to `OUTDIR` under its original name.

- **Flipping a patch** changes `ux` to `-ux` for every point. `uy` and the 3D positions stay the same.
- **`rel.csv` then describes the patches in `OUTDIR`**, not those in `DIR`. Without `OUTDIR`, nothing is flipped and it describes `DIR`.
- **`OUTDIR` must not already contain patches.** It is created if it does not exist, and needs as much disk space as the original patches.

Some flips may remain. These are relations that contradict others, so at least one relation in each contradiction is wrong. To list them:

```
grep ",1$" rel.csv
```

Finding the fewest flips is a hard problem, so the program uses a heuristic search. The result is not guaranteed to be the minimum.

## Input files

`N` in `patch_<N>.bin` is the patch number. Leading zeros are allowed, but two files must not have the same number. Other files in the folder are ignored.

Each file is a list of 20-byte little-endian records with no header:

```cpp
#pragma pack(push, 1)
typedef struct {
    float ux, uy, vx, vy, vz;
} gridPointStruct;
#pragma pack(pop)
```

The points can be in any order. Points are ignored if any value is not finite, or if the 3D position is (0,0,0) or (-1,-1,-1), which mark missing data.

## Messages

Progress and warnings are printed to stderr.

- **Files re-read because of the memory limit:** patches dropped from memory and loaded again. This affects speed, not results. Raise `--mem` to reduce it; about 4 times the total size of the patch files avoids it completely.
- **UV scales more than 5% apart:** one unit of `ux,uy` covers a different distance in the two patches. A rotation and translation cannot correct this, so the alignment is only approximate.

Relations are written to `rel.csv.partial`, which is renamed when the run finishes. An interrupted run has to be started again.

| Exit code | Meaning |
|---|---|
| 0 | Complete |
| 1 | Usage error or fatal error |
| 3 | Complete, but some files could not be read and were skipped |

## How it works

1. **Summarise.** Each file is read once and reduced to a few small boxes that follow its surface.
2. **Find candidates.** A spatial index over those boxes finds pairs that might overlap. It never rules out a true overlap.
3. **Match.** Each point of M is matched to the closest place on N's surface, not just its closest point, so the two grids can differ. Large overlaps use an evenly spread sample of points. Matches must be within `threshold` and the surfaces roughly parallel, so patches that merely cross do not count. At least 10 matches are needed.
4. **Align.** RANSAC followed by least squares finds the rotation and translation with the highest score.
5. **Flip.** With `OUTDIR`, the search starts from the relations that agree best with their neighbours, then tries flipping whole domains and small groups.

There are more details in the comments at the top of `patch_align.cpp`.
