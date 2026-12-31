# bad_patches

Finds patches whose 2D alignments with their neighbours are inconsistent with their 3D positions in the volume. This is a standalone version of the `c` command of `simpaper10`.

## Building

Requires a C++17 compiler. There are no library dependencies. `parameters.h` and `vec3.h` must be in the same directory as `bad_patches.cpp`.

Windows (MSVC):

```
cl /O2 /std:c++17 /EHsc /W4 bad_patches.cpp
```

Linux (g++):

```
g++ -O2 -std=c++17 -pthread -o bad_patches bad_patches.cpp
```

It has been tested with g++ on Linux, but not yet with MSVC.

## Usage

```
bad_patches <patch dir> <rel.csv> <badpatches.csv> <badpatchscores.csv>
```

All four arguments are required. For example:

```
bad_patches c:/vesuvius/output/PHerc0490B/patches rel.csv badpatches.csv badpatchscores.csv
```

The two output files are overwritten if they already exist. The exit code is 0 on success and non-zero on failure.

## Inputs

### Patch directory

Contains one file per patch, named `patch_<N>.bin`, where `<N>` is the patch number. Other files are ignored.

Each file is a sequence of 20-byte records with no header. Each record is five 32-bit little-endian floats:

| Field | Meaning |
|---|---|
| `x`, `y` | Position of the point within the patch (whole numbers) |
| `px`, `py`, `pz` | Position of the point in the volume |

### rel.csv

One alignment per row, with exactly 11 columns:

```
M,N,score,overlap,a,b,c,d,e,f,flipped
```

| Column | Meaning |
|---|---|
| `M`, `N` | Patch numbers |
| `score`, `overlap` | Ignored |
| `a` to `f` | Transform from patch M's coordinates to patch N's (see below) |
| `flipped` | 0 or 1. Flipped alignments (1) are not used |

```
xN = a*xM + b*yM + c
yN = d*xM + e*yM + f
```

The transform should be a rotation plus a translation. The program warns if any unflipped transforms are not.

- A header row is allowed.
- Any other row that doesn't fit the format stops the program with an error giving the line number. This includes the older 15-column format with variance columns.
- Each alignment only needs to be listed in one direction. The inverse is added automatically, unless the file already contains it.
- Patches that have no patch file are ignored, with a warning. Patches that don't appear in `rel.csv` are not loaded.

## Outputs

### badpatches.csv

One bad patch number per line, in ascending order.

### badpatchscores.csv

One row per sequence of patches scored, with no header:

```
first patch,last patch,distance
```

`distance` is the largest mismatch found between the first and last patches of the sequence, in the same units as `px`, `py`, `pz`. The same pair of patches can appear more than once, because different sequences can connect them.

## How it works

1. The program looks at sequences of patches in which each patch is aligned with the next. It does four rounds, with sequences of 2, 3, 4 and then 5 patches.
2. For each sequence, the transforms are combined to place the last patch in the first patch's coordinates.
3. Where the two patches overlap, the distance between their volume positions is measured along the surface normal of each patch, and the larger of the two is used. The sequence's score is the largest distance over all overlapping points. If the patches don't overlap, it is 0.
4. A sequence is bad if its score is more than `BP_MAX_XYZ_DISTANCE * (length - 1)`.
5. At the end of each round, the patch that appears in the most bad sequences is marked as bad and those sequences are removed. This repeats until no bad sequences are left.
6. Patches marked as bad are left out of later rounds.

## Settings

| Setting | File | Value | Meaning |
|---|---|---|---|
| `BP_MAX_XYZ_DISTANCE` | `parameters.h` | 10 | Mismatch allowed per step in a sequence |
| `MAX_SEQUENCE_LENGTH` | `bad_patches.cpp` | 5 | Longest sequence tested |
| `R_ARRAY_SIZE` | `bad_patches.cpp` | 1000 | Size of the grid that patches are compared on. Points outside it are ignored, so increase it for larger patches or longer sequences |
| `MAX_LOAD_THREADS` | `bad_patches.cpp` | 16 | Most threads used to load patches. A lower value may be faster on a spinning hard disk |

`BP_MAX_XYZ_DISTANCE` is the only setting used from `parameters.h`. Rebuild after changing any of these.

## Performance

Patches are loaded in parallel, but the search uses a single thread. The number of sequences can grow quickly with sequence length, so the later rounds usually take the longest. The `Start patch` lines show progress within each round.

