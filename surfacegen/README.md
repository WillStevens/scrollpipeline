# surfacegen

Combines a set of positioned patches into a single flattened surface. Where patches overlap, their volume coordinates are blended.

This is the `f` command of simpaper10 as a standalone program. It doesn't use `parameters.h`.

## Building

You need `surfacegen.cpp`, `vec3.h` and a C++17 compiler.

```
g++ -std=c++17 -O2 -o surfacegen surfacegen.cpp
```

With Visual Studio:

```
cl /std:c++17 /O2 /EHsc surfacegen.cpp
```

Don't leave out the optimisation flag: without it, a 22,000-patch test took about five times as long.

## Usage

```
surfacegen <positions.csv> <patch-dir> <output.bin> [patches to colour...]
```

| Argument | Meaning |
|---|---|
| `positions.csv` | The patches to use, and where each one goes |
| `patch-dir` | Directory containing the `patch_<patchnum>.bin` files |
| `output.bin` | Surface file to write. Its directory must already exist, and an existing file is overwritten |
| `patches to colour` | Optional patch numbers, separated by spaces, to show in their own colours |

For example, to generate a surface with patches 3, 17 and 42 coloured:

```
surfacegen positions.csv patches surface.bin 3 17 42
```

This writes `surface.bin` and `surface_colours.csv`.

## Input files

### Positions CSV

One row per patch, with the angle in radians:

```
patchnum,x,y,angle
3,12.5,-40.25,1.5708
17,60.0,8.75,-0.3
```

- The header row is optional.
- Every patch listed is used, and patches that aren't listed are ignored.
- If a patch is listed more than once, the last row is used.
- Fields must be separated by commas. The old space-separated `patchPositions.txt` format is rejected.

### Patch files

Each `patch_<patchnum>.bin` is a list of points with no header. A point is five 32-bit little-endian floats (20 bytes):

| Field | Meaning |
|---|---|
| `x`, `y` | Position on the patch's own grid (whole numbers) |
| `px`, `py`, `pz` | Position in the volume |

## Output files

### Surface

`output.bin` has the same format as a patch file, with `x`, `y` now being positions on the flattened surface. Points are ordered by `x`, then `y`. Positions that no patch covers are left out.

### Colours

`<output>_colours.csv` has one `r,g,b` row (0-255) for each point in the surface file, in the same order. It has no header.

- Points are white, unless they are covered by one of the patches to colour.
- Where several of the patches to colour overlap, one is picked at random for each point. The random seed is fixed (`COLOUR_RANDOM_SEED` in the source), so repeated runs of the same build give the same result.
- A red tint is then added where overlapping patches disagree. It is based on the largest distance between any two patches at that point, measured along their normals. It starts at a distance of 1, and a white point becomes pure red at about 64.

## How it works

1. Each patch is rotated by its angle, then moved to its `x`, `y` position.
2. At each whole-number position on the surface, the program finds the patches that cover it and interpolates a volume position from each one.
3. The surface point is the weighted average of these. A patch's weight is 1 at its centre and falls to 0 at its radius.

## Messages and exit codes

While running, it prints the area covered by the patches and its progress. At the end it prints a score, which is the number of points in the surface. The score is a single-precision float, so it stops increasing at 16,777,216. The surface itself isn't affected.

The exit code is 0 on success and 1 on an error. A patch file that can't be read only gives a warning, and that patch is left out. It is an error if none of them can be read.

## If it is slow

- **Check that it was built with optimisation.** See [Building](#building).
- **Progress sticks at one percentage:** many patches are probably stacked in the same place, for example unplaced patches all at 0,0. Every overlapping pair is compared at each point, so this gets slow quickly.
- **The area covered is much bigger than expected:** some patches probably have bad positions. This has little effect on speed, but those patches will be in the surface.

All the patches are held in memory at once, so a large set also needs enough RAM.
