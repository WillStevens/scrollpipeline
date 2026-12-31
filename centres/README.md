# patch_centres

Finds the 3D centre of every surface patch in a folder and writes them to a CSV file.

## Build

Requires a C++17 compiler; no other libraries.

```
g++ -O2 -std=c++17 patch_centres.cpp -o patch_centres
```

## Usage

```
./patch_centres PATCH_FOLDER OUTPUT.csv
```

An existing output file is overwritten. Subfolders are not searched.

## Input

Files named `patch_N.bin`, where N is a positive integer (stored as 64-bit). Other files are ignored.

Each file is a sequence of 20-byte points with no header. A point is five little-endian 32-bit floats:

| Field | Meaning |
|---|---|
| `ux, uy` | 2D coordinates on the patch |
| `vx, vy, vz` | 3D coordinates |

The patch centre is the point where `ux` and `uy` are both exactly 0. If there are several, the first is used.

## Output

One row per patch, sorted by N, with no header row:

```
N,vx,vy,vz
```

Values have up to 9 significant digits, enough to recover each 32-bit float exactly. Some may be in scientific notation, e.g. `8.50148863e-05`.

## Errors

A patch is skipped, with a message on stderr, if it can't be read, has no point at (0, 0), or its size is not a multiple of 20 bytes. The remaining patches are still processed.

| Exit code | Meaning |
|---|---|
| 0 | All patches written |
| 1 | Some patches skipped, or the run failed (see stderr) |
| 2 | Wrong number of arguments |
