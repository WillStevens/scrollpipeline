# patch_rel

Combines the relations between surface patches (`rel.csv`) with the size of each patch, and writes them as a space-separated text file. Optionally keeps only the relations within one piece.

A patch is a piece of surface in a 3D volume. Each point has 2D coordinates on the patch (`ux,uy`) and a 3D position in the volume (`vx,vy,vz`).

## Build

Needs a C++17 compiler. There are no other dependencies.

```
g++ -O2 -std=c++17 -pthread patch_rel.cpp -o patch_rel
```

## Usage

```
patch_rel DIR rel.csv out.txt [pose.csv (--N piece | --largest L)] [--threads T]
```

| Argument | Meaning |
|---|---|
| `DIR` | Folder of `patch_<N>.bin` files that `rel.csv` describes |
| `rel.csv` | Relations between pairs of patches |
| `out.txt` | Output file (overwritten if it exists) |
| `pose.csv` | Optional. Only write rows where both patches are in one piece, chosen with `--N` or `--largest` |
| `--N piece` | Choose the piece with this number |
| `--largest L` | Choose the `L`th largest piece, by number of patches: 0 is the largest, 1 the second largest, and so on. Pieces of equal size are taken in order of piece number |
| `--threads T` | Number of threads (default: all cores) |

If `pose.csv` is given, exactly one of `--N` and `--largest` is required.

All relations:

```
./patch_rel patches rel.csv out.txt
```

Only those within piece 5:

```
./patch_rel patches rel.csv out.txt pose.csv --N 5
```

Only those within the largest piece:

```
./patch_rel patches rel.csv out.txt pose.csv --largest 0
```

## Output

One row for each relation, in the same order as `rel.csv`:

```
<patch1> <radius1> <patch2> a b c d e f
```

For example:

```
196 325.4126 43 -0.99098491 0.133973537 503.817431 -0.133973537 -0.99098491 438.681464
```

- **`patch1`, `patch2`** are the first and second columns of `rel.csv`.
- **`radius1`** is the largest distance from (0,0) to any point of patch1, in `ux,uy` units.
- **`a`–`f`** are copied unchanged from `rel.csv`. They map patch1's 2D coordinates into patch2's:

```
ux2 = a*ux1 + b*uy1 + c
uy2 = d*ux1 + e*uy1 + f
```

Rows marked as flipped in `rel.csv` are included. The output has no `flipped` column, but these rows can be recognised because `a*e - b*d` is -1 instead of +1.

## Input files

### `patch_<N>.bin`

`N` is the patch number. The file is a list of 20-byte little-endian records with no header:

```cpp
#pragma pack(push, 1)
typedef struct {
    float ux, uy, vx, vy, vz;
} gridPointStruct;
#pragma pack(pop)
```

Points are ignored if any value is not finite, or if the 3D position is (0,0,0) or (-1,-1,-1), which mark missing data.

### `rel.csv`

The output of `patch_align`, with no header:

```
M,N,score,overlap,a,b,c,d,e,f,flipped
```

Files without the `overlap` column are also accepted. `a`–`f` must be in the order shown under [Output](#output), so don't use a file made with `patch_align --svg`.

### `pose.csv`

```
patch,piece,x,y,angle
```

Only `patch` and `piece` are used. A header line is allowed but not required. Patch numbers must match those in `rel.csv`.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Complete |
| 1 | Usage error or fatal error, such as a piece that does not exist |
| 3 | Complete, but some rows were left out because patch1's file was missing, unreadable or had no valid points |

Progress and warnings are printed to stderr.
