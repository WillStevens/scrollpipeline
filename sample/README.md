# sample_patches

Picks `N` evenly spaced points from each patch file in a directory and writes them to a separate output directory.

A patch is a small, flat, roughly octagonal piece of 2D surface embedded in 3D space, centred on 2D coordinates `(0, 0)`. Each patch is stored as a flat array of grid points.

## File format

Input and output files use the same packed binary layout, 20 bytes per point:

```c
#pragma pack(push, 1)
typedef struct {
    float ux, uy;       // 2D patch coordinates
    float vx, vy, vz;   // 3D position
} gridPointStruct;
#pragma pack(pop)
```

There is no header. A file is just the points one after another.

| Input                    | Output                      |
|--------------------------|-----------------------------|
| `<input_dir>/patch_x.bin` | `<output_dir>/sample_x.bin` |

`x` is an integer (it may be negative). Files in the input directory that don't match `patch_<x>.bin` are ignored.

## Building

You need a C++17 compiler.

```sh
g++ -std=c++17 -O2 -pthread -o sample_patches sample_patches.cpp
```

## Usage

```sh
./sample_patches <input_dir> <output_dir> <N> [--seed S] [--threads T]
```

| Argument      | Meaning |
|---------------|---------|
| `input_dir`   | Directory containing `patch_<x>.bin` files. |
| `output_dir`  | Where `sample_<x>.bin` files are written. Created if it doesn't exist. Existing files of the same name are overwritten. |
| `N`           | Number of points to pick from each patch (positive integer). |
| `--seed S`    | Fixed seed, for output that is the same every run. Without it, each run uses a random seed. |
| `--threads T` | Number of worker threads. Defaults to all hardware threads. |

Example:

```sh
./sample_patches patches/ samples/ 50 --seed 42
```

## How points are chosen

Samples are always existing grid points from the patch, with all five floats copied unchanged. No point is picked twice. Spacing is measured in the 2D `(ux, uy)` coordinates.

1. **Farthest-point sampling.** Start at a random grid point, then repeatedly add the grid point farthest from all points chosen so far. This stops samples from bunching together, but tends to put too many on the patch edge.
2. **Lloyd relaxation.** Up to 20 passes. Each pass groups every grid point with its nearest sample, then moves each sample to the free grid point closest to the centre of its group. This evens out the density between the edge and the interior. It stops early if no sample moves.

In a test with 50 samples from a 7,000-point patch, the closest pair of samples was about 7 times farther apart than with plain random sampling. The gaps between neighbouring samples were also much more uniform.

If a patch has fewer than `N` points, all of its points are written and a warning is printed.

## Reproducibility

Each patch gets its own random generator, seeded from `--seed` and the patch number. With the same seed, the output is identical whatever the thread count, the processing order or the compiler.

## Performance

Run time grows roughly with (points per patch) × `N`. Patches are spread across threads, so the speed-up is close to the number of cores.

Measured with patches of 1,000 to 10,000 points (about 5,500 on average) and `N = 50`:

| Threads | Per patch | 50,000 patches |
|---------|-----------|----------------|
| 1       | ~9.8 ms   | ~8 min         |
| 2       | ~5.5 ms   | ~4.5 min       |
| 8 (est.)| —         | ~1–1.5 min     |

On a slow or network drive, reading the files may take longer than the sampling itself.

## Output and exit codes

The program prints a progress line every 1,000 patches, then a summary of how many patches were processed, how many had fewer than `N` points, and how many failed. Warnings and errors go to stderr.

| Exit code | Meaning |
|-----------|---------|
| `0`       | All patches processed. |
| `1`       | Bad arguments, missing input directory, or no patch files found. |
| `2`       | One or more patches could not be read or written. |

A patch whose file size is not a multiple of 20 bytes is still processed. The trailing bytes are ignored and a warning is printed.
