# patchgen

Grows surface patches from a scroll's surface prediction, on an NVIDIA GPU.

Each patch is a small square mesh that starts at a seed point and spreads across the papyrus sheet. The program generates large numbers of overlapping patches that together cover the surface. It doesn't align them: patches can be flipped relative to each other, and some may have strayed onto the wrong sheet. A later alignment stage has to deal with that.

## Building

Requires CUDA (`nvcc`), Microsoft Visual C++ and blosc2.

1. Set `BLOSC2_DIR` in the `Makefile`.
2. Edit `parameters.h` (see below).
3. Run `nmake`.
4. Put `blosc2.dll` next to `patchgen.exe`, or in a folder on the `PATH`.

`nmake patchgen_cpu.exe` builds a very slow version that needs no GPU, for testing only.

Note that this uses a bespoke ZARR reader in zarr_1.cpp and zarr_1.h produced from a code generator.
A separate subfolder of this repo will contain details about how to generate these files for a given scroll.

## Usage

```
patchgen g|r [numPatches] [slots] [spacing]
```

| Argument | Default | Meaning |
|---|---|---|
| `g` or `r` | | `g` starts a new run from the seed point in `parameters.h`. It refuses to run if the output folder already has data in it. `r` continues an earlier run. |
| `numPatches` | 100 | Number of patches to try, including those that are rejected |
| `slots` | 64 | Maximum number of patches growing at the same time |
| `spacing` | 600 | Minimum distance, in voxels, between the seeds of patches growing at the same time. A smaller value lets more patches grow at once, but they overlap more, so each covers less new surface. |

For example, to start a run and then add to it:

```
patchgen g 10000
patchgen r 50000
```

## Parameters

These are set in `parameters.h`, so rebuild after changing them. If you generate that file from `parameters.json`, make changes there instead. The file is shared with other programs, and patchgen ignores any parameter not listed here.

**Input and output**

| Parameter | Meaning |
|---|---|
| `SURFACE_ZARR` | Folder of the surface prediction zarr. Surface voxels must be 255. It is fastest if all others are 0. |
| `OUTPUT_DIR` | Output folder, created if necessary |
| `VOL_SIZE_X/Y/Z` | Size of the volume in voxels |
| `VOL_OFFSET_X/Y/Z` | Offset of the volume, normally 0 |

**First seed**

| Parameter | Meaning |
|---|---|
| `SEED_X/Y/Z` | Starting point of the first patch. Must be a surface voxel. |
| `SEED_AXIS1_X/Y/Z`, `SEED_AXIS2_X/Y/Z` | Directions of the first patch's two axes: unit vectors, at right angles, lying roughly along the surface |
| `RANDOM_SEED` | Seed for random choices. Runs still aren't exactly repeatable, because the choices also depend on which patches finish first. |

**Patch growth**

| Parameter | Current value | Meaning |
|---|---|---|
| `QUADMESH_SIZE` | 4 | Distance between neighbouring mesh points, in voxels |
| `MAX_GROWTH_STEPS` | 125 | Growth steps before a patch is complete. A full patch reaches about 250 voxels from its seed. If you increase this, increase `spacing` too. |
| `MIN_PATCH_ITERS` | 45 | Patches that stop before this many growth steps are rejected |
| `HIGH_STRESS_THRESHHOLD` | 0.05 | A patch stops growing when the mesh is too stretched or squashed at any point. Measured as the average squared error, in voxels, of the distances to its neighbours. |

**Simulation**

| Parameter | Current value | Meaning |
|---|---|---|
| `SPRING_FORCE_CONSTANT` | 0.05 | Strength of all forces on the mesh |
| `VECTORFIELD_CONSTANT` | 0.0032 | Pull towards the surface, relative to the springs |
| `FRICTION_CONSTANT` | 0.6 | Fraction of its velocity that a point keeps in each iteration |
| `RELAX_FORCE_THRESHHOLD` | 0.015 | The mesh has settled when no force is larger than this |
| `MIN_RELAX_ITERATIONS`, `MAX_RELAX_ITERATIONS` | 15, 100 | Limits on the number of iterations between growth steps |

**Choosing new seeds**

| Parameter | Current value | Meaning |
|---|---|---|
| `CURRENT_BOUNDARY_ERASE_DISTANCE` | 10 | Existing boundary points this close to a new patch are removed |
| `NEW_BOUNDARY_ERASE_DISTANCE` | 5 | Points on a new patch's edge this close to the existing surface aren't added to the boundary |

Settings for memory use and the interval between saves are at the top of `patchgen.cpp`.

## How it works

**Growing a patch.** A patch starts as five points around its seed. It then repeats two steps:

1. **Relax:** springs keep the mesh evenly spaced, while a force field calculated from the surface voxels pulls each point towards the middle of the sheet. This continues until the mesh settles.
2. **Grow:** new points are added around the edge by extending the mesh. They must land on surface voxels, and not too close to existing points.

Growth ends when the patch is complete or the stress is too high. A patch is also abandoned early if it hardly grows at all.

**Covering the surface.** Every patch that is kept is added to the surface, and its outermost points to the boundary. New seeds are picked at random from the boundary, so the surface spreads outwards from the first seed. The run ends after `numPatches` patches, or when there are no usable seeds left.

**Running quickly.** All patches grow together in shared GPU jobs, and a finished patch is replaced straight away. Meanwhile, CPU threads load the zarr, update the surface, pick seeds and save the results.

## Output

| In `OUTPUT_DIR` | Contents |
|---|---|
| `patches/patch_N.bin` | One file per patch. For each point: mesh coordinates `x, y`, then volume position `x, y, z`. |
| `surface.bp` | All points of all patches, stored by location |
| `boundary.bp` | Points that can still be used as seeds |

Patch numbers have gaps where patches were rejected.

The surface and boundary are saved in the background about every 20 seconds. After a crash, use `r` to continue from the last completed save. Patches finished since then stay in `patches`, but aren't in the surface, so the same areas may be covered again.

## Reading the statistics

At the end of a run:

- **Patches growing on average** well below `slots` means there aren't enough seeds far enough apart. More slots won't help.
- **Surface: new chunks** shows how much surface was covered. Use it as well as patches per second when comparing settings.
- **Patches waiting for voxels** should be a few percent. If it's high, loading the zarr is the bottleneck.
