# patch_layout

Lays out a network of surface patches in 2D. Each patch gets a position and an
orientation chosen to:

1. **minimise the stress** between patches. Each pairwise alignment acts as a
   spring that tries to keep its two patches in the relative position and
   orientation the alignment describes.
2. **respect the 3D geometry**. Two patches are never placed closer together in
   2D than their centres are in the 3D volume, because a surface cannot be
   flattened so that two of its points end up closer than they are in space.

It's a single C++17 source file that needs only the standard library.

## Build

```sh
g++ -O3 -std=c++17 -fopenmp patch_layout.cpp -o patch_layout
```

`-fopenmp` is optional. It parallelises the all-pairs 3D check and parts of the
solver.

## Usage

```sh
./patch_layout <alignments.txt> <centres.csv | -> <output.txt> [options]
```

Pass `-` instead of a CSV to lay out the patches without any 3D constraints.

### Input 1: alignments (whitespace separated)

One row per relationship between two patches:

```
<patch1> <radius1> <patch2> a b c d e f
```

- `[a b c; d e f]` is a 2×3 affine transform relating the two patches. It's
  read as `pose(patch1) = pose(patch2) ∘ T`:
  - `θ1 = θ2 + angle(T)`
  - `p1 = p2 + R(θ2)·(c, f)`
- If the 2×2 part is not an exact rotation, the nearest rotation is used:
  `angle = atan2(d − b, a + e)`.
- `radius1` is the radius of patch 1. It scales the rotational spring (see
  [Method](#method)).
- **The first row is the reference patch.** Its `patch2` is `-1` and its
  transform is the identity. It is fixed at x = 0, y = 0, orientation = 0.
- Blank lines and lines starting with `#` are ignored.

Example:

```
2 42 -1 1 0 0 0 1 0
234 44 2 -0.990592 0.136846 -58.2363 -0.136846 -0.990592 -3.2448
305 37 234 -0.662357 -0.749189 48.4915 0.749189 -0.662357 39.7552
```

### Input 2: 3D centres (CSV)

```
<patch>,vx,vy,vz
```

A header line, or any line that doesn't parse, is skipped. Patches with no
centre are laid out but are not distance-constrained (a warning says how many).

### Output

One row per patch, in order of first appearance in the alignment file:

```
<patch> x y orientation
```

The orientation is in radians, in [−π, π).

The progress report and final statistics go to stderr. The exit code is 0 on
success and 2 if some pair still violates the 3D rule when the program stops.

## Units: set `--scale3d` correctly

**This is the setting most likely to need changing.** The 3D distances are
multiplied by `--scale3d` and then compared with distances in the 2D layout.
So `--scale3d` must convert 3D volume units into the units of the alignment
translations (`c`, `f`):

```
scale3d = (2D units) / (one 3D unit)
```

For example, if the 2D patches are rendered at half the volume's resolution,
use `--scale3d 0.5`.

If the scale is wrong, the 3D rules contradict good alignments. Typical
symptoms:

- the 3D check rejects a large share of the alignments, with a large
  tolerance;
- the alignment graph falls apart into thousands of disconnected components;
- millions of pairs overlap before the 3D constraints are applied, and the
  stress rises instead of falling.

`check_units.py` (below) estimates the right value from your files.

## Method

The problem is solved as an **SE(2) pose-graph optimisation with pairwise
minimum-distance inequality constraints**, using an **augmented Lagrangian
method** with a **Levenberg–Marquardt** inner solver.

### Springs

For an alignment between patches i and j with transform T = (t, α):

| spring      | residual                                         |
|-------------|--------------------------------------------------|
| translation | `e_t = p_i − p_j − R(θ_j)·t`                     |
| rotation    | `e_r = rot_weight · radius_i · wrap(θ_i − θ_j − α)` |

Multiplying the rotation error by the radius measures a misorientation as the
distance it moves the patch's rim. That keeps both springs in the same length
units.

Each spring goes through a robust loss. The default is a **Cauchy** loss whose
scale is estimated from the data. A grossly wrong alignment, such as a patch
matched to the neighbouring sheet, then goes slack instead of folding the
layout. `--robust none` gives pure quadratic springs.

### Pipeline

0. **3D check of alignments.** A genuine alignment can't put two patch centres
   closer together on the sheet than they are in 3D (`|t| ≥ d3`). Alignments
   that break this by more than a tolerance are dropped. The default tolerance
   is three robust standard deviations of `d3 − |t|`.
1. **Robust linear initialisation**, in the spirit of LAGO. A spanning-tree
   guess is followed by iteratively reweighted least squares over *all*
   alignments: orientations first, then positions with the orientations held
   fixed. Each step is a weighted graph-Laplacian solve. Errors are averaged
   around every loop in the graph instead of building up along tree branches,
   and inconsistent alignments are down-weighted.
2. **Springs-only Levenberg–Marquardt** on the full nonlinear problem.
3. **Augmented Lagrangian rounds** that add the constraint
   `|p_i − p_j| ≥ scale3d·|v_i − v_j|` for every pair of patches, not just
   neighbours. Only pairs that are violated, nearly violated, or currently
   binding are kept in the active set. The set is capped (`--max-active`) so
   memory stays bounded. Each pair has a Lagrange multiplier, and the penalty
   weight increases only while violations stop shrinking.
4. **Final projection.** Any pair that still overlaps by a tiny amount is
   pushed apart along the line joining the two patches. All pairs are then
   rechecked, so the 3D rule holds exactly.

Each LM step is solved exactly with a sparse LDLᵀ factorisation. The
fill-reducing ordering is a nested dissection by recursive coordinate
bisection of the current layout. If that factor would be too large, the
program factors only the springs and uses that factor to precondition
conjugate gradients.

Disconnected parts of the alignment graph are placed side by side to the right
of the reference component. Their position relative to it is arbitrary, and a
warning is printed.

## Options

| option | default | meaning |
|---|---|---|
| `--scale3d s` | 1 | multiply 3D distances by `s` before comparing (see [Units](#units-set---scale3d-correctly)) |
| `--tolerance t` | 0 | require only `|p_i − p_j| ≥ d3 − t`. 0 means strict |
| `--robust none\|huber\|cauchy` | cauchy | spring loss |
| `--robust-scale k` | auto | robust-loss scale in length units |
| `--huber k` | | shorthand for `--robust huber --robust-scale k` |
| `--rot-weight w` | 1 | weight on the rotational springs |
| `--no-radius` | | don't scale rotation residuals by the patch radius |
| `--reject-3d t` | auto | drop alignments with `|t| < d3 − t` before solving. Negative turns the check off |
| `--residuals f` | | write per-alignment errors and weights to `f` |
| `--init-out f` | | also write the layout from before the 3D constraints |
| `--slack s` | 1e-3 | internal safety margin on the 3D constraint |
| `--margin m` | 0.02 | active-set look-ahead (fraction of the target distance) |
| `--max-active n` | 5e6 | cap on constraint pairs handled per round |
| `--max-outer n` | 100 | maximum number of augmented Lagrangian rounds |
| `--max-lm n` | 200 | maximum LM iterations, springs-only stage (rounds use ≤ 50) |
| `--rho-max r` | 1000 | cap on the constraint penalty weight (springs have weight 1) |
| `--cg` | | use conjugate gradients instead of the sparse direct solver (less memory, much slower) |
| `--cg-iters n` | 10000 | maximum CG iterations per LM step |
| `--quiet` | | less progress output |

Setting the environment variable `PL_DEBUG=1` prints every LM iteration.

## Reading the output

A typical run reports:

```
3D check of alignments: N rejected ...
Robust initialisation: rotation scale ..., translation scale ..., N alignment(s) look inconsistent
Robust loss: Cauchy, scale ...
Unconstrained relaxation: stress ... after N LM iterations
Layout before 3D constraints: N pair(s) closer in 2D than in 3D (worst by ...)
Round  1: stress ...  LM its ...  active ...  binding ...  violating ...  worst ...  rho ...
...
Final projection: ...
Final quadratic stress: ...   RMS translation error: ...   RMS rotation error: ...
N alignment(s) effectively ignored as inconsistent (weight < 0.1)
3D constraint satisfied for all N pairs (M binding)
```

- **Rejected / inconsistent alignments** should be a small fraction. If many
  are rejected, check `--scale3d` first.
- **Round lines:** `violating` and `worst` should fall towards 0. The stress
  usually rises a little at first, as the constraints push overlapping patches
  apart, and then levels off.
- **`--residuals` file:** columns are
  `patch1 patch2 translation_error rotation_error_degrees weight`. Alignments
  rejected by the 3D check are listed with weight 0 and marked `rejected-3d`.
  Sort by error to find the alignments the rest of the network disagrees with.

## Strict vs tolerant 3D rule

On a gently curved sheet, nearby patches are almost exactly as far apart in 3D
as on the flattened sheet, so the constraint is nearly tight for a very large
number of pairs. Noise makes about half of them slightly too close, and a
strict rule can only push them apart. The result is a slight overall stretch
of the layout: about 0.4% in synthetic tests.

Setting `--tolerance` to about the alignment noise (the "translation scale"
printed at start-up) removes most of that bias and usually makes the run
faster. The price is that pairs may end up to `t` closer than their 3D
distance.

## Performance

The 3D check compares every pair of patches, so its cost grows with the square
of the number of patches. Reference timings on 2 cores, synthetic rolled-up
sheet:

| patches | alignments | pairs checked | time | memory |
|---|---|---|---|---|
| 9,250 | 19,926 | 43 M | ~8 min strict, ~4 min with `--tolerance 3` | < 1 GB |
| 27,750 | 59,781 | 385 M | ~21 min strict | < 1 GB |

## Helper scripts

| script | purpose |
|---|---|
| `check_units.py alignments.txt centres.csv` | Compares each alignment's implied centre distance with the 3D centre distance. Tests a different scale and patch frames whose origin isn't the patch centre, and suggests a `--scale3d` value. |
| `gen_spiral.py prefix [cross_frac] [rand_frac] [seed]` | Generates a synthetic scroll-like test set (spiral sheet, sparse alignments, random and cross-sheet bad alignments) with ground truth. |
| `evalsp.py prefix layout.txt` | Compares a layout with the ground truth from `gen_spiral.py`. |

## Limitations

- Every pair of patches is checked against the 3D rule, which becomes slow for
  very large collections (hundreds of thousands of patches).
- Patches outside the reference component have no meaningful placement
  relative to it.
- An alignment that is the only link between two parts of the graph can't be
  checked against anything else. If it's wrong, the part beyond it is
  misplaced, unless the 3D check catches it.
- With the default robust loss, the reported "stress" in the round lines is
  the robust cost. The final line also reports the plain quadratic stress.
