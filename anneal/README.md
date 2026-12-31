# anneal_surface

Chooses which patches to omit from a 2D surface embedded in 3D, by simulated annealing.

## Build

    g++ -std=c++17 -O3 -march=native -fno-math-errno -fopenmp anneal_surface.cpp -o anneal_surface

It also builds and gives the same results without `-fopenmp`.

## Run

Unzip `samples.zip` first. The output directory must already exist.

    ./anneal_surface --rel rel.csv --centres patchVolCoords.csv --samples samples \
        --bad badpatches.csv --out results --time-limit 900 --seed 1

- `rel.csv`: patch1,patch2,score,overlap,a,b,c,d,e,f,flip, with overlap in square voxels on the 3D
  surface. Files without the overlap column still work, ordered by score only.
- `excluded.csv`: omitted patch numbers, including bad patches still omitted. Usable as `--initial`.
- `poses.csv`: patch,piece,x,y,angle. Angle in radians; x = c, y = f, angle = atan2(d, a) in rel.csv terms.
- The best state so far is saved to `excluded.csv` at each progress report. `poses.csv` is written at the end.
- Use `--iterations N --time-limit 0` for an exactly repeatable run. Timed runs vary slightly.
- `--score-only --initial FILE` scores a list without annealing.

Use `poses.csv` as the record of the layout, and `--initial-poses poses.csv` to continue from it. The
positions are averaged again first, so the score starts lower and then recovers. Starting from
`excluded.csv` assembles the pieces again from scratch.

## Main options (`--help` lists all of them)

| Option | Default | Meaning |
|---|---|---|
| `--keep-bad` | off | keep every patch in `--bad` omitted |
| `--initial FILE` | none | starting state, instead of `--bad` |
| `--max-gap X` | 7 | ignore relations whose patches are further apart than X voxels in 3D where they overlap |
| `--order-score A`, `--order-overlap B` | 1, 0.0003 | relations are used in order of A * score + B * overlap, highest first |
| `--join-support N` | 1 | patches on each side that must agree on a join (3, then 2, are always tried first) |
| `--join-conflict`, `--join-slack` | 0.2, 1200 | how much 3D conflict a join may cause |
| `--top-pieces N` | 50 | only the area of the N largest pieces counts; penalties count for every piece |
| `--piece-cost X` | 1000000 | a piece adds its area minus X, or nothing if that is negative, so joining two large pieces gains X |
| `--join-trials N` | 4 | refused joins with good support are averaged and scored; stop after N failures per round |
| `--initial-poses FILE` | none | start from the layout in a poses.csv |
| `--smooth-rounds N` | 6 | how often positions are averaged and joins retried |
| `--sample-step N` | 5 | score every Nth grid point in x and y |
| `--w-overlap`, `--w-stretch` | 10, 0.2 | penalty weights |
| `--normal-ok/bad` | 4, 12 | voxels, along the surface normal |
| `--tangent-ok/bad`, `--stretch-ok/bad` | 10, 40 | voxels, beyond the drift allowance |
| `--drift X` | 0.4 | allowed drift is X * L^2 voxels in a loop of L patches |
| `--min-piece N` | 20 | smaller pieces add no area |
| `--threads N` | all cores | results do not depend on this |

## How the layout works

1. Relations whose two patches overlap in 2D but lie more than `--max-gap` voxels apart in 3D are
   dropped: they link neighbouring sheets. The alignment score does not reveal this.
2. Pieces are assembled by joining parts, best supported joins first. Two parts are often linked at
   several placements, such as the right one and one on the next sheet, so each placement is tried. A join is refused if the two parts
   would then lie on top of each other at different depths.
3. Positions are averaged over all neighbours, so small errors do not add up and pieces stay straight.
4. Well supported joins that were refused are tried again after averaging, which can close a small misfit,
   and kept if the score improves (early in a run, or falls only slightly).
5. Annealing omits and reinstates patches. Steps 2 to 4 are repeated at intervals.

Score = sum over the `--top-pieces` largest pieces of max(0, area - piece-cost)
        - w-overlap * overlap - w-stretch * stretch.

With the default cost, pieces under roughly 500 patches add nothing. Lower `--piece-cost` to keep them.

## Results on the example data (15 minutes, 1 core, ordered by score only)

| | Seed 1 (supplied) | Seed 2 |
|---|---|---|
| Score | 61.7 M | 61.2 M |
| Largest piece | 30554 | 29845 |
| Omitted | 14903 | 15240 |
| Patches on a distant sheet in the largest piece | 0 | 0 |

## Placement order: score and overlap

Only the ratio of A to B matters. With 1 and 0.0003, 1000 square voxels count as much as 0.3 of score.
Relations whose overlap passed the 3D gap check always come before those that could not be checked.

Tested with overlaps computed from the sample patches (`rel_overlap.csv`), before annealing, on six
patch selections. "Correct" means agreeing with the reference layout.

| B (A = 1) | Correct relations missed | Mean score | Spread of score (sd) |
|---|---|---|---|
| 0 | 0.90% | 32.5 M | 8.0 M |
| 0.00001 | 0.66% | 36.1 M | 2.5 M |
| 0.00003 | 0.70% | 31.4 M | 6.3 M |
| 0.0001 | 0.63% | 36.6 M | 1.5 M |
| **0.0003** | **0.59%** | **36.6 M** | **2.6 M** |
| 0.001 | 0.56% | 32.3 M | 11.9 M |
| 1 | 0.57% | 26.9 M | 15.0 M |

After 15 minutes of annealing: 62.3 M and 63.6 M with overlap (seeds 1 and 2), 60.9 M and 63.5 M without.

Do not use a large B with `--max-gap 0`: neighbouring sheets often overlap a lot, so overlap is only a
good guide after the 3D check.

## Large inputs

- Progress is best judged by "moves per patch" in the log. Overlaps clear up properly after about 1-2.
  A note at the end of the run estimates the `--time-limit` needed for 2.
- Layout rounds now wait until annealing has had `--round-rest` times (4) as long as the last round took.
- The best state from before a layout round is kept, and restored at the end if nothing beats it.
- `poses.csv` is only written at the end; `excluded.csv` is updated at each progress report.

Tested on four copies of the example data (217116 patches, 2 cores, --time-limit 900):

| | Moves | Score | Overlap penalty | Peak memory |
|---|---|---|---|---|
| Before | 27312 | 173.1 M | 7.57 M | not measured |
| Now | 133474 | 226.9 M | 3.13 M | 4.9 GB |

## OpenMP

Used for loading, the 3D check, full scoring, and moves that re-place at least `--parallel-min` patches.
Assembly and averaging are serial. In the first version, 2 cores made loading and scoring about 1.8 times
faster and annealing 1.35-1.6 times faster; this version has not been re-timed.
