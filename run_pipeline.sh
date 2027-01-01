#!/bin/bash

# Scroll unwrapping pipeline : starts from a surface prediction zarr, outputs the 5 largest segments of the unwrapping

# Load the shared parameters (generated from parameters.json by parse_parameters.py)
source ./parameters.sh || exit 1

# Generate patches until there are no more surface predictions left to visit.
# Use 256 slots, any surface within 3 voxels of a visited point counts as visited.
# Don't generate seeds less than 500 voxels from a current seed.
# Use as much memory as is available.
# On 64Gb laptop with 6Gb GPU I find that PHerc1667 patchgen take 4 minutes, PHerc0490B patchgen takes 21 minutes
patchgen/patchgen g 0 256 3 500 0

# Align overlapping patches with each other, and flip any flipped domains so as to minimise the number of 'flipped' realtionships between patches
align/patch_align $OUTPUT_DIR/patches 4 $OUTPUT_DIR/rel.csv $OUTPUT_DIR/flipped

# Identify some of the patches that cause sheet switching - anneling performance is probably better when it receives a list of these prefiltered patches
bad_patches/bad_patches $OUTPUT_DIR/flipped $OUTPUT_DIR/rel.csv $OUTPUT_DIR/badpatches.csv $OUTPUT_DIR/badpatchscores.csv

# Get the centre of each patch
centres/patch_centres $OUTPUT_DIR/flipped $OUTPUT_DIR/centres.csv

# Sample 50 evenly spaced points form each patch - annealer fits a 4th-degree polynomial to these samples
sample/sample_patches $OUTPUT_DIR/flipped $OUTPUT_DIR/samples 50

# Anneal the surface. 900 seconds is okay for about 65000 patches (e.g. PHerc1667). I have found that 750000 patchs can be done in 7200 seconds.
anneal/anneal_surface --rel $OUTPUT_DIR/rel.csv --centres $OUTPUT_DIR/centres.csv --samples $OUTPUT_DIR/samples --bad $OUTPUT_DIR/badpatches.csv --out $OUTPUT_DIR --time-limit 900 --seed 1

# Get each of the 5 largest pieces (largest by number of patches)
for i in {seq 0 4}; do
  patch_rel/patch_rel $OUTPUT_DIR/flipped $OUTPUT_DIR/rel.csv $OUTPUT_DIR/piece_${i}_rel.csv $OUTPUT_DIR/pose.csv --largest ${i}

  # Layout results of annealing - this positions patches more carefully than annealling does
  layout/patch_layout $OUTPUT_DIR/piece_${i}_rel.csv $OUTPUT_DIR/centres.csv piece_positions_refined_${i}.csv

  # Generate surface from patches
  surfacegen/surfacegen piece_positions_refined_${i}.csv $OUTPUT_DIR/flipped $OUTPUT_DIR/piece_${i}.bin
  
  # Convert to tifxyz
  utility/bin2tifxyz $OUTPUT_DIR/piece_${i}.bin $OUTPUT_DIR/tifxyz/piece_${i}
  
  # Render
  utility/render_from_zarr6 $VOLUME_ZARR $OUTPUT_DIR/piece_${i}.bin -
  
done

