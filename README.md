# scrollpipeline
Pipeline for unwrapping and reading CT scans of Herculaneum scrolls

This is designed as a low-dependency quick-build pipeline.

You need recent versions of python and g++, along with libblosc2 and libtiff.

It was developed under windows using Cygwin and NVCC, but should be easy to build and run under linux too.

To use the pipeline you need to do the following:

1. Set relevant parameters in parameters.h : OUTPUT_DIR, SURFACE_ZARR, VOLUME_ZARR and the corresponding X,Y,Z extents and VOXEL_SIZE
2. Run build_pipeline.sh
3. Run run_pipeline.sh

Currently the zarr_1.cpp and zarr_1.h files are setup for use with VC prize scrolls.
