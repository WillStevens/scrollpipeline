# ============================================================
# Windows NMake Makefile for patchgen.exe
# Compiler: NVIDIA nvcc
# Host compiler: Microsoft MSVC
#
# Release build:  nmake
# Debug build:    nmake clean  then  nmake DEBUG=1
# CPU test build: nmake patchgen_cpu.exe     (very slow, only for testing without a GPU)
#
# blosc2.dll must be next to patchgen.exe, or in a folder on the PATH
# ============================================================

NVCC = nvcc

# /O2 = optimisation, /W4 = warning level 4, /openmp = OpenMP support
# Debug: /Od = no optimisation, /Z7 = debug info in each .obj, /DEBUG = linker writes a .pdb
!IFDEF DEBUG
NVCCFLAGS = -O0 -std=c++17 -arch=native -Xcompiler=/Od -Xcompiler=/Z7 -Xcompiler=/W4 -Xcompiler=/openmp -Xcompiler=/EHsc
LDEBUG    = -Xlinker=/DEBUG
!ELSE
NVCCFLAGS = -O3 -std=c++17 -arch=native -Xcompiler=/O2 -Xcompiler=/W4 -Xcompiler=/openmp -Xcompiler=/EHsc
LDEBUG    =
!ENDIF

# Adjust this to match your installation
BLOSC2_DIR = C:/libs/blosc2

INCLUDES = -I$(BLOSC2_DIR)/include

LIBS = $(BLOSC2_DIR)/lib/blosc2.lib \
       cudart_static.lib

OBJS = patchgen.obj volume_cache.obj calcvectorfield.obj common_types.obj \
       bigpatch.obj erasepoints.obj zarr_1.obj

all: patchgen.exe

.SUFFIXES: .cpp .cu .obj

.cpp.obj:
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

.cu.obj:
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

patchgen.exe: $(OBJS) patch_engine_cuda.obj
	$(NVCC) -o patchgen.exe $(OBJS) patch_engine_cuda.obj $(LIBS) -Xcompiler=/openmp $(LDEBUG)

patchgen_cpu.exe: $(OBJS) patch_engine_cpu.obj
	$(NVCC) -o patchgen_cpu.exe $(OBJS) patch_engine_cpu.obj $(LIBS) -Xcompiler=/openmp $(LDEBUG)

ENGINE_H = patch_engine_impl.h patch_kernels.h patch_engine.h vf_core.h vf_table.h calcvectorfield.h vec3.h parameters.h zarr_1.h

patch_engine_cuda.obj: patch_engine_cuda.cu $(ENGINE_H)

patch_engine_cpu.obj: patch_engine_cpu.cpp $(ENGINE_H)

patchgen.obj: patchgen.cpp parameters.h bigpatch.h erasepoints.h patch_engine.h volume_cache.h common_types.h vec3.h

volume_cache.obj: volume_cache.cpp volume_cache.h patch_engine.h parameters.h zarr_1.h

calcvectorfield.obj: calcvectorfield.cpp calcvectorfield.h parameters.h vec3.h zarr_1.h

common_types.obj: common_types.cpp common_types.h vec3.h parameters.h

bigpatch.obj: bigpatch.cpp bigpatch.h common_types.h vec3.h

erasepoints.obj: erasepoints.cpp erasepoints.h bigpatch.h common_types.h vec3.h

zarr_1.obj: zarr_1.cpp zarr_1.h

clean:
	-del /Q *.obj
	-del /Q *.exe
	-del /Q *.pdb
	-del /Q *.ilk
