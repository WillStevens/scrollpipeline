#!/bin/bash
#
# Builds every program in the pipeline. Run from Cygwin:
#
#   ./build_pipeline.sh
#
# Everything is built with Cygwin's g++, except patchgen, which is built with
# nmake (nvcc + MSVC). nmake needs the Visual Studio environment, so it is run
# from a small temporary batch file that sets that up first.
#
# Optional environment variables:
#   PYTHON    Python command (default: python)
#   VCVARS    Path of vcvarsall.bat (default: from the newest Visual Studio).
#             Set this if nvcc doesn't support your newest Visual Studio.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

die() { echo "ERROR: $*" >&2; exit 1; }

trap 'rc=$?; rm -f patchgen/_build_tmp.bat; [ $rc -eq 0 ] || echo "BUILD FAILED" >&2' EXIT

# ---------------------------------------------------------------- parameters

echo "== parameters.h"
"${PYTHON:-python}" parse_parameters.py parameters.json
[ -f parameters.h ] || die "parse_parameters.py did not create parameters.h"

# Only copy if changed, so that nmake doesn't rebuild the CUDA code needlessly
for dir in bad_patches patchgen; do
	cmp -s parameters.h "$dir/parameters.h" || cp parameters.h "$dir/parameters.h"
done

# -------------------------------------------------------------- g++ programs

# build FOLDER PROGRAM FLAGS...    compiles FOLDER/PROGRAM.cpp
build() {
	local dir=$1 prog=$2
	shift 2
	echo "== $dir/$prog"
	(cd "$dir" && g++ -std=c++17 "$@" "$prog.cpp" -o "$prog")
}

# AVX code from GCC can crash on Windows (GCC bug 54412), and -march=native
# turns AVX on. patch_align.cpp deals with this itself; anneal_surface doesn't.
native=(-march=native)
case "$(uname -s)" in
	CYGWIN*) native+=(-mno-avx) ;;
esac

build align       patch_align     -O3 -fopenmp-simd -pthread
build anneal      anneal_surface  -O3 "${native[@]}" -fno-math-errno -fopenmp
build bad_patches bad_patches     -O2 -pthread
build centres     patch_centres   -O2
build layout      patch_layout    -O3 -fopenmp
build patch_rel   patch_rel       -O2 -pthread
build sample      sample_patches  -O2 -pthread
build surfacegen  surfacegen      -O2

# --------------------------------------------------------- patchgen (nmake)

echo "== patchgen/patchgen"

command -v cygpath >/dev/null || die "patchgen can only be built from Cygwin on Windows"

if [ -n "${VCVARS:-}" ]; then
	vcvars=$(cygpath -u "$VCVARS")
else
	# 42 is the "Program Files (x86)" folder
	vswhere="$(cygpath -u -F 42)/Microsoft Visual Studio/Installer/vswhere.exe"
	[ -f "$vswhere" ] || die "can't find Visual Studio: set VCVARS to the path of vcvarsall.bat"
	vsdir=$("$vswhere" -latest -products '*' \
		-requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 \
		-property installationPath | tr -d '\r')
	[ -n "$vsdir" ] || die "no Visual Studio with C++ tools found: set VCVARS to the path of vcvarsall.bat"
	vcvars="$(cygpath -u "$vsdir")/VC/Auxiliary/Build/vcvarsall.bat"
fi
[ -f "$vcvars" ] || die "not found: $vcvars"

# Batch files need Windows line endings
sed 's/$/\r/' > patchgen/_build_tmp.bat <<BAT
@echo off
call "$(cygpath -w "$vcvars")" x64
cd /d "%~dp0"
where nvcc >nul 2>nul
if errorlevel 1 (
  echo nvcc is not on the PATH
  exit /b 1
)
nmake /nologo
exit /b %errorlevel%
BAT

# nmake reads MAKEFLAGS too, and would misread one meant for GNU make
(cd patchgen && env -u MAKEFLAGS cmd.exe /c '.\_build_tmp.bat')

echo "== All programs built"