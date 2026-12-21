#!/usr/bin/env bash
# Build the native CUDA kernels into native/build/libjht_native_cuda.so (development build).
# Run inside a CUDA pixi env so nvcc, the host compiler and the FFI headers match jaxlib:
#   pixi run -e gpu build-native-cuda        (CUDA 12)
#   pixi run -e gpu13 build-native-cuda      (CUDA 13)
# JHT_CUDA_ARCH sets the GPU targets (default: the GPU of this machine, -arch=native), e.g.
#   JHT_CUDA_ARCH="-gencode arch=compute_90,code=sm_90" (on a node without a GPU).
# JHT_CUDA_MIN_CAPABILITY (10 major + minor, e.g. 80) records the lowest compute capability the
# targets run on; jht then checks the devices against it (unset: no check, as for -arch=native).
# The CUDA and C++ runtimes are linked statically (the library needs only the driver) and only
# jht's entry points are exported (exports.map).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${JHT_NATIVE_CUDA_OUT:-$here/../build/libjht_native_cuda.so}"
inc="$(python -c 'import jax; print(jax.ffi.include_dir())')"
arch="${JHT_CUDA_ARCH:--arch=native}"
mkdir -p "$(dirname "$out")"
# shellcheck disable=SC2086  # $arch holds several words
nvcc -O3 -std=c++17 -shared -Xcompiler -fPIC --cudart=static -Xcompiler -static-libstdc++,-static-libgcc ${CXX:+-ccbin "$CXX"} $arch \
  ${JHT_CUDA_MIN_CAPABILITY:+-DJHT_CUDA_MIN_CAPABILITY=$JHT_CUDA_MIN_CAPABILITY} \
  -Xlinker --version-script="$here/exports.map" \
  -I"$inc" -I"$here" "$here/legendre.cu" "$here/ring.cu" "$here/offgrid.cu" -o "$out"
echo "built $out with $(nvcc --version | tail -1) ($arch)"
