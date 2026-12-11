#!/usr/bin/env bash
# Build the native CPU kernels into native/build/libjht_native.so (development build).
# Run inside the pixi env so the FFI headers match the installed jaxlib:
#   pixi run build-native
# -ffp-contract=off: the stencil base must round as in jht (multiply-adds that may fuse
# are std::fma). On x86-64, -march=native for hardware FMA (std::fma is a slow library
# call without it); arm64 has it in the baseline.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
inc="$(python -c 'import jax; print(jax.ffi.include_dir())')"
flags=(-std=c++17 -O3 -ffp-contract=off -fPIC -shared)
[[ "$(uname -m)" == "x86_64" ]] && flags+=(-march=native)
[[ "$(uname -s)" == "Linux" ]] && flags+=(-pthread)
mkdir -p "$here/build"
"${CXX:-c++}" "${flags[@]}" -I"$inc" "$here/src/offgrid.cc" "$here/src/cpu_check.cc" \
  -o "$here/build/libjht_native.so"
echo "built $here/build/libjht_native.so with ${CXX:-c++} ${flags[*]}"
