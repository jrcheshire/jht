#!/usr/bin/env bash
# Build the native CPU kernels into native/build/libjht_native.so (development build).
# Run inside the pixi env so the FFI headers match the installed jaxlib:
#   pixi run bash native/build.sh
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
inc="$(python -c 'import jax; print(jax.ffi.include_dir())')"
mkdir -p "$here/build"
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=fast -fPIC -shared \
  -I"$inc" "$here/src/offgrid.cc" -o "$here/build/libjht_native.so"
echo "built $here/build/libjht_native.so"
