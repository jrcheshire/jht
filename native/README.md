# jaxht-native

Native CPU kernels for [jaxht](https://github.com/jrcheshire/jht) (`import jht`), through
the XLA FFI: the Legendre contraction and the ring stage (per-ring FFTs) of the on-grid
transforms `synthesis` / `adjoint_synthesis` (and everything built on them), the Legendre
contraction and grid stage (theta and phi FFT passes) of the off-grid transforms, and the
off-grid stencil read and spread behind `synthesis_general`, `adjoint_synthesis_general`,
`grid_to_points` and `points_to_grid`.

Install with `pip install jaxht[native]`, which pins this package to jaxht's version. jht
uses the kernels on CPU when they are installed (`jht.set_backend`, default `"auto"`) and
its JAX implementation otherwise; the two agree to rounding (gated at ≤1e-12 relative,
`docs/validation.md`). Wheels: Linux x86-64 (AVX2 +
FMA; on older CPUs jht falls back to JAX), Linux aarch64, macOS arm64.

The CUDA kernels are a separate package built from `cuda/` (`jaxht-native-cuda12` /
`-cuda13`, `cuda/README.md`).

License: MIT (`LICENSE`). The FFTs (per HEALPix ring, and the off-grid theta and phi
passes) use pocketfft by Martin Reinecke and Peter Bell (Max-Planck-Society), vendored in
`third_party/pocketfft/` under the BSD 3-clause license (`third_party/pocketfft/LICENSE.md`).
