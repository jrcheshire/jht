# jaxht-native

Native CPU kernels for [jaxht](https://github.com/jrcheshire/jht) (`import jht`): the
off-grid stencil read and spread behind `synthesis_general`, `adjoint_synthesis_general`,
`grid_to_points` and `points_to_grid`, through the XLA FFI.

Install with `pip install jaxht[native]`, which pins this package to jaxht's version. jht
uses the kernels on CPU when they are installed (`jht.set_backend`, default `"auto"`) and
its JAX implementation otherwise; results agree to ~1e-14. Wheels: Linux x86-64 (AVX2 +
FMA; on older CPUs jht falls back to JAX), Linux aarch64, macOS arm64.
