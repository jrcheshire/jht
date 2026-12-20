# jaxht-native-cuda12 / jaxht-native-cuda13

Native CUDA kernels for [jaxht](https://github.com/jrcheshire/jht) (`import jht`): the
half-grid Legendre contraction of the on-grid and off-grid transforms (spin 0–3, synthesis and
adjoint), the on-grid ring stage and the off-grid stencil (read at the points and its
transpose), through the XLA FFI. jht loads them when this package is
installed and JAX has a CUDA backend; the transforms then run them on the GPU under
`jht.set_backend("auto")` (the default) or `"native"`. Without them, the same transforms run
jht's JAX implementation.

```bash
pip install "jaxht[cuda12]"   # with jax[cuda12]
pip install "jaxht[cuda13]"   # with jax[cuda13]
```

Install the one matching the CUDA major version of your JAX; each pins this package to jaxht's
own version. The CUDA runtime is linked statically, so only an NVIDIA driver of that major
version or newer is needed. Linux x86-64 and aarch64; GPUs of compute capability 8.0 and up
(native code for 8.0, 8.6, 9.0 and 10.0, PTX beyond; run on 8.6 and 9.0). On an older GPU jht
warns and runs its JAX implementation. Float64 only.

Licence: this package's own code is MIT. The library in the wheels statically links NVIDIA's
CUDA Runtime, which is NVIDIA's software, redistributed under the
[CUDA Toolkit EULA](https://docs.nvidia.com/cuda/eula/index.html) and not covered by the MIT
licence (see `NOTICE`).

Development build from a checkout: `pixi run -e gpu build-native-cuda` (or `-e gpu13`), which
writes `native/build/libjht_native_cuda.so`; jht finds it there, or at `$JHT_NATIVE_CUDA_LIB`.
