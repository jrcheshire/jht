# Configuration

Process-wide settings, environment variables, and building the native kernels. All settings
are read when a transform is traced: set them before the first call of a jitted function
(a function already compiled keeps the setting it was compiled with).

| setting | default | applies to |
|---|---|---|
| `set_backend("auto" \| "jax" \| "native")` | `"auto"` | which implementation runs ([Backends](#backends)) |
| `set_ell_block(k)` | `"auto"` | JAX Legendre contraction ([Legendre block size](#legendre-block-size)) |
| `set_azimuth_fft_mode("unrolled" \| "looped")`, `enable_looped_fft()` | `"unrolled"` | JAX ring stage ([Ring FFT mode](#ring-fft-mode)) |
| `set_cap_chunk(g)` | `"auto"` (32) | JAX ring stage, looped mode |
| `enable_compilation_cache(directory, *, min_compile_time_secs=1.0)` | off | JAX's on-disk compilation cache |
| `clear_plan_cache()` | | releases the native CPU kernels' FFT plans |

Each `set_*` has a matching `get_*`.

## Backends

Parts of the transforms have compiled implementations next to the JAX one:

| part | native CPU (`jaxht-native`) | native CUDA (`jaxht-native-cuda12/13`) |
|---|---|---|
| Legendre contraction, on-grid and off-grid harmonic stage (spin 0–3) | yes | yes |
| on-grid ring stage (assembly, phase, per-ring FFTs) | yes | yes (FFTs by XLA) |
| off-grid grid stage (θ and φ passes) | yes | no: JAX |
| off-grid stencil read and spread | yes | yes |

`jht.set_backend` chooses:

- **`"auto"`** (default): on each platform, the native kernels where they are installed and
  cover the call, the JAX implementation otherwise.
- **`"jax"`**: always the JAX implementation.
- **`"native"`**: as `"auto"`, but raises where the native kernels do not cover a call
  (the cases below; `RuntimeError`, or `NotImplementedError` for second derivatives in the
  points), and at `set_backend` if no native library loaded. On a GPU, the off-grid grid
  stage, which has no CUDA kernels, runs the JAX implementation.

What the native kernels cover; outside it `"auto"` runs the JAX implementation:

- float64 only: with `jax_enable_x64` off, the native kernels are not used.
- The stencil and grid stage take float64 / complex128 data and float64 points, not
  float32.
- Prepared points with stored weights (called with `loc=None`) use the JAX stencil.
- Derivatives with respect to the points: the native stencil gives first derivatives;
  second and higher derivatives use the JAX stencil.
- The native Legendre kernels recompute the recursion and do not read stored tables
  (`tables=`); jht warns once when tables are passed to them.

Which platform a program runs on is JAX's device placement. Each native operation lowers per
platform (`jax.lax.platform_dependent`), so a program exported for several platforms runs
the CPU kernels on CPU, the CUDA kernels on a CUDA GPU, and the JAX implementation
elsewhere. Results of the native and JAX implementations agree to rounding (the gates are in
[validation.md](validation.md#native-and-cuda-kernels)).

### Loading

jht looks for the CPU library at `$JHT_NATIVE_LIB`, then in the installed `jaxht-native`
package, then in `native/build/` of a source checkout; the CUDA library at
`$JHT_NATIVE_CUDA_LIB`, then in `jaxht-native-cuda12` / `-cuda13`, then in `native/build/`.
The libraries are loaded on first use (the first transform traced, `set_backend("native")`
or `clear_plan_cache()`), so the variables may be set after `import jht`. jht does not use a
library, and warns once, when:

- the package's version differs from jaxht's,
- the library's kernel-interface version differs from jht's (a stale development build:
  rebuild it),
- on x86-64, the CPU lacks any of AVX2, FMA, BMI2 and F16C (`x86-64-v3`, the wheel's
  baseline),
- for CUDA: the driver does not support the library's CUDA major version, or a visible GPU
  is below the library's minimum compute capability (8.0 for the wheels).

Without a CUDA backend in JAX the CUDA library is not loaded, silently.
`jht.set_backend("native")` reports the reason when no library is usable.

### Threads and repeatability

The CPU kernels run on XLA's CPU thread pool, capped by `JHT_NATIVE_THREADS` when it is a
positive integer (read once per process). Each output element is written by one task, so
results are bitwise repeatable and independent of the thread count, and a `vmap` batch
equals a loop of single calls, with one exception: a batch always runs the buffered form of
the Legendre contraction, and where a single map's spin-s adjoint runs fused by default
(arm64 builds; `kFusedByDefault` in `native/src/legendre.cc`) the two agree to rounding
(≤ 1e-13 of the largest output), not bitwise.

The CUDA contraction's synthesis is bitwise repeatable and the same for a batch as for each
map. Its adjoint splits an order's rings over several thread blocks when there are few
orders and adds their sums with atomics, so repeated calls agree to rounding (≤ 1e-13), not
bitwise. Through the ring stage's FFTs a batch and a single map agree to rounding.

The CUDA stencil's read is bitwise repeatable, and a batch equals a loop of single calls. Its
spread adds into the grid with atomics, so repeated calls, and a batch against single calls,
agree to rounding (≤ 1e-13), not bitwise; so do the adjoint off-grid transforms and the
gradients in the aₗₘ that run through it.

### FFT plan cache

The native CPU ring stage keeps one FFT plan and phase table per ring length for the life
of the process: at the largest nside used, about `5.5·nside²` complex values once spin 0 has
run and `10.5·nside²` once both spins have, 16 B each (about 0.37 / 0.70 GB at nside 2048,
1.5 / 2.8 GB at nside 4096). `jht.clear_plan_cache()` releases them and returns how many were held; the
next transform rebuilds what it needs. It is safe while transforms run in other threads.

## Legendre block size

The JAX Legendre contraction runs the recursion in blocks of `K` steps and contracts each
block as one matrix product. `jht.set_ell_block(k)` fixes `K`; `"auto"` takes
`K = clamp(512 MiB / (n_stacks · ⌈(lmax+1)/2⌉ · 2·nside · 8 B), 1, 32)`, which is 32 up to
beyond nside 512 and smaller above (`n_stacks` = 2 for spin s > 0). `K` changes only the order
of the ℓ-sum, so results agree to rounding for every `K`; larger `K` is faster for batches.
Stored tables fix their own `K` when built. The native kernels do not use this setting.

## Ring FFT mode

The JAX ring stage transforms each HEALPix ring at its exact length. In the default
`"unrolled"` mode the polar caps compile one FFT per distinct ring length, about nside of
them, which dominates compile time at large nside
([performance.md](performance.md#compile-time)). Two remedies:

- `jht.enable_compilation_cache(directory)` turns on JAX's persistent compilation cache, so
  each program compiles once across processes. It changes JAX's global configuration;
  like float64, call it from the entry point.
- `jht.set_azimuth_fft_mode("looped")` (or `jht.enable_looped_fft()`) evaluates every cap
  ring through one common-length Bluestein (chirp-z) transform inside a `lax.scan`, so the
  compiled program holds O(1) FFT kernels instead of ~nside. The equatorial belt keeps its
  direct FFT. It costs extra arithmetic on the cap rings; results agree with `"unrolled"`
  to FFT rounding. Use it for programs with many transforms at large nside, where the
  unrolled program's size becomes the limit.

`jht.set_cap_chunk(g)` sets how many cap ring pairs the looped scan transforms per step
(default 32, capped at `nside − 1`); each step holds `O(g · L)` complex values per channel,
with the common length `L ≈ lmax + 4·nside`, times any `vmap` batch. Results match `g = 1` to FFT rounding.

These settings do not apply to the native ring stages: the CPU kernels transform each ring
at its exact length, and the CUDA kernels use their own Bluestein grouping.

## Environment variables

| variable | read by | effect |
|---|---|---|
| `JHT_NATIVE_LIB` | jht, when the library is first loaded | path of the CPU library to load |
| `JHT_NATIVE_CUDA_LIB` | jht, when the library is first loaded | path of the CUDA library to load |
| `JHT_NATIVE_THREADS` | CPU kernels, once | caps the threads of the native CPU kernels |
| `JHT_NATIVE_LEGENDRE_KERNEL` | CPU kernels, per call | `fused` or `buffered` forces one form of the Legendre contraction (testing and benchmarking) |
| `JHT_CUDA_ADJOINT` | CUDA kernels, per compiled program | `"BT,R"`: the adjoint contraction's batch tile (1, 2; 4 for spin 0) and rings per thread (1, 2, 4) (testing and tuning; set before the first call) |
| `JHT_CUDA_READ_PATCH_MIN` | CUDA kernels, per compiled program | fewest points of a 32 × 32 grid tile that the off-grid read reads through shared memory (default 64; `0`: every tile); sparser tiles read the grid directly (testing and tuning; set before the first call) |
| `JHT_CUDA_SPREAD_PATCH_MIN` | CUDA kernels, per compiled program | fewest points of a 32 × 32 grid tile that the off-grid spread adds through shared memory (default 128 for real data, 8 for complex; `0`: every tile); sparser tiles add onto the grid directly (testing and tuning; set before the first call) |
| `JHT_TEST_BACKEND` | `tests/conftest.py` | `jax` or `native`: run the test session on that backend |
| `JHT_CUDA_ARCH` | `native/cuda/build.sh` | nvcc GPU targets (default `-arch=native`) |
| `JHT_CUDA_MIN_CAPABILITY` | `native/cuda/build.sh` | lowest compute capability (e.g. `80`) recorded in the library and checked at load |
| `JHT_NATIVE_CUDA_OUT` | `native/cuda/build.sh` | output path of the CUDA library |

## Building the native kernels

### CPU

```bash
pixi run build-native       # native/build/libjht_native.so
```

`native/build.sh` compiles against the FFI headers of the environment's jaxlib, so the
library must be rebuilt after a jaxlib upgrade (jht reports a library it cannot register).
On x86-64 it builds for the machine it runs on (`-march=native`); the `jaxht-native` wheels
target `x86-64-v3` (`native/CMakeLists.txt`). Floating-point contraction is part
of the numerics: `offgrid.cc` is compiled with `-ffp-contract=off` (its stencil base must
round as jht's does), while `legendre.cc`, `ring.cc` and `sphere_grid.cc` contract freely.

### CUDA

The `gpu` (CUDA 12.9, driver ≥ 525) and `gpu13` (CUDA 13, driver ≥ 580) pixi environments
hold the CUDA jaxlib, `nvcc` and the static CUDA runtime, on linux-64 and linux-aarch64 with
Python 3.13. Both declare compute capability ≥ 8.0, which conda-forge's cuDNN requires. To
install on a cluster from a node without a GPU, set the driver and capability for the
solve; the real ones are detected at run time:

```bash
CONDA_OVERRIDE_CUDA=12.9 CONDA_OVERRIDE_CUDA_ARCH=8.6 pixi install -e gpu
pixi run --frozen -e gpu build-native-cuda    # native/build/libjht_native_cuda.so
pixi run --frozen -e gpu test                 # the suite, including the CUDA gates
```

For `gpu13`, use `CONDA_OVERRIDE_CUDA=13.0` and `-e gpu13`. `native/cuda/build.sh` builds for
the GPU of the machine unless `JHT_CUDA_ARCH` says otherwise; it links the CUDA and C++
runtimes statically and exports only jht's entry points. The wheels carry native code for
compute capability 8.0, 8.6, 9.0 and 10.0 and PTX beyond.
