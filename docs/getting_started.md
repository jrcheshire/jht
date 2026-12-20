# Getting started

Install, a first set of transforms, gradients, and running the tests. Conventions (aₗₘ
layout, normalization, polarization) are in [conventions.md](conventions.md); runtime
settings and environment variables in [configuration.md](configuration.md).

## Install

jht is published on PyPI as `jaxht`; the import name is `jht`. It needs Python ≥ 3.12 and
JAX ≥ 0.12.1, and its only runtime dependencies are `jax` and `numpy`.

```bash
pip install jaxht                 # JAX implementation only, every platform
pip install "jaxht[native]"       # + native CPU kernels
pip install "jaxht[cuda12]" "jax[cuda12]"   # + native CUDA kernels, CUDA 12
pip install "jaxht[cuda13]" "jax[cuda13]"   # + native CUDA kernels, CUDA 13
```

The CUDA extras do not install a CUDA build of JAX; install the `jax[cuda12]` or
`jax[cuda13]` that matches the extra.

The extras install optional compiled kernels that replace the most expensive parts of the
transforms; every transform works without them, and the results agree to rounding.

| extra | package | platforms | requirement |
|---|---|---|---|
| `native` | `jaxht-native` | Linux x86-64, Linux aarch64, macOS arm64 | x86-64 CPUs at `x86-64-v3` (AVX2, FMA, BMI2, F16C) |
| `cuda12` / `cuda13` | `jaxht-native-cuda12` / `-cuda13` | Linux x86-64 and aarch64 | an NVIDIA driver for that CUDA major version; compute capability ≥ 8.0 |

Each extra pins its package to jaxht's version. When a native library cannot be used (wrong
version, CPU without AVX2, old driver or GPU), jht warns once and runs its JAX
implementation. What runs where, and how to choose: [configuration.md](configuration.md#backends).

From a checkout, development uses [pixi](https://pixi.sh):

```bash
pixi install                        # CPU env: osx-arm64, linux-64, linux-aarch64
pixi run build-native               # native CPU kernels into native/build/ (optional)
pixi install -e gpu                 # CUDA 12.9 env (linux-64, linux-aarch64); -e gpu13 for CUDA 13
pixi run -e gpu build-native-cuda   # native CUDA kernels into native/build/ (optional)
```

The CUDA environments, installing them from a node without a GPU, and building the kernels
by hand are in [configuration.md](configuration.md#building-the-native-kernels).

## Enable float64

Library code never changes JAX's global configuration. Enable float64 in your entry point
before creating any array:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

Without it every array is float32: errors rise from ~1e-13 to float32 rounding (~1e-7 at
nside 32, more at large nside and lmax), and jht only warns. The native kernels are float64
only and are not used without it.

## On-grid transforms

Maps are HEALPix RING arrays of `12·nside²` pixels; aₗₘ are complex, packed m-major
triangular as in healpy (`jht.alm_size(lmax)` entries).

```python
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jht

nside, lmax = 256, 383

m   = jnp.asarray(my_map)                     # (12 * nside**2,) RING map, spin 0
alm = jht.analysis(m, nside, lmax)            # map -> aₗₘ: ring weights + 3 Jacobi iterations
cl  = jht.bandpower(alm, lmax)                # C_ℓ, == healpy.alm2cl
m2  = jht.synthesis(alm, nside, lmax)         # aₗₘ -> map

qu  = jnp.asarray(my_qu)                      # (2, 12 * nside**2): Q, U
eb  = jht.analysis(qu, nside, lmax, spin=2)   # (2, alm_size(lmax)): E, B
```

- `synthesis` is the operator S (aₗₘ → map). `adjoint_synthesis` is its exact transpose
  Sᵀ, the operator a linear solver or a hand-written gradient needs. `analysis` (alias
  `map2alm`) is the approximate inverse: weighted quadrature followed by `niter` Jacobi
  iterations. They are three different operators; see
  [transforms.md](transforms.md#three-operators).
- `analysis` reaches ~1e-13 on band-limited maps with `lmax ≤ nside`; between `nside` and
  the `1.5·nside` band limit, raise `niter` (8 recovers machine precision). Details and
  measured floors: [validation.md](validation.md#full-sky-analysis).
- Every transform is jit-compiled and works under `jax.vmap`, `jax.grad` and on GPU.

## Off-grid transforms

`synthesis_general` evaluates the same aₗₘ at arbitrary points, given as `(θ, φ)` pairs:

```python
loc = jnp.stack([theta, phi], axis=-1)                  # (npts, 2), θ in [0, π]
f   = jht.synthesis_general(alm, loc, lmax=lmax)        # (npts,) for spin 0
g   = jht.synthesis_general(eb, loc, spin=2, lmax=lmax) # (2, npts) for spin > 0
back = jht.adjoint_synthesis_general(f, loc, lmax=lmax) # exact transpose
```

Spins 0–3, accuracy set by `epsilon` (default 1e-10), differentiable in the aₗₘ and in
`loc`. For many point blocks on one sky, split the transform at its intermediate grid
(`prepare_points`, `sky_to_grid`, `grid_to_points`, ...): [offgrid.md](offgrid.md).

## Gradients

All transforms differentiate under JAX's own autodiff. For gradient-based work the real-DOF
wrappers are the simplest: they act on a real vector `x` of length `jht.n_dof(lmax, spin)`
whose Euclidean norm equals the aₗₘ norm, so there is no complex-conjugation convention to
track and `jax.jacfwd` and `jax.jacrev` agree.

```python
x = jht.alm_to_real(alm, lmax)                           # aₗₘ -> real DOF vector

def loss(x):
    return jnp.sum((jht.synthesis_real(x, nside, lmax) - m) ** 2)

g = jax.grad(loss)(x)
```

The complex transforms' cotangent convention, the memory of reverse mode at high nside and
the `*_vjp` wrappers: [transforms.md](transforms.md#gradients).

## Masked analysis

`pseudo_alm`, `deconvolve`, `wiener` and `constrained_realization` analyze a partial sky:
[masked.md](masked.md).

## Which implementation is running

```python
jht.get_backend()        # "auto" by default
jht.set_backend("jax")   # force the JAX implementation; "native" requires the kernels
```

Under `"auto"` jht uses the native kernels of the platform a program runs on, where they are
installed and cover the call. Set the backend before a transform is first compiled:
[configuration.md](configuration.md#backends).

## Tests

```bash
pixi run test-fast     # the fast subset (CI's gate)
pixi run test          # the full suite, including tests marked slow and heavy
pixi run test-fast-jax # the fast subset on the JAX implementation only
pixi run lint
pixi run typecheck
```

- The suites run one pytest worker per core (`-n auto`). Budget ~5.5 GB of memory per
  worker for the fast subset and pass a worker count on smaller machines:
  `pixi run test-fast -n 4`.
- With the native kernels built, the test tasks run them under `"auto"`;
  `JHT_TEST_BACKEND=jax` or `=native` forces one backend for the session
  (`tests/conftest.py`).
- `slow` marks size and variant sweeps; `heavy` marks tests whose memory exceeds a hosted CI
  runner (several GB each). `pixi run test` runs them in parallel with the rest; where
  memory is short, run `pixi run test -m "not heavy"` and then the heavy tests one at a time
  (`pixi run pytest -m heavy -p no:xdist`).
- The CUDA gates (`tests/test_cuda_legendre.py`, `tests/test_cuda_ring.py`,
  `tests/test_cuda_offgrid.py`) run in the
  `gpu` / `gpu13` environments on an NVIDIA GPU with the CUDA library built, and skip
  elsewhere.

What each test gates, and at which tolerance: [validation.md](validation.md).
