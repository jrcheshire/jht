# jht — JAX harmonic transforms

jht computes spherical harmonic transforms in JAX: spin-0 and spin-2 transforms between
aₗₘ and HEALPix RING maps, and synthesis and its transpose at arbitrary points on the sphere
for spins 0–3. The transforms are differentiable under JAX's own autodiff (including with
respect to the points), run on CPU and GPU, and depend only on `jax` and `numpy`. Optional
native kernels for CPU and NVIDIA GPUs make them faster without changing results beyond
rounding.

- **On-grid:** `synthesis`, its exact transpose `adjoint_synthesis`, and `analysis`, an
  iterated inverse with jht's own ring quadrature weights that reaches ~1e-13 on band-limited
  maps. Validated against healpy and ducc0 to nside 4096 / ℓ ≈ 6000.
- **Off-grid:** `synthesis_general` / `adjoint_synthesis_general` at arbitrary `(θ, φ)`
  (the method of ducc0's `synthesis_general`), with a two-stage form for many point sets on
  one sky.
- **Masked analysis:** pseudo-aₗₘ, cut-sky least squares, and a Wiener filter with posterior
  sampling and a preconditioner.
- **Native kernels:** on CPU, on-grid transforms in 0.8–1.7× ducc0's time; on a GH200, one
  map at nside 512 in about 1 ms.

## Install

```bash
pip install jaxht                 # import jht
pip install "jaxht[native]"       # + native CPU kernels (Linux x86-64 / aarch64, macOS arm64)
pip install "jaxht[cuda12]" "jax[cuda12]"   # + native CUDA kernels (or cuda13 for both)
```

Python ≥ 3.12, JAX ≥ 0.12.1. Development uses [pixi](https://pixi.sh); see
[docs/getting_started.md](docs/getting_started.md#install).

## A first transform

```python
import jax
jax.config.update("jax_enable_x64", True)   # float64 is opt-in, before creating arrays
import jax.numpy as jnp
import jht

nside, lmax = 256, 383
alm = jht.analysis(jnp.asarray(my_map), nside, lmax)   # RING map -> aₗₘ (healpy packing)
m   = jht.synthesis(alm, nside, lmax)                  # aₗₘ -> map
cl  = jht.bandpower(alm, lmax)                         # C_ℓ

loc = jnp.stack([theta, phi], axis=-1)                 # (npts, 2)
f   = jht.synthesis_general(alm, loc, lmax=lmax)       # aₗₘ -> field at the points
```

`spin=2` takes (E, B) coefficients of shape `(2, alm_size(lmax))` and (Q, U) maps of shape
`(2, 12·nside²)`.

## Documentation

- [Getting started](docs/getting_started.md): install, float64, first transforms, gradients,
  tests
- [Conventions](docs/conventions.md): aₗₘ layout, normalization, polarization, inner products,
  real-DOF coordinates, the public API
- [On-grid transforms](docs/transforms.md): synthesis, adjoint, analysis, gradients, stored
  Legendre tables
- [Off-grid transforms](docs/offgrid.md): arbitrary points, accuracy, the two-stage form,
  prepared points
- [Masked analysis](docs/masked.md): pseudo-aₗₘ, deconvolution, Wiener filter
- [Configuration](docs/configuration.md): backends, native kernels, settings, environment
  variables, building the kernels
- [Performance](docs/performance.md): timings and memory by transform and machine
- [Validation](docs/validation.md): what is tested against what, at which tolerance
- [Architecture](docs/architecture.md): how the transforms are computed
- [DISCREPANCIES.md](DISCREPANCIES.md): known differences from healpy / ducc0 and their causes
- [CHANGELOG.md](CHANGELOG.md)

## Scope

Spin 0 and 2 on HEALPix RING maps; off-grid spins 0–3. HEALPix has no sampling theorem, so
any HEALPix analysis is approximate; jht's iterated analysis reaches machine precision on
band-limited maps. It is not a drop-in replacement for a purity-critical (~1e-4) production
transform. Arbitrary spin and other pixelizations are out of scope.

## Tests

```bash
pixi run test-fast     # the fast subset (CI's gate)
pixi run test          # the full suite
```

## Citing and license

Cite jht with the metadata in [CITATION.cff](CITATION.cff). MIT license
([LICENSE](LICENSE)); the native packages include pocketfft (BSD-3-Clause), and the CUDA
wheels NVIDIA's CUDA runtime under its EULA (`native/cuda/NOTICE`).
