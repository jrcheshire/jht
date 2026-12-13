# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What jht is

JAX-native spherical harmonic transforms for **spin-0 and spin-2** fields on the
**HEALPix RING** grid: GPU-capable, fully differentiable, JAX + NumPy at runtime (no
third-party SHT library). Optional native CPU kernels (`native/`, XLA FFI) replace the
Legendre contraction, the on-grid ring stage and the off-grid stencil step on CPU;
everything works without them. Validated to nside ≤ 4096 /
ℓ_max ≲ 6000. Published on PyPI as `jaxht`; the import name is `jht`.

Out of scope: arbitrary spin, non-HEALPix samplings, and drop-in replacement of a
purity-critical (~1e-4) production transform. Keep the core consumer-agnostic:
nothing in `src/` should assume a particular downstream pipeline.

## Layout

| module | contents |
|---|---|
| `healpix.py` | on-grid `synthesis` and its exact transpose `adjoint_synthesis`; ring geometry, aₗₘ packing |
| `_recursion.py` | normalized associated-Legendre ℓ-recursion with branch-free log-renormalization |
| `_azimuth.py` | per-ring azimuthal FFTs (unrolled, or the looped/chirp-z mode for O(1) compiled kernels) |
| `_analysis.py`, `weights.py` | `analysis` / `map2alm` (ring quadrature weights + Jacobi iteration), `bare_analysis` |
| `diff.py` | real-DOF transforms (`synthesis_real`, `analysis_real`, …), `bandpower`, reverse-only `*_vjp` |
| `offgrid.py`, `_nufft.py` | `synthesis_general` / `adjoint_synthesis_general` at arbitrary pointings (spin 0–3); the grid over theta in [0, pi] plus margins, built by theta and phi passes; the two-stage form on prepared point sets (`prepare_points`, `sky_to_grid` / `grid_to_sky`, `grid_to_points` / `points_to_grid`) |
| `masked.py` | `pseudo_alm`, `deconvolve`, `wiener`, `constrained_realization`, `wiener_preconditioner`, `SolveInfo` |
| `_cache.py` | opt-in persistent compilation cache |
| `_backend.py` | `set_backend` / `get_backend`: JAX or native CPU kernels, decided at trace time |
| `_native.py`, `native/src/offgrid.cc` | native off-grid read / spread (periodic or theta-windowed grid): FFI primitives with derivative, transpose and batching rules; kernel polynomial fits; loads and registers every FFI target |
| `_native_grid.py`, `native/src/sphere_grid.cc` | native off-grid grid stage: Legendre output <-> oversampled grid (north / south assembly, theta and phi passes, pocketfft) and its transpose; real-linear primitives whose non-CPU lowering is `offgrid._legs_to_grid_jax` / `_grid_to_legs_jax` |
| `_native_legendre.py`, `native/src/legendre.cc`, `legendre_kernels.inc` | native half-grid Legendre / Wigner-d contraction (on-grid spin 0/2, off-grid harmonic stage spin 0–3); dispatch via `platform_dependent`; the `.inc` holds the vector-width-dependent kernels, compiled once per width (AVX-512: 8 doubles for spin s and the fused spin-0 synthesis, 4 for the rest of spin 0); a ready block runs fused (recursion + contraction in registers) for one map where measured faster per ISA (`kFusedByDefault` in legendre.cc), else buffered (`JHT_NATIVE_LEGENDRE_KERNEL=fused\|buffered` forces one) |
| `_native_ring.py`, `native/src/ring.cc` | native on-grid ring stage (assembly, exact phase, m-fold, per-ring FFTs); real-linear primitives whose non-CPU lowering is `healpix._ring_stage` |
| `native/third_party/pocketfft/` | vendored pocketfft C++ header (BSD-3-Clause), used by `ring.cc` and `sphere_grid.cc` |

Docs: `docs/design.md` (design, conventions, differentiability), `docs/accuracy.md`
(the accuracy contract and the measured HEALPix floor), `docs/masked.md`,
`docs/offgrid.md`, `docs/performance.md`, `docs/gpu.md`, `docs/consumers.md` (the
operator seam a downstream depends on).

## Conventions (pinned in `docs/design.md`)

- aₗₘ: healpy m-major triangular packing, complex, m ≥ 0; orthonormal Yₗₘ with the
  Condon–Shortley phase. Spin 2 is `(2, K)` (E, B) and maps are `(2, Npix)` (Q, U),
  HEALPix-internal (COSMO) polarization.
- `adjoint_synthesis` is the exact transpose in the `(2 − δ_m0)`-weighted aₗₘ inner
  product, not the Euclidean one. The real-DOF isometry (`alm_to_real` /
  `real_to_alm`) makes operators real-symmetric in plain Euclidean form; use it for
  linear algebra and gradients.
- **float64 is opt-in per entry point** (`jax.config.update("jax_enable_x64", True)`
  in tests and scripts). Library code never touches global JAX config.
- Static per-(nside, lmax) tables are built in-trace or held as NumPy, never cached as
  jnp arrays: a cache first populated under a trace leaks tracers.

## Validation contract

- Every transform is gated against **healpy and ducc0** at an a-priori tolerance,
  recorded in the relevant doc's gate table.
- Tolerances are not relaxed to make a test pass. Find the mechanism first; log any
  residual numeric mismatch in `DISCREPANCIES.md`.
- Gate spin-2 analysis per (ℓ, m) below the ℓ ≤ 1.5·nside band-limit ceiling, so
  recursion, quadrature and ceiling errors stay separate.
- Iterative solvers are gated against a dense oracle at small nside.

## Tooling

- Pixi: `pixi run test` (full suite), `pixi run test-fast` (excludes `slow`),
  `pixi run lint`, `pixi run typecheck`. Tests marked `heavy` exceed a hosted CI
  runner's memory and run locally only.
- The fast subset is CI's gate (JAX path on a 4-core hosted runner, 35-minute job limit).
  A new test puts one representative case per feature and convention in it; size and
  variant sweeps (more spins, geometries, larger nside / lmax) are marked `slow` from
  the start (`pytest.param(..., marks=pytest.mark.slow)`).
- The suites run `-n auto` (one worker per core). Memory scales with the workers: the
  fast subset peaks at ~51 GB total over 16 workers (largest worker 5.4 GB). On smaller
  machines pass a count after the task, e.g. `pixi run test-fast -n 5` (it overrides
  `-n auto`); budget ~5.5 GB per worker.
- Native kernels: `pixi run build-native` (development build into `native/build/`, or
  `JHT_NATIVE_LIB`). With them built, the test tasks run the native path under `"auto"`;
  `pixi run test-fast-jax` runs the fast subset on the JAX implementation
  (`JHT_TEST_BACKEND`, `tests/conftest.py`). Build `offgrid.cc` with `-ffp-contract=off`
  (the stencil base must round as in jht); `legendre.cc`, `ring.cc` and `sphere_grid.cc`
  contract freely.
- Runtime dependencies are `jax` + `numpy` only; healpy / ducc0 are test oracles in
  the pixi env, never `[project.dependencies]`.
- GPU env: `pixi run -e gpu ...` on an NVIDIA machine (see `docs/gpu.md`).
- Scripts + `ipython %run` for exploration; no notebooks.
- Before committing: `lint` + `typecheck` + `test-fast`. Commit messages: one terse line.
- Releases: bump `__version__` in `src/jht/__init__.py` (the single source; hatch reads
  it), `tests/test_api.py::test_version`, `native/jht_native/__init__.py` and the
  `native` extra's pin in `pyproject.toml` (`test_native_package_version_matches` checks
  them), date the CHANGELOG section, tag `vX.Y.Z`; `.github/workflows/release.yml`
  (jaxht) and `native-wheels.yml` (jaxht-native wheels + sdist) build and publish on the
  tag. Author metadata lives in `pyproject.toml`, `native/pyproject.toml` and
  `CITATION.cff`; keep them consistent.

## Writing style for code and docs

Docstrings and docs describe what the code does now: purpose, call signature,
conventions, cost, and the reason for any non-obvious choice. Development history
belongs in git and `CHANGELOG.md`, not in docstrings, comments, or docs.
