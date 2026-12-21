# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What jht is

JAX-native spherical harmonic transforms for fields of **spin 0–3** on the **HEALPix
RING** grid and at arbitrary pointings: GPU-capable, fully differentiable, JAX + NumPy at
runtime (no third-party SHT library). Optional native CPU kernels (`native/`, XLA FFI) replace the
Legendre contraction, the on-grid ring stage and the off-grid stencil step on CPU, and
optional native CUDA kernels (`native/cuda/`) the Legendre contraction, the on-grid ring
stage and the off-grid stencil step on NVIDIA GPUs; everything works without them. Validated to nside ≤ 4096 /
ℓ_max ≲ 6000. Published on PyPI as `jaxht`; the import name is `jht`.

Out of scope: arbitrary spin, non-HEALPix samplings, and drop-in replacement of a
purity-critical (~1e-4) production transform. Keep the core consumer-agnostic:
nothing in `src/` should assume a particular downstream pipeline.

## Layout

| module | contents |
|---|---|
| `healpix.py` | on-grid `synthesis` and its exact transpose `adjoint_synthesis`; ring geometry, aₗₘ packing |
| `_recursion.py` | normalized associated-Legendre ℓ-recursion with branch-free log-renormalization; seeds from per-order constants and per-ring logarithms (`ring_logs`) |
| `_azimuth.py` | per-ring azimuthal FFTs (unrolled, or the looped/chirp-z mode for O(1) compiled kernels) |
| `_analysis.py`, `weights.py` | `analysis` / `map2alm` (ring quadrature weights + Jacobi iteration), `bare_analysis` |
| `diff.py` | real-DOF transforms (`synthesis_real`, `analysis_real`, …), `bandpower`, reverse-only `*_vjp` |
| `offgrid.py`, `_nufft.py` | `synthesis_general` / `adjoint_synthesis_general` at arbitrary pointings (spin 0–3); the grid over theta in [0, pi] plus margins, built by theta and phi passes; the two-stage form on prepared point sets (`prepare_points`, `sky_to_grid` / `grid_to_sky`, `grid_to_points` / `points_to_grid`) |
| `masked.py` | `pseudo_alm`, `deconvolve`, `wiener`, `constrained_realization`, `wiener_preconditioner`, `SolveInfo` |
| `_cache.py` | opt-in persistent compilation cache |
| `_backend.py` | `set_backend` / `get_backend`: JAX or native kernels (each platform its own: CPU, CUDA), decided at trace time |
| `_native.py`, `native/src/offgrid.cc` | native off-grid read / spread (periodic or theta-windowed grid): FFI primitives with derivative, transpose and batching rules, lowered per platform (CPU `offgrid.cc`, CUDA `offgrid.cu`); kernel polynomial fits; `stencil_branches` for `platform_dependent` call sites; loads and registers every CPU FFI target |
| `_native_grid.py`, `native/src/sphere_grid.cc` | native off-grid grid stage: Legendre output <-> oversampled grid (north / south assembly, theta and phi passes, pocketfft) and its transpose; real-linear primitives whose non-CPU lowering is `offgrid._legs_to_grid_jax` / `_grid_to_legs_jax` |
| `_native_legendre.py`, `native/src/legendre.cc`, `legendre_kernels.inc` | native half-grid Legendre / Wigner-d contraction (spin 0–3, on-grid and the off-grid harmonic stage); dispatch via `platform_dependent`; the `.inc` holds the vector-width-dependent kernels, compiled once per width (AVX-512: 8 doubles for spin s and the fused spin-0 synthesis, 4 for the rest of spin 0); a ready block runs fused (recursion + contraction in registers) for one map where measured faster per ISA (`kFusedByDefault` in legendre.cc), else buffered (`JHT_NATIVE_LEGENDRE_KERNEL=fused\|buffered` forces one) |
| `_native_ring.py`, `native/src/ring.cc` | native on-grid ring stage (assembly, exact phase, m-fold, per-ring FFTs); real-linear primitives whose non-CPU lowering is `healpix._ring_stage` |
| `native/third_party/pocketfft/` | vendored pocketfft C++ header (BSD-3-Clause), used by `ring.cc` and `sphere_grid.cc` |
| `_native_cuda.py` | loads the CUDA library (`$JHT_NATIVE_CUDA_LIB`, package `jht_native_cuda`, or `native/build/`) when JAX has a CUDA backend and the driver supports its CUDA major; registers its Legendre handlers under the CPU targets' names for platform CUDA and the ring stage's pre / post kernels and the stencil's read / spread under their own; `covers(kind, spin)` gates the primitives' CUDA lowerings |
| `native/cuda/common.cuh`, `legendre.cu` | CUDA Legendre contraction (spin 0–3, synthesis + adjoint): thread per ring, recursion in registers, coefficients staged per 32 l; synthesis batch tiles 1/2/4 (bitwise across batch); adjoint block per m, warp butterfly, 4 rings per thread, atomics when rings split over blocks (`$JHT_CUDA_ADJOINT=BT,R` picks a variant) |
| `native/cuda/ring.cu` | CUDA on-grid ring stage: pre / post kernels around XLA FFTs (belt batched; polar caps by Bluestein at ~log2 nside lengths); the ring primitives' CUDA lowering is `_native_ring._synth_cuda` / `_adj_cuda` |
| `native/cuda/offgrid.cu` | CUDA off-grid stencil read / spread (the CPU stencil's contract): points counting-sorted by 32 x 32 grid tile per call (CUB scan), or a prepared order (`PreparedPoints.tile_order` / `tile_start`, the `*_sorted` targets); a block per tile slice, a lane group per point (lane per stencil column); dense tiles through a shared-memory patch (read: staged grid, bitwise repeatable; spread: atomics into the patch, then onto the grid), sparse tiles and points outside their listed tile directly; scratch is an extra FFI output sized by `jht_cuda_stencil_scratch_bytes`; lowered from `_native.read_p` / `spread_p` (`_read_cuda` / `_spread_cuda`) |

Docs, one owner per topic (organized for lookup, current state only; history goes in
`CHANGELOG.md` and git): `docs/getting_started.md` (install, first transforms, tests),
`docs/conventions.md` (layouts, normalization, inner products, public API),
`docs/transforms.md` (on-grid use, gradients, stored tables), `docs/offgrid.md`,
`docs/masked.md`, `docs/configuration.md` (backends, settings, env vars, building the
kernels), `docs/performance.md` (every timing, with its machine and script),
`docs/validation.md` (every gate table: tolerance, reference, measured), `docs/architecture.md`
(how it works, by module). Code comments cite docs by file; when renaming a doc or section,
`git grep` for citers (src, tests, scripts, native, workflows, pyproject).

## Conventions (pinned in `docs/conventions.md`)

- aₗₘ: healpy m-major triangular packing, complex, m ≥ 0; orthonormal Yₗₘ with the
  Condon–Shortley phase. Spin s > 0 is `(2, K)` (E, B) and maps are `(2, Npix)` (Q, U),
  HEALPix-internal (COSMO) polarization; the −s channel carries `(−1)^s`
  (`−s a = −(−1)^s (a_E − i a_B)`), as ducc0 and healpy.
- `adjoint_synthesis` is the exact transpose in the `(2 − δ_m0)`-weighted aₗₘ inner
  product, not the Euclidean one. The real-DOF isometry (`alm_to_real` /
  `real_to_alm`) makes operators real-symmetric in plain Euclidean form; use it for
  linear algebra and gradients.
- **float64 is opt-in per entry point** (`jax.config.update("jax_enable_x64", True)`
  in tests and scripts). Library code never touches global JAX config.
- Static per-(nside, lmax) tables are built in-trace or held as NumPy, never cached as
  jnp arrays: a cache first populated under a trace leaks tracers.
- A recursion plan for a grid with rings near a pole takes the grid's `1 ∓ cos θ`
  (`build_recursion_plan(x, spin, lmax, versine)`; `RingInfo.versine`): a float64 `cos θ`
  does not hold it there, and the seeds need it.
- The native kernels' FFI signatures are versioned: `_ABI` in `_native.py` /
  `_native_cuda.py` against `jht_native_abi()` (`native/src/cpu_check.cc`) /
  `jht_cuda_abi()` (`native/cuda/legendre.cu`). Bump both sides when a handler's arguments
  or their meaning change.

## Validation contract

- Every transform is gated against **healpy and ducc0** at an a-priori tolerance,
  recorded in `docs/validation.md`.
- Tolerances are not relaxed to make a test pass. Find the mechanism first; log any
  residual numeric mismatch in `DISCREPANCIES.md`.
- Gate spin-s analysis per (ℓ, m) below the ℓ ≤ 1.5·nside band-limit ceiling, so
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
- GPU envs: `pixi run -e gpu ...` (CUDA 12.9) or `-e gpu13` (CUDA 13) on an NVIDIA machine
  (`docs/configuration.md`); `pixi run -e gpu build-native-cuda` builds the CUDA kernels into
  `native/build/libjht_native_cuda.so`. The CUDA gates are `tests/test_cuda_legendre.py`,
  `tests/test_cuda_ring.py` and `tests/test_cuda_offgrid.py` (skipped without a GPU and the
  library); no CI has a GPU, so
  they run on a GPU host before a merge. Lock the CUDA envs from macOS with `osx-arm64` in
  their features' platforms (pixi needs one host-runnable platform per env).
- Scripts + `ipython %run` for exploration; no notebooks.
- Before committing: `lint` + `typecheck` + `test-fast`. Commit messages: one terse line.
- Releases: one commit on `main`, then the tag; no release branch, PR or extra test runs
  (the merged PRs already passed their gates). The commit bumps `__version__` in
  `src/jht/__init__.py` (the single source; hatch reads it), `tests/test_api.py::test_version`,
  `native/jht_native/__init__.py`, `native/cuda/jht_native_cuda/__init__.py`, the `native` /
  `cuda12` / `cuda13` extras' pins in `pyproject.toml` (`test_native_package_version_matches`
  checks them; the pins are in `pixi.lock`, so commit the regenerated lock) and
  `CITATION.cff`, and dates the CHANGELOG section. On the tag `vX.Y.Z`, `native-wheels.yml`
  builds, checks and publishes the native packages (nothing is published unless all of them
  build), and `release.yml` publishes jaxht only after that run has succeeded; both refuse a
  tag that is not the packages' version. Author metadata lives in `pyproject.toml`,
  `native/pyproject.toml`, `native/cuda/pyproject.toml` and `CITATION.cff`; keep them
  consistent.

## Writing style for code and docs

Docstrings and docs describe what the code does now: purpose, call signature,
conventions, cost, and the reason for any non-obvious choice. Development history
belongs in git and `CHANGELOG.md`, not in docstrings, comments, or docs.
