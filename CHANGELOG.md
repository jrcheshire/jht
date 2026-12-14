# Changelog

All notable changes to jht are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project
adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Native CUDA kernels** (`native/cuda/`, through the XLA FFI) for the Legendre contraction
  of the on-grid transforms (spin 0, 2) and the off-grid harmonic stage (spins 0–3),
  synthesis and adjoint, and for the on-grid ring stage (assembly, exact azimuth phase and
  m-fold in kernels; the per-ring FFTs by XLA, the polar caps through Bluestein convolutions
  at ~log₂ nside common lengths). Used on a CUDA GPU under `set_backend("auto")` /
  `"native"` when installed; the off-grid grid stage and stencil keep the JAX implementation
  on GPU. Results agree with the JAX implementation to ≤1e-12; the synthesis is bitwise
  repeatable, the adjoint to rounding. Speed: `docs/gpu.md`.
- The CUDA kernels ship as `jaxht-native-cuda12` and `jaxht-native-cuda13` (`pip install
  "jaxht[cuda12]"` / `"jaxht[cuda13]"`, pinned to jaxht's version): Linux x86-64 and aarch64,
  static CUDA runtime, native code for compute capability 8.0 / 8.6 / 9.0 / 10.0 and PTX
  beyond; built by `.github/workflows/native-wheels.yml` on a version tag. jht checks that
  the driver supports the library's CUDA major version and that the GPUs have the compute
  capability it needs before using it (else a warning, and the JAX implementation). The
  packages are MIT for their own code; the wheels' library carries NVIDIA's CUDA Runtime
  under the CUDA Toolkit EULA (`MIT AND LicenseRef-NVIDIA-CUDA-EULA`, `native/cuda/NOTICE`).
- pixi environment `gpu13` (CUDA 13) next to `gpu` (CUDA 12.9), both with the CUDA compiler;
  `pixi run -e gpu build-native-cuda` builds the CUDA kernels from a checkout.
- **Native CPU kernels for the off-grid stencil** (`native/`, through the XLA FFI): the
  per-point read and spread of `synthesis_general`, `adjoint_synthesis_general`,
  `grid_to_points`, `points_to_grid` and their real-DOF wrappers. 8x (read) to 25x
  (spread) the JAX implementation per point on CPU, on a par with ducc0; no
  `(Npts, W, W)` intermediates. Differentiable (first order in the points by the kernels;
  higher orders in the points are taken by the JAX stencil), batched under `vmap`,
  deterministic. Results agree with the JAX implementation to ~1e-14.
- The native Legendre kernels contract a single map fused: once a block of rings is in
  floating-point range, the recursion and the contraction run together in registers. On a
  16-core Apple M4 Max at nside 512 (one thread) the contraction is 1.25-1.35x faster at
  spin 0 and ~1.1x at spin 2. It runs where measured faster: on arm64 always; on x86-64
  with AVX-512 in all but the spin-s adjoint, with AVX2 only in the spin-0 adjoint (0.89x
  the time; the spin-s groups exceed AVX2's 16 vector registers). Batches keep the separate
  passes, which share the recursion. A batch and a loop
  of single maps now agree to rounding rather than bitwise (spin-s adjoint).
- The native Legendre kernels fit their hot loops to the vector registers of each ISA (16
  with AVX2, 32 on arm64 and with AVX-512); built for AVX-512, the spin-1-3 kernels and the
  fused spin-0 synthesis use 8-double vectors (the rest of spin 0 keeps 4). On one thread
  at nside 512 the on-grid transforms take 0.81-0.87x ducc0's time with AVX-512 and
  0.88-1.05x with AVX2 on an AMD Zen 5 (0.89-1.09x with AVX2 on an Intel i7-14700).
- **Native CPU kernel for the off-grid grid stage** (`native/src/sphere_grid.cc`): from
  the Legendre kernel's output to the oversampled grid (north / south assembly, theta and
  phi passes) and back, multi-threaded, in place of XLA's single-threaded copies and 2-D
  FFT. Agrees with the JAX implementation to ~6e-16. With it, on a 16-core Apple M4 Max
  (1e5-1e6 points, 16 threads), `synthesis_general` / `adjoint_synthesis_general` take
  1.4-1.6x / 1.5-1.9x ducc0's time at lmax 1000 and 1.5-2.0x / 1.8-2.1x at lmax 2000; at
  lmax 256, 0.65-1.3x.
- `jht.clear_plan_cache()`: releases the FFT plans the native CPU kernels keep for the
  process (the ring stage's per-length plans: 0.34–0.65 GB at nside 2048, 1.5–2.7 GB at nside
  4096); the next transform rebuilds what it needs.
- `jht.set_backend(backend)` / `jht.get_backend()`: `"auto"` (default; the native kernels of
  the platform a program runs on, CPU or CUDA, when installed and applicable), `"jax"`,
  `"native"`.
- The kernels ship as the optional package `jaxht-native` (`pip install "jaxht[native]"`,
  pinned to jaxht's version): wheels for Linux x86-64 (AVX2 + FMA), Linux aarch64 and
  macOS arm64, built and published by `.github/workflows/native-wheels.yml` on a version
  tag.
- **Native CPU kernels for the on-grid transforms**, behind the same `jht.set_backend`:
  the half-grid Legendre / Wigner-d contraction (`native/src/legendre.cc`; also the
  off-grid harmonic stage, spins 0-3) and the ring stage (`native/src/ring.cc`: north /
  south assembly, azimuth phase, m-folding and the per-ring FFTs, parallel over rings).
  Covers `synthesis`, `adjoint_synthesis` and everything built on them (`analysis`, the
  masked solvers, the `*_vjp` wrappers, the real-DOF transforms). On a 16-core Apple M4
  Max at nside 512 / lmax 768: 1.2-1.7x ducc0's time with 16 threads and 1.3-1.6x with one
  (spin 0 and 2); at nside 128, on a par with ducc0 (spin 2: faster). The native program
  is a few kernel calls at any nside: the first CPU call at nside 1024 takes ~0.2-0.4 s
  (JAX implementation 13-20 s). Differentiable (linear primitives with JVP, transpose and
  batching rules), batched under `vmap` as one call, deterministic and independent of the
  thread count. Against the JAX implementation: ring stage within 1.5e-14 (to nside 512),
  contraction gated at 1e-12 (toward the poles, against 50-digit values: as accurate as
  the JAX recursion); every healpy / ducc0 gate passes on both. The stored Legendre tables
  (`tables=`) are not read on this path (a one-time warning says so).
- The FFTs use a vendored copy of pocketfft (C++, BSD-3-Clause,
  `native/third_party/pocketfft/`); `jaxht-native` is licensed MIT AND BSD-3-Clause.

### Changed
- **The off-grid grid covers θ in [0, π] only.** The oversampled NUFFT grid holds the θ
  rows over `[0, π]` plus a margin past each pole (`offgrid_grid_shape(lmax, epsilon)` is
  now `(nk/2 + W + 2, nm)`, half the rows of the double-Fourier-sphere torus) and is built
  by separable θ and φ passes (FFT, kernel deconvolution, zero padding, inverse FFT per m,
  then an inverse FFT per row, real for spin 0) instead of a 2-D FFT of the zero-padded
  torus. Grid memory halves for spin > 0 and quarters for spin 0 (lmax 2000: 1.06 GB ->
  0.53 / 0.27 GB). Results change at the rounding level. Grids and prepared point sets
  from earlier versions do not carry over: prepare the points again.
- **θ must lie in [0, π]** in the off-grid transforms and `prepare_points` (up to one
  oversampled grid cell beyond a pole). A concrete `loc` outside raises `ValueError`; a
  traced one makes the whole output NaN. Earlier versions evaluated any θ on the torus
  extension.
- The native spread writes the grid rows each chunk of points owns directly and buffers
  only the rows past them (no grid-sized buffers); its chunk count follows the point count
  and the grid (32-256, was 16). Deterministic and independent of the thread count, as
  before; at lmax 2000, spin 2 on 16 threads: 25 / 28 / 39 ms -> 11 / 15 / 26 ms at 1e4 /
  1e5 / 1e6 points.
- The JAX implementation reads a real grid through its complex cast: XLA's gather of a
  real grid does not fuse into the stencil sum (it materializes `(N, W, W)`); the complex
  gather does, ~5x faster.
- **Requires jax >= 0.12.1 and Python >= 3.12** (jax 0.12.1's own floor). The
  `jaxht-native` wheels are built against jax 0.12.1: a native library built with newer
  FFI headers does not register under an older jaxlib.
- The pixi `gpu` environment declares its CUDA platforms with a compute capability
  (`cuda = { driver = "12", arch = "8.0" }`), which conda-forge's cuDNN for jaxlib 0.12
  requires; it covers A100 (8.0) and newer, including the RTX 3050 (8.6) and GH200 (9.0).
- **A non-finite φ is refused** by the off-grid transforms and `prepare_points`, like a θ
  outside the grid: a concrete `loc` raises `ValueError`, a traced one makes the whole
  output NaN (earlier versions returned 0 at such a point and dropped it from the adjoint).
  The same holds for a φ more than 2^30 grid cells from 0.
- The native libraries carry a kernel-interface version that jht checks when it loads them:
  a library built for another jht (a stale `native/build/`) is reported and not used.
- `set_azimuth_fft_mode` / `set_cap_chunk` apply to the JAX ring stage only (off CPU, or
  under `jht.set_backend("jax")`); the native CPU ring stage transforms each ring at its
  exact length.
- The off-grid harmonic stage (`synthesis_general`, `adjoint_synthesis_general`,
  `sky_to_grid`, `grid_to_sky`) runs the Legendre recursion over the north half of its
  reflection-symmetric Clenshaw-Curtis grid and reflects, as the on-grid transforms do:
  1.5-2.7x faster synthesis and 2.4-3.1x faster adjoint at lmax 512-1024 on CPU (JAX
  implementation, 10,000 points). Results change at the rounding level (<= 2e-13 at lmax
  256).

### Fixed
- **Recursion seeds on rings near a pole.** The seed of order m carries `sin^m θ` (spin 0)
  or powers of `sin(θ/2)` and `cos(θ/2)` (spin ≠ 0), which were formed from the float64
  `cos θ`; near a pole that loses ~1e-16·nside²/i² per power on HEALPix ring i (m × 1e-9 on
  the first ring of nside 4096). The seeds now take `1 ∓ cos θ` from the ring geometry, on
  the HEALPix grid and on the off-grid transforms' Clenshaw–Curtis rings. Spin 0 against
  ducc0 on the first ring moves from 1.6e-10 / 8.1e-10 to 1.2e-11 / 6.8e-11 at nside 2048 /
  4096; what remains there is rounding in the recursion. For spin ≠ 0, ducc0 forms these
  factors from the float64 `cos θ` too, so jht and ducc0 now differ on the first rings (spin
  2, ring 1: 1e-10 at nside 2048, 7e-10 at nside 4096); the seeds are gated against exact
  values (`DISCREPANCIES.md`, `tests/test_seeds.py`). Other rings change at the rounding
  level.
- **Spin ≠ 0 seed constants.** They were a difference of large `lgamma` values, off by 4e-12
  at m = 6000 and 1–2e-11 at m = 12000 (differently for +s and −s). They are now a short sum
  of small terms, within 4e-16 of exact, and the seed's 2^m is carried by the ring terms, so
  high-m seeds toward the equator are accurate to rounding.
- Pointing derivatives of the off-grid transforms next to the ES kernel's support edge
  (points within ~1e-8 grid cells of a node of the NUFFT grid): the kernel's `1 - z^2` is
  now formed without cancellation, so the derivative, singular there, is accurate (it
  was off by up to ~7%). Values and other points are unchanged to rounding.

## [0.6.0] - 2026-12-10

### Changed
- **The recursion skips the inactive triangle.** Order m is active only for ℓ ≥
  max(m, |s|); each row of the sweep now runs order m and then M−1−m, so the recursion
  covers ⌈M/2⌉ rows instead of M. Single transforms are 1.3-1.45x faster on CPU
  (nside 128).
- **The ℓ-contraction runs in blocks of K steps.** The recursion emits a λ stack per
  block, contracted as one matrix product batched over rows, instead of updating the
  accumulators once per ℓ. Under `vmap` (where the recursion is shared across the batch)
  this removes most of the contraction's memory traffic: 2-3x per batched call of 80
  maps on CPU at nside 128, 2.3-4.9x for 40 maps on an RTX 3050 at nside 256.
- Both apply to the on-grid and off-grid transforms; results agree with 0.5.0 to
  rounding. The native-AD tape holds float64 λ blocks over the folded rows instead of
  complex products (~0.3x the bytes).

- **The looped mode's polar-cap scan transforms 32 ring pairs per step** (batched FFT)
  instead of one, so a transform takes ⌈(nside−1)/32⌉ scan steps instead of nside−1.
  Results agree with one ring pair per step to FFT roundoff.

### Added
- `jht.set_ell_block(k)` / `jht.get_ell_block()`: the block size (`"auto"` by default:
  up to 32, limited to a 512 MiB λ stack). Part of the transform cache key.
- **Stored Legendre tables.** `jht.legendre_tables(nside, lmax, spin)` returns a
  `jht.LegendreTables` pytree; `tables=` on `synthesis`, `adjoint_synthesis`,
  `analysis` / `bare_analysis`, `synthesis_vjp` and `adjoint_synthesis_vjp` reads λ from it
  instead of running the ℓ-recursion. Same values and contraction order as the recursion
  path. `jht.legendre_tables_nbytes` gives the size (~2.4 GB per table at nside 512 /
  lmax 768). The transforms raise if concrete tables would be compiled into a jitted
  program as constants; pass them as arguments.
- `jht.set_cap_chunk(g)` / `jht.get_cap_chunk()`: ring pairs per step of the looped
  mode's cap scan (`"auto"` = 32). Part of the transform cache key.
- `scripts/bench_contract.py`: batched transform timings over batch size and block size.

### Fixed
- **Off-grid reads keep their fused working memory under JAX >= 0.12.1.** The stencil
  sum in `synthesis_general` and `grid_to_points` multiplied real weights by complex
  grid values; JAX 0.12.1 evaluates such a product as separate real and imaginary
  products, after which XLA stopped fusing the gather and materialized the
  `(N, W, W, 2)` gather indices: about four times the read's temporary memory (165 MB
  against 38 MB at 81,920 points, W = 14; a charybdis prediction pass went from 18 to
  57 GB). The weights now take the grid's dtype first, so the product is one complex
  multiply and the read fuses as before. Outputs change at round-off (<= 6e-16
  relative). Gated by `tests/test_offgrid_memory.py` (compiled temporary memory below
  one float64 `(N, W, W)` array), which fails on JAX 0.12.1 without the fix.

## [0.5.0] - 2026-11-14

### Added
- **Off-grid transform in two stages, on prepared point sets.** `jht.prepare_points(loc,
  *, lmax, epsilon, store_weights=False, group_size=None)` fixes each point's NUFFT
  stencil cell and groups the points by cell; `jht.sky_to_grid` / `jht.grid_to_sky`
  (a_lm <-> the NUFFT's oversampled grid, the point-independent half) and
  `jht.grid_to_points` / `jht.points_to_grid` (grid <-> a prepared point set) compose to
  `synthesis_general` / `adjoint_synthesis_general`. Grids from several point blocks add,
  so a transposed pass over many blocks pays the Legendre step once. On CPU
  `points_to_grid` writes one block per group of points sharing a cell: 42-45 ns per
  point on dense point sets and ~175 on uniform ones, against ~300-330 for a per-cell
  scatter-add (lmax 256, epsilon 1e-10), for arbitrary pointings. Off CPU it uses the
  per-cell scatter-add, which is faster there (RTX 3050). Pointing-differentiable with `loc`
  passed; a point outside its prepared cell raises (concrete `loc`) or gives NaN
  (traced). `store_weights=True` keeps the kernel weights instead (no `loc`, no pointing
  gradient). `jht.offgrid_grid_shape`, `jht.PreparedPoints`.
- Real-DOF stage wrappers `jht.sky_to_grid_real` / `jht.grid_to_sky_real`.
- `scripts/bench_offgrid_spread.py`: off-grid stage timings and peak memory.

### Changed
- On CPU, `adjoint_synthesis_general` spreads with one `(W, W)` window write per point
  instead of a per-cell scatter-add: 1.5-1.6x faster stencil step (spin > 0) and 2x for
  spin 0, which now spreads a real grid. Other platforms keep the per-cell scatter-add
  (`jax.lax.platform_dependent`). Results agree with the previous formulation to
  roundoff (~1e-15 relative).

## [0.4.1] - 2026-11-12

### Fixed
- **`synthesis_general` / `adjoint_synthesis_general` under `jax.jit` at points exactly
  on a node of the NUFFT's oversampled grid** (a colatitude or longitude that is an
  exact multiple of `2 pi / n`, e.g. some HEALPix pixel centres) returned values wrong
  by of order the field itself. The stencil's first cell was `ceil(x n / 2 pi - W/2)`;
  a compiled program evaluated that expression twice with different rounding, once for
  the cell indices and once for the weights, and on a node the two differed by one
  cell. The base is now `ceil` of a single product, which has only one evaluation.
  Uncompiled calls were never affected; neither were points off the nodes. Gated by
  `tests/test_nufft_stencil.py` (compiled vs uncompiled stencil on every node; compiled
  transform vs the exact direct sum on node points).

## [0.4.0] - 2026-10-10

### Added
- **Wiener-solve preconditioner** `jht.wiener_preconditioner(signal_cl, nside, lmax, spin,
  inv_noise=..., ell_split=32)`, passed as `precond=` to `wiener` /
  `constrained_realization`. `M = 1 + Cl * nbar` per DOF, with the exact operator block on
  `l <= ell_split`; the block is what makes the large-scale modes under a large cut
  converge. It changes the iteration count, not the solution. On Galactic masks at nside
  128 / lmax 192 (spin 2) it cuts iterations to 1e-8 from 616 / 971 to 241 / 267 (f_sky
  0.2 / 0.7). Build cost: one operator application per low-l DOF (2170 at the default).
- **Convergence diagnostics** `return_info=True` on `wiener`, `constrained_realization`
  and `deconvolve` returns `(a_lm, SolveInfo(n_iter, rel_residual))`. Stock jax `cg`
  reports nothing, so a solve that hit `max_iter` unconverged was indistinguishable from
  a converged one.

### Changed
- With `precond=` or `return_info=True` the solve runs jht's own preconditioned CG
  (`lax.while_loop`, same stopping rule as jax's `cg`) under `lax.custom_linear_solve`,
  so gradients stay implicit. With neither, the stock `cg` path is unchanged.
- **Docs consolidated.** `docs/motivation.md` is folded into `docs/design.md` ("Why
  jht"), and the measured HEALPix floor from `docs/findings_phase0.md` into
  `docs/accuracy.md`; docs and docstrings describe current behaviour only.
  `scripts/exploratory/phase0_floor.py` is renamed `spin2_floor.py`.

### Removed
- Site-specific SLURM submission scripts (`scripts/submit_*.sh`,
  `scripts/vista_gh_validate.slurm`). `docs/gpu.md` describes running the GPU harnesses
  on any machine or cluster.

## [0.3.0] - 2026-09-14

### Added
- **Reverse-only transforms** `jht.synthesis_vjp` / `jht.adjoint_synthesis_vjp` (in
  `jht.diff`): the same values and cotangents as native AD via a transpose-pair
  `custom_vjp`, where each VJP is one call to the partner kernel. Native reverse-mode AD
  through the Legendre-recursion `lax.scan` keeps one `(lmax+1, lmax+1, 2·nside)` table
  per transform for the backward (~nside³ bytes); these keep none. They block forward
  mode (`jvp` / `jacfwd` raise), so the plain transforms stay the default (GitHub #4).

### Changed
- **Static tables are built in-trace.** The recursion coefficients and seeds, the
  azimuth phase and the looped-mode cap gather/mask are computed inside each kernel's
  trace behind `optimization_barrier` instead of being closed over as NumPy arrays.
  Closed-over arrays are embedded as XLA constants with a copy per use site, and the
  CUDA driver loads that constant data outside JAX's memory pool, so SHT-heavy programs
  failed to load at high nside (`Failed to load in-memory CUBIN ... OUT_OF_MEMORY`,
  GitHub #5). In a downstream design gradient the optimized graph's constant data fell
  from 53.3 to 5.4 MB at nside=64 and from 209.8 to 19.1 MB at nside=128.
  `RecursionPlan` / `CapPlan` now hold only small vectors; `_recursion.recursion_tables_np`
  is the NumPy reference.
  - Numerics: every table matches the reference exactly except `seed_log` (≤1 ulp under
    jit, where XLA contracts multiply-add) and the phase (≤1 ulp, XLA vs libm `cos`/`sin`).
    Transforms move by ~5e-15 relative at lmax=192 and ~2e-13 at lmax=4000 versus 0.2.0.
- **Save-nothing checkpoint around each on-grid kernel**, on by default: under `grad` of a
  scanned body, JAX can no longer hoist the grid-only recursion out of the loop as a
  stacked constant. Forward mode is unaffected; the backward recomputes each transform.

## [0.2.0] - 2026-06-30

### Added
- **Opt-in looped/chirp-z azimuth-FFT mode** (`set_azimuth_fft_mode("looped")` /
  `enable_looped_fft()`; default stays `"unrolled"`). The default path emits one FFT
  kernel per distinct HEALPix ring length (`~nside` kernels), so compile time /
  executable size scale as `nside x (#SHTs in the graph)` — an SHT-heavy differentiable
  graph (e.g. a masked Wiener + bandpower forecast) can exceed XLA's 2 GB executable cap
  before it runs out of memory (GitHub #2). The looped mode reroutes the polar-cap FFTs
  through **one common-length Bluestein (chirp-z) transform inside a single `lax.scan`**
  (the equatorial belt keeps its native FFT), dropping the compiled FFT-kernel count from
  **~nside to O(1)**. A chirp-z evaluates the exact pruned/aliased length-N DFT via a
  fixed length-L convolution, so the ~nside distinct cap lengths share one FFT kernel
  without the (invalid) padding to a common length.
  - The mode is a process-global flip (like `enable_compilation_cache`), read by
    `synthesis` / `adjoint_synthesis` and forwarded as part of the transform cache key,
    so the whole `analysis` / masked / Wiener chain inherits it and both variants coexist.
  - Numerically an exact FFT-algebra identity: gated at `atol=1e-12` vs the unrolled path
    (spin 0/2, synthesis + adjoint, incl. the band-ceiling `N=4` aliasing and the spin-2
    +2/-2 channel asymmetry), plus healpy/ducc0 parity and the transpose inner-product
    identity with the mode on, and jit/grad/`lax.scan` safety (`tests/test_azimuth_fft.py`,
    `tests/test_azimuth_compile.py`). Chirp phases use an exact `k^2 mod 2N` argument
    reduction (mandatory: without it the `N=4` rings at large `lmax` lose ~8 digits).
  - Tradeoff: a bounded per-run FLOP tax on the cap rings (each at the common length
    `L ≈ 5.5·nside`); the belt — the runtime bulk — is untouched. Measured (CPU, fp64):
    ~6–7× faster compile for an ~11–15% steady-runtime tax at nside 128–256 (well under
    the ≤2× budget; `scripts/profile_compile_time.py` reports both modes side by side).

## [0.1.4] - 2026-06-16

### Fixed
- **Trace-safe Wiener-path caches.** The `lru_cache`'d geometry / index helpers on
  the `wiener` + SHT path (`healpix._prepare`, `_analysis._wvec`,
  `masked._dof_layout` / `_prior_ell_index`) now return NumPy instead of device
  arrays. When first populated inside a `jit` / `grad` / `lax.scan` trace, a cached
  value produced by a jnp op (`jnp.conj` in `_prepare`) was a tracer that leaked
  (`UnexpectedTracerError`) on reuse from a later trace; static NumPy tables bake
  into the jitted transforms as constants instead. No numerics change — the tables
  are static constants (ducc0 / healpy parity unchanged) — so `wiener`,
  `synthesis`, and `analysis` now run inside `lax.scan` and `grad`-of-`scan`
  without a pre-warm workaround.

## [0.1.3] - 2026-06-14

### Added
- **High-ℓ / high-nside validation** establishing the transform holds far past the
  former ℓ_max ≲ 1000 / nside ≤ 2048 scope:
  - Recursion fp64 roundoff vs a 50-digit mpmath reference: `ε·√ℓ`, flat at a few
    ×10⁻¹⁴ to **ℓ = 32000**, spin-2 ≡ spin-0 — the libsharp-style log-renorm needs
    no two-part (X-number) scaling (`scripts/exploratory/highL_recursion_growth.py`).
  - Forward `synthesis` vs ducc0 **and** healpy to < 1e-10 through **nside = 4096 /
    ℓ_max ≈ 6000**, both spins; gated routinely to nside ≤ 2048
    (`tests/test_highL.py`, `slow`).
  - Ring-weight solve verified well-conditioned (cond ≈ 1.24·nside) and m=0-exact
    (~1e-16) through nside = 4096 (`tests/test_weights.py`, `slow`); the weighted
    inverse reaches the deep ~3e-14 floor at nside = 2048.
  - Empirical compute ceiling (`scripts/highL_ceiling.py`): nside ≤ 4096
    compiles/runs on one CPU box; nside = 8192 is the per-ring-FFT compile wall.
- `accuracy_sweep.py --ladder` for arbitrary (nside, lmax) inverse round-trip points.

### Changed
- **Scope statements** in the package docstring, README, and design/motivation docs
  updated to the validated **nside ≤ 4096 / ℓ_max ≲ 6000** envelope (was
  ℓ_max ≲ 1000, nside ≤ 2048); the band-ceiling warning notes the transform is
  validated up to the ceiling.
- New "High-ℓ / high-nside validation" section in `docs/accuracy.md`; the prior
  weight-conditioning "documented follow-up" is resolved.

## [0.1.2] - 2026-06-10

### Fixed
- **`constrained_realization` with zero-power multipoles** (e.g. `Cl[0:2] = 0`,
  the standard zeroed monopole/dipole) returned garbage for the *physical* modes:
  the old `1/Cl → 1e30` prior injected ~1e15-scale noise into the CG RHS, so the
  relative-residual stopping rule fired before the physical modes were solved
  (measured relative error ~1 vs the dense solve; ~3e-9 with all-positive Cl).
  `wiener` and `constrained_realization` now solve in **prior-whitened**
  coordinates (`P = diag(√Cl)`, operator `P·A_x·P + I`): zero-power modes are
  pinned to 0 exactly, no `1/Cl` scale ever enters the system, and the operator
  is much better conditioned (eigenvalues ≥ 1). Same math, same posterior;
  regression-gated with zero-Cl spectra in `tests/test_wiener.py`.
- **Off-grid pointing gradients at grid-aligned points** — `jax.grad` of
  `synthesis_general` w.r.t. `loc` returned `±inf` whenever θ or φ landed exactly
  on an oversampled-grid node (θ ∈ {0, π}, φ = 0, …): the ES-kernel support
  boundary has an infinite `sqrt` derivative. The kernel now excludes the
  boundary with a double-`where` guard (value change ≤ e^(−β), below every
  kernel tier); gradients are finite everywhere. Regression-gated in
  `tests/test_diff_offgrid.py`.

### Added
- **Input validation** — `synthesis` / `adjoint_synthesis` /
  `synthesis_general` / `adjoint_synthesis_general` now raise `ValueError` on
  wrong-shape `alm` / map / `field` / `loc` (previously silently clamped by the
  gather → silently wrong results), and `adjoint_synthesis_general` rejects
  complex fields. `wiener` / `constrained_realization` validate the `signal_cl`
  length.
- **Warnings** — the on-grid transforms warn once per geometry when
  `lmax > 1.5·nside` (the documented design ceiling, previously unenforced), and
  all transforms warn when `jax_enable_x64` is off (silent float32 execution).

### Changed
- **Accuracy docs** — corrected the ring-weight exactness claim: `Lw = 2·nside`
  covers the analysis quadrature products in full only for `lmax ≤ nside`, not
  the whole `1.5·nside` band. Added the measured band-ceiling table (weighted
  `niter=3`: ~1e-13 at `lmax = nside` → ~5e-7 at `lmax = 1.5·nside`; `niter=8`
  recovers ~1e-14) to `docs/accuracy.md`, a band-ceiling row (`nside=64,
  lmax=96`) to the accuracy gate, and a `DISCREPANCIES.md` entry.
- **Docs** — rewrote `docs/` for a public audience: removed consumer-specific and
  development-process references, trimmed `motivation.md` to a concise justification,
  and de-jargoned (e.g. MUSE → field-level inference). No code or API changes.

## [0.1.1] - 2026-06-10

### Added
- **`enable_compilation_cache(dir)`** — opt in to JAX's persistent on-disk
  compilation cache. The nside≥1024 on-grid compile is multi-minute and structural
  (~458 s at nside=2048, ~93% the per-ring-length FFT unroll); the cache makes it
  pay-once-ever rather than per run. Consumer-opted-in (like x64); numerics untouched.
  Measured table in `docs/performance.md`.
- **Off-grid real-DOF layer** — `synthesis_general_real` (`S_g ∘ T⁻¹`) and
  `adjoint_synthesis_general_real` (`T ∘ S_gᵀ`): the arbitrary-pointing duals of
  `synthesis_real`, a plain real-linear `ℝⁿ→ℝᵐ` over spin 0–3 (`jacfwd ≡ jacrev`,
  native VJP == the exact transpose, no `2·conj` bridge). The ergonomic
  gradient-based entry point to the NUFFT path.

### Changed
- **`map2alm` → `analysis`** — the map→aₗₘ inverse is now canonically `jht.analysis`,
  the field-standard mirror of `synthesis` (and consistent with `bare_analysis` /
  `analysis_real`). **`jht.map2alm` stays as a back-compat alias** (same object), so
  nothing breaks. The internal module `jht/analysis.py` moved to `jht/_analysis.py`.
- **CI** — a `slow` marker splits the heavy off-grid oracle suite out of the fast
  subset; `test.yml` runs that fast subset (`pixi run test-fast`, ~5 min) on pushes
  to `main` and on PRs, while the full suite (`full-suite.yml`, `pixi run test`)
  stays **manual-only** (`workflow_dispatch`).
- Pixi manifest table `[tool.pixi.project]` → `[tool.pixi.workspace]` (the deprecated
  form).

## [0.1.0] - 2026-06-10

Inaugural release. Published on PyPI as **`jaxht`** (`pip install jaxht` → `import jht`;
the name `jht` is unavailable on PyPI). GitHub repo and import package stay `jht`.

### Added
- **On-grid transforms** — spin-0 and spin-2 `synthesis` (a_lm → map) and the
  exact adjoint `adjoint_synthesis`, validated to machine precision against
  healpy **and** ducc0 (spin-2 inverse at the HEALPix floor, no s2fft-style
  structural defect).
- **Approximate inverse** — `bare_analysis` (Sᵀ W) and `map2alm` (jht's own ring
  quadrature weights + Jacobi iteration; ~1e-13 on band-limited maps).
- **Quadrature weights** — `ring_weights`, `pixel_weights`.
- **Partial-sky / masked** — `pseudo_alm`, `deconvolve` (cut-sky CG), `wiener`
  (masked Wiener filter / MUSE inner solve), `constrained_realization`.
- **Off-grid (NUFFT)** — `synthesis_general` / `adjoint_synthesis_general` for
  spin 0–3 at arbitrary pointings; alm- **and** pointing-differentiable under
  native autodiff. JAX-native replacement for ducc0's `synthesis_general`.
- **Differentiable real-DOF interface** — `synthesis_real`, `analysis_real`,
  `bandpower`, with the `alm_to_real` / `real_to_alm` isometry and the
  `alm_metric_weight` (2 − δ_m0) bridge.
- **GPU (CUDA)** — pure JAX, runs on GPU with no code change. Measured on
  A100/V100 (fp64): GPU==CPU parity ~1e-13 through **nside=2048**; forward synthesis
  14–60× CPU. Three fp64-scatter→gather reworks (the
  `dense_to_tri` adjoint packing, the `nufft2d2` off-grid grid build, and the on-grid
  ring assembly) make the adjoint and off-grid forward fast and let nside=2048 compile.
  Parity + diagnostic harnesses `scripts/gpu_check.py`, `scripts/gpu_diagnostic.py`.

[Unreleased]: https://github.com/jrcheshire/jht/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/jrcheshire/jht/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/jrcheshire/jht/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/jrcheshire/jht/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/jrcheshire/jht/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/jrcheshire/jht/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/jrcheshire/jht/compare/v0.1.4...v0.2.0
[0.1.4]: https://github.com/jrcheshire/jht/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/jrcheshire/jht/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/jrcheshire/jht/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/jrcheshire/jht/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/jrcheshire/jht/releases/tag/v0.1.0
