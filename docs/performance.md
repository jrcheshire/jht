# jht — performance

Performance characterization of the on-grid HEALPix transforms. The fast path is
gated against the eager reference implementation (`jht._reference`) by
`tests/test_vectorized.py`, and against healpy / ducc0 by `tests/test_healpix.py`.

**Headline:** small transforms run in ~1–2 ms (nside=32), dominated by the
ℓ-recursion. The code is jit/vmap-clean and runs unchanged on GPU (`docs/gpu.md`).

## How the transforms are made fast

1. **jit + cached plans.** The public transforms are jit-compiled; geometry, recursion
   plans and index maps are built once per `(nside, lmax, spin)` (`lru_cache` on
   `_prepare`), so `analysis`'s Jacobi iteration reuses one compiled kernel.
2. **One fused all-m recursion, triangle-folded, contracted in ℓ-blocks.** A `lax.scan`
   vectorizes the recursion over m. Order m is active only for ℓ ≥ max(m, |s|), so row r
   of the sweep runs order r and then its partner M−1−r: ≈ lmax+2 steps over ⌈M/2⌉ rows
   instead of lmax+1 steps over M rows, about half the recursion work. The sweep runs in
   blocks of K steps: an inner scan emits a `(K, ⌈M/2⌉, n_θ)` λ stack and the block is
   contracted with the coefficients (or the ring data, for the adjoint) as one matrix
   product batched over rows. The full λ table is never materialized: peak λ memory is
   `O(K·M·n_θ)`, not `O(L·M·n_θ)` (≈ 16 GB per component at nside=2048). See "ℓ-block
   size" below.
3. **Batched ring FFTs.** The φ-FFTs are batched by ring length: the equatorial belt
   (`2·nside+1` rings) in one FFT, the polar caps by length group.
4. **Equatorial symmetry.** The recursion runs only on the north half + equator
   (`2·nside` colatitudes), using `λˢ_{ℓm}(π−θ) = (−1)^{ℓ+m} λ⁻ˢ_{ℓm}(θ)`. Spin 0 splits
   the ℓ-sum into even/odd; spin 2 advances the ±2 recursions together. ~1.8× at
   nside=512, tending to 2× as the recursion dominates.

Synthesis is **90–98% recursion** (FFTs ≲ 10%), which is why the fused on-the-fly
contraction and the N/S halving are the levers that matter, and why there is no dense
λ cache (it would not fit at the ceiling).

## Benchmark (CPU, float64)

The JAX implementation (`jht.set_backend("jax")`, and the path on GPU); the native CPU
kernels are in the next section. Reproduce with `pixi run python
scripts/bench_transforms.py` (Apple-silicon osx-arm64; jax 0.9.2). `compile_s` is the first-call wall time (trace + XLA
compile, cached thereafter); `synth`/`adj`/`map2alm` are steady-state best-of-N
jitted run times; `map2alm` uses `niter=3` (= 1 + 2·niter = 7 transform passes).
`lmax` follows the usual band-limit (~1.5·nside, capped at 1000). peak RSS is the
process high-water mark (cumulative, single process — indicative, not per-call).

| nside | lmax | npix | spin | compile (s) | synth (ms) | adj (ms) | map2alm (ms) | peak RSS (MB) |
|------:|-----:|-----:|:----:|------------:|-----------:|---------:|-------------:|--------------:|
| 32   | 48   | 12 288     | 0 | 0.3 | 1.1   | 1.1   | 6.8     | 380 |
| 32   | 48   | 12 288     | 2 | 0.5 | 1.9   | 1.8   | 12.6    | 460 |
| 128  | 192  | 196 608    | 0 | 0.9 | 28.9  | 30.0  | 206     | 730 |
| 128  | 192  | 196 608    | 2 | 1.8 | 38.2  | 41.6  | 279     | 1 015 |
| 256  | 384  | 786 432    | 0 | 1.7 | 144   | 156   | 1 052   | 1 460 |
| 256  | 384  | 786 432    | 2 | 3.1 | 170   | 203   | 1 323   | 2 123 |
| 512  | 768  | 3 145 728  | 0 | 4.6 | 1 004 | 1 168 | 7 683   | 3 667 |
| 512  | 768  | 3 145 728  | 2 | 7.6 | 1 282 | 1 542 | 10 271  | 5 468 |
| 1024 | 1000 | 12 582 912 | 0 | 11.2 | 3 190 | 3 465 | 23 397 | 9 269 |
| 1024 | 1000 | 12 582 912 | 2 | 17.8 | 4 373 | 4 934 | 33 311 | 12 230 |
| 2048 | 1000 | 50 331 648 | 0 | 24.0 | 6 631 | 7 050 | n/a | 18 788 |
| 2048 | 1000 | 50 331 648 | 2 | 39.2 | 9 138 | 10 302 | n/a | 25 909 |

(map2alm skipped above nside=1024 in the default run — it is ≈7× a single
synthesis; derive from the synth/adj columns.)

The peak-RSS column is the **cumulative** process high-water of the single
laddered run (one process climbing from nside=32, retaining every compiled kernel
and cached plan), so it is monotonic and overstates any one size's footprint. The
**isolated** ceiling footprint (fresh process, nside=2048 alone) is **10.8 GB
(spin-0)** and **13.2 GB (spin-2)**.

## Native CPU kernels (on-grid)

On CPU, with the native kernels installed (`jht.set_backend`, default `"auto"`;
`docs/design.md`), the on-grid transforms run two compiled kernels each: the half-grid
Legendre contraction (`native/src/legendre.cc`) and the ring stage
(`native/src/ring.cc`: north / south assembly, phase, m-folding, per-ring FFTs and pixel
layout). Both parallelize on XLA's CPU thread pool. Time in ms against ducc0's
`synthesis` / `adjoint_synthesis` on the same HEALPix geometry and thread count
(16-core Apple M4 Max, best of 20; `pixi run python scripts/bench_legendre.py --backend
native [--threads 1] --reps 20`):

| nside | lmax | spin | threads | jht synth | jht adjoint | ducc0 synth | ducc0 adjoint |
|------:|-----:|:----:|--------:|----------:|------------:|------------:|--------------:|
| 128 | 192 | 0 | 16 | 0.32 | 0.40 | 0.33 | 0.33 |
| 128 | 192 | 2 | 16 | 0.64 | 0.64 | 0.77 | 0.65 |
| 512 | 768 | 0 | 16 | 5.1 | 5.4 | 4.9 | 4.6 |
| 512 | 768 | 2 | 16 | 14.5 | 15.9 | 11.1 | 9.4 |
| 128 | 192 | 0 | 1 | 1.8 | 1.8 | 1.8 | 1.6 |
| 128 | 192 | 2 | 1 | 3.9 | 3.7 | 5.0 | 4.3 |
| 512 | 768 | 0 | 1 | 61 | 61 | 55 | 48 |
| 512 | 768 | 2 | 1 | 162 | 156 | 116 | 102 |

16-thread times can vary by up to ~20% between processes (the 16 cores include
efficiency cores). At nside 512 the contraction is most of the time (spin 2 at 16
threads: 12.5 of 14.5–16 ms); the ring stage takes 2–3.5 ms there. Against ducc0's Legendre
stage alone (`alm2leg` / `leg2alm`, also printed by the script), the contraction takes
1.1–1.3x (spin 0) and 1.6–1.9x (spin 2) at nside 512.

The kernel works per order m on blocks of rings. Near the poles, where some values of a
block are still below the floating-point range, it writes the recursion values into a
buffer of 32 l and contracts the buffer. Once every value of the block is in range (most of
the work), a single map can run fused: the rest of the l range with the recursion and the
contraction together in registers, where the contraction's multiply-adds fill the time the
recursion's dependent steps leave idle. On the M4 (one thread, nside 512, both forms timed
in one process) this makes the contraction 1.25–1.35x faster at spin 0 and ~1.1x at spin 2
than the two separate passes. A batch of maps keeps the
separate passes, which share one recursion among its members: from two maps on that is
faster (1.1–1.6x at 2–16 maps). Of the remaining spin-2 difference, part is work: ducc0
leaves out the rings where an order's values are negligible, while this kernel computes
them down to ~5e-91.

The fused form runs by default where it measured faster (`kFusedByDefault` in
`native/src/legendre.cc`): on arm64 in every case; on x86-64 with AVX-512 in all but the
spin-s adjoint; with AVX2 only in the spin-0 adjoint, since its register groups exceed
AVX2's 16 vector registers. Fused / buffered time on the AMD Zen 5 workstation (one thread,
nside 512, both in one process): AVX-512 spin 0 0.88 (synthesis, fused at 8 doubles; see
below) / 0.89 (adjoint), spin 2 0.93 / 1.64; AVX2 spin 0 1.09 / 0.89, spin 2 1.31 / 1.03.

On x86-64 (one thread, nside 512 / lmax 768, jht / ducc0 whole-transform time, synthesis /
adjoint), on an AMD Zen 5 workstation: built for AVX-512 (`x86-64-v4`, e.g. `pixi run
build-native` on such a machine) 0.85 / 0.87 for spin 2 and 0.81 / 0.87 for spin 0; with
AVX2 (`x86-64-v3`, the `jaxht-native` wheel target) 1.03 / 1.05 and 0.97 / 0.88. On an
Intel i7-14700 with AVX2, measured before the fused path: 1.05–1.09 / 1.00–1.02 and
0.91–0.97 / 0.89–0.92. AVX2 keeps the kernels' hot loops within its 16 vector registers
(smaller register groups than on arm64; `native/src/legendre_kernels.inc`). With AVX-512
the spin-s kernels and the fused spin-0 synthesis use 8-double vectors: the synthesis of
one spin-0 map takes 0.89–0.98x the time it takes at 4, with the same output (Zen 5, one
thread, nside 512 and 1024, off-grid lmax 2000). The rest of spin 0 keeps 4: at 8 its
fused adjoint is 2.2x slower and its buffered forms up to 1.17x. A block holds 32 rings
at 8 doubles; blocks of 16, which reach the ready phase sooner near the poles, measured
slower everywhere, the polar caps included (spin 2, 1.0–1.4x).

Compile and first call do not grow with nside, since the program is the same few kernel
calls: at nside 1024 / lmax 1536 the first call (trace, compile and run) takes 0.17–0.44
s and a steady call 0.05–0.13 s (JAX implementation: 13–20 s and 6.7–9.2 s); at nside
2048 / lmax 3072, 1.0–1.9 s and 0.35–1.2 s, peak process memory 4.7 GB (spin 0) / 7.2 GB
(spin 2). The JAX ring stage stays in the program only as the lowering for other
platforms, traced when lowering for them.

## Memory model

Per transform, the dominant live arrays are:

- recursion carry (the fused scan): `O(M · n_θ)` per recursion state, with
  `n_θ = 2·nside` (north half) and `M = lmax+1`. spin-2 runs two states (±2)
  with a few complex accumulators → ~hundreds of MB at the ceiling, not GB.
- the per-block λ stack: `K · ⌈M/2⌉ · n_θ` float64 per recursion state, capped at
  512 MiB by the `"auto"` block size.
- the per-m ring coefficients `F` / `V`: `O(M · nrings)` complex.
- the map and the batched belt FFT: `O(npix)`.
- static plan tables (recurrence coeffs, seeds, index maps): `O(M² + M·n_θ)`,
  built in numpy once and captured as compile-time constants.

There is **no dense `O(L·M·n_θ)` λ table** — that is the deliberate on-the-fly
choice (a dense table would be ≈16 GB *per spin component* at the ceiling).

The FFT-assembly stage processes the polar caps as ~`nside` length groups: a
length-N HEALPix ring needs an exact length-N FFT, so the per-ring FFTs cannot be
padded to a common length. The per-group outputs are assembled by a **single combined
gather** (`pix_to_buf` / `ring_to_col` static permutations in `src/jht/healpix.py`)
outside the ring loop; an unrolled per-group scatter would not compile on GPU at
nside=2048.

## ℓ-block size

`jht.set_ell_block(k)` sets K; `"auto"` (default) takes
`K = clamp(512 MiB // (n_stacks · ⌈M/2⌉ · n_θ · 8 B), 1, 32)`, i.e. K = 32 to beyond
nside = 512 and smaller at high nside (spin 2 keeps two stacks). K changes only the order
of the ℓ-sum (the λ values are identical), so results agree to rounding for every K;
`K = 1` contracts one step at a time.

The recursion does not depend on the data, so under `vmap` over maps it is computed once
and shared, while the contraction scales with the batch. With one step at a time the
contraction reads and writes the whole batched accumulator (or reads the batched ring
data) once per ℓ, which is memory-bandwidth bound; a block does that once per K steps.

`scripts/bench_contract.py`, steady ms per call (`vmap` over 80 maps, or a single map),
0.5.0 (rectangular per-row sweep) vs the folded, blocked sweep at K = 32:

| transform | CPU 1 map | CPU 80 maps | RTX 3050, nside 256, 40 maps |
|---|---:|---:|---:|
| synthesis, spin 0 | 28.8 → 21.9 | 355 → 177 | 2397 → 598 |
| adjoint, spin 0 | 31.3 → 22.7 | 398 → 131 | 1055 → 460 |
| synthesis, spin 2 | 40.2 → 29.0 | 419 → 224 | 5451 → 1110 |
| adjoint, spin 2 | 44.9 → 34.3 | 616 → 216 | 2091 → 906 |

CPU: Apple-silicon, nside 128, lmax 192. The RTX 3050 column is the blocked sweep before
folding; that card's fp64 rate is 1/64 of fp32, so it understates the gain on datacenter
GPUs.

Reverse mode saves the λ values per block, `(n_blocks, K, ⌈M/2⌉, n_θ)` float64, where the
rectangular per-row contraction saved complex `(L, M, n_θ)` products: ~0.3× the bytes.

## Stored Legendre tables

`jht.legendre_tables(nside, lmax, spin)` precomputes the λ values the folded recursion
produces and returns a `jht.LegendreTables`; pass it as `tables=` to `synthesis`,
`adjoint_synthesis`, `analysis` / `bare_analysis` or the `*_vjp` wrappers, and the
transform reads λ from it instead of running the ℓ-recursion. The contraction is the
same block GEMM in the same order, so results equal the recursion path (bitwise on one
backend). The table's ℓ-block K is fixed when it is built and overrides
`set_ell_block` for transforms that use it.

Size (`jht.legendre_tables_nbytes`): `8 · n_tab · nb · K · ⌈(lmax+1)/2⌉ · 2 nside` bytes,
`n_tab` = 1 (spin 0) or 2 (spin 2), `nb · K ≥ lmax + 2` folded steps. About 2.4 GB per
table at nside 512 / lmax 768, so 7.3 GB for spin 0 + spin 2; it grows as nside · lmax²,
so it is a moderate-nside option (~150 GB per table at nside 2048 / lmax 3072).

When it pays: many transforms at one `(nside, lmax, spin)` -- iterated `analysis`,
`vmap` over many maps, Monte Carlo loops, gradients. A transform then streams the table
once (shared across a `vmap` batch) instead of running ~lmax recursion steps, each a
small memory-bound kernel. Reverse mode needs no λ tape for the transform either.

**Pass the tables as an argument.** Inside `jit` or a `lax.scan` / `lax.map` body, a
closed-over array is compiled into the program as a constant (one copy per use, and on
GPU loaded outside JAX's memory pool). The transforms raise if they find concrete tables
while a jaxpr is being staged; build them eagerly and pass them through the jitted
function's arguments (an unbatched `in_axes=None` under `vmap`), or build them inside the
traced function.

## Known costs

- **Compile time** grows with the number of cap-FFT length groups (~nside distinct
  lengths in one jit). It is one-time per program and modest on CPU, but multi-minute
  at nside ≥ 1024 on GPU; see "Compile time" below.
- **`analysis` recomputes the recursion** in each of its `1 + 2·niter` passes (the
  memory-safe on-the-fly choice) unless it is given `tables=`.

Ring weights and the accuracy matrix are in `docs/accuracy.md`; partial-sky analysis in
`docs/masked.md`.

## Off-grid transforms (CPU)

The off-grid transforms (`docs/offgrid.md`) cost a point-independent half (`sky_to_grid`
/ `grid_to_sky`: the Legendre step and the grid's θ and φ passes) plus a stencil step per
point.

**Against ducc0**, native kernels, ε = 1e-10, uniform points, ms (`pixi run python
scripts/bench_offgrid_vs_ducc.py`; M4 Max, 16 threads, jax 0.12.1, ducc0 at the same thread
count):

| lmax | points | spin | synthesis jht / ducc0 | adjoint jht / ducc0 |
|---|---:|---|---:|---:|
| 256 | 1e5 | 0 | 1.5 / 1.7 | 1.8 / 2.0 |
| 256 | 1e5 | 2 | 1.7 / 2.7 | 2.3 / 3.0 |
| 256 | 1e6 | 2 | 7.6 / 7.3 | 11.3 / 9.0 |
| 1000 | 1e5 | 0 | 10.5 / 6.5 | 12.3 / 6.6 |
| 1000 | 1e6 | 2 | 28.8 / 20.7 | 36.2 / 22.0 |
| 2000 | 1e6 | 0 | 59.6 / 39.8 | 69.4 / 38.6 |
| 2000 | 1e6 | 2 | 150.5 / 77.6 | 149.8 / 76.1 |

One thread (1e5 points): 1.65–1.75x ducc0's time for the synthesis and 1.9–2.1x for the
adjoint at lmax 1000–2000. The fields agree with ducc0's to 3e-12–2e-11 relative. Per
stage at lmax 2000, spin 2, 16 threads (`scripts/profile_offgrid_stages.py`): Legendre step
73 ms, θ and φ passes 39 ms (transposed 47), read of 1e6 points 9 ms, spread 26 ms. The Legendre
contraction is the largest remaining difference: on this machine the native kernel takes
1.3x (spin 0) and 1.5–2.0x (spin 1–2) ducc0's Legendre time at lmax 2000 on 16 threads (see
"Native CPU kernels (on-grid)"; on x86-64 the on-grid transforms ran at 0.87–1.09x ducc0's
time on one thread).

On macOS, a compiled program holding the Legendre output and the grid as temporaries
(`synthesis_general`, or `sky_to_grid` followed by a read) takes ~87,000 minor page faults
per call at lmax 2000, spin 2, about 35 ms; `sky_to_grid` alone, returning the grid, takes
~200.

**Stencil step.** ns per point, positions and values in, kernel weights computed in the
call, JAX implementation (`pixi run python scripts/bench_offgrid_spread.py`; M4 Max, 12
performance cores, jax 0.9.2, lmax 256, ε = 1e-10 so W = 14, spin 2 unless noted):

| point set | per-cell scatter-add (reference) | per-point window (`adjoint_synthesis_general`) | grouped (`points_to_grid`, prepared) | grouped, stored weights |
|---|---:|---:|---:|---:|
| dense patch, 2^18 points (~100 per cell) | 300 | 189 | 45 | — |
| dense patch, 2^20 points | — | — | 42 | 34 |
| uniform sphere, 2^18 points (1.3 per cell) | 329 | 210 | 177 | 168 |
| uniform sphere, 2^18, spin 0 (real spread) | 325 | 164 | — | — |

- The forward gather is 32–38 ns per point (`synthesis_general`, `grid_to_points`), 22
  with stored weights.
- `prepare_points` costs 55–125 ns per point once (more with `store_weights=True`, which
  compiles the weight kernel on first use). The default `group_size=16` was the fastest
  of 8 / 16 / 32 on dense sets; on sparse sets the group size makes no difference.
- Peak process RSS for the grouped spread of 2^20 dense points: 1.4 GB. The per-point
  forms hold `(Npts, W, W)` arrays, ~3 kB per point.

**Spread by platform.** The window and grouped spreads are the CPU path. Off CPU the
transforms use the per-cell scatter-add (`jax.lax.platform_dependent`, chosen when the
program is lowered; the forms agree to ~1e-15). Measured on an RTX 3050 (6 GB, consumer
fp64), same settings, ns per point:

| point set | per-cell scatter-add | per-point window | grouped (group size 32) | forward gather |
|---|---:|---:|---:|---:|
| dense patch, 2^18 | 58 | 73 | 101 | 55 |
| uniform sphere, 2^18 | 66 | 85 | 64 | 55 |

There the Legendre half (68 ms forward, 79 ms transposed) dominates either way.
Datacenter GPUs were not measured.

### Native CPU kernels

With the native kernels (`jht.set_backend`, `docs/offgrid.md`), ns per point, 2^22
points, 16 threads (same machine, lmax 256, ε = 1e-10; `pixi run python
scripts/bench_native.py`):

| | JAX implementation | native | ducc0 whole transform (16 threads) |
|---|---:|---:|---:|
| read, real grid | 35 | 4.5 | 4.8 (synthesis) |
| read, complex grid | 42 | 6.0 | |
| spread, real | 180 | 7.2 | 5.0 (adjoint) |
| spread, complex | 300 | 11 | |

Uniform points; time-ordered scan points are as fast. One thread: read 49, spread 64.
On a mapmaking block (1.65M sky points, 13.2M beam-node points in 1e6-point pieces,
spin 0 through beam tables and spin 2): forward 0.66 → 0.26 s, transposed 4.2 → 0.96 s,
the prepared spin-0 read 0.21 → 0.009 s; process peak 8.1 → 2.4 GB. What remains there is
mostly the harmonic stage, repeated per piece.

## GPU performance

Full method and numbers in `docs/gpu.md`. With the native CUDA kernels on a GH200, float64,
one map: `synthesis` at nside 512 takes 0.84 ms (spin 0) / 1.2 ms (spin 2), 21–31× jht's JAX
implementation on the same GPU and 5–11× jht's native CPU kernels on 32 cores; at nside 2048,
23 / 42 ms. Without them (the JAX implementation), A100 / V100: synthesis 14–60× an 8-core
CPU; GPU == CPU to 1e-14–1e-13 through nside=2048. The JAX implementation assembles with
gathers, never fp64/complex scatters, which are ~10⁴× slower on GPU.

## Compile time (nside ≥ 1024) — and the persistent cache

The first compile at nside ≥ 1024 is **multi-minute**, and that cost is structural.
The on-grid `synth`
loops over the distinct HEALPix ring lengths (caps 4, 8, …, 4·nside; the equatorial
belt is one batched group), so it compiles **one ifft kernel per distinct length =
`n_groups` = nside** of them. Measured first-compile (GPU A100 MIG, fp64,
`scripts/profile_compile_time.py`), split into the recursion vs the FFT-unroll
assembly:

| nside | n_groups | synth compile | of which FFT-unroll | recursion | synth run |
|------:|---------:|--------------:|--------------------:|----------:|----------:|
| 256   | 256      | 46 s          | 26 s (57%)          | 0.4 s     | 29 ms     |
| 512   | 512      | 70 s          | 63 s (89%)          | 0.7 s     | 173 ms    |
| 1024  | 1024     | 168 s         | 154 s (92%)         | 1.1 s     | 442 ms    |
| 2048  | 2048     | **458 s**     | **425 s (93%)**     | 1.6 s     | 881 ms    |

The FFT-unroll assembly is ~93% of the compile at nside=2048 and scales
super-linearly (the kernel *count* ∝ nside and each kernel's length grows too); the
recursion compiles in ~1.6 s. (At *runtime* the inversion holds — the recursion
dominates, the many tiny FFTs are cheap to run.) A length-N ring needs an exact
length-N FFT, so distinct ring lengths cannot share a kernel and padding to a common
length is numerically invalid (it changes which harmonics alias, `m -> m mod N`).

On CPU the native kernels avoid this cost altogether (see "Native CPU kernels (on-grid)"
above). For the JAX implementation (GPU, or `set_backend("jax")`) there are two levers:

**1. Pay the compile once — persistent cache.** Opt in to JAX's on-disk compilation
cache, which jht exposes as a one-liner (it flips global JAX config, so, like x64, the
entry point opts in and the library never does):

```python
import jht
jht.enable_compilation_cache("~/.cache/jht-xla")   # before the first transform compiles
```

The first nside≥1024 compile is then written to disk and reused by every later process
(keyed by jaxlib version + accelerator + the program); numerics are untouched.

**2. Structurally collapse the kernel count — looped/chirp-z mode.** Opt in with
`jht.set_azimuth_fft_mode("looped")` (or `jht.enable_looped_fft()`). It reroutes the
polar-cap FFTs — every distinct cap length, ~nside of them — through **one common-length
Bluestein (chirp-z) transform inside a single `lax.scan`**, keeping the equatorial belt
on its native FFT. A chirp-z evaluates the exact pruned/aliased length-N DFT via a
fixed length-L convolution, so all cap lengths share one FFT kernel: the compiled
FFT-kernel count drops from **~nside to O(1)**. This is the lever for SHT-heavy /
high-nside *differentiable* graphs (e.g. a masked Wiener + bandpower forecast), where the
unrolled path's executable size — not memory — is the wall (it can exceed XLA's 2 GB
executable cap before it OOMs).

The tradeoff is a bounded per-run FLOP tax on the cap rings (each computed at the common
length `L ≈ 5.5·nside ≥ N`); the belt — the runtime bulk — is untouched. Measured (CPU,
fp64, `scripts/profile_compile_time.py`):

| nside | compile: unrolled → looped | steady runtime tax |
|------:|---------------------------:|-------------------:|
| 128   | 1123 ms → 153 ms (7.3×)    | 1.15×              |
| 256   | 2160 ms → 341 ms (6.3×)    | 1.11×              |

i.e. ~6–7× faster to compile with only an ~11–15% steady-runtime tax (well under the
≤2× a-priori budget), and the compile win widens with nside (unrolled compile ∝ nside,
looped ≈ flat). The default stays `"unrolled"` — faster for a single transform, and its
one-time compile is cached by lever 1. Numerically the two modes agree to FFT roundoff
(gated at `atol=1e-12` vs the unrolled path, plus healpy/ducc0 parity;
`tests/test_azimuth_fft.py`).

The scan transforms `G` ring pairs per step as one batched FFT (`jht.set_cap_chunk(g)`,
default `"auto"` = 32, capped at the `nside − 1` cap groups), so a transform takes
`⌈(nside−1)/G⌉` steps instead of `nside − 1`. On GPU each step is a few small kernels, so
the step count, not the FFT work, sets the cost of the cap path. Each step holds
`O(G · B · L)` complex values per transform (`B` ≤ 4 channels per ring pair), times any
`vmap` batch: about 0.5 GB per buffer for 80 batched spin-2 maps at nside 512 and G = 32.
Results match `G = 1` to FFT roundoff.
