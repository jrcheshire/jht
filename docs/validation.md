# Validation

What is tested, against what, at which tolerance, and what has been measured. Every
transform is gated against healpy and ducc0, or against exact values, at a tolerance fixed
before the measurement; tolerances are not loosened to make a test pass. Residual
differences with a known cause are recorded in [DISCREPANCIES.md](../DISCREPANCIES.md).
All figures are float64.

Tables give the gate's a-priori tolerance and the measured value. A measured value marked
with a release was taken on that release; the code it measures has changed since only at the
rounding level, and the gate still holds on every run of the suite.

## Full-sky analysis

HEALPix has no sampling theorem, so `analysis` is an approximate inverse. The gated quantity
is the broadband band-limited round trip: random aₗₘ of a real spin-s field, synthesized to
a map and recovered with `analysis`, max absolute error against the input
(`tests/test_accuracy.py`).

- **Gate:** weighted, `niter=3`, error ≤ 1e-4, at nside 32, 64, 128, 256 with
  `lmax = nside`, plus nside 64 / lmax 96 (the band limit), spins 0 to 3.
- **Measured:** ~1e-13, as `healpy.map2alm(use_weights=True, iter=3)`.

Measured round trip, `lmax = nside` (`scripts/accuracy_sweep.py`; spins 0 and 2 on jaxht
0.1, spins 1 and 3 on jaxht 0.8):

| nside | spin | unweighted, bare | unweighted, niter=3 | weighted, bare | weighted, niter=3 | healpy, niter=3 |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0 | 1.7e-2 | 5.0e-7 | 1.2e-3 | 1.1e-12 | 1.6e-12 |
| 32 | 1 | 7.3e-3 | 2.0e-7 | 7.3e-4 | 5.2e-13 | |
| 32 | 2 | 8.4e-3 | 2.3e-7 | 1.0e-3 | 5.0e-13 | |
| 32 | 3 | 1.1e-2 | 2.9e-7 | 7.8e-4 | 5.2e-13 | |
| 64 | 0 | 8.4e-3 | 2.0e-7 | 3.3e-4 | 2.1e-13 | 3.1e-13 |
| 64 | 1 | 7.4e-3 | 1.8e-7 | 3.5e-4 | 1.9e-13 | |
| 64 | 2 | 5.3e-3 | 1.3e-7 | 5.6e-4 | 2.9e-13 | |
| 64 | 3 | 8.4e-3 | 2.1e-7 | 8.2e-4 | 4.3e-13 | |
| 128 | 0 | 4.7e-3 | 1.1e-7 | 3.6e-4 | 1.3e-13 | 2.0e-13 |
| 128 | 1 | 4.6e-3 | 1.1e-7 | 4.6e-4 | 2.2e-13 | |
| 128 | 2 | 5.1e-3 | 1.2e-7 | 4.2e-4 | 2.7e-13 | |
| 128 | 3 | 3.8e-3 | 8.9e-8 | 4.4e-4 | 8.0e-14 | |
| 256 | 0 | 4.2e-3 | 9.8e-8 | 2.3e-4 | 1.0e-13 | 1.7e-13 |
| 256 | 1 | 1.9e-3 | 3.9e-8 | 2.3e-4 | 1.1e-13 | |
| 256 | 2 | 1.8e-3 | 4.1e-8 | 2.5e-4 | 8.9e-14 | |
| 256 | 3 | 3.2e-3 | 7.3e-8 | 2.3e-4 | 6.5e-14 | |

Spins 1 to 3 sit at the same floors as spin 0. Single modes do too: a spin-2 mode at ℓ₀ = 8,
analyzed bare and unweighted, has the spin-0 error at every m (no excess at m < ℓ₀), and
iteration drives it to machine precision (`tests/test_floor.py`).

**Toward the band limit** convergence slows; more iterations recover machine precision
(weighted; jaxht 0.1):

| nside | lmax | niter=3, spin 0 / 2 | niter=8, spin 0 / 2 |
|---:|---:|---:|---:|
| 32 | 32 | 1.1e-12 / 5.0e-13 | 4.4e-16 / 5.2e-16 |
| 32 | 40 | 2.6e-8 / 2.2e-8 | 5.1e-16 / 6.3e-16 |
| 32 | 48 | 8.4e-7 / 7.8e-7 | 2.6e-14 / 3.0e-14 |
| 64 | 64 | 2.1e-13 / 2.9e-13 | 6.3e-16 / 8.3e-16 |
| 64 | 80 | 2.4e-8 / 7.5e-9 | 7.8e-16 / 9.2e-16 |
| 64 | 96 | 4.0e-7 / 5.0e-7 | 1.3e-14 / 1.8e-14 |

**At large nside** the weighted `niter=3` round trip reaches ~3e-14 at nside 1024 and 2048
(`lmax = nside`, spins 0 and 2), against 1–3e-12 for healpy's iterated `map2alm`
(`scripts/accuracy_sweep.py --ladder 1024:1024,2048:2048`, jaxht 0.1.3).

**Ring weights** (`tests/test_weights.py`) are gated on their defining property, the m = 0
quadrature exact to degree `2·nside` (≤ 1e-9 to nside 512; slow tier to nside 4096, where
the solve's condition number is ~5e3 and the quadrature holds to ~1e-16), and on
`Σ W_pix = 4π`. They are not compared with HEALPix's weight files, which come from another
solver.

## On-grid transforms

| gate | reference | tolerance | measured |
|---|---|---|---|
| recursion λ_ℓm, spin 0, m from 0 to 100, ℓ ≤ 512 (`tests/test_recursion.py`) | scipy | 1e-12 | 1e-12 |
| seed constants, spins 0 to ±3, m ≤ 25000 (`tests/test_seeds.py`) | 60-digit decimal arithmetic on exact factorials | 1e-14 absolute | ≤ 4e-16 |
| seeds at the true colatitude of HEALPix rings, nside 1024–8192, m ≤ 12000: JAX, native CPU, CUDA | 60-digit values | 2e-15·(1 + \|ln seed\|) relative | CPU ≤ 0.23 of the tolerance |
| `synthesis` of seed-only coefficients, spins 0 and 2, first and last ring, nside 128 | exact values | 1e-13 | within |
| `synthesis`, spins 0 to 3 (`tests/test_healpix.py`) | healpy and ducc0 | 1e-10 | ≤ 2e-13 |
| `adjoint_synthesis`, spins 0 to 3 | `⟨S a, v⟩ = ⟨a, Sᵀ v⟩_G`; `(Npix/4π)·healpy.map2alm(iter=0)` / `map2alm_spin` | 1e-10 | ≤ 1e-15 / 1–4e-14 |
| looped ring FFTs (`tests/test_azimuth_fft.py`) | unrolled mode; healpy and ducc0 | 1e-12; 1e-10 | FFT rounding |
| `synthesis` at high ℓ, nside 1024 / lmax 1500 and nside 2048 / lmax 2000, spins 0 and 2; nside 1024 / lmax 1500, spins 1 and 3 (`tests/test_highL.py`, slow and heavy) | ducc0 and healpy | 1e-10 | see below; spins 1 / 3 at nside 1024: 1.3e-11 / 1.7e-11 |

Measured beyond the suite, native CPU kernels, lmax = 1.5·nside − 1, whole map against
ducc0: 3.2e-11 / 4.5e-11 at nside 2048 and 9.9e-11 / 1.9e-10 at nside 4096 (spin 0 / 2);
5.1e-11 / 4.7e-11 at nside 2048 and 3.0e-10 / 1.5e-10 at nside 4096 (spin 1 / 3).
The spin ≠ 0 excess at nside 4096 sits on the first polar rings, where ducc0's spin ≠ 0 seeds
are the less accurate of the two; per-ring table and mechanism in
[DISCREPANCIES.md](../DISCREPANCIES.md).

### High ℓ

**Recursion rounding** against a 50-digit evaluation of the same recursion, worst error
relative to `√((2ℓ+1)/4π)` (`scripts/exploratory/highL_recursion_growth.py`, jaxht 0.1.3;
not part of the suite):

| ℓ | spin 0 | spin 2 |
|---:|---:|---:|
| 500 | 4.9e-15 | 6.1e-15 |
| 2000 | 8.5e-15 | 1.1e-14 |
| 8000 | 4.0e-14 | 2.3e-14 |
| 16000 | 2.7e-14 | 2.8e-14 |
| 32000 | 4.5e-14 | 4.2e-14 |

The error follows `ε√ℓ`. Close to the poles it grows faster, ~ℓ³, which grids avoid by
keeping `ℓ·θ` of order one or more at the polar rings
([DISCREPANCIES.md](../DISCREPANCIES.md)).

**Synthesis at high nside**, broadband band-limited, against ducc0 / healpy, relative error
(`scripts/highL_ceiling.py`, JAX implementation, jaxht 0.1.3):

| nside | lmax | spin 0 |
|---:|---:|---:|
| 1024 | 1500 | 1.9e-11 / 3.1e-12 |
| 2048 | 2000 | 2.5e-11 |
| 2048 | 3000 | 6.5e-11 |
| 4096 | 4000 | 5.6e-11 |
| 4096 | 6000 | 9.1e-11 |

Spin 2 at nside 4096 / lmax 4000: 8.9e-12 against ducc0.

## Gradients

`tests/test_grad.py` (algebraic identities 1e-12, finite differences 1e-6):

- `jacfwd` equals `jacrev` on the real-DOF transforms; `⟨S a, v⟩ = ⟨a, Sᵀ v⟩`.
- The native VJP equals `G ⊙ conj(adjoint_synthesis(v))`, and agrees with finite
  differences.
- The transforms are clean under `jit` and `vmap`.
- `tests/test_reverse_memory.py`: the `*_vjp` wrappers give native AD's values and
  cotangents (1e-12), block forward mode, and keep no recursion table in reverse mode.
- `tests/test_legendre_tables.py`: transforms with stored tables equal the recursion path
  (1e-12), including gradients, under `vmap` and in a `lax.scan` body.

## Off-grid transforms

`tests/test_offgrid.py`, `test_offgrid_grid.py`, `test_offgrid_prepared.py`,
`test_nufft_spread.py`, `test_nufft_stencil.py`, `test_diff_offgrid.py`; spins 0–3.

| gate | reference | tolerance | measured |
|---|---|---|---|
| forward | exact sum `Σ a_ℓm sY_ℓm` | 1e-9 | ~1e-11 |
| forward and adjoint | ducc0 `synthesis_general` / `adjoint_synthesis_general` (physical modes) | ε tier | ~1.5e-11 |
| grid stages `sky_to_grid`, `grid_to_sky`, lmax 3–256 | double-Fourier-sphere torus with a 2-D FFT (`tests/_offgrid_reference.py`) | 1e-13 | ≤ 2.2e-15 |
| θ and φ passes, window | their transposes | 1e-14 | |
| θ beyond `[0, π]` within the margin | the reflected point | 1e-9 | |
| adjoint identity | `⟨S a, v⟩ = ⟨a, Sᵀ v⟩_G` | | ~1e-16 |
| aₗₘ VJP | `G ⊙ conj(adjoint)` | | ~1e-14 |
| pointing gradient | analytic derivative of the field | | ~1e-12 |
| pointing derivatives next to the kernel's support edge, JAX and native | exact kernel derivative (`tests/_es_reference.py`) | 1e-12 | |
| compiled stencil on grid nodes (`tests/test_nufft_stencil.py`) | uncompiled stencil (cell indices exactly); exact sum; adjoint identity | ε tier | |
| window and grouped spreads | per-cell scatter-add | | ~1e-15 |
| two-stage compositions | `synthesis_general` / `adjoint_synthesis_general` | | ~1e-15 |
| two-stage transposes | `Re⟨P g, v⟩ = Re⟨g, Pᵀ v⟩`, `Re⟨S a, g⟩ = ⟨a, Sᵀ g⟩_G` | | ~3e-14 |
| prepared-point pointing gradient | through `synthesis_general` / its adjoint | | ~5e-16 |

## Masked analysis

`tests/test_masked.py` (M-), `tests/test_wiener.py` (W-, P-).

| gate | quantity | tolerance | measured |
|---|---|---|---|
| M-isometry | `T⁻¹T = I`, `‖Tx‖² = ‖a‖_G²` | 1e-12 | ~2e-16 |
| M-operator | `A_x` equals dense `Sᵀ diag(MW) S`; symmetric; PSD | 1e-10 | ~4e-15 |
| M-pseudo | unweighted `pseudo_alm` equals healpy (spins 0 and 2, binary and apodized; spin 1, apodized) | 1e-10 | ~3e-15 |
| M-fsky→1 | `pseudo_alm(·, 1)` equals full-sky `analysis`; `deconvolve(·, 1)` equals the input | 1e-12 / 1e-6 | ~1e-13 |
| M-deconv | `deconvolve` equals the input; the dense solve; mild cut | 1e-6; 1e-8 | ~1e-13 |
| W-prior | the prior diagonal equals an independent `diag(1/C_ℓ)` | 1e-12 | exact |
| W-operator | `A_x + D` equals the dense operator; symmetric; positive definite | 1e-10 | ~5e-16 |
| W-adjoint | `T Sᵀ` is the Euclidean transpose of `S T⁻¹` | 1e-10 | ~1e-15 |
| W-mean | `wiener` equals the dense `(A_x + D)⁻¹ b_x` (spins 0, 1 and 2) | 1e-8 | ~1e-12 |
| W-limits | `wiener(C_ℓ → ∞)` equals `deconvolve(reg=0)`; `wiener(C_ℓ = 1/reg)` equals `deconvolve(reg)` | 1e-7 / 1e-8 | ~1e-13 / exact |
| W-CR | sample mean and covariance of `constrained_realization` equal the posterior (Monte Carlo) | 4σ of the sampling distribution | within |
| W-grad | `jax.grad(wiener)` in `C_ℓ` and the data: finite, matches finite differences, jit-clean | 1e-2 | within |
| P-diag | preconditioner diagonal equals an independent `1/(1 + C_ℓ n̄)` | 1e-12 | exact |
| P-block | low-ℓ block equals the inverse of the dense block | 1e-10 | within |
| P-mean | preconditioned `wiener` equals the dense solve (`ell_split` None / 4 / lmax; zero-C_ℓ modes exactly 0) | 1e-8 | within |
| P-pcg | jht's CG without preconditioner equals the dense and the stock-`cg` solutions | 1e-8 | within |
| P-exact | a block covering every DOF converges in ≤ 2 iterations | | ≤ 2 |
| P-info | `rel_residual` equals the true relative residual, converged and at an iteration cap | 1e-12 abs / 1e-8 rel | within |
| P-CR | preconditioned `constrained_realization` equals the unpreconditioned one (same key) | 1e-8 | within |
| P-grad | gradients with `precond` equal those without | 1e-6 relative | within |
| P-vmap | `vmap` over maps equals per-sample calls | 1e-8 | within |
| P-speedup | irregular cut, nside 32 / lmax 48: diagonal < none; diagonal + ℓ ≤ 16 block ≤ ½ none | | 454 / 241 / 123 iterations |

The W-CR budget is `E‖Ĉ − Σ‖_F² = ((tr Σ)² + ‖Σ‖_F²)/N`, the known sampling distribution of
a sample covariance. The weighted, iterated pseudo-aₗₘ uses jht's own weights and is
compared with healpy, not gated against it.

## Native and CUDA kernels

The native kernels are gated against the JAX implementation; the healpy / ducc0 gates of the
fast subset also run on both backends (`pixi run test-fast` with the kernels built, and
`test-fast-jax`).

| gate | reference | tolerance | measured |
|---|---|---|---|
| CPU recursion values, θ ≥ 0.03 from the poles to ℓ 1000, θ ≥ 0.05 to ℓ 4000 (`tests/test_native_legendre.py`) | JAX recursion | 1e-12 | |
| CPU contraction, synthesis and adjoint, on HEALPix and Clenshaw–Curtis grids | JAX contraction | 1e-12 | |
| CPU recursion toward the poles, θ 1e-6–0.5, ℓ ≤ 4000 | 50-digit values, relative to the JAX recursion's error | 2× | ≤ 1.2× |
| fused vs buffered contraction, and batch vs loop | each other | 1e-13 | |
| CPU ring stage, lmax up to above 4·nside, nside 1–32 (`tests/test_native_ring.py`) | JAX ring stage | 1e-12 | ≤ 1.5e-14 (to nside 512) |
| CPU ring-stage transposes | transpose identities in `Re Σ x·y` | 1e-14 | ≤ 1.2e-16 |
| CPU stencil read and spread, ε 1e-4–1e-12 (`tests/test_native.py`) | JAX stencil | 1e-13 | ~4e-15 |
| CPU pointing derivatives | JAX stencil | 1e-12 | ~1e-13 |
| CPU batched (`vmap`) | loop of single calls | bitwise | |
| CPU grid stage, spins 0–3, lmax 3–200 (`tests/test_native_sphere_grid.py`) | JAX θ / φ passes | 1e-14 | ≤ 6e-16 |
| CPU grid-stage transposes | `Re⟨S x, y⟩ = Re⟨x, A y⟩`; `jax.vjp` vs `jax.linear_transpose` | 1e-15; 1e-14 | |
| CPU spread, many chunks, dense clumps | JAX spread; one thread vs the pool | 1e-13; bitwise | |
| CUDA contraction, spins 0–3, synthesis / adjoint (`tests/test_cuda_legendre.py`) | JAX contraction on the same GPU | 1e-12 | ≤ 4.0e-13 / ≤ 1.8e-13 |
| CUDA contraction | CPU kernels (`scripts/cuda_gate_errors.py`) | 1e-12 | ≤ 2.2e-13 |
| CUDA contraction transpose | `⟨S c, V⟩ = ⟨c, Sᵀ V⟩` | 1e-14 | ≤ 9.7e-17 |
| CUDA recursion toward the poles | as the CPU row | 2× | within |
| CUDA ring stage, nside 1–256, lmax up to 3·nside (`tests/test_cuda_ring.py`) | JAX ring stage; CPU kernels | 1e-12 | ≤ 8.5e-15; ≤ 7.7e-16 |
| CUDA ring-stage transposes | transpose identities | 1e-14 | ≤ 1.1e-16 |
| CUDA stencil read and spread, ε 1e-4–1e-12, real and complex, periodic and windowed grids, shared-memory and direct paths (`tests/test_cuda_offgrid.py`, also with each path forced) | JAX stencil on the same GPU; CPU kernels (`scripts/cuda_gate_errors.py`) | 1e-13 | read ≤ 4.3e-15, spread ≤ 3.6e-15; ≤ 4.0e-16, ≤ 1.6e-15 |
| CUDA stencil derivative weights (orders 1, 2); pointing gradients; near the support edge | JAX stencil; exact derivative | 1e-12 | ≤ 4.6e-15 |
| CUDA stencil transpose | `⟨v, R g⟩ = ⟨S v, g⟩` | 1e-14 | ≤ 2.2e-17 |
| CUDA read: repeat, eager vs compiled, `vmap` vs loop; spread: the same, dense clumps | each other | bitwise; spread 1e-13 | |
| CUDA stencil with a prepared tile order, and with a wrong one (every point under one tile) | the call that sorts its points | read bitwise; spread 1e-13 | |
| Prepared tile order (`tests/test_offgrid_prepared.py`) | a stable sort of the points by tile, on the host | exact | |
| CUDA transforms | the on-grid and off-grid healpy / ducc0 gates on a GPU, against `set_backend("jax")` | as above | as above |

The CUDA gates run on a GPU host (RTX 3050 with CUDA 12 and 13, GH200); no CI runner has a
GPU.

## GPU

`tests/test_gpu.py` checks GPU against CPU in float64 at 1e-12 for `synthesis`, `analysis`,
the off-grid transforms and prepared point sets (eager and compiled), and skips without a
GPU.
Measured GPU–CPU agreement is 1e-14 to 1e-13 through nside 2048. `scripts/gpu_check.py` runs
the same parity check and timings standalone.
