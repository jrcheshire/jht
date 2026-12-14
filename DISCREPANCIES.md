# DISCREPANCIES

Residual numeric mismatches and known limitations, with their cause. Each entry says
whether it is a *defect* (to fix) or an *expected property* (to document).

## Weighted analysis floor rises toward the band ceiling (expected, not a defect)

The headline weighted + `niter=3` round-trip ~1e-13 is measured at `lmax ≈ nside`.
The ring weights (`Lw = 2·nside`) make the m=0 quadrature exact for the analysis
products `λ_ℓ0 λ_ℓ'0` only up to `lmax = nside`; between there and the
`lmax ≤ 1.5·nside` ceiling the `niter=3` floor rises to ~5e-7 (measured; the
committed 1e-4 contract still holds with ~2 orders of headroom).

- **Status:** expected property of the quadrature degree, **not** a transform
  defect — `niter=8` recovers ~1e-14 at the ceiling (convergence-rate effect,
  not a floor). Measured table + gate row (`nside=64, lmax=96`) in
  `docs/accuracy.md` / `tests/test_accuracy.py`.
- **Mitigation:** raise `niter` for `lmax > nside`; the transforms warn (once per
  geometry) above the `1.5·nside` ceiling, where accuracy is unvalidated.

## Spin-2 cut-sky recovery — E/B ambiguous modes (expected, not a defect)

`jht.masked.deconvolve` recovers the true a_lm from a cut sky only where the cut
leaves the modes constrained. For **spin-2** there is an additional fundamental
floor: on a cut sky, E and B are not cleanly separable — a subspace of modes
(the *ambiguous modes*, Bunn et al. 2003) is supported almost entirely under the
mask and is therefore unconstrained by the data. These near-null directions of
`Sᵀ(MW)S` are not recoverable; CG from `x0=0` returns the minimum-norm solution
within that subspace, and `reg>0` (Tikhonov) bounds it.

- **Status:** expected physics (information loss from the cut), **not** a
  transform defect. The *operator* is correct — gated to ~1e-13 against the
  explicit dense `Sᵀ diag(MW) S` (`tests/test_masked.py::test_operator_matches_dense`)
  and symmetric/PSD — and the pseudo-a_lm reproduces healpy/ducc to machine
  precision. Only the *recoverability* of cut-localized E/B modes is limited.
- **Manifestation:** in `scripts/masked_sweep.py`, deconvolution error grows as
  fsky shrinks and blows up under heavy apodization (which down-weights data).
  spin-2 reaches the same recovery floor as spin-0 for mild cuts (there is no m<ℓ
  defect; see `docs/accuracy.md`); the spin-2-specific limitation is only the
  ambiguous-mode subspace at aggressive cuts.
- **Mitigation / scope:** use `reg>0` to stabilise, restrict the recovered band, or
  bound the ambiguous subspace with a signal prior via `jht.masked.wiener` (the
  Cℓ-informed generalization of `reg`), with `constrained_realization` for posterior
  draws. The prior gives the unconstrained subspace a finite answer instead of the
  min-norm CG one. See `docs/masked.md`.

## Differentiability: `jax.linear_transpose` / forward-mode of the raw kernels (limitation, not a defect)

The supported autodiff path is JAX's **native reverse/forward AD** through the
public transforms — `jax.grad` / `vjp` / `jacrev` (complex aₗₘ), and `jacfwd ≡
jacrev` / FD on the real-DOF layer (`jht.diff`), gated in `tests/test_grad.py`.

Two lower-level entry points are **not** supported, by deliberate choice:

- `jax.linear_transpose(synthesis, …)` — the forward `lax.scan` in the recursion
  engine is not directly transposable as a standalone linear function ("Error
  interpreting argument to scan as a JAX value"). `jax.vjp`/`grad` are unaffected:
  they linearize first (baking the static recursion plan as constants) and
  transpose the linearized jaxpr, which is clean. (Forward scatters carry
  `unique_indices=True`, so scatters are not the obstacle; the scan is.)
- `jax.jacfwd` / `jax.jvp` on the **complex** `synthesis` — `jacfwd` requires
  real-valued inputs (a JAX constraint, not jht-specific). Forward-mode lives on
  the **real-DOF layer** (`synthesis_real`/`analysis_real`), where `jacfwd ≡
  jacrev` to ~1e-16.

- **Status:** expected JAX-mechanics limitations with first-class supported
  alternatives, **not** transform defects. A `custom_vjp` would *block* forward
  mode entirely, and routing reverse mode through a hand kernel while keeping forward
  mode would need JAX-internal primitives. Native AD is the version-stable path. See
  `docs/design.md` §Differentiability.

## Off-grid (`synthesis_general`): spin>0 m=0 phantom vs ducc (expected, not a defect)

For spin > 0 the off-grid synthesis keeps both real components at every m (Re→first
plane, Im→second), so the field depends on the **unphysical `Im(a_{l,0})`** at m=0 —
the same phantom documented on-grid in `docs/design.md`. jht's *strict adjoint*
`adjoint_synthesis_general` therefore carries a nonzero m=0 imaginary part, while
ducc0's `adjoint_synthesis_general` zeros it.

- **Status:** expected; jht's adjoint is the exact transpose (the inner-product
  identity `<S a, v> == <a, Sᵀ v>_G` holds to ~1e-16, `tests/test_offgrid.py::
  test_adjoint_identity`), ducc applies a different m=0 convention. **Harmless** —
  physical skies have real `a_{l,0}`, so the phantom is never excited. The ducc
  cross-check (`test_adjoint_vs_ducc`) compares the physical m≥1 modes (matched to
  ~1e-13); the m≥1 / real-m=0 content agrees with ducc bit-for-bit.

## Off-grid: the −spin channel carries `(−1)^s` (convention pin, matches ducc)

The spin-weighted E/B → ±spin mapping is `+s a = −(aE + i aB)`, `−s a =
−(−1)^s (aE − i aB)`. The `(−1)^s` on the −spin channel is **invisible for even
spin** (the on-grid 0/2 path never exposed it) but flips the result for **odd spin
(1, 3)**. Pinned by matching ducc0's `synthesis_general` for spin 1/3 (a sign probe;
`tests/test_offgrid.py::test_forward_vs_ducc` covers all of spin 0–3). Documented so
the even-only on-grid convention is not assumed to carry over to odd spin.

## Off-grid: pointing gradient on exact grid nodes depends on compiled rounding (expected, not a defect)

At a point exactly on a node of the NUFFT's oversampled grid, one stencil tap sits at
the edge of the ES kernel's support, `|t| = W/2`, where the kernel is `~e^-beta` and its
derivative is singular (`~1/sqrt(distance to the edge)`). The value is unaffected (the
tap is zero or `~e^-beta`, below every kernel tier), but the gradient with respect to
`loc` at such a point depends on how the grid coordinate `xi` is rounded: a compiled
program may fuse the multiply into neighbouring operations, putting `xi` a few ulps
inside the support. Measured: compiled and eager `adjoint_synthesis_general` pointing
gradients differ by ~4e-8 relative on node points (~1e-16 elsewhere); the prepared-point
path behaves identically.

- **Status:** expected property of the kernel at its support boundary; not specific to
  any one path. Off-node points are unaffected. Gates compare gradients eager with eager
  and compiled with compiled (`tests/test_offgrid_prepared.py`); finiteness on grid-aligned
  points is gated in `tests/test_diff_offgrid.py`.

## Looped-mode cap chunking: batched FFT rows differ from single rows at the ulp level (expected, not a defect)

`set_cap_chunk(G)` transforms G polar-cap ring pairs per scan step as one batched FFT.
The per-ring arithmetic is the same for every G, but results differ from `G = 1` by a few
ulps (~1e-14 absolute on O(10-50) values at nside 8-32). Localized on CPU: XLA's FFT
processes rows in pairs, and a row computed in a pair differs from the same row
transformed alone (in a batch of 3 rows, rows 0 and 1 differ by ~1e-14, row 2 is
bitwise equal); a batched FFT and the chirp evaluation are each bitwise when compared
like for like.

- **Status:** FFT roundoff from batching; gated at the looped-mode identity tolerance
  `IDENT_TOL = 1e-12` (`tests/test_azimuth_fft.py::test_cap_chunk_matches_one_ring_per_step`).

## Legendre recursion near the poles: rounding grows ~l^3 (expected, not a defect)

Against 50-digit values at the same float64 `x = cos(theta)`
(`scripts/exploratory/lambda_mpmath_ref.py`, `tests/data/lambda_mpmath.npz`), the
float64 recursion loses accuracy toward the poles, at low `m`, as `l` grows. Worst error
over spins 0, 1, ±2, 3 and `m` 0-100, relative to each column's largest value:

| theta from pole | l <= 1000 | l <= 2000 | l <= 4000 |
|---|---|---|---|
| 1e-6 | 4e-12 | 3e-11 | 2e-10 |
| 1e-3 | 8e-12 | 5e-11 | 7e-11 |
| 1e-2 | 2e-12 | 5e-12 | 1e-11 |
| 1e-1 | 2e-13 | 5e-13 | 1e-12 |
| 0.5 | 6e-14 | 1e-13 | 2e-13 |

Near `x = 1` the three-term recursion is close to a double root, so rounding in each
step (`a_l x` against `b_l`) is amplified along the column. The JAX recursion
(per-step renormalization) and the native one (integer scale) show the same law and the
same worst cases within ~20%; at theta = 1e-4, l <= 4000 the native one is better
(2e-10 against 1e-8). Column by column the two errors fluctuate independently (one
column can be 10x more accurate in either). Grids keep `l·theta` of order one or larger
near the poles (the first HEALPix ring sits at theta ~ 0.82/nside with l <= 1.5 nside),
so the worst entries above do not occur in a transform; the transform-level gates
against ducc0 / healpy (to nside 4096) include the polar rings.

- **Status:** a property of the three-term recursion in float64. Gated in
  `tests/test_native_legendre.py`: per colatitude and l range, the native recursion's
  worst error is at most 2x the JAX recursion's (measured <= 1.2x).
- **Recursion detail:** folding the spin prefactor `(-1)^m sqrt((2l+1)/4pi)` into the
  recurrence coefficients (a coefficient ratio per step) roughly doubles this error for
  spin != 0; both recursions apply it outside the recursion.

## First polar rings at large nside: differences from ducc0 (expected, not a defect)

On the first rings of each polar cap, at large nside, jht and ducc0 differ by more than
elsewhere, for two separate reasons. `jht.synthesis` (native CPU kernels) against
`ducc0.sht.synthesis`, lmax = 1.5·nside − 1, largest difference on a ring relative to the
ring's largest value:

| nside, spin | ring 1 | 2 | 3 | 4 | 8 | 16 | 64 | last ring | whole map (max / rms) |
|---|---|---|---|---|---|---|---|---|---|
| 2048, 0 | 1.2e-11 | 3.2e-11 | 5.1e-11 | 1.7e-11 | 4.8e-11 | 8.4e-12 | 5.8e-13 | 2.3e-11 | 3.2e-11 / 3.2e-13 |
| 4096, 0 | 6.8e-11 | 6.0e-11 | 5.4e-11 | 8.3e-11 | 1.7e-11 | 7.5e-11 | 1.9e-11 | 8.2e-11 | 9.9e-11 / 1.2e-12 |
| 2048, 2 | 9.7e-11 | 1.2e-10 | 5.7e-12 | 3.7e-11 | 2.2e-11 | 1.2e-11 | 7.1e-13 | 1.7e-10 | 4.5e-11 / 2.9e-13 |
| 4096, 2 | 7.0e-10 | 2.3e-10 | 1.6e-11 | 1.3e-10 | 6.5e-11 | 3.0e-11 | 3.2e-11 | 5.9e-10 | 1.9e-10 / 9.4e-13 |

- **Recursion rounding (every spin).** The ~l³ growth of the entry above, in two independent
  float64 recursions: it is there at m = 0, whose seed has no angular factor (Legendre stage
  on ring 1 against ducc0, m = 0 alone: 1.2e-11 at nside 1024 and 2048, 1.4e-10 at nside
  4096 with lmax 4096). ducc0's `cos θ` of these rings equals jht's bit for bit, so the
  representation of `cos θ` is not what separates the two. This sets the spin-0 rows.
- **Spin ≠ 0 seeds.** The seed of order m carries powers of `sin(θ/2)` and `cos(θ/2)`. jht
  takes `1 ∓ cos θ` from the ring geometry (`i²/(3·nside²)` on cap ring i); ducc0 forms
  `sqrt((1 ∓ cos θ)/2)` from the float64 `cos θ` (`sht_inner_loop.h`), which holds
  `1 − cos θ` to ~1e-16·nside²/i² only. On the first rings its spin ≠ 0 seeds are therefore
  off by ~(power) × 1e-9 at nside 4096, and the spin-2 rows above measure that. With the
  half-angle factors formed from `cos θ` as ducc0 forms them, the same comparison gives
  5.9e-12 (nside 2048) and 4.3e-11 (nside 4096) on ring 1. For spin 0 ducc0 uses the ring's
  `sin θ`, which is accurate, and the two agree to the recursion rounding.

- **Status:** expected. jht's seeds are gated against exact values instead of the oracle:
  the per-order constants against integer arithmetic, the seeds at the true colatitude of
  HEALPix rings (nside 1024–8192) against 60-digit values, and `synthesis` of seed-only
  coefficients (spin 0 and 2) on the first and last ring (`tests/test_seeds.py`).
- **Consequence:** against ducc0 the a-priori ≤1e-10 of synthesis holds for the whole map
  to nside 4096 at spin 0 and to nside 2048 at spin 2; at nside 4096 spin 2 it is exceeded
  on the first rings (1.9e-10 for the whole map), where ducc0 is the less accurate of the
  two. healpy has not been measured at these sizes.
