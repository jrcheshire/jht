# Discrepancies

Known numerical differences between jht and its references (healpy, ducc0, exact values),
and known limits, each with its cause and where it is tested. Every entry is an expected
property; a defect would be fixed, not listed.

## First polar rings at large nside: differences from ducc0

On the first rings of each polar cap at large nside, jht and ducc0 differ by more than
elsewhere. `jht.synthesis` (native CPU kernels) against `ducc0.sht.synthesis`,
lmax = 1.5·nside − 1, largest difference on a ring relative to that ring's largest value:

| nside, spin | ring 1 | 2 | 3 | 4 | 8 | 16 | 64 | last ring | whole map (max / rms) |
|---|---|---|---|---|---|---|---|---|---|
| 2048, 0 | 1.2e-11 | 3.2e-11 | 5.1e-11 | 1.7e-11 | 4.8e-11 | 8.4e-12 | 5.8e-13 | 2.3e-11 | 3.2e-11 / 3.2e-13 |
| 4096, 0 | 6.8e-11 | 6.0e-11 | 5.4e-11 | 8.3e-11 | 1.7e-11 | 7.5e-11 | 1.9e-11 | 8.2e-11 | 9.9e-11 / 1.2e-12 |
| 2048, 2 | 9.7e-11 | 1.2e-10 | 5.7e-12 | 3.7e-11 | 2.2e-11 | 1.2e-11 | 7.1e-13 | 1.7e-10 | 4.5e-11 / 2.9e-13 |
| 4096, 2 | 7.0e-10 | 2.3e-10 | 1.6e-11 | 1.3e-10 | 6.5e-11 | 3.0e-11 | 3.2e-11 | 5.9e-10 | 1.9e-10 / 9.4e-13 |

Two causes:

- **Recursion rounding (every spin).** The ~ℓ³ growth of rounding near the poles (next
  entry), in two independent float64 recursions. It is present at m = 0, whose seed has no
  angular factor: the Legendre stage on ring 1 at m = 0 differs from ducc0's by 1.2e-11 at
  nside 1024 and 2048 and 1.4e-10 at nside 4096 (lmax 4096). Both libraries hold the same
  float64 `cos θ` for these rings, so its representation is not the cause. This sets the
  spin-0 rows.
- **Spin ≠ 0 seeds.** The seed of order m carries powers of `sin(θ/2)` and `cos(θ/2)`. jht
  takes `1 ∓ cos θ` from the ring geometry (`i²/(3·nside²)` on cap ring i); ducc0 forms
  `√((1 ∓ cos θ)/2)` from the float64 `cos θ` (`sht_inner_loop.h`), which holds `1 − cos θ`
  only to ~1e-16·nside²/i². Its spin ≠ 0 seeds on the first rings are therefore off by
  ~(power) × 1e-9 at nside 4096, which the spin-2 rows measure. With the half-angle factors
  formed from `cos θ` as ducc0 forms them, the ring-1 difference drops to 5.9e-12
  (nside 2048) and 4.3e-11 (nside 4096). For spin 0 ducc0 uses the ring's accurate
  `sin θ`, and the two agree to the recursion rounding.

Consequence: against ducc0 the 1e-10 synthesis tolerance holds for the whole map to nside
4096 at spin 0 and to nside 2048 at spin 2; at nside 4096, spin 2 exceeds it on the first
rings (1.9e-10 for the whole map), where ducc0 is the less accurate. jht's seeds are gated
against exact values instead (`tests/test_seeds.py`). healpy has not been compared at these
sizes.

Spins 1 and 3 follow spin 2 (the same seed form). At nside 4096, lmax 6143, relative to the
whole map's largest value: 3.0e-10 / 1.5e-10 (spin 1 / 3) for the whole map, on the first
ring at either pole, against 1.6–4.3e-11 with the 16 polar rings on each side left out
(spin 2 with the same aₗₘ: 3.2e-10 / 1.8e-11).

## Legendre recursion near the poles: rounding grows ~ℓ³

Against 50-digit values at the same float64 `x = cos θ` (`scripts/exploratory/lambda_mpmath_ref.py`,
`tests/data/lambda_mpmath.npz`), the recursion loses accuracy toward the poles, at low m, as ℓ
grows. Worst error over spins 0, 1, ±2, 3 and m ∈ {0, 1, 2, 3, 10, 100}, relative to each column's largest
value:

| θ from the pole | ℓ ≤ 1000 | ℓ ≤ 2000 | ℓ ≤ 4000 |
|---|---|---|---|
| 1e-6 | 4e-12 | 3e-11 | 2e-10 |
| 1e-3 | 8e-12 | 5e-11 | 7e-11 |
| 1e-2 | 2e-12 | 5e-12 | 1e-11 |
| 1e-1 | 2e-13 | 5e-13 | 1e-12 |
| 0.5 | 6e-14 | 1e-13 | 2e-13 |

Near `x = 1` the three-term recursion is close to a double root, so the rounding of each
step (`a_ℓ x` against `b_ℓ`) is amplified along the column. The JAX recursion (per-step
renormalization) and the native one (integer scale) follow the same law with the same worst
cases to within ~20%; column by column their errors fluctuate independently. Grids keep
`ℓ·θ` of order one or more near the poles (the first HEALPix ring is at θ ≈ 0.82/nside with
ℓ ≤ 1.5·nside), so the worst entries do not occur in a transform. Folding the spin
prefactor `(−1)^m √((2ℓ+1)/4π)` into the recurrence coefficients would roughly double the
error for spin ≠ 0; both recursions apply it outside. Gated in
`tests/test_native_legendre.py`: the native recursion's worst error is at most 2× the JAX
recursion's (measured ≤ 1.2×).

## Off-grid adjoint: the m = 0 imaginary part at spin > 0

For spin > 0 the off-grid synthesis maps both real components at every m, so the field
depends on the unphysical `Im a_ℓ0`. jht's `adjoint_synthesis_general`, the exact transpose,
returns a nonzero `Im a_ℓ0`; ducc0's zeros it. Physical fields have real `a_ℓ0`, so the
difference never enters a physical result. The adjoint identity holds to ~1e-16
(`tests/test_offgrid.py::test_adjoint_identity`), and the comparison with ducc0 uses the
m ≥ 1 entries (`test_adjoint_vs_ducc`).

## Off-grid pointing gradient on exact grid nodes: compiled and eager differ

At a point exactly on a node of the oversampled grid, one stencil tap lies on the edge of
the ES kernel's support, `|t| = W/2`, where the kernel's derivative is singular. The value
is unaffected (that tap is zero or ~e^−β), but the gradient with respect to `loc` depends on
how the grid coordinate is rounded: a compiled program may fuse the multiply into
neighbouring operations, putting the coordinate a few ulps inside the support. Compiled and
eager `adjoint_synthesis_general` pointing gradients then differ by ~4e-8 relative on node
points (~1e-16 elsewhere), on every path. Gates compare compiled with compiled and eager
with eager (`tests/test_offgrid_prepared.py`); finiteness on grid-aligned points is gated in
`tests/test_diff_offgrid.py`.

## Looped ring FFTs: batched rows differ from single rows by a few ulps

`set_cap_chunk(G)` transforms G polar-cap ring pairs per scan step as one batched FFT. The
arithmetic per ring is the same for every G, but results differ from `G = 1` by a few ulps
(~1e-14 absolute on values of 10–50 at nside 8–32): XLA's CPU FFT processes rows in pairs,
and a row computed in a pair differs from the same row transformed alone. Gated at the
looped-mode tolerance 1e-12
(`tests/test_azimuth_fft.py::test_cap_chunk_matches_one_ring_per_step`).

## Analysis converges more slowly toward the band limit

The ring weights make the m = 0 quadrature exact to degree `2·nside`, which covers the
products `λ_ℓ0 λ_ℓ'0` of the analysis only for `lmax ≤ nside`. Between `nside` and
`1.5·nside` the default `niter=3` reaches ~1e-6 instead of ~1e-13; `niter=8` recovers
~1e-14 at the band limit. Measured floors: [docs/validation.md](docs/validation.md#full-sky-analysis);
gate row nside 64 / lmax 96 in `tests/test_accuracy.py`. Above `1.5·nside` the transforms warn
once per geometry.

## Cut-sky recovery of spin-2 E/B ambiguous modes

On a cut sky, a subspace of spin-2 modes (the E/B ambiguous modes, Bunn et al. 2003) is
supported almost entirely under the mask and is not constrained by the data. These are
near-null directions of `Sᵀ(MW)S`; `deconvolve` returns the minimum-norm solution in them,
`reg > 0` bounds them, and `wiener` with a signal prior gives them a finite posterior. The
operator itself is gated against the dense `Sᵀ diag(MW) S` to ~1e-13
(`tests/test_masked.py::test_operator_matches_dense`). See
[docs/masked.md](docs/masked.md#recovery-and-the-cut).
