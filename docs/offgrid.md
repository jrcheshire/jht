# Off-grid transforms

Synthesis of a band-limited field at arbitrary points on the sphere, its exact transpose,
and the two-stage form for many point sets on one sky. The method is that of ducc0's
`synthesis_general` (Reinecke, Belkner & Carron 2023): a Legendre step onto an oversampled
grid, then interpolation with an exponential-of-semicircle (ES) kernel. How it works:
[architecture.md](architecture.md#off-grid-transforms).

| function | maps |
|---|---|
| `synthesis_general(alm, loc, *, spin=0, lmax, epsilon=1e-10)` | aₗₘ → field at the points |
| `adjoint_synthesis_general(field, loc, *, spin=0, lmax, epsilon=1e-10)` | its exact transpose |
| `synthesis_general_real`, `adjoint_synthesis_general_real` | the same in real-DOF coordinates |
| `prepare_points(loc, *, lmax, epsilon=1e-10, store_weights=False, group_size=None)` | a reusable point set |
| `sky_to_grid(alm, *, spin=0, lmax, epsilon=1e-10)` / `grid_to_sky(grid, ...)` | aₗₘ ↔ oversampled grid |
| `grid_to_points(grid, points, loc=None, *, spin=0)` / `points_to_grid(field, points, loc=None, *, spin=0)` | grid ↔ field at a prepared point set |
| `sky_to_grid_real`, `grid_to_sky_real` | the grid stages in real-DOF coordinates |
| `offgrid_grid_shape(lmax, epsilon=1e-10)` | the grid's shape `(nr, nm)` |

```python
loc = jnp.stack([theta, phi], axis=-1)                      # (npts, 2)
f   = jht.synthesis_general(eb, loc, spin=2, lmax=lmax)     # (2, npts)
eb2 = jht.adjoint_synthesis_general(f, loc, spin=2, lmax=lmax)
```

## Inputs and outputs

- `alm`: packed as on-grid ([conventions.md](conventions.md#coefficient-layout)), `(alm_size(lmax),)`
  for spin 0 and `(2, alm_size(lmax))` for spin 1, 2, 3.
- `field`: real, `(npts,)` for spin 0 and `(2, npts)` for spin > 0 (the real and imaginary
  parts of the spin-s field; Q and U for spin 2). The spin field is not rotated: there is no
  orientation angle ψ, as in ducc0.
- The conventions match ducc0's `synthesis_general` / `adjoint_synthesis_general`, except
  that jht's adjoint keeps the unphysical `Im a_{ℓ0}` direction at spin > 0, which ducc0
  zeros ([conventions.md](conventions.md#spin-fields-and-polarization)).

### Points

`loc` is `(npts, 2)` float: `loc[:, 0] = θ`, `loc[:, 1] = φ`.

- θ is the colatitude in `[0, π]`. The grid's margin is also accepted, θ in
  `(−2·dk, π + dk]` with `dk = 2π/nk` the oversampled grid spacing, which absorbs rounding
  at the poles.
- φ is any finite value (periodic), within 2^30 grid cells of 0.
- A θ outside that range or a non-finite φ raises `ValueError` when `loc` is concrete, and
  makes the whole output NaN when `loc` is traced, under every backend.

## Accuracy: `epsilon`

`epsilon` selects the kernel width `W` and the oversampling `σ`: the cheapest entry of the
table below that meets the request, or the most accurate one for a tighter request.

| `epsilon` | (W, σ) | max abs error against the exact sum, lmax 256 |
|---|---|---|
| 1e-4 | (6, 2.0) | |
| 1e-6 | (8, 2.0) | ~2e-5 |
| 1e-8 | (10, 2.0) | ~3e-7 |
| 1e-10 (default) | (14, 2.0) | ~1e-10 (≤ 6e-10 at lmax 512) |
| 1e-12 | (16, 2.0) | |

The error is absolute, on fields of magnitude a few hundred, so the default is ~1e-12
relative. This tier is separate from the on-grid transforms' ~1e-13. The errors were
measured with `scripts/offgrid_sweep.py` on jaxht 0.1 (the kernel and its parameters are
unchanged since; the grid construction has changed at the rounding level). Gates:
[validation.md](validation.md#off-grid-transforms).

## Two stages

The transform splits at its oversampled grid. The grid stages (`sky_to_grid`,
`grid_to_sky`) hold the Legendre step and do not depend on the points; the point stages
(`grid_to_points`, `points_to_grid`) are the interpolation.

```python
pts  = jht.prepare_points(loc, lmax=lmax)            # host side, once per point set
grid = jht.sky_to_grid(alm, spin=spin, lmax=lmax)    # once per sky
f    = jht.grid_to_points(grid, pts, loc, spin=spin) # == synthesis_general(alm, loc, ...)
g    = jht.points_to_grid(f, pts, loc, spin=spin)    # transpose of grid_to_points
alm2 = jht.grid_to_sky(g, spin=spin, lmax=lmax)      # == adjoint_synthesis_general(f, loc, ...)
```

- **Many point sets, one sky.** Grids from several point sets add, so the transpose over
  many blocks is `grid_to_sky(Σ points_to_grid(...))`, one Legendre step in total.
- **The grid** has shape `offgrid_grid_shape(lmax, epsilon) = (nr, nm)`: `nm` φ samples by
  `nr` θ rows covering `[0, π]` plus `W/2 + 1` rows north of the pole and `W/2` south. It is
  float64 for spin 0 and complex128 for spin > 0. It is internal to the method, not a map.
- **Transposes.** The grid stages are transposes in the aₗₘ inner product
  ([conventions.md](conventions.md#inner-products-and-the-three-on-grid-operators)) and
  `Re Σ conj(g₁) g₂` on grids; the point stages in that grid product and the Euclidean
  product on fields.

### Prepared points

`prepare_points` runs on the host (NumPy) outside `jit`. It fixes each point's stencil cell
and groups the points by cell, so the JAX spread in `points_to_grid` on CPU writes one
`(W, W)` block per group instead of one per point (on GPU the JAX spread is a per-cell
scatter-add; the native CPU and CUDA kernels use their own spread). It also stores the
points' order by grid tile, with which the CUDA stencil in `grid_to_points` /
`points_to_grid` skips the sort it does in every one-call transform. A set is valid for
every spin at its `(lmax, epsilon)`.

- **Matching grid.** Prepare the points with the grid's `lmax` and `epsilon`. The grid
  shape is checked; it depends on `lmax` and `W`, so an `epsilon` that selects another
  kernel is detected.
- **Groups** hold up to `group_size` points (default 16); a cell with fewer uses the next
  power of two, so padding stays below 2× at any density. Nothing is assumed about the
  order of the points.
- **`loc` and gradients.** Pass the positions the points were prepared from; the kernel
  weights are recomputed from `loc` and the result is differentiable in it, as
  `synthesis_general` is. A point may move within its prepared cell. A point outside its
  cell raises `ValueError` for a concrete `loc` and makes the output NaN for a traced one:
  prepare again when the pointing moves further.
- **Stored weights.** `store_weights=True` keeps the kernel weights (`2W` float64 per
  point, 224 B at the default ε), and the point stages then take `loc=None`: faster, with
  no gradient in the pointing, and on the JAX stencil (under `set_backend("native")`
  such a call raises).
- `PreparedPoints` is a pytree: pass it into jitted functions as an argument.

## Differentiation

All off-grid transforms differentiate under JAX's own autodiff.

- **In the aₗₘ** they are linear; the cotangent convention is that of the on-grid
  transforms ([conventions.md](conventions.md#inner-products-and-the-three-on-grid-operators)).
  The real-DOF wrappers have plain transposes and `jacfwd` equal to `jacrev`.
- **In the pointing `loc`**, through the kernel weights; the stencil cell index is
  piecewise constant and carries no gradient. Derivatives are accurate to rounding up to
  the edge of the kernel's support, where the kernel's derivative is singular: at a point
  exactly on a grid node one tap sits on that edge, and compiled and eager gradients there
  differ at ~4e-8 relative ([DISCREPANCIES.md](../DISCREPANCIES.md)).
- With the native CPU or CUDA kernels, first derivatives in the points run natively and
  higher derivatives on the JAX stencil ([configuration.md](configuration.md#backends)).

## Memory

The grid is small (~0.13 GB complex at lmax 1000; half for the real spin-0 grid). What grows
with the number of points:

- **JAX implementation.** The per-point read and spread form `(npts, W, W)` arrays, about
  `npts · W² · 16 B` (complex; half for the real spin-0 spread): ~3.1 GB at 10⁶ points and
  W = 14. The memory is quadratic in W, so a looser `epsilon` reduces it (W = 10 at
  ε = 1e-8 halves it). On CPU the grouped spread of `points_to_grid` holds one `(W, W)`
  block per group and so needs less on dense point sets.
- **Native CPU and CUDA kernels.** No `(npts, W, W)` arrays; ~24 B (CPU) or ~12 B (CUDA)
  per point while a call runs (the points are sorted by grid tile). Prepared points hold
  the CUDA kernels' point order, 4 B per point.

## References

- M. Reinecke, S. Belkner, J. Carron 2023, arXiv:2304.10431 (the method, ducc0's
  `synthesis_general`).
- A. Barnett, J. Magland, L. af Klinteberg 2019, arXiv:1808.06736 (the ES kernel).
- A. Townsend, H. Wilber, G. Wright 2016, SIAM J. Sci. Comput. 38(4) (the double Fourier
  sphere).
