# Conventions

The array layouts, normalizations and inner products of jht's transforms, and how they relate
to healpy and ducc0. They match healpy 1.19.0 and ducc0 0.41.0 (checked by the parity gates
in [validation.md](validation.md)), so arrays stored in those conventions pass through
unchanged.

## Coefficient layout

- **Packing:** healpy's m-major triangular layout. Only m ≥ 0 is stored; a real map implies
  `a_{ℓ,−m} = (−1)^m conj(a_{ℓ,m})`. Entry `(ℓ, m)` sits at index
  `m·(2·lmax + 1 − m)/2 + ℓ`; `jht.alm_size(lmax) = (lmax + 1)(lmax + 2)/2`. This is
  `healpy.Alm.getidx`.
- **dtype:** complex. The m = 0 entries of a real field are real.
- **Spin 0:** shape `(alm_size(lmax),)`. **Spin s > 0:** shape `(2, alm_size(lmax))`, the
  E and B (gradient and curl) components. Entries with ℓ < |s| are zero.
- **Batches:** the transforms take one field; batch with `jax.vmap`.

## Maps

- **On-grid:** HEALPix RING ordering, `(12·nside²,)` for spin 0 and `(2, 12·nside²)` for
  spin > 0 (the real and imaginary parts of the spin-s field, Q and U for spin 2). No pixel
  window is applied (healpy `pixwin=False`).
- **Off-grid:** points `loc` of shape `(npts, 2)` with `loc[:, 0] = θ` (colatitude, radians,
  in `[0, π]`) and `loc[:, 1] = φ` (longitude, any finite value, periodic). The field is
  `(npts,)` for spin 0 and `(2, npts)` (the real and imaginary parts of the spin-s field, Q
  and U for spin 2) for spin > 0. There is no orientation angle ψ: rotating the spin field
  is the caller's step, as in ducc0's `synthesis_general`. The allowed θ range and what
  happens outside it: [offgrid.md](offgrid.md#points).

## Normalization and phase

- Orthonormal spherical harmonics with the Condon–Shortley phase:
  `map(θ, φ) = Σ_{ℓm} a_{ℓm} Y_{ℓm}(θ, φ)`, with no extra 4π. A constant map c has
  `a_00 = √(4π)·c`.
- The normalized associated Legendre functions are
  `λ_{ℓm}(θ) = √((2ℓ+1)/(4π) · (ℓ−m)!/(ℓ+m)!) · P_ℓ^m(cos θ)`, so
  `λ_{ℓm}(θ) = Y_{ℓm}(θ, 0)`.

## Spin fields and polarization

- `(Q ± iU) = Σ ±s a_{ℓm} · ±s Y_{ℓm}`, with `+s a = −(a_E + i a_B)` and
  `−s a = −(−1)^s (a_E − i a_B)`, on the grid and off it. The `(−1)^s` matters only for
  odd spin; it matches ducc0 and healpy (`alm2map_spin`).
- Polarization is HEALPix-internal (COSMO), healpy's default. IAU convention is
  `U_IAU = −U_HEALPix`; flipping U is the caller's step.
- **The m = 0 imaginary part.** For spin > 0, synthesis maps both the real and the imaginary
  part of every coefficient, including m = 0. A physical field has real `a_{ℓ0}`, so
  `Im a_{ℓ0}` is an unphysical direction, but the transforms do not drop it: `synthesis`
  depends on it and the exact transpose carries it. ducc0's `adjoint_synthesis_general`
  zeros it, so jht's off-grid adjoint differs from ducc0's there and only there. The
  real-DOF coordinates (below) omit it.

## Inner products and the three on-grid operators

Because only m ≥ 0 is stored, the natural aₗₘ inner product weights each m > 0 entry twice:

```
⟨a, b⟩_G = Re Σ G_m conj(a_{ℓm}) b_{ℓm},    G_m = 2 − δ_{m0}    (jht.alm_metric_weight)
```

- `adjoint_synthesis` (Sᵀ) is the exact transpose of `synthesis` in this inner product,
  with the plain Euclidean product on maps: `⟨S a, v⟩ = ⟨a, Sᵀ v⟩_G`. The off-grid pair and
  the two-stage pairs ([offgrid.md](offgrid.md#two-stages)) obey the same identity.
- `analysis` is a different operator, the approximate inverse of S (ring-weighted
  quadrature, then Jacobi iterations): `analysis(S a) ≈ a` for band-limited a.
- JAX's reverse mode returns the Euclidean cotangent of the packed array, which differs
  from Sᵀ by the metric:

  ```
  jax.vjp(synthesis, a)[1](v)  ==  G ⊙ conj(adjoint_synthesis(v))
  ```

  exactly for spin 0, and for spin s > 0 at m > 0. At spin-s m = 0 the cotangent also carries
  the unphysical `Im a_{ℓ0}` direction (`cot_E = b_E − i b_B`, `cot_B = b_B + i b_E`).
  JAX's complex gradient is `∂L/∂Re − i ∂L/∂Im`, so `jax.grad` agrees with finite
  differences.

## Real-DOF coordinates

`jht.alm_to_real` / `jht.real_to_alm` map packed aₗₘ to a real vector `x` of length
`jht.n_dof(lmax, spin)` and back:

```
a_{ℓ0} → a_{ℓ0} (real part);    a_{ℓm}, m > 0 → (√2 Re a_{ℓm}, √2 Im a_{ℓm})
```

per component, leaving out the entries with ℓ < |s| and the imaginary parts at m = 0. It is
an isometry, `‖x‖₂ = ‖a‖_G`, so operators written in `x` are real matrices in plain
Euclidean form: transposes are ordinary transposes, `jax.jacfwd` equals `jax.jacrev`, and
standard solvers (`jax.scipy.sparse.linalg.cg`) apply directly. `synthesis_real`,
`analysis_real`, `synthesis_general_real`, `adjoint_synthesis_general_real`,
`sky_to_grid_real` and `grid_to_sky_real` compose the transforms with it, and the masked
solvers work in these coordinates.

`jht.bandpower(alm, lmax, spin)` returns `C_ℓ = Σ_m G_m |a_{ℓm}|² / (2ℓ + 1)`, shape
`(lmax + 1,)` for spin 0 and `(2, lmax + 1)` (EE, BB) for spin s > 0, as `healpy.alm2cl`.

## Public API and stability

`jht.__all__` is the supported interface: the transforms and helpers documented here and in
[transforms.md](transforms.md), [offgrid.md](offgrid.md), [masked.md](masked.md) and
[configuration.md](configuration.md), with their result types (`LegendreTables`,
`PreparedPoints`, `WienerPreconditioner`, `SolveInfo`) and `__version__`.
Modules with a leading underscore and the lower-level helpers in `jht.healpix` (for example
`RingInfo`) are internal and may change between releases. jht has no knowledge of any
caller; selecting jht or another transform library at run time belongs in the caller.
