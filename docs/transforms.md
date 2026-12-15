# On-grid transforms

The transforms between aₗₘ and HEALPix RING maps, their differentiation, and the options
that trade memory for speed. Array layouts and inner products are defined in
[conventions.md](conventions.md); the off-grid transforms are in [offgrid.md](offgrid.md).

| function | maps | notes |
|---|---|---|
| `synthesis(alm, nside, lmax, spin=0, *, tables=None)` | aₗₘ → map | the operator S |
| `adjoint_synthesis(m, nside, lmax, spin=0, *, tables=None)` | map → aₗₘ | Sᵀ, the exact transpose |
| `analysis(maps, nside, lmax, spin=0, niter=3, use_weights=True, *, tables=None)` | map → aₗₘ | approximate inverse; `map2alm` is an alias |
| `bare_analysis(maps, nside, lmax, spin=0, use_weights=True, *, tables=None)` | map → aₗₘ | `analysis` with `niter=0` |
| `synthesis_real`, `analysis_real` | real DOF ↔ map | the above in real-DOF coordinates |
| `synthesis_vjp`, `adjoint_synthesis_vjp` | as S, Sᵀ | reverse-mode-only versions without a recursion tape |
| `bandpower(alm, lmax, spin=0)` | aₗₘ → C_ℓ | `healpy.alm2cl` |
| `pixel_weights(nside, use_weights=True)` | | per-pixel quadrature weights `(4π/Npix)(1 + w_i)` that `analysis` uses |
| `ring_weights(nside)` | | the per-ring deviations `w_i`, `(2·nside,)` over the north rings and equator |

`spin` is 0 (one real map) or 1, 2 or 3 (two maps, the real and imaginary parts of the
spin-s field, Q and U for spin 2; E and B coefficients); any other spin raises
`NotImplementedError`. `synthesis` and `adjoint_synthesis` check their input's shape and
raise `ValueError`. Every transform is jit-compiled, works under `jax.vmap` (one
field per call, batch with `vmap`) and on GPU.

## Three operators

- **`synthesis`** evaluates `Σ a_ℓm Y_ℓm` at the pixel centres. It is exact (to rounding)
  for any lmax.
- **`adjoint_synthesis`** is its transpose in the aₗₘ inner product of
  [conventions.md](conventions.md#inner-products-and-the-three-on-grid-operators): no
  quadrature weights, no iteration. It is the operator to use inside a linear solver, a
  hand-written gradient or a likelihood; `(4π/Npix)·adjoint_synthesis` is healpy's
  `map2alm(iter=0, use_weights=False)`.
- **`analysis`** estimates the aₗₘ of a map: the adjoint with ring quadrature weights,
  refined by `niter` Jacobi iterations `a ← a + A₀(m − S a)`. HEALPix has no sampling
  theorem, so this is an approximate inverse; on band-limited maps it converges to
  machine precision. It costs `niter + 1` adjoints and `niter` syntheses.

## Choosing lmax and niter

- `lmax ≤ 1.5·nside` is the validated range. Above it the transforms warn once per
  geometry; results there are not validated.
- With `lmax ≤ nside` the ring weights make the colatitude quadrature exact for the products
  the analysis needs, and the default `niter=3` reaches ~1e-13 on band-limited maps.
- Between `nside` and `1.5·nside` convergence slows: at the band limit `niter=3` gives
  ~1e-6 and `niter=8` ~1e-14.
- `use_weights=False` uses the uniform `4π/Npix` weight; the iteration then stalls near
  1e-7.

The measured floors behind these numbers: [validation.md](validation.md#full-sky-analysis).
How the weights are computed: [architecture.md](architecture.md#ring-weights-and-analysis).

## Gradients

All transforms differentiate under JAX's own autodiff (`jax.grad`, `jax.vjp`, `jax.jacrev`,
`jax.jvp`, `jax.jacfwd`, `jax.linear_transpose`), on both backends.

- **Real-DOF coordinates** are the simplest for optimization: `synthesis_real(x, ...)` and
  `analysis_real(maps, ...)` are real-linear maps on `x = alm_to_real(alm, lmax, spin)`
  ([conventions.md](conventions.md#real-dof-coordinates)). Their VJP is the plain matrix
  transpose and `jacfwd` equals `jacrev`.
- **Complex aₗₘ.** Reverse mode returns the Euclidean cotangent of the packed array,
  `G ⊙ conj(adjoint_synthesis(v))` with `G = alm_metric_weight(lmax)`, plus an E/B term at
  m = 0 for spin s > 0 ([conventions.md](conventions.md#inner-products-and-the-three-on-grid-operators)).
  `jax.jacfwd` needs real inputs, as everywhere in JAX: use the real-DOF wrappers for it
  (`jax.jvp` accepts complex aₗₘ).
- **Reverse-mode memory.** The transforms run their kernels under a save-nothing
  `jax.checkpoint`, so reverse mode recomputes the Legendre recursion instead of storing it.
  `synthesis_vjp` / `adjoint_synthesis_vjp` go further: their VJP is one call to the other
  transform, with no recursion values stored at all. They give the same values and
  cotangents as `synthesis` / `adjoint_synthesis` but support reverse mode only (`jvp` and
  `jacfwd` raise). Use them for `grad` at high nside.
- **Gradients with respect to pointings** belong to the off-grid transforms
  ([offgrid.md](offgrid.md#differentiation)).

## Stored Legendre tables

The Legendre (spin 0) or Wigner-d (spin s > 0) values depend only on the geometry, so a program
that transforms one `(nside, lmax, spin)` many times can compute them once:

```python
tab = jht.legendre_tables(nside, lmax, spin)          # eager: a concrete device array
alm = jht.analysis(m, nside, lmax, spin, tables=tab)  # every pass reads tab
```

- `synthesis`, `adjoint_synthesis`, `analysis`, `bare_analysis` and the `*_vjp` wrappers
  take `tables=`; the results equal those without tables (bitwise on one backend).
- Size: `jht.legendre_tables_nbytes(nside, lmax, spin)`,
  `8 · n · ⌈S/K⌉·K · ⌈(lmax+1)/2⌉ · 2·nside` bytes with `n` = 1 (spin 0) or 2 (spin s > 0),
  `S ≈ lmax + 2` folded recursion steps and `K` the ℓ-block
  ([configuration.md](configuration.md#legendre-block-size)): 2.5 GB
  per table at nside 512 / lmax 768, ~150 GB at nside 2048 / lmax 3072. It is an option
  for moderate nside.
- It pays when one geometry is transformed many times: iterated `analysis`, large `vmap`
  batches, Monte Carlo loops, gradients.
- **Pass tables as an argument** to jitted code (with `in_axes=None` under `vmap`), or build
  them inside the traced function. A closed-over concrete array would be compiled into the
  program as a constant, one copy per use; the transforms raise if they find concrete tables
  while a function is being traced.
- The native kernels recompute the recursion and do not read tables; with tables passed
  under the native backend jht warns once.
