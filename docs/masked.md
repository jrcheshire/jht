# Masked analysis

Estimating aₗₘ from a partial sky: the operators in `jht.masked`, what each computes, its
solver options, and how recovery depends on the cut. Gates: [validation.md](validation.md#masked-analysis).

| function | computes |
|---|---|
| `pseudo_alm(maps, mask, nside, lmax, spin=0, niter=3, use_weights=True)` | `analysis(mask · maps)`: the pseudo-aₗₘ |
| `deconvolve(maps, mask, nside, lmax, spin=0, *, max_iter=200, tol=1e-8, reg=0.0, use_weights=True, x0=None, return_info=False)` | cut-sky least squares by conjugate gradients |
| `wiener(maps, signal_cl, nside, lmax, spin=0, *, inv_noise=None, mask=None, max_iter=200, tol=1e-8, use_weights=True, x0=None, precond=None, return_info=False)` | the Wiener filter (posterior mean) |
| `constrained_realization(maps, signal_cl, nside, lmax, key, spin=0, *, ...)` | a posterior sample, same arguments as `wiener` plus a PRNG key |
| `wiener_preconditioner(signal_cl, nside, lmax, spin=0, *, inv_noise=None, mask=None, use_weights=True, ell_split=32)` | a preconditioner for `wiener` / `constrained_realization` |
| `SolveInfo` | iteration count and final relative residual of a solve |

A **mask** is a per-pixel array in RING order, `(12·nside²,)`, binary or apodized in
`[0, 1]`; one mask serves both Q and U. Maps and aₗₘ follow
[conventions.md](conventions.md). For spin s > 0, `signal_cl` is `(C_EE, C_BB)`, two
`(lmax + 1,)` arrays.

## The operators

### `pseudo_alm`: masked map, full-sky weights

`pseudo_alm(m, M) = analysis(M·m, ...)`. With `use_weights=False, niter=0` it is the standard
pseudo-aₗₘ `(4π/Npix)·Sᵀ(M·m)`, the input to a pseudo-C_ℓ estimator. The cut couples
(ℓ, m), so it does not recover the true aₗₘ; it is the cheap linear estimator.

### `deconvolve`: masked weights, least squares

`deconvolve` solves the masked normal equations

```
A a = b,    A = Sᵀ(M W) S,    b = Sᵀ(M W) m
```

by conjugate gradients, with W the quadrature weights: the least-squares fit
`min_a ‖√(MW)(m − S a)‖²`, in which pixels with `M = 0` are ignored and apodized pixels
down-weighted. For noiseless band-limited data it recovers the true aₗₘ wherever the cut
leaves the modes constrained, independent of the weights; at `M = 1` it reduces to the
full-sky `SᵀWS ≈ I`. Modes supported almost entirely under the cut are near-null directions
of A and are not recoverable; CG from `x0 = 0` returns the minimum-norm solution in them.
For spin s > 0 this includes the E/B ambiguous modes of a cut sky (Bunn et al. 2003). `reg > 0`
adds `reg·I` to A (in real-DOF coordinates) and bounds them.

### `wiener` and `constrained_realization`: a noise model and a signal prior

For data `m = S a + n` with per-pixel inverse noise `N⁻¹` and a Gaussian prior
`a ~ N(0, C)`, `C_ℓm = C_ℓ`, `wiener` returns the posterior mean

```
â = (Sᵀ N⁻¹ S + C⁻¹)⁻¹ Sᵀ N⁻¹ m.
```

- `inv_noise` is `N⁻¹` per pixel with the mask folded in; without it, `mask · W` is used,
  as in `deconvolve`.
- The prior bounds the near-null modes that `deconvolve` with `reg = 0` amplifies; a
  constant `C_ℓ = 1/reg` reproduces `deconvolve(reg=reg)`.
- Multipoles with `C_ℓ = 0` are fixed at zero exactly.
- `constrained_realization(..., key)` draws a sample from the posterior, mean `â` and
  covariance `(SᵀN⁻¹S + C⁻¹)⁻¹`, by solving the same system with the random source
  `s = T Sᵀ(√N⁻¹ ω) + √D ξ`, where ω and ξ are standard normal in pixel space and in
  real-DOF space, `D = diag(1/C_ℓ)` and T the real-DOF map. This needs `inv_noise`: with
  `mask` alone the source uses `√(mask·W)`, and the sample's covariance is not the
  posterior of any noise model.
- Gradients with respect to the data and to `C_ℓ` are implicit through the operator
  (`lax.custom_linear_solve`), with or without a preconditioner.

### Real-DOF coordinates

`Sᵀ` is the transpose of `S` in the `(2 − δ_m0)`-weighted aₗₘ inner product, not the
Euclidean one, so CG on packed aₗₘ would solve the wrong system. The solvers work in the
real-DOF coordinates `x = alm_to_real(a)` ([conventions.md](conventions.md#real-dof-coordinates)),
where A is a real symmetric positive semi-definite matrix and the prior `C⁻¹` is exactly
diagonal, `D = diag(1/C_ℓ)`. `wiener` solves the whitened system `(P A P + I) y = P b`,
`P = diag(√C_ℓ)`, `x = P y`.

## Convergence and preconditioning

Without `precond` or `return_info`, the solvers run `jax.scipy.sparse.linalg.cg`, which stops
at `max_iter` without reporting whether it converged. Two options change that:

- **`return_info=True`** (all three solvers) returns `(alm, SolveInfo)` with the iteration
  count and the final relative residual `‖r‖/‖b‖`. `rel_residual > tol` means the solve
  stopped at `max_iter`: the result is a truncated Krylov iterate, not the solution.
- **`precond=wiener_preconditioner(...)`** preconditions the whitened operator. It changes
  the iteration count, not the solution.

With either option the solve runs jht's own preconditioned CG (`lax.while_loop`) under
`lax.custom_linear_solve`.

The preconditioner is `1 + C_ℓ·n̄` per DOF, with `n̄ = mean(N⁻¹)·Npix/4π` the isotropic level
of `SᵀN⁻¹S`, except on the DOFs with `ℓ ≤ ell_split`, where it is the exact inverse of the
operator's block. The diagonal handles the ℓ-dependent signal-to-noise spread; the exact
block handles the large-scale modes under the cut, which the diagonal mis-scales.

- Building the block costs one operator application per low-ℓ DOF, `(ell_split + 1)²` for
  spin 0 and `2((ell_split + 1)² − s²)` for spin s > 0 (2170 for spin 2 at the default 32), plus a dense
  inverse of that size. `ell_split=None` gives the diagonal alone.
- Build it once per `(N⁻¹, C_ℓ)` and pass it to every solve with them; it is not
  differentiated.

Iterations to a relative residual of 1e-8 for spin-2 `wiener` at nside 64 / lmax 96, masks
`|b| < b_cut` plus 12 random 3–8° holes, a red prior spectrum with beam-like damping, white
noise σ = 1 (`scripts/wiener_precond_sweep.py`, jaxht 0.4.0):

| mask | f_sky | none | diagonal | diag + ℓ ≤ 16 | diag + ℓ ≤ 32 | build (s): diag / ℓ ≤ 16 / ℓ ≤ 32 |
|---|---:|---:|---:|---:|---:|---|
| \|b\| < 10 + holes | 0.797 | 931 | 257 | 181 | 98 | 0.1 / 14 / 53 |
| \|b\| < 20 + holes | 0.645 | 867 | 410 | 210 | 101 | 0.0 / 15 / 55 |
| \|b\| < 30 + holes | 0.488 | 782 | 591 | 214 | 102 | 0.0 / 16 / 55 |

With the ℓ ≤ 32 block the count is about 100 for every cut; the diagonal alone helps less as
the cut grows. On Planck Galactic masks (GAL20 / GAL70) at nside 128 / lmax 192, with a
lensed-EE / residual-BB prior, the default `ell_split=32` reduces the iterations from 616 /
971 to 241 / 267; the build takes about 3 minutes on a laptop CPU. The preconditioned
solutions agree with the unpreconditioned ones to within the CG tolerance.

## Recovery and the cut

How well a cut sky can be inverted depends on the cut, not on the transforms. Polar-cap
cuts of growing size (`t` the cap's extent in `1 − cos θ`), nside 32, lmax 24, max
absolute aₗₘ error against the input (`scripts/masked_sweep.py`; noiseless, then with
white noise σ = 0.1 and a matched prior, `--wiener`; `max_iter` 1500):

| spin | mask | f_sky | `pseudo_alm` | `deconvolve` | `deconvolve`, noisy | `wiener`, noisy |
|---:|---|---:|---:|---:|---:|---:|
| 0 | binary t < 0.2 | 0.991 | 5.1e-1 | 3.1e-11 | 1.6e-2 | 1.6e-2 |
| 0 | binary t < 0.4 | 0.961 | 9.1e-1 | 2.4e-9 | 1.3 | 2.1e-1 |
| 0 | binary t < 0.6 | 0.910 | 1.2 | 3.5e-2 | 1.0e+2 | 6.3e-1 |
| 0 | binary t < 0.8 | 0.849 | 1.3 | 6.1e-1 | 1.4e+3 | 8.6e-1 |
| 0 | apodized t < 0.4 | 0.961 | 1.1 | 2.1e+1 | 2.1e+1 | 4.8 |
| 2 | binary t < 0.2 | 0.991 | 2.9e-1 | 1.2e-12 | 9.6e-3 | 9.6e-3 |
| 2 | binary t < 0.4 | 0.961 | 9.9e-1 | 4.4e-9 | 2.0 | 3.6e-1 |
| 2 | binary t < 0.6 | 0.910 | 1.2 | 2.8e-1 | 1.4e+2 | 6.1e-1 |
| 2 | binary t < 0.8 | 0.849 | 1.4 | 6.9e-1 | 1.6e+1 | 1.2 |
| 2 | apodized t < 0.4 | 0.961 | 1.1 | 1.1e+2 | 1.1e+2 | 3.7 |

- Mild cuts: `deconvolve` recovers the input to near machine precision while the
  pseudo-aₗₘ carries an O(1) coupling bias.
- Larger cuts: near-null modes appear and `deconvolve` with `reg = 0` amplifies them, more
  so with noise and with more iterations.
- Apodization down-weights data, which hurts an exact solve; it belongs with the
  pseudo-aₗₘ, where it suppresses ringing.
- With noise, both solvers sit at the noise floor on the mildest cut; beyond it `wiener`
  stays bounded, up to ~10³ below the unregularized `deconvolve`.
