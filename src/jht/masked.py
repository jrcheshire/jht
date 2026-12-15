"""Partial-sky (masked) HEALPix analysis: cut-sky map -> a_lm operators and solvers.

For a per-pixel sky ``mask`` (RING order, binary or apodized in ``[0, 1]``):

1. :func:`pseudo_alm`: the masked pseudo-a_lm (zero-fill), :func:`jht.analysis` of the
   masked map with the full quadrature weights.  With ``use_weights=False, niter=0`` it is
   ``(4pi/Npix) S^T (M m)``, the estimator healpy and ducc0 compute.  It is biased by mode
   coupling (the cut mixes l, m) and does not recover the true a_lm.

2. :func:`deconvolve`: the cut-sky deconvolution, CG on the masked normal equations

       A a = b,    A = S^T (M W) S,    b = S^T (M W) m .

   ``A`` reduces to ``S^T W S ~ I`` as ``M -> 1``.  For noiseless band-limited data
   ``m = S a_true`` it recovers ``a_true`` independently of ``W`` wherever the cut leaves
   the modes constrained.  Near-null modes (supported almost entirely under the cut, e.g.
   spin-s E/B ambiguous modes) are not recoverable; CG from ``x0 = 0`` returns the
   minimum-norm solution, and an optional Tikhonov ``reg`` stabilizes hard masks.

3. :func:`wiener` and :func:`constrained_realization`: the Wiener filter and posterior
   draws for ``m = S a + n`` with per-pixel inverse noise ``N^-1`` and the prior
   ``a ~ N(0, C)``, ``C_lm = Cl``.  They solve ``(S^T N^-1 S + C^-1) a = S^T N^-1 m``, the
   operator of :func:`deconvolve` with the scalar ``reg`` replaced by the prior, which is
   exactly ``diag(1/Cl)`` in the real-DOF coordinates below; it bounds the near-null modes.
   CG runs in prior-whitened coordinates ``y = P^-1 x``, ``P = diag(sqrt(Cl))``, where the
   operator is ``P A_x P + I`` (eigenvalues >= 1) and zero-power multipoles (``Cl = 0``)
   have ``P = 0`` and are pinned to 0, so no ``1/Cl`` enters the relative-residual stopping
   rule.  :func:`wiener_preconditioner` builds an optional preconditioner, and
   ``return_info=True`` reports the iterations and final residual (:class:`SolveInfo`).

Inner product: ``S`` and ``S^T`` are adjoint in the ``(2 - delta_m0)``-weighted a_lm inner
product ``<.,.>_w`` (:func:`jht.healpix.adjoint_synthesis`), so ``A`` is Hermitian
positive definite there, not in the Euclidean one.  The real-DOF isometry ``T: a <-> x``
(:func:`alm_to_real` / :func:`real_to_alm`, ``||x||_2 = ||a||_w``) maps ``a_l0 -> a_l0``
(real) and ``a_lm (m > 0) -> [sqrt2 Re, sqrt2 Im]``, and drops the structurally zero
``l < |spin|`` modes.  ``A_x = T A T^-1`` is real symmetric positive definite, so plain CG
applies.

Library code does not enable x64; callers opt in per entry point (the solvers' accuracy
needs float64).
"""

from __future__ import annotations

from functools import lru_cache, partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.sparse.linalg import cg

from ._analysis import analysis
from .healpix import adjoint_synthesis, alm_size, synthesis
from .weights import pixel_weights

_SQRT2 = float(np.sqrt(2.0))


# --------------------------------------------------------------------------- #
# per-pixel weight (inverse-noise N^-1, or the mask * quadrature default)
# --------------------------------------------------------------------------- #
def _weight_pix(nside: int, spin: int, *, inv_noise=None, mask=None, use_weights: bool = True) -> jax.Array:
    """Per-pixel weight for the masked normal operator, broadcastable to the map.

    ``inv_noise`` (the per-pixel inverse-noise variance ``N^-1``, mask folded in: masked
    pixels are 0) takes precedence; otherwise the weight is ``mask * W``, the mask times the
    ring quadrature weight.  ``mask`` / ``inv_noise`` are one ``(Npix,)`` sky array, shared
    by Q and U; returns ``(Npix,)`` for spin 0, ``(1, Npix)`` for spin > 0.  Raises
    ``ValueError`` when neither is given.
    """
    if inv_noise is not None:
        w = jnp.asarray(inv_noise)
    elif mask is not None:
        w = jnp.asarray(mask) * jnp.asarray(pixel_weights(nside, use_weights))
    else:
        raise ValueError("provide either inv_noise (per-pixel N^-1) or mask")
    return w if spin == 0 else w[None, :]


# --------------------------------------------------------------------------- #
# masked pseudo-a_lm (zero-fill)
# --------------------------------------------------------------------------- #
def pseudo_alm(maps, mask, nside: int, lmax: int, spin: int = 0, niter: int = 3, use_weights: bool = True) -> jax.Array:
    """Masked pseudo-a_lm: ``analysis(M * map)`` (zero-fill).

    ``maps`` is ``(Npix,)`` (spin 0) or ``(2, Npix)`` Q, U (spin > 0), ``mask`` ``(Npix,)``;
    the other arguments as in :func:`jht.analysis`.  With ``use_weights=False, niter=0``
    this is the uniform pseudo-a_lm ``(4pi/Npix) S^T (M m)`` of healpy / ducc0; with ring
    weights or iterations, the weighted variant.  Biased by mode coupling: a building block
    (e.g. for pseudo-C_ell); :func:`deconvolve` recovers the true a_lm.
    """
    maps = jnp.asarray(maps)
    msk = jnp.asarray(mask)
    masked = (msk if spin == 0 else msk[None, :]) * maps
    return analysis(masked, nside, lmax, spin=spin, niter=niter, use_weights=use_weights)


# --------------------------------------------------------------------------- #
# the real-DOF isometry  T : a (complex, healpy-packed) <-> x (real)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def _dof_layout(lmax: int, spin: int) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Static index arrays for ``T``: ``(k_m0, k_mpos, K, nx_per_channel)``.

    ``k_m0`` are the flat a_lm indices with ``m = 0`` and ``l >= |spin|``; ``k_mpos`` those
    with ``m > 0`` and ``l >= |spin|``; ``K`` is ``alm_size(lmax)``.  The structurally zero
    ``l < |spin|`` modes (null directions of ``A``) are excluded.
    """
    ms = np.concatenate([np.full(lmax + 1 - m, m) for m in range(lmax + 1)])
    ls = np.concatenate([np.arange(m, lmax + 1) for m in range(lmax + 1)])
    active = ls >= abs(spin)
    idx = np.arange(alm_size(lmax))
    k_m0 = idx[active & (ms == 0)]
    k_mpos = idx[active & (ms > 0)]
    nx = int(k_m0.size + 2 * k_mpos.size)
    # NumPy, not jnp: a cached jnp array first built under a trace would hold a tracer and
    # leak it (UnexpectedTracerError).  NumPy indices gather from jnp arrays unchanged.
    return k_m0, k_mpos, alm_size(lmax), nx


def n_dof(lmax: int, spin: int = 0) -> int:
    """Total length of the real DOF vector ``x`` (both E,B channels for spin > 0)."""
    nx = _dof_layout(lmax, spin)[3]
    return nx if spin == 0 else 2 * nx


def _to_real_1(a: jax.Array, k_m0: np.ndarray, k_mpos: np.ndarray) -> jax.Array:
    """``T`` on one channel: ``[a_l0 (real), sqrt2 Re a_lm, sqrt2 Im a_lm]``."""
    return jnp.concatenate([a[k_m0].real, _SQRT2 * a[k_mpos].real, _SQRT2 * a[k_mpos].imag])


def _to_alm_1(x: jax.Array, k_m0: np.ndarray, k_mpos: np.ndarray, k: int) -> jax.Array:
    """``T^-1`` on one channel: the length-``k`` complex a_lm, zero off the active modes."""
    n0 = k_m0.shape[0]
    npp = k_mpos.shape[0]
    a = jnp.zeros(k, dtype=jnp.complex128)
    a = a.at[k_m0].set(x[:n0].astype(jnp.complex128))
    re = x[n0 : n0 + npp]
    im = x[n0 + npp : n0 + 2 * npp]
    return a.at[k_mpos].set((re + 1j * im) / _SQRT2)


def alm_to_real(alm, lmax: int, spin: int = 0) -> jax.Array:
    """``T``: healpy-packed a_lm -> real DOF vector ``x`` with ``||x||_2 = ||a||_w``.

    ``alm`` is ``(alm_size(lmax),)`` for spin 0 or ``(2, alm_size(lmax))`` (E, B) for
    spin > 0; returns length :func:`n_dof`, the E block then the B block.  The imaginary
    part of ``a_l0`` and the ``l < |spin|`` modes are dropped.
    """
    k_m0, k_mpos, _, _ = _dof_layout(lmax, spin)
    a = jnp.asarray(alm)
    if spin == 0:
        return _to_real_1(a, k_m0, k_mpos)
    return jnp.concatenate([_to_real_1(a[0], k_m0, k_mpos), _to_real_1(a[1], k_m0, k_mpos)])


def real_to_alm(x, lmax: int, spin: int = 0) -> jax.Array:
    """``T^-1``: real DOF vector ``x`` -> healpy-packed complex a_lm (``l < |spin|`` modes
    zero)."""
    k_m0, k_mpos, k, nx = _dof_layout(lmax, spin)
    xv = jnp.asarray(x)
    if spin == 0:
        return _to_alm_1(xv, k_m0, k_mpos, k)
    return jnp.stack([_to_alm_1(xv[:nx], k_m0, k_mpos, k), _to_alm_1(xv[nx:], k_m0, k_mpos, k)])


# --------------------------------------------------------------------------- #
# Cl signal prior: the x-space whitening  P = T C^1/2 T^-1 = diag(sqrt(Cl))
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def _prior_ell_index(lmax: int, spin: int) -> np.ndarray:
    """Per-DOF multipole ``l`` for one channel, in the ``_to_real_1`` layout.

    One channel of ``x`` is ``[m = 0 block, Re block, Im block]``; this returns the ``l`` of
    each entry (length ``nx``).  As ``C_lm = Cl`` is constant over ``m``, the prior ``C^-1``
    is exactly diagonal in ``x``: ``D[i] = 1/Cl(l(i))``.
    """
    ms = np.concatenate([np.full(lmax + 1 - m, m) for m in range(lmax + 1)])
    ls = np.concatenate([np.arange(m, lmax + 1) for m in range(lmax + 1)])
    active = ls >= abs(spin)
    l_m0 = ls[active & (ms == 0)]
    l_mpos = ls[active & (ms > 0)]
    # NumPy, not jnp: lru_cached (see _dof_layout)
    return np.concatenate([l_m0, l_mpos, l_mpos])


def _prior_sqrt(signal_cl, lmax: int, spin: int) -> jax.Array:
    """x-space prior whitening ``pw = sqrt(Cl)`` per DOF (length :func:`n_dof`).

    ``signal_cl`` is the signal power spectrum: ``(lmax+1,)`` for spin 0, or
    ``(C_EE, C_BB)`` (two ``(lmax+1,)`` arrays) for spin > 0; another channel shape raises
    ``ValueError``.  ``P = diag(pw)`` is the change of variables ``x = P y`` that turns the
    prior ``C^-1`` into the identity.  Zero-power multipoles get ``pw = 0`` exactly (the
    infinite-prior limit), not a large finite ``1/Cl``, which would corrupt the CG stopping
    rule (badly so through the constrained-realization noise source).  The sqrt is guarded,
    so the gradient in ``Cl`` is finite.
    """
    ell = _prior_ell_index(lmax, spin)

    def one(cl) -> jax.Array:
        clv = jnp.asarray(cl)
        if clv.shape != (lmax + 1,):
            raise ValueError(
                f"signal_cl channel must have shape (lmax+1,) = ({lmax + 1},), got {clv.shape}"
            )
        clv = clv[ell]
        pos = clv > 0
        return jnp.where(pos, jnp.sqrt(jnp.where(pos, clv, 1.0)), 0.0)

    if spin == 0:
        return one(signal_cl)
    c_ee, c_bb = signal_cl
    return jnp.concatenate([one(c_ee), one(c_bb)])


# --------------------------------------------------------------------------- #
# the masked normal operator A_x + D  and its RHS (shared by deconvolve/wiener)
# --------------------------------------------------------------------------- #
def _normal_op(x, w_pix, d_diag, nside: int, lmax: int, spin: int) -> jax.Array:
    """``(A_x + D) x = T S^T diag(w) S T^-1 x + D x`` -- real-symmetric-PD in ``x``.

    ``w_pix`` is the per-pixel weight (``N^-1`` or ``M W``, broadcastable to the map);
    ``d_diag`` is the scalar Tikhonov ``reg`` of :func:`deconvolve` (the Cl-prior solves
    use :func:`_whitened_op`).
    """
    a = real_to_alm(x, lmax, spin)
    wmp = w_pix * synthesis(a, nside, lmax, spin)
    ax = alm_to_real(adjoint_synthesis(wmp, nside, lmax, spin), lmax, spin)
    return ax + d_diag * x


def _whitened_op(y, w_pix, pw, nside: int, lmax: int, spin: int) -> jax.Array:
    """``(P A_x P + I) y`` with ``P = diag(pw)`` -- the prior-whitened normal operator.

    The substitution ``x = P y`` turns ``(A_x + diag(1/Cl)) x = b`` into
    ``(P A_x P + I) y = P b``: ``P diag(1/Cl) P = I`` on the ``Cl > 0`` modes, and on
    zero-power modes (``pw = 0``) the operator is the identity and the right-hand side is
    zero, which pins them to ``y = 0`` (so ``x = 0``) exactly.  The eigenvalues are
    ``>= 1``, so the relative-residual stopping rule is meaningful for every mode.
    """
    a = real_to_alm(pw * y, lmax, spin)
    wmp = w_pix * synthesis(a, nside, lmax, spin)
    ax = alm_to_real(adjoint_synthesis(wmp, nside, lmax, spin), lmax, spin)
    return pw * ax + y


def _whiten_x0(x0, pw, lmax: int, spin: int) -> jax.Array:
    """Warm-start a_lm -> whitened coordinates ``y0 = P^+ T(x0)`` (0 on the pinned modes)."""
    xv = alm_to_real(x0, lmax, spin)
    return jnp.where(pw > 0, xv / jnp.where(pw > 0, pw, 1.0), 0.0)


def _rhs_x(maps, w_pix, nside: int, lmax: int, spin: int) -> jax.Array:
    """``b_x = T S^T (w * m)``, the weighted adjoint of the data in x-space."""
    return alm_to_real(adjoint_synthesis(w_pix * jnp.asarray(maps), nside, lmax, spin), lmax, spin)


# --------------------------------------------------------------------------- #
# preconditioned CG with convergence diagnostics, and the Wiener preconditioner
# --------------------------------------------------------------------------- #
class SolveInfo(NamedTuple):
    """CG convergence diagnostics: ``n_iter``, the iterations run, and ``rel_residual``, the
    final ``||r|| / ||b||``.

    ``rel_residual > tol`` means the solve stopped at ``max_iter`` unconverged.  Both are
    arrays (per lane under ``vmap``).
    """

    n_iter: jax.Array
    rel_residual: jax.Array


class WienerPreconditioner(NamedTuple):
    """``M^-1`` for the whitened Wiener operator ``P A_x P + I``, from :func:`wiener_preconditioner`.

    ``M`` is diagonal, ``1 + Cl * nbar``, except on the DOFs ``low_idx``
    (``l <= ell_split``), where it is the exact operator block; ``diag_inv`` and
    ``low_inv`` hold the inverses.
    """

    diag_inv: jax.Array
    low_idx: jax.Array
    low_inv: jax.Array


def _apply_precond(p: WienerPreconditioner, r: jax.Array) -> jax.Array:
    """``M^-1 r``: diagonal everywhere, then the exact low-l block on ``low_idx``."""
    return (r * p.diag_inv).at[p.low_idx].set(p.low_inv @ r[p.low_idx])


def _pcg(a_op, b, minv, x0, tol: float, max_iter: int):
    """Preconditioned CG (``lax.while_loop``) -> ``(x, n_iter, ||r||/||b||)``.

    Same stopping rule as :func:`jax.scipy.sparse.linalg.cg`: stop once
    ``||r||^2 <= tol^2 ||b||^2`` or after ``max_iter`` iterations.
    """
    x = jnp.zeros_like(b) if x0 is None else x0
    r = b if x0 is None else b - a_op(x0)
    z = minv(r)
    bs = jnp.vdot(b, b)
    thresh = tol**2 * bs

    def cond(s):
        k, _, _, _, _, _, rs = s
        return (k < max_iter) & (rs > thresh)

    def body(s):
        k, x, r, z, d, rz, _ = s
        ad = a_op(d)
        alpha = rz / jnp.vdot(d, ad)
        x, r = x + alpha * d, r - alpha * ad
        z = minv(r)
        rz_new = jnp.vdot(r, z)
        return k + 1, x, r, z, z + (rz_new / rz) * d, rz_new, jnp.vdot(r, r)

    k, x, *_, rs = jax.lax.while_loop(cond, body, (0, x, r, z, z, jnp.vdot(r, z), jnp.vdot(r, r)))
    rel = jnp.where(bs > 0, jnp.sqrt(rs / jnp.where(bs > 0, bs, 1.0)), 0.0)
    return x, k, rel


def _solve(a_op, b, minv, x0, tol: float, max_iter: int):
    """:func:`_pcg` under ``lax.custom_linear_solve`` -> ``(x, SolveInfo)``.

    Gradients are implicit through ``a_op`` (symmetric), as with jax's ``cg``; the
    preconditioner is not differentiated.  ``x0`` warm-starts the primal and the transpose
    solve alike, as in jax's ``_isolve``.
    """

    def solve(matvec, rhs):
        x, k, rel = _pcg(matvec, rhs, minv, x0, tol, max_iter)
        return x, SolveInfo(k, rel)

    return jax.lax.custom_linear_solve(a_op, b, solve, symmetric=True, has_aux=True)


def _precond_fn(precond: WienerPreconditioner | None, lmax: int, spin: int):
    """The ``M^-1`` callable for :func:`_solve` (identity when ``precond`` is None); raises
    ``ValueError`` when ``precond`` was built for another DOF count."""
    if precond is None:
        return lambda r: r
    nx = n_dof(lmax, spin)
    if tuple(precond.diag_inv.shape) != (nx,):
        raise ValueError(
            f"precond has {precond.diag_inv.shape[0]} DOFs; lmax={lmax}, spin={spin} needs {nx} "
            "(build it with wiener_preconditioner at the same lmax/spin)"
        )
    return partial(_apply_precond, precond)


def wiener_preconditioner(
    signal_cl,
    nside: int,
    lmax: int,
    spin: int = 0,
    *,
    inv_noise=None,
    mask=None,
    use_weights: bool = True,
    ell_split: int | None = 32,
) -> WienerPreconditioner:
    """Preconditioner for :func:`wiener` / :func:`constrained_realization` at fixed ``N^-1``, ``Cl``.

    ``M = 1 + Cl * nbar`` per DOF, with ``nbar = mean(N^-1) * Npix / 4pi`` the isotropic
    level of ``S^T N^-1 S`` (the cut enters through the mean), except that the DOFs with
    ``l <= ell_split`` get the exact block of ``P A_x P + I``: under a large cut the
    diagonal mis-scales the large-scale modes, which see only the prior.  The
    preconditioner changes the iteration count, not the solution.

    Build it eagerly, once, and reuse it for every solve with the same ``inv_noise`` /
    ``mask`` and ``signal_cl``.  The low block costs one application of the Wiener
    operator per DOF: ``(ell_split+1)^2`` for spin 0, ``2((ell_split+1)^2 - s^2)`` for spin
    s > 0 (2170 for spin 2 at the default 32), plus a dense inverse of that size.
    ``ell_split=None`` gives the diagonal alone.  The default is chosen by measurement (``docs/masked.md``).

    Parameters mirror :func:`wiener`.  Returns a :class:`WienerPreconditioner`.
    """
    w_pix = _weight_pix(nside, spin, inv_noise=inv_noise, mask=mask, use_weights=use_weights)
    pw = _prior_sqrt(signal_cl, lmax, spin)
    nbar = jnp.mean(w_pix) * (12 * nside * nside) / (4.0 * np.pi)
    diag_inv = 1.0 / (1.0 + pw**2 * nbar)

    ell = _prior_ell_index(lmax, spin)
    ell = ell if spin == 0 else np.concatenate([ell, ell])
    low = np.flatnonzero(ell <= ell_split) if ell_split is not None else np.zeros(0, dtype=int)
    if low.size == 0:
        return WienerPreconditioner(diag_inv, jnp.asarray(low, dtype=jnp.int32), jnp.zeros((0, 0), pw.dtype))

    nx = n_dof(lmax, spin)

    @jax.jit
    def column(j):
        e = jnp.zeros(nx, dtype=pw.dtype).at[j].set(1.0)
        return _whitened_op(e, w_pix, pw, nside, lmax, spin)[low]

    g = np.stack([np.asarray(column(int(j)), dtype=np.float64) for j in low], axis=1)
    low_inv = np.linalg.inv(0.5 * (g + g.T))
    return WienerPreconditioner(diag_inv, jnp.asarray(low, dtype=jnp.int32), jnp.asarray(low_inv, dtype=pw.dtype))


# --------------------------------------------------------------------------- #
# cut-sky deconvolution (CG on the masked normal equations)
# --------------------------------------------------------------------------- #
def deconvolve(
    maps,
    mask,
    nside: int,
    lmax: int,
    spin: int = 0,
    *,
    max_iter: int = 200,
    tol: float = 1e-8,
    reg: float = 0.0,
    use_weights: bool = True,
    x0=None,
    return_info: bool = False,
):
    """Recover the true a_lm from a cut sky by CG on ``S^T(MW)S a = S^T(MW)m``.

    Parameters
    ----------
    maps, mask : the observed map (``(Npix,)`` spin 0, ``(2, Npix)`` spin > 0) and the
        ``(Npix,)`` sky mask, RING order.  Pixels with ``mask=0`` are ignored; apodized
        ``mask in (0,1)`` are down-weighted.
    max_iter, tol : CG budget and relative residual tolerance.
    reg : optional Tikhonov ``A -> A + reg*I`` (in the real-DOF metric) for
        ill-conditioned masks; ``reg=0`` gives the minimum-norm CG solution.
        :func:`wiener` uses a Cl prior instead.
    use_weights : ``W`` is the ring quadrature weight (True) or the uniform ``4pi/Npix``.
    x0 : optional warm-start a_lm.
    return_info : also return a :class:`SolveInfo` (iterations, final relative
        residual), the only way to see that ``max_iter`` was hit unconverged.

    Returns the recovered a_lm (``(K,)`` spin 0, ``(2,K)`` spin > 0), or ``(a_lm,
    SolveInfo)`` with ``return_info``.
    """
    w_pix = _weight_pix(nside, spin, mask=mask, use_weights=use_weights)
    b_x = _rhs_x(maps, w_pix, nside, lmax, spin)

    def a_op(x: jax.Array) -> jax.Array:
        return _normal_op(x, w_pix, reg, nside, lmax, spin)

    x_init = None if x0 is None else alm_to_real(x0, lmax, spin)
    if not return_info:
        x_sol, _ = cg(a_op, b_x, x0=x_init, tol=tol, maxiter=max_iter)
        return real_to_alm(x_sol, lmax, spin)
    x_sol, info = _solve(a_op, b_x, lambda r: r, x_init, tol, max_iter)
    return real_to_alm(x_sol, lmax, spin), info


# --------------------------------------------------------------------------- #
# Wiener filter: Cl prior + per-pixel inverse-noise N^-1
# --------------------------------------------------------------------------- #
def wiener(
    maps,
    signal_cl,
    nside: int,
    lmax: int,
    spin: int = 0,
    *,
    inv_noise=None,
    mask=None,
    max_iter: int = 200,
    tol: float = 1e-8,
    use_weights: bool = True,
    x0=None,
    precond: WienerPreconditioner | None = None,
    return_info: bool = False,
):
    """Wiener-filter / MAP a_lm: solve ``(S^T N^-1 S + C^-1) a = S^T N^-1 m``.

    The posterior mean for the data model ``m = S a + n`` with per-pixel inverse noise
    ``N^-1`` and a diagonal signal prior ``a ~ N(0, C)``, ``C_lm = Cl``.  In the real-DOF
    coordinates ``x`` the prior is ``D = diag(1/Cl)``; ``(A_x + D) x = b_x`` is solved by CG
    in prior-whitened coordinates ``x = P y``, ``P = diag(sqrt(Cl))``, as
    ``(P A_x P + I) y = P b_x``, where zero-power multipoles (``Cl = 0``) are pinned to 0.
    :func:`deconvolve`'s ``reg`` is the case of a constant ``Cl = 1/reg``.  For a posterior
    draw see :func:`constrained_realization`.

    Parameters
    ----------
    maps : the observed map (RING order; ``(Npix,)`` spin 0, ``(2, Npix)`` spin > 0).
    signal_cl : the signal power spectrum, ``(lmax+1,)`` for spin 0, or ``(C_EE, C_BB)``
        (two ``(lmax+1,)`` arrays) for spin > 0; the convention of :func:`jht.diff.bandpower`
        / ``healpy.alm2cl``.
    inv_noise : the per-pixel inverse noise ``N^-1`` (``(Npix,)``, mask folded in).  If
        omitted, the weight is ``mask * W`` (as in :func:`deconvolve`), and ``mask`` is
        required.
    mask, use_weights : the fallback weighting, as in :func:`deconvolve`.
    max_iter, tol : CG budget and relative residual tolerance.
    x0 : optional warm-start a_lm.
    precond : a :class:`WienerPreconditioner` from :func:`wiener_preconditioner` built
        for the same ``inv_noise`` / ``mask``, ``signal_cl``, ``lmax`` and ``spin``.  It
        changes the iteration count, not the solution.
    return_info : also return a :class:`SolveInfo` (iterations, final relative
        residual), the only way to see that ``max_iter`` was hit unconverged.

    With neither ``precond`` nor ``return_info`` the solve is stock
    :func:`jax.scipy.sparse.linalg.cg`; otherwise it is jht's preconditioned CG under the
    same implicit-gradient rule.  Returns the Wiener-mean a_lm (``(K,)`` spin-0,
    ``(2,K)`` spin > 0), or ``(a_lm, SolveInfo)`` with ``return_info``.
    """
    w_pix = _weight_pix(nside, spin, inv_noise=inv_noise, mask=mask, use_weights=use_weights)
    pw = _prior_sqrt(signal_cl, lmax, spin)
    b_y = pw * _rhs_x(maps, w_pix, nside, lmax, spin)

    def a_op(y: jax.Array) -> jax.Array:
        return _whitened_op(y, w_pix, pw, nside, lmax, spin)

    y_init = None if x0 is None else _whiten_x0(x0, pw, lmax, spin)
    if precond is None and not return_info:
        y_sol, _ = cg(a_op, b_y, x0=y_init, tol=tol, maxiter=max_iter)
        return real_to_alm(pw * y_sol, lmax, spin)
    y_sol, info = _solve(a_op, b_y, _precond_fn(precond, lmax, spin), y_init, tol, max_iter)
    alm = real_to_alm(pw * y_sol, lmax, spin)
    return (alm, info) if return_info else alm


def constrained_realization(
    maps,
    signal_cl,
    nside: int,
    lmax: int,
    key,
    spin: int = 0,
    *,
    inv_noise=None,
    mask=None,
    max_iter: int = 200,
    tol: float = 1e-8,
    use_weights: bool = True,
    x0=None,
    precond: WienerPreconditioner | None = None,
    return_info: bool = False,
):
    """One posterior draw ``a ~ N(a_wiener, (S^T N^-1 S + C^-1)^-1)`` (a constrained realization).

    The system of :func:`wiener`, in the same prior-whitened coordinates ``x = P y``,
    ``P = diag(sqrt(Cl))``, with a random source added to the right-hand side::

        y_sample = (P A_x P + I)^-1 (P (b_x + s1) + xi_phys),
        s1 = T S^T(sqrt(N^-1) w1),

    with ``w1 ~ N(0, I)`` in pixel space and ``xi ~ N(0, I)`` in x-space, restricted to the
    ``Cl > 0`` modes (the draw is exactly 0 on the pinned modes).  ``Cov(P s1 + xi_phys) =
    P A_x P + I`` on those modes, because ``T S^T`` is the Euclidean transpose of
    ``S T^-1``; so ``x = P y`` has mean ``a_wiener`` and covariance ``(A_x + D)^-1``, the
    posterior.  ``key`` is a ``jax.random`` PRNG key; one call returns one draw.

    Parameters (including ``precond`` / ``return_info``) mirror :func:`wiener`.  Returns
    a posterior a_lm sample, or ``(sample, SolveInfo)`` with ``return_info``.

    .. note::
       The draw follows the posterior only when ``inv_noise`` is given: the source
       ``s1 = T S^T(sqrt(w_pix) * omega)`` has covariance ``A_x`` only if ``w_pix`` is the
       inverse-noise weight.  With ``mask`` alone, ``sqrt(mask * W)`` stands in for a noise
       model and the draw's covariance is not the posterior.
    """
    w_pix = _weight_pix(nside, spin, inv_noise=inv_noise, mask=mask, use_weights=use_weights)
    pw = _prior_sqrt(signal_cl, lmax, spin)
    b_x = _rhs_x(maps, w_pix, nside, lmax, spin)

    npix = 12 * nside * nside
    omega_shape = (npix,) if spin == 0 else (2, npix)
    k1, k2 = jax.random.split(key)
    omega1 = jax.random.normal(k1, omega_shape, dtype=b_x.dtype)
    s1 = alm_to_real(adjoint_synthesis(jnp.sqrt(w_pix) * omega1, nside, lmax, spin), lmax, spin)
    xi = jax.random.normal(k2, (n_dof(lmax, spin),), dtype=b_x.dtype)
    rhs = pw * (b_x + s1) + jnp.where(pw > 0, xi, 0.0)

    def a_op(y: jax.Array) -> jax.Array:
        return _whitened_op(y, w_pix, pw, nside, lmax, spin)

    y_init = None if x0 is None else _whiten_x0(x0, pw, lmax, spin)
    if precond is None and not return_info:
        y_sol, _ = cg(a_op, rhs, x0=y_init, tol=tol, maxiter=max_iter)
        return real_to_alm(pw * y_sol, lmax, spin)
    y_sol, info = _solve(a_op, rhs, _precond_fn(precond, lmax, spin), y_init, tol, max_iter)
    sample = real_to_alm(pw * y_sol, lmax, spin)
    return (sample, info) if return_info else sample
