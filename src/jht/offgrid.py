"""Off-grid spherical harmonic synthesis and its adjoint, spin 0-3.

``synthesis_general`` evaluates a band-limited field at arbitrary points ``(theta, phi)``;
``adjoint_synthesis_general`` is its exact transpose (the counterparts of ducc0's
functions of the same names). The two-stage interface splits them at the NUFFT's
oversampled grid: ``sky_to_grid`` / ``grid_to_sky`` (point-independent) and
``grid_to_points`` / ``points_to_grid`` on a point set fixed once by ``prepare_points``.

Algorithm (ducc0's ``sphere_interpol``): the Legendre step evaluates the per-m
coefficients on a Clenshaw-Curtis (CC) theta grid (the on-grid half-grid contraction over
the north half, reflected to the south); the theta pass extends each m row to the
double-Fourier sphere, FFTs, deconvolves by the kernel, zero-pads to the oversampled period
and inverse-FFTs, keeping the rows over ``[0, pi]`` plus a margin; the phi pass deconvolves
and inverse-FFTs each row (c2r for spin 0); the ES-kernel stencil (:mod:`jht._nufft`)
reads the grid at the points. The adjoint runs the transposed steps in reverse.

Conventions are the on-grid ones (healpy m-major triangular a_lm, orthonormal Y, the
``(2 - delta_m0)`` metric, the E,B <-> Q,U sign; :mod:`jht.healpix`); the -spin channel
carries ``(-1)^s``. Accuracy is set by the NUFFT ``epsilon`` (default 1e-10), not the
on-grid tolerance. Both the a_lm gradient (native AD == ``G * conj(adjoint)``) and the
gradient with respect to the pointing (``d field / d loc``) are exact under JAX's native
autodiff.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import _backend, _nufft
from ._nufft import NufftPlan, PreparedPoints, _next_size, nufft_plan
from ._native_legendre import adjoint_legs, synth_legs
from ._recursion import RecursionPlan, build_recursion_plan, get_ell_block
from .healpix import _tri_dense_maps, alm_metric_weight, alm_size

TWO_PI = 2.0 * np.pi


class _OffgridPrep(NamedTuple):
    """Static (host-side) tables of the off-grid transform at ``(lmax, spin, epsilon)``."""

    lmax: int
    spin: int
    epsilon: float
    ncomp: int  # 1 (spin-0) or 2 (spin>0)
    ntheta_s: int
    ntheta_d: int
    x_cc: np.ndarray  # cos(theta) at the Clenshaw-Curtis rings (n_theta_s,)
    t_half: int  # north-half rings, incl. the equator ring when n_theta_s is odd
    plan_pos: RecursionPlan  # +spin recursion plan at the north-half CC rings
    plan_neg: RecursionPlan  # -spin recursion plan (== plan_pos for spin 0)
    sign_mpos: np.ndarray  # (lmax+1, 1) (-1)^m, m = 0..lmax: the south reflection parity
    nplan: NufftPlan  # the windowed NUFFT plan (rows k0 .. k0 + nr - 1 of the theta period)
    row_sign: np.ndarray  # (R,) DFS parity (-1)^m (-1)^s of each m row
    row_scale: np.ndarray  # (R,) 1 / corr_m of each m row (the phi deconvolution)
    theta_scale: np.ndarray  # (ntheta_d,) 1 / (ntheta_d corr_k), theta modes in FFT order
    phi_weight: np.ndarray  # (lmax+1,) spin 0: the c2r transpose weight, 1 at m = 0, else 2
    gather: np.ndarray  # tri<->dense index maps
    valid: np.ndarray
    pack: np.ndarray  # dense.ravel() -> tri gather index (dense_to_tri)
    gmetric: np.ndarray  # (alm_size,) the (2 - delta_m0) weight


# The m rows of the theta pass: m = 0..lmax for spin 0 (a real field: the phi pass is c2r);
# m = -lmax..lmax for spin > 0 (the -m rows are the conjugated -spin channel).


@lru_cache(maxsize=None)
def _prepare(lmax: int, spin: int, epsilon: float) -> _OffgridPrep:
    if spin not in (0, 1, 2, 3):
        raise NotImplementedError(f"spin={spin} unsupported (0, 1, 2, 3)")
    # lru_cache => warns once per (lmax, spin, epsilon); getattr: the attr is dynamic (mypy)
    if not getattr(jax.config, "jax_enable_x64", True):
        warnings.warn(
            "jht: jax_enable_x64 is OFF -- the off-grid transforms will silently run in "
            "float32, far below the requested NUFFT epsilon. Enable it before creating "
            'any array: jax.config.update("jax_enable_x64", True).',
            stacklevel=2,
        )
    ntheta_s = _next_size(lmax + 1) + 1  # CC rings on [0, pi], incl. both poles
    theta_cc = np.arange(ntheta_s) * np.pi / (ntheta_s - 1)
    x_cc = np.cos(theta_cc)
    # The CC grid is reflection-symmetric (ring i <-> ntheta_s-1-i): the recursion runs over
    # the north half (+ equator) only; see _recursion "North/South (equatorial) symmetry".
    t_half = (ntheta_s + 1) // 2
    # 1 -+ cos(theta) from theta itself, for the recursion's seeds near the pole
    half = theta_cc[:t_half] / 2.0
    vers = (2.0 * np.sin(half) ** 2, 2.0 * np.cos(half) ** 2)
    plan_pos = build_recursion_plan(x_cc[:t_half], spin, lmax, vers)
    plan_neg = plan_pos if spin == 0 else build_recursion_plan(x_cc[:t_half], -spin, lmax, vers)
    ntheta_d = 2 * ntheta_s - 2  # DFS period
    nplan = nufft_plan(ntheta_d, 2 * lmax + 1, epsilon, True)
    mrows = np.arange(lmax + 1) if spin == 0 else np.arange(-lmax, lmax + 1)
    row_sign = ((-1.0) ** np.abs(mrows)) * ((-1.0) ** spin)
    row_scale = 1.0 / nplan.corr_m[mrows + lmax]  # corr_m over centered m = -lmax..lmax
    kfft = np.fft.fftfreq(ntheta_d, 1.0 / ntheta_d).astype(np.int64)  # k in FFT order
    theta_scale = 1.0 / (ntheta_d * nplan.corr_k[kfft + ntheta_d // 2])
    phi_weight = np.where(np.arange(lmax + 1) == 0, 1.0, 2.0)
    gather, valid, pack = _tri_dense_maps(lmax)
    return _OffgridPrep(
        lmax, spin, epsilon, 1 if spin == 0 else 2, ntheta_s, ntheta_d, x_cc, t_half,
        plan_pos, plan_neg, ((-1.0) ** np.arange(lmax + 1))[:, None], nplan,
        row_sign, row_scale, theta_scale, phi_weight,
        gather, valid, pack, alm_metric_weight(lmax),
    )


def _tri_to_dense(p: _OffgridPrep, alm):
    return jnp.where(jnp.asarray(p.valid), jnp.asarray(alm)[jnp.asarray(p.gather)], 0.0 + 0.0j)


def _dense_to_tri(p: _OffgridPrep, dense):
    return dense.ravel()[jnp.asarray(p.pack)]  # gather, not scatter (fp64 GPU; see healpix)


def _channels(p: _OffgridPrep, alm):
    """alm -> dense inputs ``(alpha, beta)`` of the +spin / -spin Legendre channels.

    Spin 0: one real field; both channels are the a_lm. Spin s > 0: ``alpha = -(aE + i aB)``,
    ``beta = -(-1)^s (aE - i aB)``.
    """
    if p.spin == 0:
        d = _tri_to_dense(p, alm)
        return d, d
    aE, aB = _tri_to_dense(p, alm[0]), _tri_to_dense(p, alm[1])
    s_sign = (-1.0) ** p.spin  # the -spin channel carries (-1)^s (hidden for even spin)
    return -(aE + 1j * aB), -s_sign * (aE - 1j * aB)


def _channels_adjoint(p: _OffgridPrep, p_cot, n_cot):
    """Transpose of :func:`_channels`: (alpha_cot, beta_cot) dense -> alm cotangent."""
    if p.spin == 0:
        return _dense_to_tri(p, p_cot + n_cot)
    # (aE, aB) -> (-(aE + i aB), -s (aE - i aB)), s = (-1)^spin, has Hermitian adjoint
    #   aE_cot = -(p_cot + s n_cot),  aB_cot = i (p_cot - s n_cot).
    s_sign = (-1.0) ** p.spin
    aE = _dense_to_tri(p, -(p_cot + s_sign * n_cot))
    aB = _dense_to_tri(p, 1j * (p_cot - s_sign * n_cot))
    return jnp.stack([aE, aB])


def _half_to_full(p: _OffgridPrep, north, south):
    """North-half ``(M, t_half)`` values and south sums -> ``(M, ntheta_s)`` over the CC grid.

    ``south[:, i]`` is the value at the mirror ``ntheta_s-1-i`` of ring ``i`` before the
    ``(-1)^m`` factor; rings ``i < ntheta_s // 2`` have a distinct mirror (slices, no scatter).
    """
    tail = (jnp.asarray(p.sign_mpos) * south[:, : p.ntheta_s // 2])[:, ::-1]
    return jnp.concatenate([north, tail], axis=1)


def _fold_south(p: _OffgridPrep, V):
    """Transpose of :func:`_half_to_full`: ``(M, ntheta_s)`` -> north ``(M, t_half)`` and the
    reflected south with the ``(-1)^m`` factor (zero at an equator ring)."""
    south = V[:, p.t_half :][:, ::-1]
    pad = jnp.zeros((V.shape[0], p.t_half - p.ntheta_s // 2), dtype=V.dtype)
    return V[:, : p.t_half], jnp.asarray(p.sign_mpos) * jnp.concatenate([south, pad], axis=1)


# --------------------------------------------------------------------------- #
# harmonic stage: alm <-> the half-grid Legendre output ("legs")
# --------------------------------------------------------------------------- #
def _alm_to_legs(p: _OffgridPrep, alm):
    """alm -> legs ``(nch, 2, lmax + 1, t_half)``: per channel (+spin; -spin for spin > 0)
    the north-half values and south sums of the per-m coefficients at the CC rings."""
    a, b = _channels(p, alm)
    x = jnp.asarray(p.x_cc[: p.t_half])
    nat = _backend.use_native_legendre("the off-grid harmonic stage")
    return synth_legs(p.plan_pos, p.plan_neg, x, a, b, get_ell_block(), native=nat)


def _legs_to_alm(p: _OffgridPrep, V):
    """Hermitian transpose of :func:`_alm_to_legs` (raw, no metric)."""
    x = jnp.asarray(p.x_cc[: p.t_half])
    nat = _backend.use_native_legendre("the off-grid harmonic stage")
    d = adjoint_legs(p.plan_pos, p.plan_neg, x, V, get_ell_block(), native=nat)
    if p.spin == 0:
        return _dense_to_tri(p, d[0])
    return _channels_adjoint(p, d[0], d[1])


def _alm_to_cc(p: _OffgridPrep, alm):
    """alm -> ``(Cpos, Cneg)``: the +spin / -spin per-m coefficients ``(lmax + 1,
    ntheta_s)`` on all CC rings (``Cneg is Cpos`` for spin 0)."""
    legs = _alm_to_legs(p, alm)
    Cpos = _half_to_full(p, legs[0, 0], legs[0, 1])
    return Cpos, (Cpos if p.spin == 0 else _half_to_full(p, legs[1, 0], legs[1, 1]))


def _cc_to_alm(p: _OffgridPrep, Cpos_cot, Cneg_cot=None):
    """Hermitian transpose of :func:`_alm_to_cc` (raw, no metric). Spin 0 takes one
    cotangent, the two channels' sum (they share the recursion)."""
    chans = [Cpos_cot] if p.spin == 0 else [Cpos_cot, Cneg_cot]
    return _legs_to_alm(p, jnp.stack([jnp.stack(_fold_south(p, c)) for c in chans]))


# --------------------------------------------------------------------------- #
# grid stage: per-m CC coefficients <-> the windowed oversampled grid (JAX)
# --------------------------------------------------------------------------- #
def _cc_rows(p: _OffgridPrep, Cpos, Cneg):
    """The theta pass's m rows ``(R, ntheta_s)``: ``Cpos`` (spin 0), or ``m = -lmax..lmax``
    with ``conj(Cneg)`` at ``m < 0``."""
    if p.spin == 0:
        return Cpos
    return jnp.concatenate([jnp.conj(Cneg[1:][::-1]), Cpos], axis=0)


def _cc_rows_adjoint(p: _OffgridPrep, rows):
    """Transpose of :func:`_cc_rows` -> ``(Cpos_cot, Cneg_cot)`` (``Cneg_cot`` None for spin 0)."""
    if p.spin == 0:
        return rows, None
    lmax = p.lmax
    Cneg_cot = jnp.concatenate(
        [jnp.zeros((1, rows.shape[1]), rows.dtype), jnp.conj(rows[:lmax][::-1])], axis=0)
    return rows[lmax:], Cneg_cot


def _window(plan: NufftPlan, T):
    """Rows ``k0 .. k0 + nr - 1`` (modulo ``nk``) of the period, along the last axis."""
    s = plan.k0 % plan.nk
    reps = -(-(s + plan.nr) // plan.nk)
    if reps > 1:
        T = jnp.concatenate([T] * reps, axis=-1)
    return T[..., s : s + plan.nr]


def _window_adjoint(plan: NufftPlan, U):
    """Transpose of :func:`_window`: window rows added back onto the period."""
    s = plan.k0 % plan.nk
    reps = -(-(s + plan.nr) // plan.nk)
    U = jnp.pad(U, [(0, 0)] * (U.ndim - 1) + [(s, reps * plan.nk - s - plan.nr)])
    return U.reshape(U.shape[:-1] + (reps, plan.nk)).sum(axis=-2)


def _theta_pass(p: _OffgridPrep, rows):
    """m rows on the CC rings ``(R, ntheta_s)`` -> the window rows ``(R, nr)``, deconvolved
    in theta and phi: DFS extension, FFT, deconvolution, zero padding to the oversampled
    period, unnormalized inverse FFT."""
    plan, ns, nd = p.nplan, p.ntheta_s, p.ntheta_d
    south = jnp.asarray(p.row_sign)[:, None] * rows[:, ns - 2 : 0 : -1]
    D = jnp.concatenate([rows, south], axis=1)  # (R, ntheta_d): theta in [0, 2 pi)
    scale = jnp.asarray(p.theta_scale)[None, :] * jnp.asarray(p.row_scale)[:, None]
    X = jnp.fft.fft(D, axis=-1) * scale
    h = nd // 2
    Y = jnp.concatenate([X[:, :h], jnp.zeros((X.shape[0], plan.nk - nd), X.dtype), X[:, h:]], 1)
    return _window(plan, jnp.fft.ifft(Y, axis=-1) * plan.nk)


def _theta_pass_adjoint(p: _OffgridPrep, U):
    """Hermitian transpose of :func:`_theta_pass`: ``(R, nr)`` -> ``(R, ntheta_s)``."""
    plan, ns, nd = p.nplan, p.ntheta_s, p.ntheta_d
    Y = jnp.fft.fft(_window_adjoint(plan, U), axis=-1)
    h = nd // 2
    scale = jnp.asarray(p.theta_scale)[None, :] * jnp.asarray(p.row_scale)[:, None]
    X = jnp.concatenate([Y[:, :h], Y[:, plan.nk - h :]], axis=1) * scale
    D = jnp.fft.ifft(X, axis=-1) * nd
    south = jnp.asarray(p.row_sign)[:, None] * D[:, ns:]
    return D[:, :ns] + jnp.pad(south[:, ::-1], ((0, 0), (1, 1)))


def _phi_pass(p: _OffgridPrep, X):
    """Window rows ``(R, nr)`` -> the grid ``(nr, nm)``: per grid row, the m coefficients at
    their FFT positions and an unnormalized inverse FFT (c2r for spin 0)."""
    lmax, nm = p.lmax, p.nplan.nm
    Xt = X.T
    if p.spin == 0:
        Xt = jnp.pad(Xt, ((0, 0), (0, nm // 2 + 1 - (lmax + 1))))
        return jnp.fft.irfft(Xt, n=nm, axis=-1) * nm
    gap = jnp.zeros((Xt.shape[0], nm - (2 * lmax + 1)), Xt.dtype)
    return jnp.fft.ifft(jnp.concatenate([Xt[:, lmax:], gap, Xt[:, :lmax]], axis=1), axis=-1) * nm


def _phi_pass_adjoint(p: _OffgridPrep, g):
    """Transpose of :func:`_phi_pass` (``Re`` pairing): grid -> ``(R, nr)``."""
    lmax, nm = p.lmax, p.nplan.nm
    if p.spin == 0:
        return (jnp.fft.rfft(g, axis=-1)[:, : lmax + 1] * jnp.asarray(p.phi_weight)).T
    F = jnp.fft.fft(g, axis=-1)
    return jnp.concatenate([F[:, nm - lmax :], F[:, : lmax + 1]], axis=1).T


def _legs_to_grid_jax(p: _OffgridPrep, legs):
    """Legs ``(nch, 2, M, t_half)`` -> the grid ``(nr, nm)``: CC rows, theta pass, phi pass."""
    Cpos = _half_to_full(p, legs[0, 0], legs[0, 1])
    Cneg = Cpos if p.spin == 0 else _half_to_full(p, legs[1, 0], legs[1, 1])
    return _phi_pass(p, _theta_pass(p, _cc_rows(p, Cpos, Cneg)))


def _grid_to_legs_jax(p: _OffgridPrep, g):
    """Hermitian transpose of :func:`_legs_to_grid_jax`."""
    Cpos_cot, Cneg_cot = _cc_rows_adjoint(p, _theta_pass_adjoint(p, _phi_pass_adjoint(p, g)))
    chans = [Cpos_cot] if p.spin == 0 else [Cpos_cot, Cneg_cot]
    return jnp.stack([jnp.stack(_fold_south(p, c)) for c in chans])


def _legs_to_grid(p: _OffgridPrep, legs):
    """:func:`_legs_to_grid_jax`, by the native kernel on CPU when the backend selects it."""
    if _backend.use_native_grid("the off-grid grid stage", legs):
        from . import _native_grid

        return _native_grid.legs_to_grid(legs, lmax=p.lmax, spin=p.spin, epsilon=p.epsilon)
    return _legs_to_grid_jax(p, legs)


def _grid_to_legs(p: _OffgridPrep, g):
    """:func:`_grid_to_legs_jax`, by the native kernel on CPU when the backend selects it."""
    if _backend.use_native_grid("the off-grid grid stage", g):
        from . import _native_grid

        return _native_grid.grid_to_legs(g, lmax=p.lmax, spin=p.spin, epsilon=p.epsilon)
    return _grid_to_legs_jax(p, g)


def _sky_to_grid(p: _OffgridPrep, alm):
    """alm -> the windowed oversampled grid ``(nr, nm)``."""
    return _legs_to_grid(p, _alm_to_legs(p, alm))


def _grid_to_sky(p: _OffgridPrep, g):
    """Raw Hermitian transpose of :func:`_sky_to_grid` (no metric)."""
    return _legs_to_alm(p, _grid_to_legs(p, g))


def _check_alm(alm, lmax: int, spin: int):
    """``alm`` as an array; raises ``ValueError`` unless its shape matches ``(lmax, spin)``."""
    alm = jnp.asarray(alm)
    expect = (alm_size(lmax),) if spin == 0 else (2, alm_size(lmax))
    if alm.shape != expect:
        raise ValueError(
            f"alm shape {alm.shape} != expected {expect} for lmax={lmax}, spin={spin} "
            "(a wrong-size alm would otherwise be silently clamped by the gather)"
        )
    return alm


# --------------------------------------------------------------------------- #
# public transforms
# --------------------------------------------------------------------------- #
def synthesis_general(alm, loc, *, spin: int = 0, lmax: int, epsilon: float = 1e-10):
    """``a_lm -> field`` at arbitrary points ``loc`` (the off-grid synthesis).

    Parameters
    ----------
    alm : complex array
        healpy-packed coefficients: ``(alm_size(lmax),)`` for ``spin=0``;
        ``(2, alm_size(lmax))`` (E, B) for ``spin > 0``.  Another shape raises ``ValueError``.
    loc : real array ``(npts, 2)``
        ``loc[:,0] = theta``, the colatitude in ``[0, pi]`` (the grid's margin is accepted
        beyond each pole: theta in ``(-2 dk, pi + dk]``, ``dk = 2 pi / nk`` the oversampled
        grid cell); ``loc[:,1] = phi``, any finite real (periodic; within 2^30 grid cells
        of 0).  A theta outside, or a non-finite phi, raises ``ValueError`` when ``loc`` is
        concrete and makes the whole output NaN under a trace.
    spin : int
        0, 1, 2 or 3 (others raise ``NotImplementedError``); 0 for a scalar field, 2 for
        polarization Q, U.
    lmax : int
    epsilon : float
        NUFFT accuracy (default 1e-10); selects the kernel width.

    Returns
    -------
    field : real array ``(npts,)`` for ``spin=0``, or ``(2, npts)`` (Q, U) for ``spin > 0``.
    """
    p = _prepare(lmax, spin, epsilon)
    loc = jnp.asarray(loc)
    if loc.ndim != 2 or loc.shape[-1] != 2:
        raise ValueError(f"loc must have shape (npts, 2) [theta, phi]; got {loc.shape}")
    alm = _check_alm(alm, lmax, spin)
    theta, phi = loc[:, 0], loc[:, 1]
    ok = _loc_ok(p.nplan, theta, phi)
    field = _nufft._interp_points(p.nplan, _sky_to_grid(p, alm), theta, phi)
    if p.spin:
        field = jnp.stack([jnp.real(field), jnp.imag(field)])  # (Q, U)
    return _poison(field, ok)


def adjoint_synthesis_general(field, loc, *, spin: int = 0, lmax: int, epsilon: float = 1e-10):
    """Exact transpose of :func:`synthesis_general` (``field -> a_lm``).

    Satisfies ``<S_g a, v>_pts == <a, S_g^T v>_G`` with the ``(2 - delta_m0)`` metric
    ``G``, the convention of the on-grid :func:`jht.healpix.adjoint_synthesis`.  ``field``
    is real, ``(npts,)`` for ``spin=0`` or ``(2, npts)`` (Q, U) for ``spin > 0`` (a complex
    field raises ``TypeError``, another shape ``ValueError``); ``loc``, ``spin``, ``lmax``
    and ``epsilon`` as in :func:`synthesis_general`.  Returns the a_lm, shaped as
    :func:`synthesis_general` takes them.
    """
    p = _prepare(lmax, spin, epsilon)
    loc = jnp.asarray(loc)
    if loc.ndim != 2 or loc.shape[-1] != 2:
        raise ValueError(f"loc must have shape (npts, 2) [theta, phi]; got {loc.shape}")
    field = jnp.asarray(field)
    if jnp.iscomplexobj(field):
        raise TypeError(
            "field must be real ((npts,) for spin=0; (2, npts) real Q/U planes for spin>0); "
            "a complex field would be silently mis-folded"
        )
    npts = loc.shape[0]
    expect = (npts,) if spin == 0 else (2, npts)
    if field.shape != expect:
        raise ValueError(f"field shape {field.shape} != expected {expect} for {npts} points")
    theta, phi = loc[:, 0], loc[:, 1]
    ok = _loc_ok(p.nplan, theta, phi)
    # transpose of the (Re) / (Re, Im) field reduction; spin-0 spreads a real grid
    fc = field if p.spin == 0 else (field[0] + 1j * field[1])
    g = _nufft._spread_points(p.nplan, fc, theta, phi)
    # _grid_to_sky is the raw Hermitian transpose; the adjoint in the (2 - delta_m0) metric
    # divides by G (the m < 0 modes are implicit).
    return _poison(_grid_to_sky(p, g) / jnp.asarray(p.gmetric), ok)


# --------------------------------------------------------------------------- #
# two-stage interface: sky <-> NUFFT grid <-> points
# --------------------------------------------------------------------------- #
DEFAULT_GROUP_SIZE = 16


def offgrid_grid_shape(lmax: int, epsilon: float = 1e-10) -> tuple[int, int]:
    """Shape ``(nr, nm)`` of the oversampled NUFFT grid used at ``(lmax, epsilon)``: ``nm``
    phi samples on ``[0, 2 pi)`` by ``nr`` theta rows, spaced ``2 pi / nk`` from ``-(W/2 + 1)``
    cells north of theta = 0 to ``W/2`` cells south of theta = pi (``nk`` the oversampled
    double-Fourier-sphere period, ``W`` the kernel width)."""
    plan = _prepare(lmax, 0, epsilon).nplan
    return plan.nr, plan.nm


def _loc_ok(plan: NufftPlan, theta, phi):
    """Point check: None when every point is usable (theta in the grid window, phi finite and
    within the stencil's range, ``_nufft.coord_ok``); under a trace, a traced scalar, False
    if any point is not. A concrete unusable point raises ``ValueError``."""
    inside = _nufft.in_window(plan, theta)
    usable = _nufft.coord_ok(phi, plan.nm)
    ok = jnp.all(inside & usable)
    try:
        concrete = bool(ok)
    except jax.errors.ConcretizationTypeError:
        return ok
    if not concrete:
        n_theta = int(np.sum(~np.asarray(inside)))
        if n_theta:
            raise ValueError(f"{n_theta} of {theta.shape[0]} points have theta outside "
                             "[0, pi] (beyond the grid's margin)")
        raise ValueError(f"{int(np.sum(~np.asarray(usable)))} of {theta.shape[0]} points have "
                         "a non-finite phi or one beyond 2^30 grid cells from 0")
    return None


def prepare_points(
    loc, *, lmax: int, epsilon: float = 1e-10, store_weights: bool = False,
    group_size: int | None = None,
) -> PreparedPoints:
    """Prepare a point set for :func:`grid_to_points` / :func:`points_to_grid`.

    Runs on the host (NumPy), once per point set, outside ``jax.jit`` (a traced ``loc``
    raises ``TypeError``).  Fixes each point's NUFFT stencil cell and groups the points by
    cell, so the spread writes one ``(W, W)`` block per group instead of one per point.
    Valid for every spin at this ``(lmax, epsilon)``.

    Parameters
    ----------
    loc : ``(npts, 2)`` real, ``[theta, phi]`` as in :func:`synthesis_general` (a theta
        outside ``[0, pi]`` raises).
    lmax, epsilon : the transform the points will be used with.
    store_weights : keep the kernel weights (``2 W`` float64 per point, 224 B at the
        default epsilon) so calls need no ``loc``.  Calls without ``loc`` carry no
        gradient with respect to the pointing.
    group_size : the largest group (default 16).  Cells with fewer points use groups
        of the next power of two, so sparse and dense sets both pad less than 2x.

    The returned :class:`PreparedPoints` is a pytree; pass it into compiled functions
    as an argument.
    """
    if isinstance(loc, jax.core.Tracer):
        raise TypeError("prepare_points runs on the host: call it outside jax.jit / grad")
    loc = np.asarray(loc, dtype=np.float64)
    if loc.ndim != 2 or loc.shape[-1] != 2:
        raise ValueError(f"loc must have shape (npts, 2) [theta, phi]; got {loc.shape}")
    p = _prepare(lmax, 0, epsilon)
    _loc_ok(p.nplan, loc[:, 0], loc[:, 1])
    return _nufft.prepare_points_plan(
        (p.ntheta_d, 2 * lmax + 1, epsilon, True), loc[:, 0], loc[:, 1],
        group_size=DEFAULT_GROUP_SIZE if group_size is None else int(group_size),
        store_weights=store_weights,
    )


def _check_points(points) -> NufftPlan:
    """The NUFFT plan of ``points``; raises ``TypeError`` unless they are PreparedPoints."""
    if not isinstance(points, PreparedPoints):
        raise TypeError(f"points must come from prepare_points; got {type(points).__name__}")
    return points.plan


def _point_loc(points: PreparedPoints, plan: NufftPlan, loc):
    """``(x, y, ok)`` from ``loc``, ``ok`` a scalar (False if a point left its prepared
    cell) or None when known true.  A concrete stale ``loc`` raises."""
    loc = jnp.asarray(loc)
    if loc.shape != (points.npts, 2):
        raise ValueError(f"loc must have shape ({points.npts}, 2) [theta, phi]; got {loc.shape}")
    x, y = loc[:, 0], loc[:, 1]
    bk, bm = points.base[:, 0], points.base[:, 1]
    inside = (_nufft._in_prepared_cell(x, bk, plan.nk, plan.W)
              & _nufft._in_prepared_cell(y, bm, plan.nm, plan.W))
    ok = jnp.all(inside)
    try:
        concrete = bool(ok)
    except jax.errors.ConcretizationTypeError:  # traced: poison the output instead
        concrete = None
    if concrete is False:
        raise ValueError(
            f"{int(np.sum(~np.asarray(inside)))} of {points.npts} points are outside the "
            "grid cells they were prepared in: call prepare_points with the new loc"
        )
    return x, y, (None if concrete else ok)


def _point_weights(points: PreparedPoints, plan: NufftPlan, loc):
    """Kernel weights ``(wk, wm)`` and ``ok`` (see :func:`_point_loc`).

    With ``loc`` the weights are recomputed at the prepared bases (differentiable in
    ``loc``); without, the stored weights are used.
    """
    if loc is None:
        _require_stored(points)
        return points.wk, points.wm, None
    x, y, ok = _point_loc(points, plan, loc)
    return _prepared_weights(points, plan, x, y) + (ok,)


def _prepared_weights(points: PreparedPoints, plan: NufftPlan, x, y):
    """Kernel weights ``(wk, wm)`` at coordinates ``x, y`` on the prepared stencil bases."""
    bk, bm = points.base[:, 0], points.base[:, 1]
    wk = _nufft._weights_from_base(x, bk, plan.nk, plan.W, plan.beta_k)
    wm = _nufft._weights_from_base(y, bm, plan.nm, plan.W, plan.beta_m)
    return wk, wm


def _require_stored(points: PreparedPoints) -> None:
    """A call without ``loc`` needs stored weights (an input error under any backend)."""
    if not points.stores_weights:
        raise ValueError("loc is required: these points were prepared without store_weights=True")


def _native_prepared(what: str, points: PreparedPoints, plan: NufftPlan, data, loc) -> bool:
    """Whether a prepared-point call takes the native branch: it needs ``loc``."""
    if loc is None:
        _require_stored(points)
        _backend.refuse(f"{what} without loc (stored weights)")
        return False
    return _backend.use_native(what, plan, data, jnp.asarray(loc))


def _poison(out, ok):
    """``out``, or all NaN if the traced scalar ``ok`` is False (``ok`` None: no check)."""
    return out if ok is None else jnp.where(ok, out, jnp.nan)


def _check_grid(grid, plan: NufftPlan, spin: int):
    """``grid`` as an array; raises unless it has the plan's shape (and is real for spin 0)."""
    grid = jnp.asarray(grid)
    if grid.shape != (plan.nr, plan.nm):
        raise ValueError(f"grid must have shape ({plan.nr}, {plan.nm}); got {grid.shape}")
    if spin == 0 and jnp.iscomplexobj(grid):
        raise TypeError("the spin-0 grid is real; got a complex array")
    return grid


def sky_to_grid(alm, *, spin: int = 0, lmax: int, epsilon: float = 1e-10):
    """``a_lm`` -> the oversampled NUFFT grid (the point-independent half of
    :func:`synthesis_general`).

    Legendre step, then the theta and phi passes (double-Fourier-sphere extension, kernel
    deconvolution, inverse FFTs). Returns ``offgrid_grid_shape(lmax, epsilon)``, real
    float64 for ``spin=0`` and complex128 for ``spin>0``; :func:`grid_to_points` evaluates
    it at a point set.  The grid is the NUFFT's internal grid, not a HEALPix map.
    """
    p = _prepare(lmax, spin, epsilon)
    return _sky_to_grid(p, _check_alm(alm, lmax, spin))


def grid_to_sky(grid, *, spin: int = 0, lmax: int, epsilon: float = 1e-10):
    """Exact transpose of :func:`sky_to_grid`: grid -> ``a_lm``.

    Transpose in the ``(2 - delta_m0)`` metric on ``a_lm`` and the plain inner product
    ``Re sum conj(g1) g2`` on the grid, so
    ``adjoint_synthesis_general(v, loc) == grid_to_sky(points_to_grid(v, points, loc))``.
    Grids from several point sets may be summed first.
    """
    p = _prepare(lmax, spin, epsilon)
    grid = _check_grid(grid, p.nplan, spin)
    return _grid_to_sky(p, grid) / jnp.asarray(p.gmetric)


def grid_to_points(grid, points: PreparedPoints, loc=None, *, spin: int = 0):
    """Evaluate a :func:`sky_to_grid` grid at a prepared point set.

    The points must be prepared with the grid's ``lmax`` and ``epsilon``: the grid shape
    is checked, and it depends on ``lmax`` and the kernel width, so an ``epsilon`` that
    selects another kernel is detected.  ``loc`` must be the positions the points were
    prepared from (or positions still in the same NUFFT grid cells); the result is
    differentiable in it.  ``loc=None`` uses stored weights
    (``prepare_points(..., store_weights=True)``) and raises ``ValueError`` without them.
    A point outside its prepared cell raises ``ValueError`` when ``loc`` is concrete and
    turns the whole output into NaN under a trace.  Returns ``(npts,)`` for ``spin=0`` or
    ``(2, npts)`` (Q, U) otherwise, as :func:`synthesis_general`.
    """
    plan = _check_points(points)
    grid = _check_grid(grid, plan, spin)
    if _native_prepared("grid_to_points", points, plan, grid, loc):
        from . import _native

        x, y, ok = _point_loc(points, plan, loc)
        tiles = (points.tile_order, points.tile_start)  # the CUDA kernels skip their sort

        def read_jax(g, x, y):
            wk, wm = _prepared_weights(points, plan, x, y)
            return _nufft._interp_prepared(plan, g, wk, wm, points.base)

        f = jax.lax.platform_dependent(
            grid, x, y,
            **_native.stencil_branches(lambda g, x, y: _native.read(plan, g, x, y, tiles=tiles),
                                       "stencil_read"),
            default=read_jax)
    else:
        wk, wm, ok = _point_weights(points, plan, loc)
        f = _nufft._interp_prepared(plan, grid, wk, wm, points.base)
    out = f if spin == 0 else jnp.stack([jnp.real(f), jnp.imag(f)])
    return _poison(out, ok)


def points_to_grid(field, points: PreparedPoints, loc=None, *, spin: int = 0):
    """Exact transpose of :func:`grid_to_points`: spread point values onto the grid.

    ``field`` is real, ``(npts,)`` for ``spin=0`` or ``(2, npts)`` otherwise (a complex
    field raises ``TypeError``).  Returns the grid (real for ``spin=0``); grids from several
    point sets add before one :func:`grid_to_sky`.  ``loc`` as in :func:`grid_to_points`.
    """
    plan = _check_points(points)
    field = jnp.asarray(field)
    if jnp.iscomplexobj(field):
        raise TypeError("field must be real ((npts,) for spin=0; (2, npts) for spin>0)")
    expect = (points.npts,) if spin == 0 else (2, points.npts)
    if field.shape != expect:
        raise ValueError(f"field shape {field.shape} != expected {expect}")
    v = field if spin == 0 else field[0] + 1j * field[1]
    if _native_prepared("points_to_grid", points, plan, v, loc):
        from . import _native

        x, y, ok = _point_loc(points, plan, loc)
        tiles = (points.tile_order, points.tile_start)

        def spread_jax(v, x, y):
            wk, wm = _prepared_weights(points, plan, x, y)
            return _nufft._spread_prepared(plan, v, wk, wm, points.base, points.buckets)

        g = jax.lax.platform_dependent(
            v, x, y,
            **_native.stencil_branches(
                lambda v, x, y: _native.spread(plan, v, x, y, tiles=tiles), "stencil_spread"),
            default=spread_jax)
        return _poison(g, ok)
    wk, wm, ok = _point_weights(points, plan, loc)
    return _poison(_nufft._spread_prepared(plan, v, wk, wm, points.base, points.buckets), ok)
