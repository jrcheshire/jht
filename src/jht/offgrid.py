"""Off-grid spherical harmonic synthesis -- ``synthesis_general`` / its adjoint.

Evaluate a band-limited field at *arbitrary* points (detector pointings) on the
sphere: a JAX-native, differentiable counterpart of ducc0's
``synthesis_general`` / ``adjoint_synthesis_general``.

Algorithm (matches ducc's ``sphere_interpol``): **Double-Fourier-Sphere + 2D
type-2 NUFFT**.  ``alm`` --(Legendre step at a Clenshaw-Curtis theta grid; the on-grid
half-grid contraction, run over the grid's north half and reflected)--> per-m field
coefficients --(DFS theta-extension + theta-FFT)--> 2D Fourier coefficients ``F(k,m)``
--(:mod:`jht._nufft`)--> field at the points.  The adjoint is the exact transpose
(type-1 NUFFT + transposed DFS + the half-grid adjoint contraction).

Conventions are inherited from the on-grid core (healpy m-major triangular alm,
orthonormal Y, the ``(2 - delta_m0)`` metric and the E,B<->Q,U sign -- see
:mod:`jht.healpix`).  Accuracy is a deliberately new tier set by the NUFFT
``epsilon`` (default 1e-10, matching ducc) -- *not* the on-grid 1e-13.  Both the
alm gradient (native AD == ``G*conj(adjoint)``) and the **pointing gradient**
(``d field / d loc``, the capability ducc's FFI cannot provide) are exact under
JAX's native autodiff.  spin 0, 1, 2, 3 (the -spin channel carries (-1)^s).
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import _backend, _nufft
from ._nufft import NufftPlan, PreparedPoints, _next_size, nufft2d1, nufft_plan
from ._native_legendre import adjoint_eo, adjoint_ns, synth_eo, synth_ns
from ._recursion import RecursionPlan, build_recursion_plan, get_ell_block
from .healpix import _tri_dense_maps, alm_metric_weight, alm_size

TWO_PI = 2.0 * np.pi


class _OffgridPrep(NamedTuple):
    lmax: int
    spin: int
    ncomp: int  # 1 (spin-0) or 2 (spin>0)
    ntheta_s: int
    ntheta_d: int
    x_cc: np.ndarray  # cos(theta) at the Clenshaw-Curtis rings (n_theta_s,)
    t_half: int  # north-half rings, incl. the equator ring when n_theta_s is odd
    plan_pos: RecursionPlan  # +spin recursion plan at the north-half CC rings
    plan_neg: RecursionPlan  # -spin recursion plan (== plan_pos for spin 0)
    sign_mpos: np.ndarray  # (lmax+1, 1) (-1)^m, m = 0..lmax: the south reflection parity
    nplan: NufftPlan
    sign_m: np.ndarray  # (2lmax+1,) DFS parity (-1)^m * (-1)^s over m=-lmax..lmax
    gather: np.ndarray  # tri<->dense index maps
    valid: np.ndarray
    pack: np.ndarray  # dense.ravel() -> tri gather index (dense_to_tri)
    gmetric: np.ndarray  # (alm_size,) the (2 - delta_m0) weight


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
    plan_pos = build_recursion_plan(x_cc[:t_half], spin, lmax)
    plan_neg = plan_pos if spin == 0 else build_recursion_plan(x_cc[:t_half], -spin, lmax)
    ntheta_d = 2 * ntheta_s - 2  # DFS period
    nplan = nufft_plan(ntheta_d, 2 * lmax + 1, epsilon)
    mvals = np.arange(-lmax, lmax + 1)
    sign_m = ((-1.0) ** np.abs(mvals)) * ((-1.0) ** spin)
    gather, valid, pack = _tri_dense_maps(lmax)
    return _OffgridPrep(
        lmax, spin, 1 if spin == 0 else 2, ntheta_s, ntheta_d, x_cc, t_half,
        plan_pos, plan_neg, ((-1.0) ** np.arange(lmax + 1))[:, None], nplan, sign_m,
        gather, valid, pack, alm_metric_weight(lmax),
    )


def _tri_to_dense(p: _OffgridPrep, alm):
    return jnp.where(jnp.asarray(p.valid), jnp.asarray(alm)[jnp.asarray(p.gather)], 0.0 + 0.0j)


def _dense_to_tri(p: _OffgridPrep, dense):
    return dense.ravel()[jnp.asarray(p.pack)]  # gather, not scatter (fp64 GPU; see healpix)


def _channels(p: _OffgridPrep, alm):
    """alm -> (alpha, beta) dense inputs for the +spin / -spin Legendre channels.

    spin-0: a single real field, both channels are the same a_lm.
    spin-2: the +-2 fields, ``+2a = -(aE + i aB)``, ``-2a = -(aE - i aB)``.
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
    # (aE,aB) -> (-(aE+i aB), -(-1)^s (aE-i aB)) has Hermitian adjoint
    #   aE_cot = -(p_cot + s n_cot),  aB_cot = i (p_cot - s n_cot),  s = (-1)^spin.
    s_sign = (-1.0) ** p.spin
    aE = _dense_to_tri(p, -(p_cot + s_sign * n_cot))
    aB = _dense_to_tri(p, 1j * (p_cot - s_sign * n_cot))
    return jnp.stack([aE, aB])


def _coeffs_to_Fkm(p: _OffgridPrep, Cpos, Cneg):
    """+spin / -spin per-m field coeffs (m>=0) -> DFS-extended 2D Fourier coeffs F(k,m),
    laid out ``(2 lmax + 1, ntheta_d)``: m rows, theta modes last.

    The theta FFT runs along the last axis: XLA's CPU FFT along a leading axis transposes
    around the transform, 4-20x the time; the NUFFT grid build reads this layout through
    its gather index (``theta_last``).
    """
    lmax = p.lmax
    Cfull = jnp.zeros((2 * lmax + 1, p.ntheta_s), dtype=jnp.complex128)
    Cfull = Cfull.at[lmax:].set(Cpos)  # m = 0..lmax (the +spin field)
    Cfull = Cfull.at[:lmax].set(jnp.conj(Cneg[1:][::-1]))  # m = -lmax..-1 = conj(-spin field)
    # theta in [0, pi] (north), then the DFS reflection theta_d - i of rings i = ntheta_s - 2 .. 1
    south = jnp.asarray(p.sign_m)[:, None] * Cfull[:, p.ntheta_s - 2 : 0 : -1]
    Dd = jnp.concatenate([Cfull, south], axis=1)
    return jnp.fft.fftshift(jnp.fft.fft(Dd, axis=-1), axes=-1) / p.ntheta_d


def _Fkm_to_coeffs(p: _OffgridPrep, G):
    """Hermitian adjoint of :func:`_coeffs_to_Fkm`: F(k,m) cotangent ``(2 lmax + 1,
    ntheta_d)`` -> (Cpos_cot, Cneg_cot)."""
    lmax = p.lmax
    dDd = jnp.fft.ifft(jnp.fft.ifftshift(G, axes=-1), axis=-1)  # adj of fftshift(fft)/Nd
    # rings ntheta_s - 2 .. 1 receive their DFS reflections (a padded add, no scatter)
    south = jnp.asarray(p.sign_m)[:, None] * dDd[:, p.ntheta_s :]
    dCfull = dDd[:, : p.ntheta_s] + jnp.pad(south[:, ::-1], ((0, 0), (1, 1)))  # (2lmax+1, ntheta_s)
    Cpos_cot = dCfull[lmax:]  # m = 0..lmax
    Cneg_cot = jnp.zeros((lmax + 1, p.ntheta_s), dtype=jnp.complex128)
    Cneg_cot = Cneg_cot.at[1:].set(jnp.conj(dCfull[:lmax][::-1]))  # m = 1..lmax
    return Cpos_cot, Cneg_cot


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


def _alm_to_Fkm(p: _OffgridPrep, alm):
    a, b = _channels(p, alm)
    kb = get_ell_block()
    x = jnp.asarray(p.x_cc[: p.t_half])
    nat = _backend.use_native_legendre("the off-grid harmonic stage")
    if p.spin == 0:  # plan_neg is plan_pos and a == b: one recursion serves both channels
        Cpos = _half_to_full(p, *synth_eo(p.plan_pos, x, a, kb, native=nat))
        return _coeffs_to_Fkm(p, Cpos, Cpos)
    FpN, FpS, FmN, FmS = synth_ns(p.plan_pos, p.plan_neg, x, a, b, kb, native=nat)
    return _coeffs_to_Fkm(p, _half_to_full(p, FpN, FpS), _half_to_full(p, FmN, FmS))


def _Fkm_to_alm(p: _OffgridPrep, G):
    Cpos_cot, Cneg_cot = _Fkm_to_coeffs(p, G)
    kb = get_ell_block()
    x = jnp.asarray(p.x_cc[: p.t_half])
    nat = _backend.use_native_legendre("the off-grid harmonic stage")
    if p.spin == 0:  # both channels share the recursion: contract their sum once
        Vn, Vs = _fold_south(p, Cpos_cot + Cneg_cot)
        return _dense_to_tri(p, adjoint_eo(p.plan_pos, x, Vn, Vs, kb, native=nat))
    Vpn, Sp = _fold_south(p, Cpos_cot)
    Vmn, Sm = _fold_south(p, Cneg_cot)
    p_cot, n_cot = adjoint_ns(p.plan_pos, p.plan_neg, x, Vpn, Sp, Vmn, Sm, kb, native=nat)
    return _channels_adjoint(p, p_cot, n_cot)


def _check_alm(alm, lmax: int, spin: int):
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
        ``(2, alm_size(lmax))`` (E, B) for ``spin=2``.
    loc : real array ``(npts, 2)``
        ``loc[:,0] = theta`` (colatitude in ``[0, pi]``), ``loc[:,1] = phi`` (in
        ``[0, 2pi)``).  Out-of-range angles are not validated: both coordinates
        are evaluated on the smooth period-2pi torus extension (theta through the
        double-Fourier-sphere identity ``F(-theta, phi) = (-1)^spin F(theta,
        phi + pi)``), so e.g. ``theta = -0.1`` returns the field at the reflected
        point, not an error.
    spin : int
        ``0`` (temperature) or ``2`` (polarization Q/U).
    lmax : int
    epsilon : float
        NUFFT accuracy (default 1e-10, matching ducc's production setting).

    Returns
    -------
    field : real array ``(npts,)`` for ``spin=0``, or ``(2, npts)`` (Q, U) for ``spin=2``.
    """
    p = _prepare(lmax, spin, epsilon)
    loc = jnp.asarray(loc)
    if loc.ndim != 2 or loc.shape[-1] != 2:
        raise ValueError(f"loc must have shape (npts, 2) [theta, phi]; got {loc.shape}")
    alm = _check_alm(alm, lmax, spin)
    theta, phi = loc[:, 0], loc[:, 1]
    g = _nufft._modes_to_grid(p.nplan, _alm_to_Fkm(p, alm), theta_last=True)
    if p.spin == 0:
        return _nufft._interp_points_real(p.nplan, g, theta, phi)
    field = _nufft._interp_points(p.nplan, g, theta, phi)
    return jnp.stack([jnp.real(field), jnp.imag(field)])  # (Q, U)


def adjoint_synthesis_general(field, loc, *, spin: int = 0, lmax: int, epsilon: float = 1e-10):
    """Exact transpose of :func:`synthesis_general` (``field -> a_lm``).

    Satisfies ``<S_g a, v>_pts == <a, S_g^T v>_G`` with the ``(2 - delta_m0)``
    metric ``G`` -- the same strict-adjoint / VJP-bridge convention as the on-grid
    :func:`jht.healpix.adjoint_synthesis`.  ``field`` is ``(npts,)`` for ``spin=0``
    or ``(2, npts)`` (Q, U) for ``spin=2``.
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
    # transpose of the (Re) / (Re, Im) field reduction; spin-0 spreads a real grid
    fc = field if p.spin == 0 else (field[0] + 1j * field[1])
    fkm_cot = nufft2d1(p.nplan, fc, theta, phi, theta_last=True)
    # _Fkm_to_alm is the raw C^K Hermitian transpose (== conj(vjp)); the strict
    # adjoint in jht's (2 - delta_m0) metric divides by G (m<0 modes are implicit).
    return _Fkm_to_alm(p, fkm_cot) / jnp.asarray(p.gmetric)


# --------------------------------------------------------------------------- #
# two-stage interface: sky <-> NUFFT grid <-> points
# --------------------------------------------------------------------------- #
DEFAULT_GROUP_SIZE = 16


def offgrid_grid_shape(lmax: int, epsilon: float = 1e-10) -> tuple[int, int]:
    """Shape ``(nk, nm)`` of the oversampled NUFFT grid used at ``(lmax, epsilon)``."""
    plan = _prepare(lmax, 0, epsilon).nplan
    return plan.nk, plan.nm


def prepare_points(
    loc, *, lmax: int, epsilon: float = 1e-10, store_weights: bool = False,
    group_size: int | None = None,
) -> PreparedPoints:
    """Prepare a point set for :func:`grid_to_points` / :func:`points_to_grid`.

    Host-side (NumPy), once per point set; call it outside ``jax.jit``.  Fixes each
    point's NUFFT stencil cell and groups the points by cell, so the transposed step
    writes one ``(W, W)`` block per group instead of one per point.  Valid for any
    pointings, and for every spin at this ``(lmax, epsilon)``.

    Parameters
    ----------
    loc : ``(npts, 2)`` real, ``[theta, phi]`` as in :func:`synthesis_general`.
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
    return _nufft.prepare_points_plan(
        (p.ntheta_d, 2 * lmax + 1, epsilon), loc[:, 0], loc[:, 1],
        group_size=DEFAULT_GROUP_SIZE if group_size is None else int(group_size),
        store_weights=store_weights,
    )


def _check_points(points) -> NufftPlan:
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
        if not points.stores_weights:
            raise ValueError(
                "loc is required: these points were prepared without store_weights=True"
            )
        return points.wk, points.wm, None
    x, y, ok = _point_loc(points, plan, loc)
    return _prepared_weights(points, plan, x, y) + (ok,)


def _prepared_weights(points: PreparedPoints, plan: NufftPlan, x, y):
    bk, bm = points.base[:, 0], points.base[:, 1]
    wk = _nufft._weights_from_base(x, bk, plan.nk, plan.W, plan.beta_k)
    wm = _nufft._weights_from_base(y, bm, plan.nm, plan.W, plan.beta_m)
    return wk, wm


def _native_prepared(what: str, plan: NufftPlan, data, loc) -> bool:
    """Whether a prepared-point call takes the native branch: it needs ``loc``."""
    if loc is None:
        _backend.refuse(f"{what} without loc (stored weights)")
        return False
    return _backend.use_native(what, plan, data, jnp.asarray(loc))


def _poison(out, ok):
    return out if ok is None else jnp.where(ok, out, jnp.nan)


def _check_grid(grid, plan: NufftPlan, spin: int):
    grid = jnp.asarray(grid)
    if grid.shape != (plan.nk, plan.nm):
        raise ValueError(f"grid must have shape ({plan.nk}, {plan.nm}); got {grid.shape}")
    if spin == 0 and jnp.iscomplexobj(grid):
        raise TypeError("the spin-0 grid is real; got a complex array")
    return grid


def sky_to_grid(alm, *, spin: int = 0, lmax: int, epsilon: float = 1e-10):
    """``a_lm`` -> the oversampled NUFFT grid (the point-independent half of
    :func:`synthesis_general`).

    Legendre step, double-Fourier-sphere extension, kernel deconvolution and inverse FFT.
    Returns ``offgrid_grid_shape(lmax, epsilon)``, real float64 for ``spin=0`` and
    complex128 for ``spin>0``; :func:`grid_to_points` evaluates it at a point set.  The
    grid is the NUFFT's internal torus grid, not a HEALPix map.
    """
    p = _prepare(lmax, spin, epsilon)
    alm = _check_alm(alm, lmax, spin)
    g = _nufft._modes_to_grid(p.nplan, _alm_to_Fkm(p, alm), theta_last=True)
    return jnp.real(g) if spin == 0 else g


def grid_to_sky(grid, *, spin: int = 0, lmax: int, epsilon: float = 1e-10):
    """Exact transpose of :func:`sky_to_grid`: grid -> ``a_lm``.

    Transpose in the ``(2 - delta_m0)`` metric on ``a_lm`` and the plain inner product
    ``Re sum conj(g1) g2`` on the grid, so
    ``adjoint_synthesis_general(v, loc) == grid_to_sky(points_to_grid(v, points, loc))``.
    Grids from several point sets may be summed first.
    """
    p = _prepare(lmax, spin, epsilon)
    grid = _check_grid(grid, p.nplan, spin)
    return _Fkm_to_alm(p, _nufft._grid_to_modes(p.nplan, grid, theta_last=True)) / jnp.asarray(p.gmetric)


def grid_to_points(grid, points: PreparedPoints, loc=None, *, spin: int = 0):
    """Evaluate a :func:`sky_to_grid` grid at a prepared point set.

    The points must be prepared with the grid's ``lmax`` and ``epsilon``: the grid shape
    is checked, but it depends on ``lmax`` only, so an ``epsilon`` mismatch is not
    detected.  ``loc`` must be the positions the points were prepared from (or points still in
    the same NUFFT grid cells); the result is differentiable in it.  ``loc=None`` uses
    stored weights (``prepare_points(..., store_weights=True)``).  A point outside its
    prepared cell raises when ``loc`` is concrete and turns the whole output into NaN
    under a trace.  Returns ``(npts,)`` for ``spin=0`` or ``(2, npts)`` otherwise, as
    :func:`synthesis_general`.
    """
    plan = _check_points(points)
    grid = _check_grid(grid, plan, spin)
    if _native_prepared("grid_to_points", plan, grid, loc):
        from . import _native

        x, y, ok = _point_loc(points, plan, loc)

        def read_jax(g, x, y):
            wk, wm = _prepared_weights(points, plan, x, y)
            return _nufft._interp_prepared(plan, g, wk, wm, points.base)

        f = jax.lax.platform_dependent(
            grid, x, y, cpu=lambda g, x, y: _native.read(plan, g, x, y), default=read_jax)
    else:
        wk, wm, ok = _point_weights(points, plan, loc)
        f = _nufft._interp_prepared(plan, grid, wk, wm, points.base)
    out = f if spin == 0 else jnp.stack([jnp.real(f), jnp.imag(f)])
    return _poison(out, ok)


def points_to_grid(field, points: PreparedPoints, loc=None, *, spin: int = 0):
    """Exact transpose of :func:`grid_to_points`: spread point values onto the grid.

    ``field`` is ``(npts,)`` real for ``spin=0`` or ``(2, npts)`` otherwise.  Returns
    the grid (real for ``spin=0``); grids from several point sets add before one
    :func:`grid_to_sky`.  ``loc`` as in :func:`grid_to_points`.
    """
    plan = _check_points(points)
    field = jnp.asarray(field)
    if jnp.iscomplexobj(field):
        raise TypeError("field must be real ((npts,) for spin=0; (2, npts) for spin>0)")
    expect = (points.npts,) if spin == 0 else (2, points.npts)
    if field.shape != expect:
        raise ValueError(f"field shape {field.shape} != expected {expect}")
    v = field if spin == 0 else field[0] + 1j * field[1]
    if _native_prepared("points_to_grid", plan, v, loc):
        from . import _native

        x, y, ok = _point_loc(points, plan, loc)

        def spread_jax(v, x, y):
            wk, wm = _prepared_weights(points, plan, x, y)
            return _nufft._spread_prepared(plan, v, wk, wm, points.base, points.buckets)

        g = jax.lax.platform_dependent(
            v, x, y, cpu=lambda v, x, y: _native.spread(plan, v, x, y), default=spread_jax)
        return _poison(g, ok)
    wk, wm, ok = _point_weights(points, plan, loc)
    return _poison(_nufft._spread_prepared(plan, v, wk, wm, points.base, points.buckets), ok)
