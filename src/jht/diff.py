"""Real-DOF, power-spectrum and reverse-only wrappers of the transforms.

The transforms are a_lm-linear and differentiate under JAX's native autodiff (no
``custom_vjp`` on the plain transforms, which would block forward mode; ``docs/transforms.md``).
Reverse mode returns JAX's cotangent, ``G * conj(S^T v)`` with the ``(2 - delta_m0)``
metric ``G`` (:func:`jht.healpix.alm_metric_weight`), i.e. the
:func:`jht.healpix.adjoint_synthesis` kernel.

This module adds:

* real-DOF transforms (:func:`synthesis_real`, :func:`analysis_real` and the off-grid
  ones), which compose the complex transforms with the isometry ``T`` of
  :mod:`jht.masked` (``||x||_2 = ||a||_w``). They are plain ``R^n -> R^m`` maps with no
  complex-conjugate convention: ``jacfwd == jacrev`` and finite differences are
  unambiguous. Use them for gradients and linear algebra.
* :func:`bandpower`, the angular auto-power ``C_ell`` with the ``(2 - delta_m0)`` fold.
* :func:`synthesis_vjp` / :func:`adjoint_synthesis_vjp`, reverse-only transforms with a
  transpose-pair ``custom_vjp``: native AD's values and cotangents without its
  per-transform recursion tape, so ``grad`` needs far less memory at high nside; forward
  mode raises.

Library code does not enable x64; callers opt in per entry point.
"""

from __future__ import annotations

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np

from ._analysis import analysis
from .healpix import _lam_arg, adjoint_synthesis, alm_metric_weight, alm_size, synthesis
from .masked import alm_to_real, n_dof, real_to_alm
from .offgrid import adjoint_synthesis_general, grid_to_sky, sky_to_grid, synthesis_general

__all__ = [
    "synthesis_real",
    "analysis_real",
    "synthesis_general_real",
    "adjoint_synthesis_general_real",
    "sky_to_grid_real",
    "grid_to_sky_real",
    "bandpower",
    "synthesis_vjp",
    "adjoint_synthesis_vjp",
    "alm_to_real",
    "real_to_alm",
    "n_dof",
]


# --------------------------------------------------------------------------- #
# real-DOF transforms (compose the complex transforms with the isometry T)
# --------------------------------------------------------------------------- #
def synthesis_real(x, nside: int, lmax: int, spin: int = 0) -> jax.Array:
    """``S o T^-1``: real-DOF vector ``x`` -> map.

    ``x`` has length :func:`n_dof(lmax, spin) <jht.masked.n_dof>`; returns the map as
    :func:`jht.synthesis` (``(Npix,)`` for spin 0, ``(2, Npix)`` Q, U for spin > 0).
    """
    return synthesis(real_to_alm(x, lmax, spin), nside, lmax, spin)


def analysis_real(
    maps, nside: int, lmax: int, spin: int = 0, niter: int = 3, use_weights: bool = True
) -> jax.Array:
    """``T o analysis``: map -> real-DOF vector ``x`` (the iterated approximate inverse).

    Arguments as :func:`jht.analysis`; returns length :func:`n_dof(lmax, spin)
    <jht.masked.n_dof>`. Differentiable in forward and reverse mode.
    """
    a = analysis(maps, nside, lmax, spin=spin, niter=niter, use_weights=use_weights)
    return alm_to_real(a, lmax, spin)


# --------------------------------------------------------------------------- #
# off-grid (NUFFT) real-DOF transforms, spin 0-3
# --------------------------------------------------------------------------- #
def synthesis_general_real(
    x, loc, *, spin: int = 0, lmax: int, epsilon: float = 1e-10
) -> jax.Array:
    """``S_g o T^-1``: real-DOF vector ``x`` -> field at arbitrary points ``loc``.

    :func:`jht.masked.real_to_alm` followed by :func:`jht.offgrid.synthesis_general`.
    ``x`` has length :func:`n_dof(lmax, spin) <jht.masked.n_dof>`; ``loc`` is ``(npts, 2)``
    ``[theta, phi]``. Returns ``(npts,)`` for ``spin=0`` or ``(2, npts)`` (Q, U) for
    ``spin=1..3``, as :func:`jht.offgrid.synthesis_general`.
    """
    return synthesis_general(real_to_alm(x, lmax, spin), loc, spin=spin, lmax=lmax, epsilon=epsilon)


def adjoint_synthesis_general_real(
    field, loc, *, spin: int = 0, lmax: int, epsilon: float = 1e-10
) -> jax.Array:
    """``T o S_g^T``: field at points ``loc`` -> real-DOF vector ``x``.

    The exact transpose of :func:`synthesis_general_real` in the plain Euclidean inner
    products (``T`` is an isometry in the ``(2 - delta_m0)`` metric ``G`` that
    ``S_g^T`` is the transpose in), and so also its reverse-mode cotangent. ``field`` and
    ``loc`` as in :func:`jht.offgrid.adjoint_synthesis_general`.
    """
    a = adjoint_synthesis_general(field, loc, spin=spin, lmax=lmax, epsilon=epsilon)
    return alm_to_real(a, lmax, spin)


def sky_to_grid_real(x, *, spin: int = 0, lmax: int, epsilon: float = 1e-10) -> jax.Array:
    """``sky_to_grid o T^-1``: real-DOF vector ``x`` -> the off-grid NUFFT grid.

    The first stage of the two-stage off-grid transform (:func:`jht.offgrid.sky_to_grid`)
    on a real-DOF input; :func:`jht.offgrid.grid_to_points` completes
    :func:`synthesis_general_real`. The grid is real for ``spin=0`` and complex otherwise.
    """
    return sky_to_grid(real_to_alm(x, lmax, spin), spin=spin, lmax=lmax, epsilon=epsilon)


def grid_to_sky_real(grid, *, spin: int = 0, lmax: int, epsilon: float = 1e-10) -> jax.Array:
    """``T o grid_to_sky``: NUFFT grid -> real-DOF vector, the exact transpose of
    :func:`sky_to_grid_real`.

    Transpose in the plain inner products, ``Re sum conj(g1) g2`` on the grid:
    ``Re<sky_to_grid_real(x), g> == <x, grid_to_sky_real(g)>``.  For ``spin=0`` (a real
    grid) this is also the reverse-mode cotangent of :func:`sky_to_grid_real`; for a
    complex grid JAX's cotangent is ``grid_to_sky_real(conj(g))``.
    """
    return alm_to_real(grid_to_sky(grid, spin=spin, lmax=lmax, epsilon=epsilon), lmax, spin)


# --------------------------------------------------------------------------- #
# angular auto-power C_ell  (the (2 - delta_m0) fold)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=None)
def _ell_of_idx(lmax: int) -> np.ndarray:
    """ell of each healpy-packed a_lm index (m-major triangular order)."""
    return np.concatenate([np.arange(m, lmax + 1) for m in range(lmax + 1)])


def bandpower(alm, lmax: int, spin: int = 0) -> jax.Array:
    """Angular auto-power ``C_ell = (1/(2l+1)) sum_m (2 - delta_m0) |a_lm|^2``.

    The ``(2 - delta_m0)`` fold counts the implied ``m < 0`` half of the ``m >= 0``
    packing, as ``healpy.alm2cl`` does. ``alm`` is ``(alm_size(lmax),)`` for ``spin=0``
    (returns ``(lmax+1,)``) or ``(2, alm_size(lmax))`` E, B for ``spin > 0`` (returns
    ``(2, lmax+1)``: ``C_ell^EE``, ``C_ell^BB``).
    """
    ells = jnp.asarray(_ell_of_idx(lmax))
    weight = jnp.asarray(alm_metric_weight(lmax))
    norm = 1.0 / (2.0 * jnp.arange(lmax + 1) + 1.0)

    def _one(a: jax.Array) -> jax.Array:
        power = weight * jnp.abs(a) ** 2
        cl = jax.ops.segment_sum(power, ells, num_segments=lmax + 1)
        return cl * norm

    a = jnp.asarray(alm)
    if spin == 0:
        return _one(a)
    return jnp.stack([_one(a[0]), _one(a[1])])


# --------------------------------------------------------------------------- #
# reverse-only transforms: native AD's cotangents without the recursion tape
# --------------------------------------------------------------------------- #
def synthesis_vjp(alm, nside: int, lmax: int, spin: int = 0, *, tables=None) -> jax.Array:
    """:func:`jht.synthesis` with a transpose-pair ``custom_vjp`` (reverse mode only).

    Same values as :func:`jht.synthesis`. The VJP is one :func:`jht.adjoint_synthesis`
    call and equals native AD's cotangent, ``G * conj(S^T v)`` including the spin-s m=0
    E/B term (``docs/conventions.md``). Native AD through the Legendre recursion keeps one
    ``(lmax+1, lmax+1, 2 nside)`` table per transform for the backward; this keeps none.
    ``jax.jvp`` / ``jacfwd`` raise. A real ``alm`` is cast to complex. ``tables``:
    optional :func:`jht.legendre_tables`, used by both directions (no cotangent).
    """
    a = jnp.asarray(alm)
    if not jnp.iscomplexobj(a):
        a = a.astype(jnp.result_type(a.dtype, jnp.complex64))
    _lam_arg(tables, int(nside), int(lmax), int(spin))  # before custom_vjp lifts it to a tracer
    return _synthesis_vjp(a, tables, int(nside), int(lmax), int(spin))


def adjoint_synthesis_vjp(
    maps, nside: int, lmax: int, spin: int = 0, *, tables=None
) -> jax.Array:
    """:func:`jht.adjoint_synthesis` with a transpose-pair ``custom_vjp`` (reverse mode only).

    Same values as :func:`jht.adjoint_synthesis`. The VJP is one :func:`jht.synthesis`
    call and equals native AD's cotangent; no recursion table is kept for the backward.
    ``jax.jvp`` / ``jacfwd`` raise. An integer ``maps`` is cast to float. ``tables``:
    as in :func:`synthesis_vjp`.
    """
    m = jnp.asarray(maps)
    if not jnp.issubdtype(m.dtype, jnp.floating):
        m = m.astype(jnp.result_type(float))
    _lam_arg(tables, int(nside), int(lmax), int(spin))  # before custom_vjp lifts it to a tracer
    return _adjoint_synthesis_vjp(m, tables, int(nside), int(lmax), int(spin))


def _m0_mask(lmax: int) -> jax.Array:
    """``True`` at the m=0 a_lm entries (the first ``lmax+1``), built in-trace."""
    return jax.lax.optimization_barrier(jnp.arange(alm_size(lmax)) <= lmax)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _synthesis_vjp(alm, tables, nside, lmax, spin):
    return synthesis(alm, nside, lmax, spin, tables=tables)


def _synthesis_vjp_fwd(alm, tables, nside, lmax, spin):
    return synthesis(alm, nside, lmax, spin, tables=tables), tables


def _synthesis_vjp_bwd(nside, lmax, spin, tables, v):
    b = adjoint_synthesis(v, nside, lmax, spin, tables=tables)
    m0 = _m0_mask(lmax)
    cot = jnp.where(m0, 1.0, 2.0) * jnp.conj(b)  # G * conj(S^T v)
    if spin == 0:
        return (cot, None)
    # spin s > 0, m=0: the map depends on Im(a_l0) too (through the +s channel alone, so the
    # same for every s), and native AD's cotangent includes it
    bE, bB = jnp.real(b[0]), jnp.real(b[1])
    cot_E = jnp.where(m0, bE - 1j * bB, cot[0])
    cot_B = jnp.where(m0, bB + 1j * bE, cot[1])
    return (jnp.stack([cot_E, cot_B]), None)


_synthesis_vjp.defvjp(_synthesis_vjp_fwd, _synthesis_vjp_bwd)


@partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
def _adjoint_synthesis_vjp(maps, tables, nside, lmax, spin):
    return adjoint_synthesis(maps, nside, lmax, spin, tables=tables)


def _adjoint_synthesis_vjp_fwd(maps, tables, nside, lmax, spin):
    return adjoint_synthesis(maps, nside, lmax, spin, tables=tables), tables


def _adjoint_synthesis_vjp_bwd(nside, lmax, spin, tables, c):
    # the synthesis input whose map is the cotangent: Re(c) at m=0, conj(c)/2 at m>0
    a = jnp.where(_m0_mask(lmax), jnp.real(c).astype(c.dtype), jnp.conj(c) / 2.0)
    return (synthesis(a, nside, lmax, spin, tables=tables), None)


_adjoint_synthesis_vjp.defvjp(_adjoint_synthesis_vjp_fwd, _adjoint_synthesis_vjp_bwd)
