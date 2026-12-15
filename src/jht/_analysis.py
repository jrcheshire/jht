"""HEALPix analysis, map -> a_lm: the approximate inverse of synthesis.

The bare estimator is ``A0 = S^T W``, the exact adjoint applied to the map times
per-pixel quadrature weights ``W``: ring weights (:mod:`jht.weights`) by default, which
make the m=0 colatitude quadrature exact across the band, or the uniform ``4pi/Npix``
with ``use_weights=False``. HEALPix has no sampling theorem, so neither is exact;
:func:`analysis` refines it by Jacobi (stationary Richardson) iteration on the residual,

    a_{k+1} = a_k + A0 (map - S a_k),

i.e. on the normal equations ``S^T W S a = S^T W map``. It converges for a band-limited
map because the HEALPix points are quasi-uniform; ring weights improve its conditioning
(accuracy per ``niter``: ``docs/validation.md``).

:func:`jht.healpix.adjoint_synthesis` is the exact (unweighted) transpose ``S^T``, not
an inverse.
"""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from .healpix import adjoint_synthesis, synthesis
from .weights import pixel_weights


@lru_cache(maxsize=None)
def _wvec(nside: int, spin: int, use_weights: bool) -> np.ndarray:
    """Per-pixel quadrature weights, broadcastable against a spin-``spin`` map.

    Cached as NumPy, not jnp: a cached device array first created inside a ``jit`` /
    ``grad`` / ``lax.scan`` trace is a tracer, which leaks (``UnexpectedTracerError``)
    when read from a later trace.
    """
    wv = pixel_weights(nside, use_weights)
    return wv if spin == 0 else wv[None, :]  # (Npix,) for spin 0, (1, Npix) for spin > 0


def bare_analysis(
    maps, nside: int, lmax: int, spin: int = 0, use_weights: bool = True, *, tables=None
) -> jax.Array:
    """Bare (non-iterated) estimator ``A0 = S^T W``: quadrature-weighted adjoint synthesis.

    ``maps``: real, ``(12 nside**2,)`` for ``spin=0`` or ``(2, 12 nside**2)`` (Q, U) for
    ``spin`` 1, 2 or 3, RING order. ``use_weights``: ring weights
    (:func:`jht.weights.pixel_weights`) if True, uniform ``4pi/Npix`` if False.
    ``tables``: optional :func:`jht.legendre_tables` for ``(nside, lmax, spin)``.
    Returns healpy-packed complex a_lm, ``(alm_size(lmax),)`` or ``(2, alm_size(lmax))``
    (E, B).
    """
    wmaps = _wvec(nside, spin, use_weights) * jnp.asarray(maps)
    return adjoint_synthesis(wmaps, nside, lmax, spin, tables=tables)


def analysis(
    maps,
    nside: int,
    lmax: int,
    spin: int = 0,
    niter: int = 3,
    use_weights: bool = True,
    *,
    tables=None,
) -> jax.Array:
    """Approximate inverse of :func:`jht.synthesis`: :func:`bare_analysis` refined by
    ``niter`` Jacobi steps (``niter=0`` is the bare estimator).

    Arguments and return as in :func:`bare_analysis`; ``tables`` is used by every
    transform in the iteration. Costs ``niter + 1`` adjoint and ``niter`` forward
    transforms. Between ``lmax = nside`` and the ``1.5 nside`` ceiling more steps are
    needed for the same accuracy (``docs/validation.md``).
    """
    a = bare_analysis(maps, nside, lmax, spin, use_weights, tables=tables)
    for _ in range(niter):
        residual = maps - synthesis(a, nside, lmax, spin, tables=tables)
        a = a + bare_analysis(residual, nside, lmax, spin, use_weights, tables=tables)
    return a


# healpy-style alias; ``analysis`` is the canonical name.
map2alm = analysis
