"""HEALPix ring quadrature weights, computed in NumPy (no data files).

Analysis weights each pixel by ``W_i = (4pi/Npix)(1 + w_i)``, ``w_i`` being a per-ring
deviation from the uniform solid angle (the convention of HEALPix's ``weight_ring``
files). The azimuthal FFT is exact in ``m``, so the remaining quadrature error is in the
colatitude (ring) integral. The weights make the ``m=0`` colatitude quadrature exact for
the even Legendre polynomials up to degree ``Lw = 2*nside``, as the minimum-norm solution
of

    sum_rings c_i n_i (1 + w_i) P_l(x_i) = Npix * delta_{l0},   l = 0, 2, ..., Lw,

with ``n_i`` the ring's pixel count and ``c_i`` its multiplicity: 2 for a north/south
pair, 1 for the equator. There are ``2*nside`` distinct weights, on the north half and
equator (:class:`jht.healpix.RingInfo` ``z[:2*nside]``). Applied to every ``m`` (the
weight is azimuthally symmetric) they are a heuristic correction: they lower the
bare-estimator floor and condition the Jacobi iteration of :func:`jht.analysis`.

Degree ``2*nside`` integrates the analysis products ``lambda_l0 lambda_l'0`` (degree
``l + l' <= 2*lmax``) exactly only for ``lmax <= nside``; between ``nside`` and the
``1.5*nside`` ceiling the residual quadrature error grows and analysis needs more
iterations (``docs/validation.md``). The fully determined ``Lw = 4*nside-2`` is an
ill-conditioned Vandermonde system; the minimum-norm solution regularizes the freedom
left at ``Lw = 2*nside``.

These are jht's own weights, not HEALPix's: the solver behind HEALPix's
``weight_ring_n*.fits`` files has no documented degree target. They are validated end to
end (the weighted round trip matches ``healpy.map2alm(use_weights=True)``;
``docs/validation.md``), not against HEALPix's weight array. Computed once per ``nside``
(cached), outside any JAX trace.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import legvander

from .healpix import RingInfo


@lru_cache(maxsize=None)
def ring_weights(nside: int) -> np.ndarray:
    """Per-ring multiplicative weight deviations ``w_i`` (length ``2*nside``).

    The effective per-pixel weight for a ring is ``(4pi/Npix)(1 + w_i)``.  Indexed
    over the northern half + equator (``RingInfo.z[:2*nside]``); the southern
    rings reuse their N/S partner's weight.
    """
    geo = RingInfo(nside)
    t_half = 2 * nside
    z = geo.z[:t_half]
    npr = geo.npix_ring[:t_half].astype(np.float64)
    c = np.full(t_half, 2.0)
    c[-1] = 1.0  # the equatorial ring is its own N/S reflection

    lw = 2 * nside  # covers the l <= 1.5*nside band and stays well-conditioned
    P_even = legvander(z, lw)[:, ::2]  # P_0, P_2, ..., P_lw at the ring nodes
    A = ((c * npr)[:, None] * P_even).T  # (n_even, t_half)
    rhs = -A.sum(axis=1)
    rhs[0] += geo.npix  # l=0: sum c_i n_i (1 + w_i) = Npix  ->  sum c_i n_i w_i = 0

    w, *_ = np.linalg.lstsq(A, rhs, rcond=None)  # minimum-norm solution
    w.setflags(write=False)
    return w


@lru_cache(maxsize=None)
def pixel_weights(nside: int, use_weights: bool = True) -> np.ndarray:
    """Per-pixel quadrature weights in RING order (length ``Npix``).

    ``use_weights=False`` returns the uniform ``4pi/Npix`` (the bare estimator);
    ``True`` returns ``(4pi/Npix)(1 + w_ring)`` with each pixel taking its ring's
    weight (south rings fold onto their northern partner via
    ``r -> 4*nside-2-r``).
    """
    geo = RingInfo(nside)
    base = 4.0 * np.pi / geo.npix
    if not use_weights:
        wv = np.full(geo.npix, base)
        wv.setflags(write=False)
        return wv
    w = ring_weights(nside)
    r = np.arange(geo.nrings)
    half = np.where(r < 2 * nside, r, 4 * nside - 2 - r)  # south ring -> north partner
    wv = base * (1.0 + np.repeat(w[half], geo.npix_ring))  # RING-order per-pixel
    wv.setflags(write=False)
    return wv
