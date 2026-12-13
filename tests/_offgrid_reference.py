"""Reference for the off-grid grid stage: the full double-Fourier-sphere torus.

The off-grid NUFFT grid holds the rows ``k0 .. k0 + nr - 1`` of the oversampled theta
period (``jht.offgrid``: theta and phi passes). This module builds the whole periodic
``(nk, nm)`` torus the direct way -- DFS extension of the per-m coefficients, theta FFT,
centered modes, deconvolution and zero padding, one 2-D inverse FFT
(``jht._nufft._modes_to_grid``) -- and its Hermitian transpose. In exact arithmetic the
windowed grid equals the torus rows ``(k0 + j) mod nk`` (the real part for spin 0), and
``grid_to_sky`` of a window equals the torus transpose of the window added onto its rows.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from jht import _nufft, offgrid


def torus_plan(lmax: int, epsilon: float):
    p = offgrid._prepare(lmax, 0, epsilon)
    return _nufft.nufft_plan(p.ntheta_d, 2 * lmax + 1, epsilon)


def window_rows(lmax: int, epsilon: float) -> np.ndarray:
    plan = offgrid._prepare(lmax, 0, epsilon).nplan
    return (plan.k0 + np.arange(plan.nr)) % plan.nk


def _sign_m(p):
    m = np.arange(-p.lmax, p.lmax + 1)
    return ((-1.0) ** np.abs(m)) * ((-1.0) ** p.spin)


def _coeffs_to_modes(p, Cpos, Cneg):
    """``(Nk, Nm)`` centered modes of the DFS-extended per-m coefficients."""
    ns = p.ntheta_s
    Cfull = jnp.concatenate([jnp.conj(Cneg[1:][::-1]), Cpos], axis=0)  # m = -lmax..lmax
    south = jnp.asarray(_sign_m(p))[:, None] * Cfull[:, ns - 2 : 0 : -1]
    Dd = jnp.concatenate([Cfull, south], axis=1)
    return (jnp.fft.fftshift(jnp.fft.fft(Dd, axis=-1), axes=-1) / p.ntheta_d).T


def _modes_to_coeffs(p, G):
    """Hermitian transpose of :func:`_coeffs_to_modes`."""
    lmax, ns = p.lmax, p.ntheta_s
    dDd = jnp.fft.ifft(jnp.fft.ifftshift(G.T, axes=-1), axis=-1)
    south = jnp.asarray(_sign_m(p))[:, None] * dDd[:, ns:]
    dCfull = dDd[:, :ns] + jnp.pad(south[:, ::-1], ((0, 0), (1, 1)))
    Cneg_cot = jnp.concatenate([jnp.zeros((1, ns), dCfull.dtype), jnp.conj(dCfull[:lmax][::-1])])
    return dCfull[lmax:], Cneg_cot


def torus_grid(alm, *, spin: int, lmax: int, epsilon: float = 1e-10):
    """The complex ``(nk, nm)`` torus grid of ``alm``."""
    p = offgrid._prepare(lmax, spin, epsilon)
    Cpos, Cneg = offgrid._alm_to_cc(p, jnp.asarray(alm))
    return _nufft._modes_to_grid(torus_plan(lmax, epsilon), _coeffs_to_modes(p, Cpos, Cneg))


def sky_to_grid(alm, *, spin: int, lmax: int, epsilon: float = 1e-10):
    """The windowed grid, from the torus."""
    g = np.asarray(torus_grid(alm, spin=spin, lmax=lmax, epsilon=epsilon))[window_rows(lmax, epsilon)]
    return g.real if spin == 0 else g


def grid_to_sky(grid, *, spin: int, lmax: int, epsilon: float = 1e-10):
    """``grid_to_sky`` of a windowed grid, through the torus transpose."""
    p = offgrid._prepare(lmax, spin, epsilon)
    tplan = torus_plan(lmax, epsilon)
    G = np.zeros((tplan.nk, tplan.nm), dtype=np.complex128)
    np.add.at(G, window_rows(lmax, epsilon), np.asarray(grid))
    Cpos_cot, Cneg_cot = _modes_to_coeffs(p, _nufft._grid_to_modes(tplan, jnp.asarray(G)))
    if spin == 0:
        raw = offgrid._cc_to_alm(p, Cpos_cot + Cneg_cot)
    else:
        raw = offgrid._cc_to_alm(p, Cpos_cot, Cneg_cot)
    return raw / jnp.asarray(p.gmetric)
