"""High-l (l > 1000) synthesis against ducc0 and healpy, spins 0-3.

The accuracy matrix (``test_accuracy.py``) and the operator gates (``test_healpix.py``)
stop at ``lmax = 256`` / ``150``. This file gates the full forward transform (recursion,
l-contraction, per-ring FFT assembly) at high l. Synthesis has no quadrature, so the check
is independent of the ring weights; the weighted analysis at high nside is a separate
contract (``docs/validation.md``). Recursion roundoff alone is measured against mpmath in
``scripts/exploratory/highL_recursion_growth.py``.

nside up to 2048 (~13 GB peak RSS, multi-second compiles): ``slow`` and ``heavy``, run in
the local full suite only.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import healpy as hp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jht.healpix import alm_column_base, alm_size, synthesis  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.heavy]

HIGHL_TOL = 1e-10  # a-priori; same operator tier as test_healpix (measured ~1e-12)


def _ducc_synthesis(alm2d, nside, lmax, spin):
    import ducc0

    info = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    return ducc0.sht.experimental.synthesis(
        alm=alm2d, lmax=lmax, spin=spin, mmax=lmax, nthreads=0, **info
    )


def _rand_alm(lmax, rng, lmin=0):
    """Random healpy-packed alm; m=0 real, l<lmin zeroed (lmin=spin for E/B)."""
    a = (rng.standard_normal(alm_size(lmax)) + 1j * rng.standard_normal(alm_size(lmax))) / np.sqrt(2)
    for ell in range(lmax + 1):
        a[ell] = a[ell].real
    for m in range(min(lmin, lmax + 1)):
        base = alm_column_base(m, lmax)
        a[base : base + (lmin - m)] = 0.0
    return a.astype(np.complex128)


# (nside, lmax): 1500 = 1.46 nside at nside 1024, inside the l <= 1.5 nside ceiling;
# 2000 ~ nside at nside 2048, the deep-floor band.
HIGHL_MATRIX = [(1024, 1500), (2048, 2000)]
# spin s > 0: spin 2 over the matrix; the odd spins at nside 1024
SPIN_HIGHL_CASES = [(2, n, lm) for (n, lm) in HIGHL_MATRIX] + [(1, 1024, 1500), (3, 1024, 1500)]


@pytest.mark.parametrize("nside,lmax", HIGHL_MATRIX)
def test_highL_synthesis_spin0(nside, lmax):
    """l > 1000 spin-0 synthesis matches ducc0 and healpy to the operator tolerance."""
    rng = np.random.default_rng(0)
    alm = _rand_alm(lmax, rng)
    m_jht = np.asarray(synthesis(alm, nside, lmax, spin=0))
    m_ducc = np.asarray(_ducc_synthesis(alm[None, :], nside, lmax, 0)[0])
    m_hp = hp.alm2map(alm, nside, lmax=lmax, mmax=lmax, pol=False)
    scale = np.max(np.abs(m_ducc))
    assert np.max(np.abs(m_jht - m_ducc)) / scale <= HIGHL_TOL
    assert np.max(np.abs(m_jht - m_hp)) / scale <= HIGHL_TOL


@pytest.mark.parametrize("spin,nside,lmax", SPIN_HIGHL_CASES)
def test_highL_synthesis_spin(spin, nside, lmax):
    """l > 1000 spin-s (E, B) synthesis matches ducc0 and healpy."""
    rng = np.random.default_rng(1)
    aE, aB = _rand_alm(lmax, rng, lmin=spin), _rand_alm(lmax, rng, lmin=spin)
    QU = np.asarray(synthesis(np.stack([aE, aB]), nside, lmax, spin=spin))
    QU_ducc = np.asarray(_ducc_synthesis(np.stack([aE, aB]), nside, lmax, spin))
    QU_hp = np.asarray(hp.alm2map_spin([aE, aB], nside, spin, lmax, mmax=lmax))
    scale = np.max(np.abs(QU_ducc))
    assert np.max(np.abs(QU - QU_ducc)) / scale <= HIGHL_TOL
    assert np.max(np.abs(QU - QU_hp)) / scale <= HIGHL_TOL


def test_highL_single_mode_spin2_no_m_lt_l_defect():
    """A single spin-2 mode (l=1400, m=700, below the l <= 1.5 nside ceiling at
    nside 1024) matches ducc0: an m < l defect is per mode, so one mode is gated
    directly."""
    nside, lmax = 1024, 1500
    ell, m = 1400, 700
    aE = np.zeros(alm_size(lmax), dtype=np.complex128)
    aB = np.zeros(alm_size(lmax), dtype=np.complex128)
    aE[alm_column_base(m, lmax) + (ell - m)] = 1.0 + 0.5j  # one (l,m) in E
    QU = np.asarray(synthesis(np.stack([aE, aB]), nside, lmax, spin=2))
    QU_ducc = np.asarray(_ducc_synthesis(np.stack([aE, aB]), nside, lmax, 2))
    scale = np.max(np.abs(QU_ducc))
    assert np.max(np.abs(QU - QU_ducc)) / scale <= HIGHL_TOL
