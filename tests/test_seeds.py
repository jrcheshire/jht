"""Seeds of the Legendre / Wigner-d recursion: their constants and their values at the rings.

The recursion of order ``m`` and spin ``s`` starts at ``l = lmin = max(m, |s|)`` from

    seed = sign[m] * exp(c[m] + pow_cos[m] * lc + pow_sin[m] * ls),
    lc = log(sqrt(2) cos(theta/2)) = log(1 + cos theta) / 2,
    ls = log(sqrt(2) sin(theta/2)) = log(1 - cos theta) / 2

(:func:`jht._recursion._seed_vectors_np`, :func:`jht._recursion.ring_logs`), the same numbers
in the JAX tables, the native CPU kernel and the CUDA kernel. Near a pole ``1 - cos theta`` is
not recoverable from a float64 ``cos theta``, so the ring geometry supplies it
(``RingInfo.versine``). References here are exact: integer arithmetic for the constants,
exact rational ring geometry, 60-digit logarithms.

Tolerances (a priori):

* ``CONST_TOL`` = 1e-14 absolute on ``c[m]`` (an O(log m) number);
* ``SEED_TOL`` = 2e-15 * (1 + |ln seed|) relative on a seed at the true ring colatitude.
"""

from __future__ import annotations

import functools
import math
from decimal import Decimal, getcontext
from fractions import Fraction

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import jht  # noqa: E402
from jht import _native  # noqa: E402
from jht import _recursion as R  # noqa: E402
from jht.healpix import RingInfo, alm_column_base, alm_size  # noqa: E402

getcontext().prec = 60
CONST_TOL = 1e-14
PI = Decimal("3.14159265358979323846264338327950288419716939937510582097494")
LN2 = Decimal(2).ln()
SPINS = [-3, -2, -1, 0, 1, 2, 3]


def _seed_tol(ln_seed: float) -> float:
    return 2e-15 * (1.0 + abs(ln_seed))


@functools.lru_cache(maxsize=None)
def _lnfact(n: int) -> Decimal:
    return Decimal(math.factorial(n)).ln()


def _exact_const(spin: int, m: int):
    """``(sign, c, pow_cos, pow_sin, lmin)`` of the seed, ``c`` to 60 digits.

    Spin 0: ``lambda_mm = (-1)^m sqrt((2m+1)!! / (4 pi (2m)!!)) sin^m theta``. Spin s: the
    single surviving term of Wigner's formula for ``d^lmin_{-m,s}`` (the recursion's
    prefactor ``(-1)^m sqrt((2l+1)/4pi)`` is applied to the recursion's output)."""
    if spin == 0:
        c = ((Decimal(2 * m + 1) * Decimal(math.comb(2 * m, m))) / (4 * PI)).ln() / 2 - m * LN2
        return (1.0 if m % 2 == 0 else -1.0), c, m, m, m
    M, Mp, j = -m, spin, max(m, abs(spin))
    k0 = max(0, M - Mp)
    log_fac = (_lnfact(j + M) + _lnfact(j - M) + _lnfact(j + Mp) + _lnfact(j - Mp)) / 2 - (
        _lnfact(k0) + _lnfact(j + M - k0) + _lnfact(j - Mp - k0) + _lnfact(k0 - M + Mp))
    return ((-1.0 if k0 % 2 else 1.0), log_fac - j * LN2, 2 * j - 2 * k0 + M - Mp,
            2 * k0 - M + Mp, j)


# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spin", SPINS)
def test_seed_constants_match_exact_arithmetic(spin):
    lmax = 25000
    sign, c, pow_cos, pow_sin = R._seed_vectors_np(spin, lmax)
    assert c.shape == (lmax + 1,)
    for m in [*range(12), 17, 100, 999, 3000, 6000, 12000, 25000]:
        esign, ec, epc, eps, _ = _exact_const(spin, m)
        assert (sign[m], pow_cos[m], pow_sin[m]) == (esign, epc, eps), m
        assert abs(Decimal(float(c[m])) - ec) <= CONST_TOL, (m, float(Decimal(float(c[m])) - ec))


def test_wigner_seed_constants_match_exact_arithmetic():
    """The general ``(M, M')`` seed of the per-m reference recursion."""
    cases = [(M, Mp) for M in range(-5, 6) for Mp in range(-5, 6)]
    cases += [(-700, 2), (700, -3), (3, 4000), (-4000, -1), (2500, 2500), (-2500, 2499)]
    for M, Mp in cases:
        j = max(abs(M), abs(Mp))
        k0 = max(0, M - Mp)
        exact = (_lnfact(j + M) + _lnfact(j - M) + _lnfact(j + Mp) + _lnfact(j - Mp)) / 2 - (
            _lnfact(k0) + _lnfact(j + M - k0) + _lnfact(j - Mp - k0) + _lnfact(k0 - M + Mp))
        sign, c, pow_cos, pow_sin = R._wigner_seed_const(M, Mp, j)
        assert (sign, pow_cos, pow_sin) == (-1.0 if k0 % 2 else 1.0, 2 * j - 2 * k0 + M - Mp,
                                            2 * k0 - M + Mp), (M, Mp)
        # |c| is O(log lmin) for the small |M'| the transforms use; with both indices
        # large it is ~lmin log 2, resolved to its own rounding only
        assert abs(Decimal(c) - (exact - j * LN2)) <= CONST_TOL * max(1.0, abs(c)), (M, Mp)


# --------------------------------------------------------------------------- #
# ring logarithms and seeds at the true colatitude
# --------------------------------------------------------------------------- #
def _exact_versine(nside: int, i: int) -> tuple[Fraction, Fraction]:
    """``(1 - cos theta, 1 + cos theta)`` of 1-based HEALPix ring ``i``, exactly."""
    north = min(i, 4 * nside - i)
    if north < nside:
        u = Fraction(north * north, 3 * nside * nside)
    else:
        u = 1 - (Fraction(4, 3) - Fraction(2 * north, 3 * nside))
    return (u, 2 - u) if i <= 2 * nside else (2 - u, u)


def _ln(fr: Fraction) -> Decimal:
    return (Decimal(fr.numerator) / Decimal(fr.denominator)).ln()


def _rings(nside: int) -> list[int]:
    """First cap rings, the last cap ring, the first belt ring, the equator and south mirrors."""
    return [1, 2, 3, 17, nside - 1, nside, 2 * nside, 3 * nside + 1, 4 * nside - 2, 4 * nside - 1]


@pytest.mark.parametrize("nside", [4, 1024, 8192])
def test_ring_logs_match_exact_geometry(nside):
    """``ls``, ``lc`` from ``RingInfo.versine`` to rounding at every ring, caps included."""
    geo = RingInfo(nside)
    ls, lc = R.ring_logs(geo.z, geo.versine)
    for i in [r for r in _rings(nside) if 1 <= r <= 4 * nside - 1]:
        u, v = _exact_versine(nside, i)
        for got, exact in ((ls[i - 1], _ln(u) / 2), (lc[i - 1], _ln(v) / 2)):
            assert abs(Decimal(float(got)) - exact) <= 4e-16 * (1 + abs(float(exact))), (i, got)


def _exact_ln_seed(nside: int, i: int, spin: int, m: int):
    sign, c, pc, ps, j = _exact_const(spin, m)
    u, v = _exact_versine(nside, i)
    return sign, c + pc * _ln(v) / 2 + ps * _ln(u) / 2, j


def _cases(nside):
    for i in _rings(nside):
        for spin in (0, 2, -2, 1, 3):
            for m in (0, 1, 2, 3, 8, 40, 1000, 6000, 12000):
                sign, ln_seed, j = _exact_ln_seed(nside, i, spin, m)
                if float(ln_seed) > -200.0:  # representable, and above the kernels' zero floor
                    yield i, spin, m, sign, ln_seed, j


def _pref(spin: int, m: int, j: int) -> Decimal:
    """The factor between the seed and ``lambda_{lmin, m}`` (1 for spin 0)."""
    if spin == 0:
        return Decimal(1)
    return (1 if m % 2 == 0 else -1) * (Decimal(2 * j + 1) / (4 * PI)).sqrt()


@pytest.mark.parametrize("nside", [1024, 4096, 8192])
def test_reference_seeds_at_true_colatitude(nside):
    """The per-m JAX reference recursion's first row at the HEALPix rings."""
    geo = RingInfo(nside)
    n = 0
    for i, spin, m, sign, ln_seed, j in _cases(nside):
        sl = slice(i - 1, i)
        vers = geo.versine[:, sl]
        if spin == 0:
            got = float(np.asarray(R.normalized_legendre(geo.z[sl], m, m, versine=vers))[0, 0])
        else:
            got = float(np.asarray(R.spin_weighted_lambda(geo.z[sl], m, spin, j, versine=vers))[0, 0])
        exact = Decimal(sign) * _pref(spin, m, j) * ln_seed.exp()
        rel = abs(float(Decimal(got) / exact - 1))
        assert rel <= _seed_tol(float(ln_seed)), (i, spin, m, rel)
        n += 1
    assert n > 150  # the selection is not empty: polar rings at low m, the belt at every m


@pytest.mark.parametrize("nside", [1024, 4096])
def test_table_seeds_at_true_colatitude(nside):
    """``seed_log`` of the vectorized recursion's tables (NumPy reference of the in-trace
    tables) on the north half grid."""
    geo = RingInfo(nside)
    lmax = 40
    half = slice(0, 2 * nside)
    for spin in (0, 2, -2, 1, 3):
        tables = R.recursion_tables_np(geo.z[half], spin, lmax, versine=geo.versine[:, half])
        seed_sign, seed_log = tables[4], tables[5]
        for i in (1, 2, 3, 17, nside - 1, nside, 2 * nside):
            for m in (0, 1, 2, 3, 8, 40):
                sign, ln_seed, _ = _exact_ln_seed(nside, i, spin, m)
                if float(ln_seed) < -600.0:
                    continue
                assert seed_sign[m] == sign
                err = abs(float(Decimal(float(seed_log[m, i - 1])) - ln_seed))
                assert err <= _seed_tol(float(ln_seed)), (i, spin, m, err)


def check_kernel_seeds(nside: int) -> None:
    """The first row of the native recursion on the default device (``lambda_table``: the CPU
    or the CUDA kernels) at the HEALPix rings, against the exact seeds."""
    from jht import _native_legendre as NL

    geo = RingInfo(nside)
    rings = np.array(_rings(nside)) - 1
    x, vers = geo.z[rings], geo.versine[:, rings]
    cases: dict = {}
    for i, spin, m, sign, ln_seed, j in _cases(nside):
        cases.setdefault((spin, m, j), []).append((i, sign, ln_seed))
    for (spin, m, j), rows in cases.items():
        table = np.asarray(NL.lambda_table(x, [m], spin, j, versine=vers))[0, j]
        for i, sign, ln_seed in rows:
            got = float(table[_rings(nside).index(i)])
            exact = Decimal(sign) * _pref(spin, m, j) * ln_seed.exp()
            rel = abs(float(Decimal(got) / exact - 1))
            assert rel <= _seed_tol(float(ln_seed)), (i, spin, m, rel)


@pytest.mark.skipif(not _native.available(), reason="native kernels not built")
@pytest.mark.usefixtures("cpu_device")
@pytest.mark.parametrize("nside", [1024, 4096, 8192])
def test_native_seeds_at_true_colatitude(nside):
    check_kernel_seeds(nside)


def test_default_ring_logs_are_exact_in_x():
    """Without a versine the logs are those of the float64 ``x``: ``log1p(-+x) / 2`` (to the
    rounding of ``log`` against ``log1p``)."""
    x = np.array([-1.0, -0.999, -0.3, 0.0, 1e-9, 0.5, 0.75, 1.0 - 2.0**-40, 1.0])
    with np.errstate(divide="ignore"):
        ls, lc = R.ring_logs(x)
        np.testing.assert_allclose(ls, 0.5 * np.log1p(-x), rtol=5e-16, atol=0)
        np.testing.assert_allclose(lc, 0.5 * np.log1p(x), rtol=5e-16, atol=0)
    assert ls[-1] == -np.inf and lc[0] == -np.inf  # the poles


# --------------------------------------------------------------------------- #
# the transforms take the ring logarithms from their grid's geometry
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("backend", ["jax", "native"])
def test_synthesis_of_sectoral_coefficients_on_the_polar_rings(backend):
    """A map of sectoral coefficients (``l = m``) is the seeds alone: on a ring it is ``sum_m
    (2 - delta_m0) Re(a_mm lambda_mm e^{i m phi})`` with ``lambda_mm`` known exactly at the
    ring's true colatitude. Coefficients scaled so that every order counts on ring 1; with
    seeds from the float64 ``cos theta`` the first ring is off by ~m x 1e-12 at this nside."""
    if backend == "native" and not _native.available():
        pytest.skip("native kernels not built")
    nside, lmax, tol = 128, 4, 1e-13
    rng = np.random.default_rng(5)
    lam = [float(Decimal(sign) * ln_seed.exp())
           for sign, ln_seed, _ in (_exact_ln_seed(nside, 1, 0, m) for m in range(lmax + 1))]
    a = np.zeros(alm_size(lmax), complex)
    amm = (rng.standard_normal(lmax + 1) + 1j * rng.standard_normal(lmax + 1)) / np.array(lam)
    amm[0] = amm[0].real
    for m in range(lmax + 1):
        a[alm_column_base(m, lmax)] = amm[m]
    old = jht.get_backend()
    jht.set_backend(backend)
    try:
        got = np.asarray(jht.synthesis(jnp.asarray(a), nside, lmax, spin=0))
    finally:
        jht.set_backend(old)
    phi = (np.arange(4) + 0.5) * np.pi / 2.0  # the 4 pixels of ring 1 (and of its south mirror)
    want = sum((1.0 if m == 0 else 2.0) * np.real(amm[m] * lam[m] * np.exp(1j * m * phi))
               for m in range(lmax + 1))
    for ring in (got[:4], got[-4:]):  # lambda_mm(pi - theta) = lambda_mm(theta)
        assert np.max(np.abs(ring - want)) / np.max(np.abs(want)) <= tol


@pytest.mark.parametrize("backend", ["jax", "native"])
def test_spin2_synthesis_of_seed_coefficients_on_the_polar_rings(backend):
    """Spin 2, as the spin-0 test above: E coefficients at ``l = max(m, 2)`` only, so that
    ``Q + iU = sum_{m>=0} F+_m e^{i m phi} + sum_{m>=1} conj(F-_m) e^{-i m phi}`` on a ring
    with ``F+-_m = -a_m (+-2)lambda_{lmin,m}``, the seeds times ``(-1)^m sqrt((2 lmin + 1) /
    4 pi)``, exact at the ring's true colatitude. ducc0 forms the spin != 0 seeds from the
    float64 ``cos theta`` and is not a reference on these rings (``DISCREPANCIES.md``); with
    such seeds the first ring is off by ~m x 1e-12 here."""
    if backend == "native" and not _native.available():
        pytest.skip("native kernels not built")
    nside, lmax, tol = 128, 4, 1e-13
    phi = (np.arange(4) + 0.5) * np.pi / 2.0  # the 4 pixels of the first and of the last ring

    def lam(ring, spin, m):
        sign, ln_seed, j = _exact_ln_seed(nside, ring, spin, m)
        return float(Decimal(sign) * _pref(spin, m, j) * ln_seed.exp())

    old = jht.get_backend()
    jht.set_backend(backend)
    try:
        for ring, pixels in ((1, slice(0, 4)), (4 * nside - 1, slice(-4, None))):
            rng = np.random.default_rng(7 + ring)
            lp = np.array([lam(ring, 2, m) for m in range(lmax + 1)])
            lm = np.array([lam(ring, -2, m) for m in range(lmax + 1)])
            # every order counts on this ring through its larger seed
            a = (rng.standard_normal(lmax + 1) + 1j * rng.standard_normal(lmax + 1)) / np.maximum(
                np.abs(lp), np.abs(lm))
            a[0] = a[0].real
            alm = np.zeros((2, alm_size(lmax)), complex)
            for m in range(lmax + 1):
                alm[0, alm_column_base(m, lmax) + max(m, 2) - m] = a[m]
            got = np.asarray(jht.synthesis(jnp.asarray(alm), nside, lmax, spin=2))[:, pixels]
            want = sum(-a[m] * lp[m] * np.exp(1j * m * phi) for m in range(lmax + 1)) + sum(
                np.conj(-a[m] * lm[m]) * np.exp(-1j * m * phi) for m in range(1, lmax + 1))
            err = np.max(np.abs(got[0] + 1j * got[1] - want)) / np.max(np.abs(want))
            assert err <= tol, (ring, err)
    finally:
        jht.set_backend(old)


def test_offgrid_plan_takes_the_ring_logs_from_theta():
    """The off-grid harmonic stage's Clenshaw-Curtis rings: ``ls`` from ``2 sin^2(theta/2)``,
    which the float64 ``cos theta`` of the rings next to the pole does not give."""
    from jht import offgrid

    p = offgrid._prepare(1000, 2, 1e-10)
    theta = np.arange(p.t_half) * np.pi / (p.ntheta_s - 1)
    want = 0.5 * np.log(2.0 * np.sin(theta[1:] / 2.0) ** 2)
    for plan in (p.plan_pos, p.plan_neg):
        np.testing.assert_allclose(plan.ls[1:], want, rtol=4e-16, atol=4e-16)
        assert plan.ls[0] == -np.inf  # the pole
    from_x = R.ring_logs(p.x_cc[: p.t_half])[0]
    assert abs(from_x[1] - want[0]) > 1e-12  # what the geometry adds at the first ring
