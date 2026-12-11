"""Native Legendre / Wigner-d recursion (``native/src/legendre.cc``) against the JAX one.

The native recursion keeps each value as a mantissa and an integer power-of-two scale
(the JAX one renormalizes every step), so the two agree to rounding, not bitwise.
Tolerances:

* ``LAMBDA_TOL`` = 1e-12 of the largest value of each ``(m, s)`` column, against the JAX
  recursion where both are well conditioned: colatitudes ``theta >= 0.03`` from either pole
  to ``lmax`` 1000 (the scipy-gated range of ``tests/test_recursion.py``), ``theta >= 0.05``
  to ``lmax`` 4000;
* toward the poles (``theta`` 1e-6 .. 0.5, ``l <= 4000``), against 50-digit values
  (``tests/data/lambda_mpmath.npz``, from ``scripts/exploratory/lambda_mpmath_ref.py``):
  per colatitude and ``l`` range, the native recursion's worst error over the ``(s, m)``
  columns is at most ``WORST_RATIO`` = 2 times the JAX recursion's. Near ``x = 1`` the
  three-term recursion is close to a double root and both drift from the true values as
  ~l^3 (~1e-11 at l = 1000, ~2e-10 at l = 4000 and theta = 1e-6; ``DISCREPANCIES.md``):
  the gate is that the native recursion is as accurate as the JAX one there. Per column
  the two errors fluctuate independently, so the comparison is of worst cases.

Values below ~5e-91 are zero natively. Skipped unless the library is built
(``pixi run build-native``).
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.special import sph_harm_y  # noqa: E402

from jht import _native  # noqa: E402
from jht._recursion import normalized_legendre, spin_weighted_lambda  # noqa: E402

pytestmark = pytest.mark.skipif(not _native.available(), reason="native kernels not built")

LAMBDA_TOL = 1e-12
WORST_RATIO = 2.0
VISIBLE = 1e-60  # columns whose largest value is below this are ignored (native drops < ~5e-91)

THETA = np.linspace(0.03, np.pi - 0.03, 29)  # theta >= 0.03 from either pole


def _native_table(x, ms, spin, lmax):
    from jht import _native_legendre

    return np.asarray(_native_legendre.lambda_table(x, ms, spin, lmax))


def _jax_column(x, m, spin, lmax):
    """The JAX recursion's ``(lmax + 1, len(x))`` column, indexed by l from 0 (zero below lmin)."""
    col = np.asarray(spin_weighted_lambda(x, m, spin, lmax) if spin
                     else normalized_legendre(x, m, lmax))
    return np.concatenate([np.zeros((lmax + 1 - col.shape[0], col.shape[1])), col])


def _worst(x, ms, spin, lmax):
    """Largest |native - JAX| over each column, relative to the column's largest value; a
    column that is zero in JAX must be zero natively."""
    table = _native_table(x, ms, spin, lmax)
    assert np.all(np.isfinite(table))
    worst = 0.0
    for i, m in enumerate(ms):
        ref = _jax_column(x, m, spin, lmax)
        assert not np.any(table[i, : max(m, abs(spin))]), (m, "nonzero below lmin")
        scale = np.max(np.abs(ref))
        if scale == 0.0:
            assert not np.any(table[i]), (m, "nonzero where JAX is zero")
            continue
        worst = max(worst, float(np.max(np.abs(table[i] - ref)) / scale))
    return worst


@pytest.mark.parametrize("spin", [-3, -2, -1, 0, 1, 2, 3])
def test_lambda_matches_jax_to_lmax_1000(spin):
    ms = [0, 1, 2, 3, 17, 250, 999, 1000]
    assert _worst(np.cos(THETA), ms, spin, 1000) <= LAMBDA_TOL


@pytest.mark.parametrize("spin", [0, 2, -2, 3])
def test_lambda_matches_jax_at_lmax_4000(spin):
    ms = [0, 100, 2000, 3999, 4000]
    theta = np.array([0.05, 0.4, 1.1, 1.5707963267948966, 2.3, np.pi - 0.05])
    assert _worst(np.cos(theta), ms, spin, 4000) <= LAMBDA_TOL


@pytest.mark.parametrize("spin", [-2, 0, 2])
def test_lambda_at_the_poles(spin):
    """Exact poles: finite, and equal to the JAX values (zero except where the order
    survives at that pole)."""
    x = np.array([1.0, -1.0])
    ms = [0, 1, 2, 3, 50]
    assert _worst(x, ms, spin, 64) <= LAMBDA_TOL
    assert np.all(np.isfinite(_native_table(x, ms, spin, 64)))


@pytest.mark.parametrize("m", [0, 1, 2, 5, 10, 50, 100])
def test_lambda_spin0_vs_scipy(m):
    """The independent oracle of the recursion gate: ``Re Y_lm(theta, 0)`` from scipy, per l
    on the scale ``max(|Y|, 1)`` as in ``tests/test_recursion.py``, to l = 512."""
    lmax = 512
    theta = np.linspace(0.03, np.pi - 0.03, 23)
    lam = _native_table(np.cos(theta), [m], 0, lmax)[0]
    worst = 0.0
    for ell in range(m, lmax + 1):
        ref = np.real(sph_harm_y(ell, m, theta, 0.0))
        worst = max(worst, float(np.max(np.abs(lam[ell] - ref)) / max(np.max(np.abs(ref)), 1.0)))
    assert worst <= LAMBDA_TOL


def test_lambda_toward_the_poles_vs_mpmath():
    """Worst error against 50-digit values per colatitude and l range: native <= 2x JAX."""
    from pathlib import Path

    ref = np.load(Path(__file__).parent / "data" / "lambda_mpmath.npz")
    x, lg, lmax = ref["x"], ref["l_grid"], int(ref["lmax"])
    ms = [int(m) for m in ref["ms"]]
    cuts = (1000, 2000, 4000)
    worst = np.zeros((2, x.size, len(cuts)))  # (native / JAX, theta, l range)
    for i, s in enumerate(int(v) for v in ref["spins"]):
        table = _native_table(x, ms, s, lmax)[:, lg, :]  # (m, l, theta)
        for j, m in enumerate(ms):
            jax_col = _jax_column(x, m, s, lmax)[lg]  # (l, theta)
            for k in range(x.size):
                scale = ref["colmax"][i, j, k]
                if scale < VISIBLE:
                    continue
                truth = ref["values"][i, j, k]
                for n, got in enumerate((table[j, :, k], jax_col[:, k])):
                    err = np.abs(got - truth) / scale
                    for c, cut in enumerate(cuts):
                        worst[n, k, c] = max(worst[n, k, c], float(err[lg <= cut].max()))
    assert np.all(np.isfinite(worst)) and np.all(worst[1] > 0.0)
    ratio = worst[0] / worst[1]
    assert np.all(ratio <= WORST_RATIO), (np.arccos(x), ratio)


def test_lambda_rejects_bad_arguments():
    from jht import _native_legendre

    with pytest.raises(ValueError):
        _native_legendre.lambda_table(np.zeros(3), [0], 4, 8)
    with pytest.raises(Exception):
        _native_legendre.lambda_table(np.zeros(3), [9], 0, 8)  # m > lmax: the kernel refuses
