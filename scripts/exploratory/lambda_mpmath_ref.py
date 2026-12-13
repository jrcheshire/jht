"""50-digit reference values of the recursion's functions: ``tests/data/lambda_mpmath.npz``.

Evaluates ``{}_s lambda_{l,m}(theta)`` (jht's convention: ``s = 0`` the normalized
associated Legendre function, else ``(-1)^m sqrt((2l+1)/4pi) d^l_{-m,s}``) in mpmath at the
exact float64 ``x = cos(theta)`` the transforms see, by the same three-term recursions
from the exact seed, at 50 digits (far beyond float64, so the result is the true value of
the functions at that ``x``). Stores the values at a grid of ``l`` and each column's
largest magnitude over all ``l <= LMAX``. Colatitudes run from 1e-6 to 0.5 from the pole,
where near ``x = 1`` the float64 recursion loses accuracy (``DISCREPANCIES.md``); used by
``tests/test_native_legendre.py``. Run in an mpmath env (~15 s):

    pixi exec --spec mpmath --spec numpy -- python scripts/exploratory/lambda_mpmath_ref.py
"""

from __future__ import annotations

from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 50
LMAX = 4000
SPINS = [0, 1, 2, -2, 3]
MS = [0, 1, 2, 3, 10, 100]
THETA = [1e-6, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 5e-1]
L_GRID = np.unique(np.round(np.linspace(3, LMAX, 100)).astype(np.int64))
OUT = Path(__file__).resolve().parents[2] / "tests" / "data" / "lambda_mpmath.npz"


def column(m: int, s: int, x: float) -> list:
    """``lambda_l`` for ``l = 0 .. LMAX`` (zero below ``lmin``) at ``x``, in mpmath."""
    X = mp.mpf(x)
    lmin = max(m, abs(s))
    vals = [mp.mpf(0)] * (LMAX + 1)
    if s == 0:
        c = mp.mpf(1) / (4 * mp.pi)
        for k in range(1, m + 1):
            c *= mp.mpf(2 * k + 1) / (2 * k)
        p, q = (-1) ** m * mp.sqrt(c) * mp.sqrt(1 - X * X) ** m, mp.mpf(0)
        vals[m] = p
        for ell in range(m + 1, LMAX + 1):
            a = mp.sqrt(mp.mpf((2 * ell - 1) * (2 * ell + 1)) / ((ell - m) * (ell + m)))
            b = mp.sqrt(mp.mpf((2 * ell + 1) * ((ell - 1) ** 2 - m * m)) / ((2 * ell - 3) * (ell - m) * (ell + m)))
            p, q = a * X * p - b * q, p
            vals[ell] = p
        return vals
    M, Mp = -m, s
    ch, sh = mp.sqrt((1 + X) / 2), mp.sqrt((1 - X) / 2)
    k0 = max(0, M - Mp)
    f = mp.factorial
    d = (mp.sqrt(f(lmin + M) * f(lmin - M) * f(lmin + Mp) * f(lmin - Mp))
         / (f(k0) * f(lmin + M - k0) * f(lmin - Mp - k0) * f(k0 - M + Mp))
         * (-1) ** k0 * ch ** (2 * lmin - 2 * k0 + M - Mp) * sh ** (2 * k0 - M + Mp))
    dprev = mp.mpf(0)

    def pref(ell):
        return (-1) ** m * mp.sqrt(mp.mpf(2 * ell + 1) / (4 * mp.pi))

    vals[lmin] = pref(lmin) * d
    for e in range(lmin, LMAX):  # d^{e+1} from d^e, d^{e-1}
        D = e * mp.sqrt(((e + 1) ** 2 - M * M) * ((e + 1) ** 2 - Mp * Mp))
        A = mp.mpf((2 * e + 1) * e * (e + 1)) / D
        C = -mp.mpf((2 * e + 1) * M * Mp) / D
        B = (e + 1) * mp.sqrt(mp.mpf((e * e - M * M) * (e * e - Mp * Mp))) / D
        d, dprev = (A * X + C) * d - B * dprev, d
        vals[e + 1] = pref(e + 1) * d
    return vals


def main() -> None:
    shape = (len(SPINS), len(MS), len(THETA))
    values = np.zeros(shape + (L_GRID.size,))
    colmax = np.zeros(shape)
    x = np.cos(np.asarray(THETA))
    for i, s in enumerate(SPINS):
        for j, m in enumerate(MS):
            for k in range(len(THETA)):
                col = column(m, s, float(x[k]))
                values[i, j, k] = [float(col[ell]) for ell in L_GRID]
                colmax[i, j, k] = float(max(abs(v) for v in col))
            print(f"spin {s:+d} m {m} done", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez(OUT, spins=np.asarray(SPINS), ms=np.asarray(MS), x=x, l_grid=L_GRID,
             values=values, colmax=colmax, lmax=LMAX, dps=mp.mp.dps)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
