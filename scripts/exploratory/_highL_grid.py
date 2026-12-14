"""Probe grid shared by ``highL_mpmath_ref.py`` and ``highL_recursion_growth.py``.

Pure Python (no dependencies), so it imports both in the project env and in the
ephemeral mpmath env (``pixi exec --spec mpmath --spec numpy``); both halves import it to
stay on the same grid.
"""

from __future__ import annotations

import math

# Colatitudes (radians), off the exact poles (near-pole accuracy is gated in
# tests/test_recursion.py).
THETA = [0.3, 0.9, 1.5, 2.2, 2.8]

# Orders: low m, a mid spread, and high m (where the sin(theta)**m seed is tiny).
# A probe at order m is evaluated only for l >= m.
M_LIST = [0, 1, 2, 50, 200, 800, 1500]

# Band limits at which the error is reported. 500 anchors the convention (jht agrees
# with scipy there); the rest lie far beyond any HEALPix geometry, to measure the
# float64 roundoff growth of the recursion itself, independent of nside.
L_LIST = [500, 2000, 8000, 16000, 32000]
LMAX = max(L_LIST)

SPINS = [0, 2]

DPS = 50  # mpmath working precision for the reference (far beyond float64)

# Scale for the relative error: the addition-theorem bound
# |lambda^s_{l,m}| <= sqrt((2l+1)/4pi), which does not vanish at a zero of the column.
def amp_scale(ell: int) -> float:
    return math.sqrt((2.0 * ell + 1.0) / (4.0 * math.pi))
