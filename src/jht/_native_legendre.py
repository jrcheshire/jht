"""Native CPU Legendre / Wigner-d recursion (``native/src/legendre.cc``) through the XLA FFI.

The library is loaded and registered by :mod:`jht._native`. :func:`lambda_table` evaluates
the recursion's functions for chosen orders, for testing the recursion apart from any
contraction.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import _native
from ._recursion import _seed_vectors_np


def _seed_args(spin: int, lmax: int):
    sign, log_const, pow_cos, pow_sin = _seed_vectors_np(int(spin), int(lmax))
    return (jnp.asarray(sign), jnp.asarray(log_const),
            jnp.asarray(pow_cos, jnp.int64), jnp.asarray(pow_sin, jnp.int64))


def lambda_table(x, ms, spin: int, lmax: int) -> jax.Array:
    """``{}_s lambda_{l,m}(theta)`` for the orders ``ms`` at ``x = cos(theta)``: ``(len(ms),
    lmax + 1, len(x))``, zero for ``l < max(m, |s|)``.

    The functions of :func:`jht._recursion.spin_weighted_lambda` (``spin = 0``:
    :func:`jht._recursion.normalized_legendre`), indexed by ``l`` from 0. Values below
    ~5e-91 are returned as zero. Needs float64 (``jax_enable_x64``).
    """
    _native._require()
    x = jnp.asarray(x, jnp.float64)
    ms = jnp.asarray(ms, jnp.int64)
    if x.ndim != 1 or ms.ndim != 1:
        raise ValueError("x and ms must be 1-d")
    if abs(int(spin)) > 3:
        raise ValueError(f"|spin| must be <= 3, got {spin}")
    out = jax.ShapeDtypeStruct((ms.shape[0], lmax + 1, x.shape[0]), jnp.float64)
    return jax.ffi.ffi_call("jht_legendre_lambda", out)(
        x, ms, *_seed_args(spin, lmax), spin=np.int64(spin), lmax=np.int64(lmax))
