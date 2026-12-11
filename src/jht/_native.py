"""Native CPU off-grid kernels (``native/src/offgrid.cc``) through the XLA FFI.

``read(plan, g, x, y)`` and ``spread(plan, vals, x, y)`` compute what
``_nufft._interp_points`` and ``_nufft._spread_points`` compute, on CPU, from a shared
library built by ``native/build.sh``. ``available()`` says whether it loaded; the
library is found at ``$JHT_NATIVE_LIB`` or ``native/build/libjht_native.so`` in a source
checkout. Neither function carries derivative rules yet.
"""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from ._nufft import TWO_PI, NufftPlan

_TARGETS = ("jht_read_f64", "jht_read_c128", "jht_spread_f64", "jht_spread_c128")
_state: dict[str, bool] = {}
_lib: ctypes.CDLL | None = None


def _library_path() -> Path | None:
    env = os.environ.get("JHT_NATIVE_LIB")
    if env:
        return Path(env)
    path = Path(__file__).resolve().parents[2] / "native" / "build" / "libjht_native.so"
    return path if path.exists() else None


def available() -> bool:
    """Load and register the kernels once; True if they are usable."""
    global _lib
    if "ok" not in _state:
        path = _library_path()
        if path is not None:
            _lib = ctypes.cdll.LoadLibrary(str(path))
            for name in _TARGETS:
                jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(getattr(_lib, name)),
                                            platform="cpu")
        _state["ok"] = _lib is not None
    return _state["ok"]


def _es(t, beta: float, W: int):
    """The ES kernel of ``_nufft._es_kernel`` in NumPy, in the cancellation-free form
    ``exp(-beta z^2 / (1 + sqrt(1 - z^2)))`` (accurate to ~1e-16 near the centre, where
    ``sqrt(1 - z^2) - 1`` loses digits)."""
    z2 = (2.0 * t / W) ** 2
    inside = z2 < 1.0
    root = np.sqrt(np.where(inside, 1.0 - z2, 1.0))
    return np.where(inside, np.exp(-beta * z2 / (1.0 + root)), 0.0)


def _horner(coef: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``sum_d coef[d] x^d`` (``coef`` ``(D + 1, ...)``, broadcast against ``x``)."""
    p = np.zeros(np.broadcast_shapes(coef.shape[1:], x.shape))
    for c in coef[::-1]:
        p = p * x + c
    return p


def _chebfit_mono(nodes: np.ndarray, f: np.ndarray, D: int) -> np.ndarray:
    """Degree-``D`` Chebyshev fit of ``f`` at ``nodes``, as ``D + 1`` monomial coefficients."""
    mono = np.polynomial.chebyshev.cheb2poly(np.polynomial.chebyshev.chebfit(nodes, f, D))
    out = np.zeros(D + 1)
    out[: mono.size] = mono  # cheb2poly drops trailing zeros
    return out


def _degrees(W: int) -> tuple[int, int]:
    """The library's polynomial degrees (interior, edge) at stencil width ``W``."""
    _require()
    assert _lib is not None
    D, De = ctypes.c_int64(), ctypes.c_int64()
    if _lib.jht_kernel_degrees(ctypes.c_int64(W), ctypes.byref(D), ctypes.byref(De)):
        raise ValueError(f"native kernels do not support stencil width {W}")
    return D.value, De.value


@lru_cache(maxsize=None)
def _kernel_poly(W: int, beta: float, D: int) -> np.ndarray:
    """Coefficients ``(D + 1, W - 2)`` of the ES kernel's interior taps, degree ``D``.

    Tap ``j = 1 .. W-2`` at fractional offset ``u = 2 (xi - ceil(xi)) + 1`` in ``(-1, 1]``
    sits at ``t = (u - 1) / 2 + W/2 - j``, where the kernel is analytic: a Chebyshev fit,
    as monomials for Horner evaluation. Raises unless the fit is within
    ``max(1.5 x floor, 1e-15)`` of the kernel on a dense grid, the floor being the best
    of degrees ``D .. D + 8`` (rounding).
    """
    nodes = np.cos(np.pi * (np.arange(64) + 0.5) / 64)
    check = np.linspace(-1.0, 1.0, 4001)
    taps = np.arange(1, W - 1)
    target = _es((check[:, None] - 1.0) / 2.0 + W / 2 - taps[None, :], beta, W)
    samples = _es((nodes[:, None] - 1.0) / 2.0 + W / 2 - taps[None, :], beta, W)

    def fit(d):
        coef = np.stack([_chebfit_mono(nodes, samples[:, k], d) for k in range(taps.size)], 1)
        return coef, float(np.abs(_horner(coef[:, None, :], check[:, None]) - target).max())

    coef, err = fit(D)
    floor = min(fit(d)[1] for d in range(D, D + 9))
    if err > max(1.5 * floor, 1e-15):
        raise RuntimeError(f"degree {D} misses the ES kernel at W={W}: {err:.1e}")
    return np.ascontiguousarray(coef)


@lru_cache(maxsize=None)
def _edge_poly(W: int, beta: float, De: int) -> np.ndarray:
    """Coefficients ``(De + 1,)`` of the ES kernel's edge taps, degree ``De``.

    An edge tap at distance ``delta`` in ``[0, 1]`` from the support end, ``t = W/2 -
    delta``, has a square-root singularity in ``delta`` and is analytic in
    ``sqrt(delta)``: fitted in ``s = 2 sqrt(delta) - 1``. Raises unless within ``1e-16``
    of the kernel on a dense grid (``delta > 0``: the support edge itself is excluded, as
    in the kernel).
    """
    nodes = np.cos(np.pi * (np.arange(96) + 0.5) / 96)
    coef = _chebfit_mono(nodes, _es(W / 2 - ((nodes + 1.0) / 2.0) ** 2, beta, W), De)
    check = np.linspace(-1.0, 1.0, 4001)[1:]
    err = float(np.abs(_horner(coef, check) - _es(W / 2 - ((check + 1.0) / 2.0) ** 2, beta, W)).max())
    if err > 1e-16:
        raise RuntimeError(f"degree {De} misses the ES kernel's edge taps at W={W}: {err:.1e}")
    return coef


def _coefs(plan: NufftPlan):
    if plan.beta_k != plan.beta_m:
        raise ValueError("native kernels assume one kernel shape on both axes")
    D, De = _degrees(plan.W)
    return (jnp.asarray(_kernel_poly(plan.W, plan.beta_k, D)),
            jnp.asarray(_edge_poly(plan.W, plan.beta_k, De)))


def _attrs(plan: NufftPlan) -> dict:
    return dict(
        W=np.int64(plan.W),
        scale_k=np.float64(plan.nk / TWO_PI),
        scale_m=np.float64(plan.nm / TWO_PI),
    )


def _require():
    if not available():
        raise RuntimeError("jht native kernels are not built (run native/build.sh)")


def read(plan: NufftPlan, g, x, y):
    """Stencil read of the grid ``g`` ``(nk, nm)`` (float64 or complex128) at ``x, y``."""
    _require()
    g = jnp.asarray(g)
    name = "jht_read_c128" if jnp.iscomplexobj(g) else "jht_read_f64"
    out = jax.ShapeDtypeStruct(jnp.shape(x), g.dtype)
    return jax.ffi.ffi_call(name, out, vmap_method="sequential")(
        g, jnp.asarray(x, jnp.float64), jnp.asarray(y, jnp.float64), *_coefs(plan),
        **_attrs(plan)
    )


def spread(plan: NufftPlan, vals, x, y):
    """Transpose of :func:`read`: point values onto the ``(nk, nm)`` grid."""
    _require()
    vals = jnp.asarray(vals)
    name = "jht_spread_c128" if jnp.iscomplexobj(vals) else "jht_spread_f64"
    out = jax.ShapeDtypeStruct((plan.nk, plan.nm), vals.dtype)
    return jax.ffi.ffi_call(name, out, vmap_method="sequential")(
        vals, jnp.asarray(x, jnp.float64), jnp.asarray(y, jnp.float64), *_coefs(plan),
        **_attrs(plan)
    )
