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
_state: dict[str, object] = {}


def _library_path() -> Path | None:
    env = os.environ.get("JHT_NATIVE_LIB")
    if env:
        return Path(env)
    path = Path(__file__).resolve().parents[2] / "native" / "build" / "libjht_native.so"
    return path if path.exists() else None


def available() -> bool:
    """Load and register the kernels once; True if they are usable."""
    if "ok" not in _state:
        path = _library_path()
        ok = False
        if path is not None:
            lib = ctypes.cdll.LoadLibrary(str(path))
            for name in _TARGETS:
                jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(getattr(lib, name)),
                                            platform="cpu")
            _state["lib"] = lib
            ok = True
        _state["ok"] = ok
    return bool(_state["ok"])


def _es(t, beta: float, W: int):
    """The ES kernel of ``_nufft._es_kernel`` in NumPy, in the cancellation-free form
    ``exp(-beta z^2 / (1 + sqrt(1 - z^2)))`` (accurate to ~1e-16 near the centre, where
    ``sqrt(1 - z^2) - 1`` loses digits)."""
    z2 = (2.0 * t / W) ** 2
    inside = z2 < 1.0
    root = np.sqrt(np.where(inside, 1.0 - z2, 1.0))
    return np.where(inside, np.exp(-beta * z2 / (1.0 + root)), 0.0)


@lru_cache(maxsize=None)
def _kernel_poly(W: int, beta: float) -> np.ndarray:
    """Per-tap polynomial coefficients ``(D + 1, W)`` of the ES kernel's interior taps.

    Tap ``j`` at fractional offset ``u = 2 (xi - ceil(xi)) + 1`` in ``(-1, 1]`` sits at
    ``t = (u - 1) / 2 + W/2 - j``. Taps ``1 .. W-2`` are analytic on their intervals and
    are fitted (Chebyshev, converted to monomials for Horner evaluation); the degree is
    the lowest within ``max(1.5 x floor, 1e-15)`` of the kernel on a dense grid, the
    floor being the best any degree reaches. The edge taps ``0`` and ``W-1`` hold the
    support edge's square-root singularity; the kernel evaluates them exactly, and their
    columns here are zero.
    """
    nodes = np.cos(np.pi * (np.arange(64) + 0.5) / 64)
    check = np.linspace(-1.0, 1.0, 4001)
    inner = np.arange(1, W - 1)
    target = _es((check[None, :] - 1.0) / 2.0 + W / 2 - inner[:, None], beta, W)
    samples = [_es((nodes - 1.0) / 2.0 + W / 2 - j, beta, W) for j in inner]
    fits, errors = {}, {}
    for D in range(2, 2 * W + 4):
        coef = np.zeros((D + 1, W))
        for k, f in zip(inner, samples, strict=True):
            mono = np.polynomial.chebyshev.cheb2poly(np.polynomial.chebyshev.chebfit(nodes, f, D))
            coef[: mono.size, k] = mono
        p = np.zeros((inner.size, check.size))
        for c in coef[::-1, inner]:
            p = p * check[None, :] + c[:, None]
        fits[D], errors[D] = coef, float(np.abs(p - target).max())
    bound = max(1.5 * min(errors.values()), 1e-15)
    D = min(d for d, e in errors.items() if e <= bound)
    return np.ascontiguousarray(fits[D])


def _coef(plan: NufftPlan):
    if plan.beta_k != plan.beta_m:
        raise ValueError("native kernels assume one kernel shape on both axes")
    return jnp.asarray(_kernel_poly(plan.W, plan.beta_k))


def _attrs(plan: NufftPlan) -> dict:
    return dict(
        W=np.int64(plan.W),
        scale_k=np.float64(plan.nk / TWO_PI),
        scale_m=np.float64(plan.nm / TWO_PI),
        beta_k=np.float64(plan.beta_k),
        beta_m=np.float64(plan.beta_m),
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
        g, jnp.asarray(x, jnp.float64), jnp.asarray(y, jnp.float64), _coef(plan), **_attrs(plan)
    )


def spread(plan: NufftPlan, vals, x, y):
    """Transpose of :func:`read`: point values onto the ``(nk, nm)`` grid."""
    _require()
    vals = jnp.asarray(vals)
    name = "jht_spread_c128" if jnp.iscomplexobj(vals) else "jht_spread_f64"
    out = jax.ShapeDtypeStruct((plan.nk, plan.nm), vals.dtype)
    return jax.ffi.ffi_call(name, out, vmap_method="sequential")(
        vals, jnp.asarray(x, jnp.float64), jnp.asarray(y, jnp.float64), _coef(plan),
        **_attrs(plan)
    )
