"""Native off-grid stencil kernels through the XLA FFI: CPU (``native/src/offgrid.cc``) and
CUDA (``native/cuda/offgrid.cu``, loaded by :mod:`jht._native_cuda`).

``read(plan, g, x, y)`` and ``spread(plan, vals, x, y)`` compute what
``_nufft._interp_points`` and ``_nufft._spread_points`` compute. The CPU library is the
``jaxht-native`` package, ``$JHT_NATIVE_LIB``, or ``native/build/`` of a source checkout
(``native/build.sh``); this module also loads it and registers every CPU FFI target.
``available()`` says whether it loaded; not on a CPU the build does not support, or with a
``jaxht-native`` of another version. :func:`cuda_stencil` says whether the CUDA kernels are
loaded.

The read and spread are JAX primitives, linear in the grid / the point values, with rules for
forward and reverse differentiation and for ``vmap``. First derivatives with respect to the
points use the kernel's derivative weights (``order`` 1 and 2, d/dx and d/dy), accurate to
rounding up to the support edge, where the kernel's derivative is singular. Second and higher
derivatives in the pointing are taken by the JAX stencil (under ``"native"`` they raise).
Under ``vmap`` over grids or values at fixed points, one kernel call handles the batch and
computes the weights once per point; one grid at several point sets is one call over the
concatenated points; batched data at batched points loops.

On CPU and on a CUDA GPU the primitives run that platform's kernels where they are loaded;
elsewhere, compiled or eager, the JAX implementation. The other native primitives choose per
platform in the same way, through :func:`eager_rule` and per-platform lowerings. Callers
choose them through :mod:`jht._backend`, and :func:`stencil_branches` gives the
``platform_dependent`` branches of a stencil call.
"""

from __future__ import annotations

import ctypes
import math
import os
import warnings
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from . import _backend, _native_cuda
from ._nufft import TWO_PI, NufftPlan

_TARGETS = ("jht_read_f64", "jht_read_c128", "jht_spread_f64", "jht_spread_c128",
            "jht_legendre_lambda", "jht_legendre_synth", "jht_legendre_adjoint",
            "jht_ring_synth", "jht_ring_adjoint", "jht_ring_geometry",
            "jht_sgrid_synth_f64", "jht_sgrid_synth_c128", "jht_sgrid_adjoint_f64",
            "jht_sgrid_adjoint_c128")
_ABI = 4  # the kernels' interface version: jht_native_abi() of native/src/cpu_check.cc
_state: dict[str, bool] = {}
_lib: ctypes.CDLL | None = None
why_unavailable = "not loaded yet"  # the reason available() is False, for messages


def _library_path() -> Path | None:
    """``$JHT_NATIVE_LIB``, else the installed ``jaxht-native`` package (``jht_native``),
    else ``native/build/`` of a source checkout. Raises if the installed package's version
    is not jht's."""
    env = os.environ.get("JHT_NATIVE_LIB")
    if env:
        return Path(env)
    try:
        import jht_native  # type: ignore[import-not-found]
    except ImportError:
        pass
    else:
        from . import __version__

        if jht_native.__version__ != __version__:
            raise RuntimeError(f"jaxht-native {jht_native.__version__} does not match jaxht "
                               f"{__version__}: install jaxht[native]")
        return Path(jht_native.library_path())
    path = Path(__file__).resolve().parents[2] / "native" / "build" / "libjht_native.so"
    return path if path.exists() else None


def _load() -> ctypes.CDLL | None:
    """The library, its FFI targets registered; None (with a warning when something is
    installed but unusable) otherwise."""
    global why_unavailable
    try:
        path = _library_path()
    except RuntimeError as e:
        why_unavailable = str(e)
        warnings.warn(f"jht: native kernels not used: {e}", stacklevel=3)
        return None
    if path is None:
        why_unavailable = "not installed (pip install jaxht[native], or native/build.sh)"
        return None
    try:
        lib = ctypes.cdll.LoadLibrary(str(path))
    except OSError as e:
        why_unavailable = f"failed to load {path}: {e}"
        warnings.warn(f"jht: native kernels not used: {why_unavailable}", stacklevel=3)
        return None
    abi = getattr(lib, "jht_native_abi", None)
    if abi is None or abi() != _ABI:  # a library of another jht version (a stale build)
        why_unavailable = (f"{path} has kernel interface {abi() if abi else 1}, this jht needs "
                           f"{_ABI}: rebuild it (native/build.sh)")
        warnings.warn(f"jht: native kernels not used: {why_unavailable}", stacklevel=3)
        return None
    check = getattr(lib, "jht_native_cpu_supported", None)
    if check is not None and not check():
        why_unavailable = "built for x86-64-v3 (AVX2, FMA), which this CPU lacks"
        warnings.warn(f"jht: native kernels not used: {why_unavailable}", stacklevel=3)
        return None
    missing = [name for name in _TARGETS if not hasattr(lib, name)]
    if missing:  # a library of another jht version (a stale development build)
        why_unavailable = f"{path} lacks {', '.join(missing)}: rebuild it (native/build.sh)"
        warnings.warn(f"jht: native kernels not used: {why_unavailable}", stacklevel=3)
        return None
    for name in _TARGETS:
        jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(getattr(lib, name)), platform="cpu")
    why_unavailable = ""
    return lib


def available() -> bool:
    """Load and register the kernels once; True if they are usable (else see
    ``why_unavailable``)."""
    global _lib
    if "ok" not in _state:
        _lib = _load()
        _state["ok"] = _lib is not None
    return _state["ok"]


def clear_plan_cache() -> int:
    """The library's cached FFT plans dropped (:func:`jht.clear_plan_cache`); how many were
    held, 0 when the library is not loaded."""
    if not _state.get("ok") or _lib is None:
        return 0
    fn = _lib.jht_native_clear_plans
    fn.restype = ctypes.c_int64
    return int(fn())


def _es(t, beta: float, W: int):
    """The ES kernel of ``_nufft._es_kernel`` in NumPy, in the cancellation-free form
    ``exp(-beta z^2 / (1 + sqrt(1 - z^2)))`` (accurate to ~1e-16 near the centre, where
    ``sqrt(1 - z^2) - 1`` loses digits)."""
    z2 = (2.0 * t / W) ** 2
    inside = z2 < 1.0
    root = np.sqrt(np.where(inside, 1.0 - z2, 1.0))
    return np.where(inside, np.exp(-beta * z2 / (1.0 + root)), 0.0)


def _es_derivative(t, beta: float, W: int):
    """d/dt of :func:`_es` inside the support (interior taps), in the same stable form."""
    h = W / 2
    q = (h - t) * (h + t) / (h * h)
    return np.exp(beta * (np.sqrt(q) - 1.0)) * beta * (-(t / h) / np.sqrt(q)) / h


def _horner(coef: np.ndarray, x: np.ndarray) -> np.ndarray:
    """``sum_d coef[d] x^d`` (``coef`` ``(D + 1, ...)``, broadcast against ``x``)."""
    p = np.zeros(np.broadcast_shapes(coef.shape[1:], x.shape))
    for c in coef[::-1]:
        p = p * x + c
    return p


def _chebfit_mono(nodes: np.ndarray, f: np.ndarray, D: int) -> np.ndarray:
    """Degree-``D`` Chebyshev fit of ``f`` at ``nodes``, as ``D + 1`` monomial coefficients.

    ``nodes`` must be the ``n`` first-kind Chebyshev nodes ``cos(pi (k + 1/2) / n)``; the fit
    is their discrete cosine transform truncated to degree ``D``, which by discrete
    orthogonality is the least-squares fit at those nodes, computed with elementwise products
    and sums (no LAPACK) so that it is the same on every platform."""
    n = nodes.shape[0]
    k = np.arange(n) + 0.5
    if not np.allclose(nodes, np.cos(np.pi * k / n), rtol=0.0, atol=1e-15):
        raise ValueError("_chebfit_mono needs first-kind Chebyshev nodes")
    c = (2.0 / n) * np.sum(np.cos(np.pi * np.outer(np.arange(D + 1), k) / n) * f[None, :], axis=1)
    c[0] *= 0.5
    mono = np.polynomial.chebyshev.cheb2poly(c)
    out = np.zeros(D + 1)
    out[: mono.size] = mono  # cheb2poly drops trailing zeros
    return out


def _cpu_degrees(W: int) -> tuple[int, int] | None:
    """The CPU library's polynomial degrees (interior, edge) at stencil width ``W``; None if
    it is not loaded or does not support ``W``."""
    if not available() or _lib is None:
        return None
    D, De = ctypes.c_int64(), ctypes.c_int64()
    if _lib.jht_kernel_degrees(ctypes.c_int64(W), ctypes.byref(D), ctypes.byref(De)):
        return None
    return D.value, De.value


def _stencil_degrees(W: int) -> tuple[int, int] | None:
    """The polynomial degrees (interior, edge) at stencil width ``W`` of whichever library is
    loaded (both carry the same table); None if neither is or ``W`` is unsupported."""
    if available():
        return _cpu_degrees(W)
    return _native_cuda.kernel_degrees(W)


def _degrees(W: int) -> tuple[int, int]:
    """:func:`_stencil_degrees`, raising if there are none."""
    _require_stencil()
    d = _stencil_degrees(W)
    if d is None:
        raise ValueError(f"native kernels do not support stencil width {W}")
    return d


@lru_cache(maxsize=None)
def _kernel_poly(W: int, beta: float, D: int, derivative: bool = False) -> np.ndarray:
    """Coefficients ``(D + 1, W - 2)`` of the ES kernel's interior taps (or of their
    derivative d psi/dt), degree ``D``.

    Tap ``j = 1 .. W-2`` at fractional offset ``u = 2 (xi - ceil(xi)) + 1`` in ``(-1, 1]``
    sits at ``t = (u - 1) / 2 + W/2 - j``, where the kernel is analytic: a Chebyshev fit,
    as monomials for Horner evaluation. The derivative is fitted itself, not taken from the
    value's fit, whose derivative is ~D^2 times less accurate at the interval ends. Raises
    unless the fit is within ``max(1.5 x floor, 1e-15 x scale)`` of its target on a dense
    grid, the floor being the best of degrees ``D .. D + 8`` (rounding) and the scale the
    target's largest value.
    """
    f = _es_derivative if derivative else _es
    nodes = np.cos(np.pi * (np.arange(64) + 0.5) / 64)
    check = np.linspace(-1.0, 1.0, 4001)
    taps = np.arange(1, W - 1)
    target = f((check[:, None] - 1.0) / 2.0 + W / 2 - taps[None, :], beta, W)
    samples = f((nodes[:, None] - 1.0) / 2.0 + W / 2 - taps[None, :], beta, W)

    def fit(d):
        coef = np.stack([_chebfit_mono(nodes, samples[:, k], d) for k in range(taps.size)], 1)
        return coef, float(np.abs(_horner(coef[:, None, :], check[:, None]) - target).max())

    coef, err = fit(D)
    floor = min(fit(d)[1] for d in range(D, D + 9))
    if err > max(1.5 * floor, 1e-15 * float(np.abs(target).max())):
        what = "derivative" if derivative else "kernel"
        raise RuntimeError(f"degree {D} misses the ES {what} at W={W}: {err:.1e}")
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


def supports(plan: NufftPlan) -> bool:
    """Whether the stencil kernels (CPU or CUDA, whichever is loaded) cover ``plan``: a
    supported stencil width no wider than the grid, one kernel shape on both axes."""
    if plan.beta_k != plan.beta_m or plan.W > min(plan.nr, plan.nm):
        return False
    return _stencil_degrees(plan.W) is not None


def cuda_stencil(kind: str = "stencil_read") -> bool:
    """Whether the CUDA library is loaded and implements the stencil's ``kind``
    (``"stencil_read"`` or ``"stencil_spread"``)."""
    return _native_cuda.covers(kind, 0)


def stencil_branches(fn, kind: str) -> dict:
    """``platform_dependent`` branches running ``fn`` (a native stencil call) on the platforms
    whose kernels are loaded and implement ``kind`` (CPU: both; CUDA: :func:`cuda_stencil`), so
    that no branch traces a call into a library that is not there."""
    branches = {}
    if available():
        branches["cpu"] = fn
    if cuda_stencil(kind):
        branches["cuda"] = fn
    return branches


def _require():
    if not available():
        raise RuntimeError(f"jht native kernels unavailable: {why_unavailable}")


def _require_stencil():
    """Raise unless the CPU or the CUDA stencil kernels are loaded."""
    if not (available() or cuda_stencil()):
        raise RuntimeError(f"jht native kernels unavailable: CPU: {why_unavailable}; "
                           f"CUDA: {_native_cuda.why_unavailable}")


def _params(plan: NufftPlan) -> dict:
    """Primitive parameters: the k period ``nk`` (its scale), the stored rows ``nr`` from
    ``k0`` (``window``: unwrapped; else ``nr == nk``, ``k0 == 0``, periodic), ``nm``, the
    kernel."""
    if plan.beta_k != plan.beta_m:
        raise ValueError("native kernels assume one kernel shape on both axes")
    return dict(nk=plan.nk, nr=plan.nr, k0=plan.k0, window=plan.window, nm=plan.nm, W=plan.W,
                beta=float(plan.beta_k))


def eager_rule(native_impl, jax_impl, gpu_ok=None, gpu_impl=None):
    """Eager evaluation rule of a native primitive, choosing as its per-platform lowerings do
    under ``jit``: ``native_impl`` (the FFI call) when the first operand is on CPU and the CPU
    kernels are loaded; on a GPU, ``gpu_impl`` (default ``native_impl``) when
    ``gpu_ok(**params)`` (the CUDA kernels cover the call); ``jax_impl`` otherwise."""

    def impl(*args, **params):
        a = args[0]
        platform = (next(iter(a.devices())).platform if isinstance(a, jax.Array)
                    else _backend.default_platform())
        if platform == "cpu" and available():
            return native_impl(*args, **params)
        if platform == "gpu" and gpu_ok is not None and gpu_ok(**params):
            return (gpu_impl or native_impl)(*args, **params)
        return jax_impl(*args, **params)

    return impl


def platform_lowering(native_impl, jax_impl, ok):
    """A lowering rule that lowers ``native_impl`` when ``ok(**params)`` holds at lowering
    time (the kernels for this platform are loaded and cover the call), else ``jax_impl``."""

    def lower(ctx, *args, **params):
        fn = native_impl if ok(**params) else jax_impl
        return mlir.lower_fun(fn, multiple_results=False)(ctx, *args, **params)

    return lower


def cpu_ok(**_) -> bool:
    """``ok`` of :func:`platform_lowering` for the CPU kernels: the library is loaded."""
    return available()


def _ffi(kind: str, data, x, y, out_shape, *, nk, k0, window, W, nm, beta, order, **_):
    """The FFI call on a batch-major ``data`` (``(B, nr, nm)`` grids or ``(B, N)`` values)."""
    _require()
    D, De = _degrees(W)
    name = f"jht_{kind}_{'c128' if jnp.iscomplexobj(data) else 'f64'}"
    return jax.ffi.ffi_call(name, jax.ShapeDtypeStruct(out_shape, data.dtype))(
        data, x, y,
        jnp.asarray(_kernel_poly(W, beta, D)), jnp.asarray(_edge_poly(W, beta, De)),
        jnp.asarray(_kernel_poly(W, beta, D + 1, derivative=True)),
        W=np.int64(W), scale_k=np.float64(nk / TWO_PI), scale_m=np.float64(nm / TWO_PI),
        beta=np.float64(beta), order=np.int64(order), k0=np.int64(k0),
        window=np.int64(window),
    )


def _read_impl(g, x, y, *_tiles, nr, nm, **p):
    batch = g.shape[:-2]
    B = math.prod(batch)
    out = _ffi("read", g.reshape((B, nr, nm)), x, y, (B, x.shape[0]), nm=nm, **p)
    return out.reshape(batch + x.shape)


def _spread_impl(v, x, y, *_tiles, nr, nm, **p):
    batch = v.shape[:-1]
    B = math.prod(batch)
    out = _ffi("spread", v.reshape((B, x.shape[0])), x, y, (B, nr, nm), nm=nm, **p)
    return out.reshape(batch + (nr, nm))


def _cuda_ffi(kind: str, data, x, y, tiles, out_shape, *, nk, nr, k0, window, W, nm, beta, order,
              **_):
    """The CUDA FFI call (``native/cuda/offgrid.cu``) on batch-major ``data``; its second
    output, the scratch, is dropped. ``tiles``: ``()`` (the call sorts the points) or a
    prepared tile order ``(perm, tile_start)`` (the ``*_sorted`` targets)."""
    D, De = _degrees(W)
    name = (f"jht_cuda_{kind}{'_sorted' if tiles else ''}_"
            f"{'c128' if jnp.iscomplexobj(data) else 'f64'}")
    scratch = _native_cuda.stencil_scratch_bytes(x.shape[0], nr, nm)
    out, _scratch = jax.ffi.ffi_call(name, (jax.ShapeDtypeStruct(out_shape, data.dtype),
                                            jax.ShapeDtypeStruct((scratch,), jnp.uint8)))(
        data, x, y,
        jnp.asarray(_kernel_poly(W, beta, D)), jnp.asarray(_edge_poly(W, beta, De)),
        jnp.asarray(_kernel_poly(W, beta, D + 1, derivative=True)), *tiles,
        W=np.int64(W), scale_k=np.float64(nk / TWO_PI), scale_m=np.float64(nm / TWO_PI),
        beta=np.float64(beta), order=np.int64(order), k0=np.int64(k0),
        window=np.int64(window),
    )
    return out


def _read_cuda(g, x, y, *tiles, nr, nm, **p):
    batch = g.shape[:-2]
    B = math.prod(batch)
    out = _cuda_ffi("read", g.reshape((B, nr, nm)), x, y, tiles, (B, x.shape[0]), nr=nr, nm=nm,
                    **p)
    return out.reshape(batch + x.shape)


def _spread_cuda(v, x, y, *tiles, nr, nm, **p):
    batch = v.shape[:-1]
    B = math.prod(batch)
    out = _cuda_ffi("spread", v.reshape((B, x.shape[0])), x, y, tiles, (B, nr, nm), nr=nr, nm=nm,
                    **p)
    return out.reshape(batch + (nr, nm))


# Operands: data, x, y and optionally a prepared tile order (perm (N,), tile_start
# (ntiles + 1,) int32: PreparedPoints.tile_order / tile_start), which only the CUDA kernels use
# (they skip their sort); the CPU kernels and the JAX implementation ignore it.
read_p = Primitive("jht_native_read")  # (*batch, nr, nm) grids, (N,) points -> (*batch, N)
spread_p = Primitive("jht_native_spread")  # (*batch, N) values, (N,) points -> (*batch, nr, nm)
read_p.def_abstract_eval(lambda g, x, y, *t, **p: ShapedArray(g.shape[:-2] + x.shape, g.dtype))
spread_p.def_abstract_eval(
    lambda v, x, y, *t, nr, nm, **p: ShapedArray(v.shape[:-1] + (nr, nm), v.dtype))


class _Shape(NamedTuple):
    """The fields of a NUFFT plan the JAX stencil functions use."""

    nk: int
    nm: int
    W: int
    beta_k: float
    beta_m: float
    window: bool
    k0: int
    nr: int


def _read_jax(g, x, y, *_tiles, nk, nr, k0, window, nm, W, beta, order):
    """:func:`_read_impl` in JAX (``_nufft._interp_points_jax``; derivative orders by
    ``jvp`` in the points: each output depends on its own point only)."""
    from ._nufft import _interp_points_jax

    shape = _Shape(nk, nm, W, beta, beta, window, k0, nr)
    batch = g.shape[:-2]

    def one(g2):
        if order == 0:
            return _interp_points_jax(shape, g2, x, y)
        if order == 1:
            return jax.jvp(lambda x: _interp_points_jax(shape, g2, x, y), (x,), (jnp.ones_like(x),))[1]
        return jax.jvp(lambda y: _interp_points_jax(shape, g2, x, y), (y,), (jnp.ones_like(y),))[1]

    out = jax.vmap(one)(g.reshape((-1, nr, nm)))
    return out.reshape(batch + x.shape)


def _spread_jax(v, x, y, *_tiles, nr, nm, order, **p):
    """:func:`_spread_impl` in JAX: the exact transpose of :func:`_read_jax`."""
    batch = v.shape[:-1]
    zero = jnp.zeros((nr, nm), v.dtype)

    def one(v1):
        read = lambda g: _read_jax(g, x, y, nr=nr, nm=nm, order=order, **p)  # noqa: E731
        return jax.linear_transpose(read, zero)(v1)[0]

    out = jax.vmap(one)(v.reshape((-1, x.shape[0])))
    return out.reshape(batch + (nr, nm))


def _cuda_ok(kind):
    return lambda **_: cuda_stencil(kind)


read_p.def_impl(eager_rule(_read_impl, _read_jax, _cuda_ok("stencil_read"), _read_cuda))
spread_p.def_impl(eager_rule(_spread_impl, _spread_jax, _cuda_ok("stencil_spread"), _spread_cuda))

# CPU and CUDA: the native kernels where they are loaded (chosen when the program is lowered).
# Elsewhere the JAX implementation, so that a program holding these primitives (a
# platform_dependent branch never taken there) lowers on every platform, e.g. for
# multi-platform export.
mlir.register_lowering(read_p, platform_lowering(_read_impl, _read_jax, cpu_ok), platform="cpu")
mlir.register_lowering(spread_p, platform_lowering(_spread_impl, _spread_jax, cpu_ok),
                       platform="cpu")
mlir.register_lowering(read_p, platform_lowering(_read_cuda, _read_jax, _cuda_ok("stencil_read")),
                       platform="cuda")
mlir.register_lowering(spread_p,
                       platform_lowering(_spread_cuda, _spread_jax, _cuda_ok("stencil_spread")),
                       platform="cuda")
for _platform in ("rocm", "tpu"):
    mlir.register_lowering(read_p, mlir.lower_fun(_read_jax, multiple_results=False),
                           platform=_platform)
    mlir.register_lowering(spread_p, mlir.lower_fun(_spread_jax, multiple_results=False),
                           platform=_platform)


def _zero(t) -> bool:
    return type(t) is ad.Zero


def _second_order(order: int, dx, dy) -> bool:
    """Whether a JVP differentiates derivative weights (``order`` 1, 2) in the points: a second
    derivative in the pointing, which the kernels do not have. The JAX stencil then takes it
    (:func:`_jax_jvp`); under ``"native"`` it raises."""
    if order == 0 or (_zero(dx) and _zero(dy)):
        return False
    if _backend.get_backend() == "native":
        raise NotImplementedError(
            "native backend: second derivatives with respect to the points are not "
            'implemented by the native kernels; jht.set_backend("auto") takes them with the '
            "JAX implementation")
    return True


def _jax_jvp(jax_fn, primals, tangents, p):
    """The JVP of a primitive through its JAX implementation ``jax_fn`` (data and points; a
    tile order does not change the value)."""
    tangents = tuple(ad.instantiate_zeros(t) if _zero(t) else t for t in tangents[:3])
    return jax.jvp(lambda *a: jax_fn(*a, **p), primals[:3], tangents)


def _read_jvp(primals, tangents, **p):
    g, x, y, *t = primals
    dg, dx, dy = tangents[:3]
    if _second_order(p["order"], dx, dy):
        return _jax_jvp(_read_jax, primals, tangents, p)
    out = read_p.bind(g, x, y, *t, **p)
    terms = []
    if not _zero(dg):
        terms.append(read_p.bind(dg, x, y, *t, **p))
    if not _zero(dx):
        terms.append(read_p.bind(g, x, y, *t, **{**p, "order": 1}) * dx)
    if not _zero(dy):
        terms.append(read_p.bind(g, x, y, *t, **{**p, "order": 2}) * dy)
    return out, (sum(terms[1:], terms[0]) if terms else jnp.zeros_like(out))


def _spread_jvp(primals, tangents, **p):
    v, x, y, *t = primals
    dv, dx, dy = tangents[:3]
    if _second_order(p["order"], dx, dy):
        return _jax_jvp(_spread_jax, primals, tangents, p)
    out = spread_p.bind(v, x, y, *t, **p)
    terms = []
    if not _zero(dv):
        terms.append(spread_p.bind(dv, x, y, *t, **p))
    if not _zero(dx):
        terms.append(spread_p.bind(v * dx, x, y, *t, **{**p, "order": 1}))
    if not _zero(dy):
        terms.append(spread_p.bind(v * dy, x, y, *t, **{**p, "order": 2}))
    return out, (sum(terms[1:], terms[0]) if terms else jnp.zeros_like(out))


def _linear_in_data(x, y) -> None:
    if ad.is_undefined_primal(x) or ad.is_undefined_primal(y):
        raise NotImplementedError("the native read and spread are linear in the data only")


def _read_transpose(ct, g, x, y, *t, **p):
    _linear_in_data(x, y)
    rest = (None,) * (2 + len(t))
    if _zero(ct):
        return (ad.Zero(g.aval),) + rest
    return (spread_p.bind(ct, x, y, *t, **p),) + rest


def _spread_transpose(ct, v, x, y, *t, **p):
    _linear_in_data(x, y)
    rest = (None,) * (2 + len(t))
    if _zero(ct):
        return (ad.Zero(v.aval),) + rest
    return (read_p.bind(ct, x, y, *t, **p),) + rest


def _batched_points(x, y, dx, dy):
    """``x``, ``y`` with their batch axis first and a common batch size."""
    size = (x.shape[dx] if dx is not None else y.shape[dy])
    x = jnp.moveaxis(x, dx, 0) if dx is not None else jnp.broadcast_to(x, (size,) + x.shape)
    y = jnp.moveaxis(y, dy, 0) if dy is not None else jnp.broadcast_to(y, (size,) + y.shape)
    return size, x, y


def _read_batch(args, dims, **p):
    g, x, y, *t = args
    dg, dx, dy, *dt = dims
    keep = t if all(d is None for d in dt) else ()  # a batched tile order is dropped
    if dx is None and dy is None:  # grids batched at fixed points: one kernel call
        if dg is None:
            return read_p.bind(g, x, y, **p), batching.not_mapped
        return read_p.bind(jnp.moveaxis(g, dg, 0), x, y, *keep, **p), 0
    # batched points: a tile order no longer describes them; it is dropped
    size, x, y = _batched_points(x, y, dx, dy)
    if dg is None:  # one grid at several point sets: the sets concatenated
        out = read_p.bind(g, x.reshape(-1), y.reshape(-1), **p)
        return out.reshape(g.shape[:-2] + x.shape), g.ndim - 2
    g = jnp.moveaxis(g, dg, 0)
    return jax.lax.map(lambda a: read_p.bind(*a, **p), (g, x, y)), 0


def _spread_batch(args, dims, **p):
    v, x, y, *t = args
    dv, dx, dy, *dt = dims
    keep = t if all(d is None for d in dt) else ()  # a batched tile order is dropped
    if dx is None and dy is None:  # values batched at fixed points: one kernel call
        if dv is None:
            return spread_p.bind(v, x, y, **p), batching.not_mapped
        return spread_p.bind(jnp.moveaxis(v, dv, 0), x, y, *keep, **p), 0
    # batched points: a tile order no longer describes them; it is dropped
    size, x, y = _batched_points(x, y, dx, dy)
    v = jnp.moveaxis(v, dv, 0) if dv is not None else jnp.broadcast_to(v, (size,) + v.shape)
    return jax.lax.map(lambda a: spread_p.bind(*a, **p), (v, x, y)), 0


ad.primitive_jvps[read_p] = _read_jvp
ad.primitive_jvps[spread_p] = _spread_jvp
ad.primitive_transposes[read_p] = _read_transpose
ad.primitive_transposes[spread_p] = _spread_transpose
batching.primitive_batchers[read_p] = _read_batch
batching.primitive_batchers[spread_p] = _spread_batch


def _points(x, y):
    x, y = jnp.asarray(x, jnp.float64), jnp.asarray(y, jnp.float64)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError(f"points must be two (N,) arrays; got {x.shape} and {y.shape}")
    return x, y


def _tiles(tiles, npts: int) -> tuple:
    """A prepared tile order as primitive operands: ``()`` or ``(perm, tile_start)``."""
    if tiles is None:
        return ()
    perm, start = (jnp.asarray(a, jnp.int32) for a in tiles)
    if perm.shape != (npts,) or start.ndim != 1:
        raise ValueError(f"tile order must be ({npts},) and (ntiles + 1,); got {perm.shape}, "
                         f"{start.shape}")
    return perm, start


def read(plan: NufftPlan, g, x, y, order: int = 0, tiles=None):
    """Stencil read of the grid ``g`` ``(*batch, nr, nm)`` (float64 or complex128) at the
    points ``x, y`` ``(N,)``: ``(*batch, N)``. ``order`` 1 / 2: with the kernel's d/dx /
    d/dy weights. ``tiles``: a prepared tile order ``(perm, tile_start)``
    (:class:`jht._nufft.PreparedPoints`), with which the CUDA kernels skip their sort; it
    affects speed only (a point not in the tile it is listed under is read directly). On a
    windowed plan a point whose stencil leaves the window reads NaN in the CPU and CUDA
    kernels, as does a point with a non-finite coordinate; the JAX implementation
    run on other platforms clamps its rows to the window (and reads 0 at a non-finite
    coordinate) instead, so callers reject such points themselves (``_nufft.in_window``,
    ``_nufft.coord_ok``)."""
    _require_stencil()
    g = jnp.asarray(g)
    if g.shape[-2:] != (plan.nr, plan.nm):
        raise ValueError(f"grid must end in ({plan.nr}, {plan.nm}); got {g.shape}")
    x, y = _points(x, y)
    return read_p.bind(g, x, y, *_tiles(tiles, x.shape[0]), **_params(plan), order=order)


def spread(plan: NufftPlan, vals, x, y, order: int = 0, tiles=None):
    """Transpose of :func:`read`: values ``(*batch, N)`` onto ``(*batch, nr, nm)`` grids
    (``tiles`` as in :func:`read`). On a
    windowed plan a point whose stencil leaves the window adds nothing in the CPU and CUDA
    kernels (on other platforms it is clamped to the window, as in :func:`read`); a point
    with a non-finite coordinate adds nothing on any platform."""
    _require_stencil()
    vals = jnp.asarray(vals)
    x, y = _points(x, y)
    if vals.shape[-1:] != x.shape:
        raise ValueError(f"values must end in ({x.shape[0]},); got {vals.shape}")
    return spread_p.bind(vals, x, y, *_tiles(tiles, x.shape[0]), **_params(plan), order=order)
