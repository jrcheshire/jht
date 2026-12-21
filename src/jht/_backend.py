"""Backend selection: jht's JAX implementation or its native kernels.

Some kernels have compiled implementations next to the JAX one.

* CPU (``jht._native``, built from ``native/``, package ``jaxht-native``): the Legendre
  contraction and the ring stage (per-ring FFTs and assembly) of the on-grid transforms
  (``synthesis``, ``adjoint_synthesis`` and everything built on them), the Legendre
  contraction and the grid stage (theta and phi passes) of the off-grid transforms, and the
  off-grid stencil read and its transpose (``synthesis_general``,
  ``adjoint_synthesis_general``, ``grid_to_points``, ``points_to_grid`` and their real-DOF
  wrappers).
* CUDA (``jht._native_cuda``, built from ``native/cuda/``, packages ``jaxht-native-cuda12`` /
  ``-cuda13``): the Legendre contraction of the on-grid and off-grid transforms, the on-grid
  ring stage and the off-grid stencil read and spread. The off-grid grid stage runs the JAX
  implementation on GPU.

:func:`set_backend` chooses between the native kernels and the JAX implementation; which
platform a program runs on is JAX's device placement, and each platform runs its own kernels.
"""

from __future__ import annotations

import jax.numpy as jnp

_LEGAL = ("auto", "jax", "native")
_BACKEND = "auto"


def set_backend(backend: str) -> None:
    """Select the implementation of kernels that have a native version.

    * ``"auto"`` (default) -- the native kernels of the platform a program runs on (CPU or
      CUDA) where they are installed and support the call (float64 / complex128 data, first
      derivatives with respect to the points), the JAX implementation otherwise. The native
      Legendre contractions recompute the recursion and ignore stored tables (``tables=``);
    * ``"jax"`` -- always the JAX implementation;
    * ``"native"`` -- as ``"auto"``, but raising on CPU where the CPU kernels do not apply.
      On a GPU, stages without CUDA kernels (the off-grid grid stage and stencil) run the
      JAX implementation.

    The two agree to rounding (gated at <= 1e-12 relative, ``docs/validation.md``).
    Process-global, like :func:`jht.set_azimuth_fft_mode`, and read when a transform is
    traced: set it before compiling. Raises ``ValueError`` for an unknown name and
    ``RuntimeError`` for ``"native"`` when neither the CPU nor the CUDA kernels load.
    """
    if backend not in _LEGAL:
        raise ValueError(f"unknown backend {backend!r}; expected one of {_LEGAL}")
    if backend == "native":
        native = _native_module()
        if native is None or not (native.available() or _cuda_available()):
            raise RuntimeError(f"the native kernels are unavailable: {_why()}")
    global _BACKEND
    _BACKEND = backend


def _native_module():
    """``jht._native``, or None when this JAX lacks the FFI and primitive APIs it uses."""
    try:
        from . import _native
    except (ImportError, AttributeError):
        return None
    return _native


def _why() -> str:
    """Why the native kernels are unavailable: the CPU loader's reason and the CUDA loader's."""
    native = _native_module()
    if native is None:
        return "this JAX is too old for them"
    try:
        from . import _native_cuda
    except (ImportError, AttributeError):
        return native.why_unavailable
    _native_cuda.available()
    return f"CPU: {native.why_unavailable}; CUDA: {_native_cuda.why_unavailable}"


def _cuda_available() -> bool:
    """Whether the native CUDA kernels are loaded and usable."""
    try:
        from . import _native_cuda
    except (ImportError, AttributeError):
        return False
    return _native_cuda.available()


def clear_plan_cache() -> int:
    """Release the FFT plans the native CPU kernels cache; returns how many were held.

    The on-grid ring stage keeps one plan per ring length for the life of the process: at
    the largest nside used, ~5.5 nside^2 complex values once spin 0 has run and ~10.5
    nside^2 once both spins have. The off-grid grid stage keeps a few small ones. The next
    transform rebuilds the plans it needs (a one-time cost per ring length); a transform
    running in another thread keeps the ones it holds, so this is safe to call at any time.
    Returns 0 when the native kernels are not in use.
    """
    native = _native_module()
    return 0 if native is None else native.clear_plan_cache()


def get_backend() -> str:
    """Return the current backend setting (see :func:`set_backend`)."""
    return _BACKEND


def use_native(what: str, plan, data, *coords) -> bool:
    """Whether a stencil call for ``plan`` (a NUFFT plan) on ``data`` at points ``coords``
    takes the native branch (each platform then runs its kernels where they are loaded, the
    JAX implementation elsewhere): stencil kernels are loaded (on a CPU default device the CPU
    kernels, on a GPU the CPU or the CUDA ones) and cover the plan, float64 / complex128 data,
    float64 coordinates. Under ``"native"``, raises where it cannot (``what`` names the
    call)."""
    if _BACKEND == "jax":
        return False
    _native = _native_module()
    reason = None
    if _native is None or not (
        _native.available()
        or (default_platform() != "cpu" and _native.cuda_stencil("stencil_read"))
    ):
        reason = f"are unavailable ({_why()})"
    elif not _native.supports(plan):
        reason = f"do not cover stencil width {plan.W} on a {plan.nk} x {plan.nm} grid"
    elif jnp.result_type(data) not in (jnp.float64, jnp.complex128):
        reason = f"take float64 / complex128 data, not {jnp.result_type(data)}"
    elif any(jnp.result_type(c) != jnp.float64 for c in coords):
        reason = "take float64 point coordinates"
    if reason is not None and _BACKEND == "native":
        raise RuntimeError(f"native backend: {what}: the native kernels {reason}")
    return reason is None


def use_native_legendre(what: str) -> bool:
    """Whether the Legendre contraction (and, for the on-grid transforms, the ring stage) of
    ``what`` takes the native branch: the CPU or the CUDA kernels are available and float64 is
    enabled (each platform then runs its kernels where they cover the call, the JAX
    implementation elsewhere). Under ``"native"``, raises where it cannot."""
    if _BACKEND == "jax":
        return False
    import jax

    _native = _native_module()
    reason = None
    if _native is None or not (_native.available() or _cuda_available()):
        reason = f"are unavailable ({_why()})"
    elif not getattr(jax.config, "jax_enable_x64", False):
        reason = "need float64 (jax_enable_x64)"
    if reason is not None and _BACKEND == "native":
        raise RuntimeError(f"native backend: {what}: the native kernels {reason}")
    return reason is None


def use_native_grid(what: str, data) -> bool:
    """Whether the off-grid grid stage of ``what`` takes the native CPU branch: the CPU kernels
    are available, float64 is enabled and ``data`` is complex128 or float64. Under
    ``"native"``, raises where it cannot."""
    if not use_native_legendre(what):
        return False
    _native = _native_module()
    if _native is None or not _native.available():
        return False
    if jnp.result_type(data) not in (jnp.float64, jnp.complex128):
        if _BACKEND == "native":
            raise RuntimeError(f"native backend: {what}: the native kernels take float64 / "
                               f"complex128 data, not {jnp.result_type(data)}")
        return False
    return True


def default_platform() -> str:
    """Platform of the default device: the ``jax.default_device`` setting (a device or a
    platform name) if any, else ``jax.default_backend()``."""
    import jax

    d = jax.config.jax_default_device
    if d is None:
        return jax.default_backend()
    return d if isinstance(d, str) else d.platform


def refuse(what: str) -> None:
    """Under ``"native"``, raise for a call the native kernels do not cover."""
    if _BACKEND == "native":
        raise RuntimeError(f"native backend: {what} is not supported by the native kernels")
