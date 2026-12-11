"""Backend selection: jht's JAX implementation or its native CPU kernels.

Some kernels have a compiled CPU implementation (``jht._native``, built from
``native/``) next to the JAX one; currently the off-grid stencil read and its transpose
(``synthesis_general``, ``adjoint_synthesis_general``, ``grid_to_points``,
``points_to_grid`` and their real-DOF wrappers). :func:`set_backend` chooses between
them; on other platforms (GPU) the JAX implementation always runs.
"""

from __future__ import annotations

import jax.numpy as jnp

_LEGAL = ("auto", "jax", "native")
_BACKEND = "auto"


def set_backend(backend: str) -> None:
    """Select the implementation of kernels that have a native CPU version.

    * ``"auto"`` (default) -- the native kernels on CPU when they are installed and
      support the call (float64 / complex128 data, first derivatives with respect to the
      points), the JAX implementation otherwise;
    * ``"jax"`` -- always the JAX implementation;
    * ``"native"`` -- the native kernels on CPU, raising where they do not apply.

    The two agree to rounding (~1e-14 relative). Process-global, like
    :func:`jht.set_azimuth_fft_mode`, and read when a transform is traced: set it before
    compiling.
    """
    if backend not in _LEGAL:
        raise ValueError(f"unknown backend {backend!r}; expected one of {_LEGAL}")
    if backend == "native":
        from . import _native

        if not _native.available():
            raise RuntimeError(
                "the native kernels are not installed (build them with native/build.sh, "
                "or set JHT_NATIVE_LIB)"
            )
    global _BACKEND
    _BACKEND = backend


def get_backend() -> str:
    """Return the current backend setting (see :func:`set_backend`)."""
    return _BACKEND


def use_native(what: str, plan, data, *coords) -> bool:
    """Whether a kernel for ``plan`` (a NUFFT plan) on ``data`` at points ``coords`` takes
    the native CPU branch: a plan the kernels cover, float64 / complex128 data, float64
    coordinates. Under ``"native"``, raises where it cannot (``what`` names the call)."""
    if _BACKEND == "jax":
        return False
    from . import _native

    reason = None
    if not _native.available():
        reason = "are not installed"
    elif not _native.supports(plan):
        reason = f"do not cover stencil width {plan.W} on a {plan.nk} x {plan.nm} grid"
    elif jnp.result_type(data) not in (jnp.float64, jnp.complex128):
        reason = f"take float64 / complex128 data, not {jnp.result_type(data)}"
    elif any(jnp.result_type(c) != jnp.float64 for c in coords):
        reason = "take float64 point coordinates"
    if reason is not None and _BACKEND == "native":
        raise RuntimeError(f"native backend: {what}: the native kernels {reason}")
    return reason is None


def refuse(what: str) -> None:
    """Under ``"native"``, raise for a call the native kernels do not cover."""
    if _BACKEND == "native":
        raise RuntimeError(f"native backend: {what} is not supported by the native kernels")
