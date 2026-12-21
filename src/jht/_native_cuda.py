"""Native CUDA kernels (``native/cuda/``) through the XLA FFI: loader and coverage.

The library registers its Legendre handlers under the CPU library's target names
(``jht_legendre_synth`` etc.) for the CUDA platform, so those primitives' implementations are
shared and the platform being compiled for picks the handler; the ring stage's pre / post
kernels and the off-grid stencil's read / spread (``native/cuda/offgrid.cu``, whose calls carry
a scratch output) have targets of their own (``jht_ring_pre_synth``, ``jht_cuda_read_f64``
etc.). It is found as
``$JHT_NATIVE_CUDA_LIB``, the installed ``jht_native_cuda`` package (pinned to jht's version),
or ``native/build/libjht_native_cuda.so`` of a source checkout (``native/cuda/build.sh``), and
loaded only when JAX has a CUDA backend.

:func:`covers` says which primitive / spin the kernels implement; the primitives' CUDA
lowerings use them there and the JAX implementation elsewhere.
"""

from __future__ import annotations

import ctypes
import os
import warnings
from pathlib import Path

import jax

# (C symbol in the library, FFI target name it is registered under)
_TARGETS = (("jht_cuda_legendre_lambda", "jht_legendre_lambda"),
            ("jht_cuda_legendre_synth", "jht_legendre_synth"),
            ("jht_cuda_legendre_adjoint", "jht_legendre_adjoint"),
            ("jht_cuda_ring_pre_synth", "jht_ring_pre_synth"),
            ("jht_cuda_ring_post_synth", "jht_ring_post_synth"),
            ("jht_cuda_ring_pre_adjoint", "jht_ring_pre_adjoint"),
            ("jht_cuda_ring_post_adjoint", "jht_ring_post_adjoint"),
            ("jht_cuda_read_f64", "jht_cuda_read_f64"),
            ("jht_cuda_read_c128", "jht_cuda_read_c128"),
            ("jht_cuda_spread_f64", "jht_cuda_spread_f64"),
            ("jht_cuda_spread_c128", "jht_cuda_spread_c128"),
            ("jht_cuda_read_sorted_f64", "jht_cuda_read_sorted_f64"),
            ("jht_cuda_read_sorted_c128", "jht_cuda_read_sorted_c128"),
            ("jht_cuda_spread_sorted_f64", "jht_cuda_spread_sorted_f64"),
            ("jht_cuda_spread_sorted_c128", "jht_cuda_spread_sorted_c128"))
# (primitive kind, spin) pairs the kernels implement
_COVERED = frozenset({(k, s) for k in ("legendre_synth", "legendre_adjoint") for s in range(4)}
                     | {(k, s) for k in ("ring_synth", "ring_adjoint") for s in range(4)}
                     | {(k, s) for k in ("stencil_read", "stencil_spread") for s in range(4)})

_ABI = 5  # the kernels' interface version: jht_cuda_abi() of native/cuda/legendre.cu
_state: dict[str, bool] = {}
_lib: ctypes.CDLL | None = None
why_unavailable = "not loaded yet"  # the reason available() is False, for messages


def _library_path() -> Path | None:
    env = os.environ.get("JHT_NATIVE_CUDA_LIB")
    if env:
        return Path(env)
    try:
        import jht_native_cuda  # type: ignore[import-not-found]
    except ImportError:
        pass
    else:
        from . import __version__

        if jht_native_cuda.__version__ != __version__:
            raise RuntimeError(f"jaxht-native-cuda {jht_native_cuda.__version__} does not match "
                               f"jaxht {__version__}: install jaxht[cuda12] or jaxht[cuda13]")
        return Path(jht_native_cuda.library_path())
    path = Path(__file__).resolve().parents[2] / "native" / "build" / "libjht_native_cuda.so"
    return path if path.exists() else None


def _has_cuda_backend() -> bool:
    try:
        return len(jax.devices("cuda")) > 0
    except RuntimeError:
        return False


def _capability_problem(need: int, have: int) -> str | None:
    """Why devices of lowest compute capability ``have`` (10 major + minor; negative: unknown)
    cannot run a library that needs ``need`` (0: no requirement recorded); None if they can."""
    if need <= 0 or have >= need:
        return None
    found = "the devices could not be queried" if have < 0 else f"found {have // 10}.{have % 10}"
    return f"needs GPUs of compute capability {need // 10}.{need % 10} or newer ({found})"


def _load() -> bool:
    global why_unavailable, _lib
    try:
        path = _library_path()
    except RuntimeError as e:
        why_unavailable = str(e)
        warnings.warn(f"jht: native CUDA kernels not used: {e}", stacklevel=3)
        return False
    if path is None:
        why_unavailable = "not installed (pip install jaxht[cuda12] or [cuda13], or native/cuda/build.sh)"
        return False
    if not _has_cuda_backend():
        why_unavailable = "JAX has no CUDA backend"
        return False
    try:
        lib = ctypes.cdll.LoadLibrary(str(path))
    except OSError as e:
        why_unavailable = f"failed to load {path}: {e}"
        warnings.warn(f"jht: native CUDA kernels not used: {why_unavailable}", stacklevel=3)
        return False
    abi = getattr(lib, "jht_cuda_abi", None)
    if abi is None or abi() != _ABI:  # a library of another jht version (a stale build)
        why_unavailable = (f"{path} has kernel interface {abi() if abi else 1}, this jht needs "
                           f"{_ABI}: rebuild it (native/cuda/build.sh)")
        warnings.warn(f"jht: native CUDA kernels not used: {why_unavailable}", stacklevel=3)
        return False
    check = getattr(lib, "jht_cuda_driver_supported", None)
    if check is not None and not check():
        rt = lib.jht_cuda_runtime_version()
        why_unavailable = (f"built for CUDA {rt // 1000}.{rt % 1000 // 10}, newer than this "
                           "NVIDIA driver supports")
        warnings.warn(f"jht: native CUDA kernels not used: {why_unavailable}", stacklevel=3)
        return False
    need = getattr(lib, "jht_cuda_required_capability", None)
    problem = _capability_problem(need() if need else 0,
                                  lib.jht_cuda_lowest_device_capability() if need else -1)
    if problem is not None:
        why_unavailable = problem
        warnings.warn(f"jht: native CUDA kernels not used: {why_unavailable}", stacklevel=3)
        return False
    missing = [symbol for symbol, _ in _TARGETS if not hasattr(lib, symbol)]
    if missing:  # a library of another jht version (a stale development build)
        why_unavailable = f"{path} lacks {', '.join(missing)}: rebuild it (native/cuda/build.sh)"
        warnings.warn(f"jht: native CUDA kernels not used: {why_unavailable}", stacklevel=3)
        return False
    for symbol, target in _TARGETS:
        jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(getattr(lib, symbol)),
                                    platform="CUDA")
    lib.jht_cuda_stencil_scratch_bytes.restype = ctypes.c_int64
    lib.jht_cuda_stencil_scratch_bytes.argtypes = [ctypes.c_int64] * 3
    _lib = lib
    why_unavailable = ""
    return True


def available() -> bool:
    """Load and register the kernels once; True if they are usable (else see
    ``why_unavailable``)."""
    if "ok" not in _state:
        _state["ok"] = _load()
    return _state["ok"]


def covers(kind: str, spin: int) -> bool:
    """Whether the CUDA kernels are available and implement primitive ``kind`` (e.g.
    ``"legendre_synth"``) at ``spin``."""
    return (kind, abs(int(spin))) in _COVERED and available()


def require() -> None:
    if not available():
        raise RuntimeError(f"jht native CUDA kernels unavailable: {why_unavailable}")


def kernel_degrees(W: int) -> tuple[int, int] | None:
    """The stencil kernel's polynomial degrees (interior, edge) at width ``W``, or None if the
    library is not loaded or does not support ``W``."""
    if not available() or _lib is None:
        return None
    D, De = ctypes.c_int64(), ctypes.c_int64()
    if _lib.jht_cuda_kernel_degrees(ctypes.c_int64(W), ctypes.byref(D), ctypes.byref(De)):
        return None
    return D.value, De.value


def stencil_scratch_bytes(npts: int, nrows: int, nm: int) -> int:
    """Bytes of scratch (the sort buffers) a stencil call of ``npts`` points on an ``nrows x nm``
    grid needs; raises ``ValueError`` where the kernels cannot take the call."""
    require()
    assert _lib is not None
    n = int(_lib.jht_cuda_stencil_scratch_bytes(npts, nrows, nm))
    if n < 0:
        raise ValueError(f"the CUDA stencil kernels cannot take {npts} points on a {nrows} x {nm} "
                         "grid (at most 2^31 - 1 points)")
    return n
