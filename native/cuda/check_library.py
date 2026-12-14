"""Check a built CUDA kernel library without a GPU: it loads next to jaxlib, exports jht's entry
points and nothing else, and reports the versions jht expects.

    python native/cuda/check_library.py [CUDA_MAJOR] [REQUIRED_CAPABILITY]

Loads ``jht_native_cuda``'s library (``$JHT_NATIVE_CUDA_LIB`` if set). ``CUDA_MAJOR``: the
CUDA major version the library must be built for; ``REQUIRED_CAPABILITY``: the compute
capability it must record (10 major + minor; the wheels: 80). Run by the wheel workflow on
each wheel before it is published; the GPU gates themselves run on GPU hosts (``docs/validation.md``).
"""

import ctypes
import os
import subprocess
import sys

# This file sits next to the package's source directory: without this, ``import
# jht_native_cuda`` would find that directory (no library in it) instead of the installed wheel.
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]

import jax  # noqa: E402, F401  (jaxlib and its libstdc++ first, as when jht loads the library)

from jht import __version__, _native_cuda  # noqa: E402


def main(cuda_major: int | None, capability: int | None) -> None:
    path = os.environ.get("JHT_NATIVE_CUDA_LIB")
    if path is None:
        import jht_native_cuda

        assert jht_native_cuda.__version__ == __version__, (jht_native_cuda.__version__, __version__)
        path = str(jht_native_cuda.library_path())
    assert os.path.exists(path), f"no library at {path}"
    lib = ctypes.CDLL(path)
    for symbol, _ in _native_cuda._TARGETS:
        assert hasattr(lib, symbol), f"missing {symbol}"
    assert lib.jht_cuda_abi() == _native_cuda._ABI, (lib.jht_cuda_abi(), _native_cuda._ABI)
    runtime = lib.jht_cuda_runtime_version()
    if cuda_major is not None:
        assert runtime // 1000 == cuda_major, f"built for CUDA {runtime}, expected {cuda_major}"
    if capability is not None:
        assert lib.jht_cuda_required_capability() == capability, lib.jht_cuda_required_capability()
    out = subprocess.run(["nm", "-D", "--defined-only", path], capture_output=True, text=True,
                         check=True).stdout
    names = [line.split()[-1] for line in out.splitlines() if line.strip()]
    foreign = [n for n in names if not n.startswith("jht_cuda_")]
    assert names and not foreign, f"{len(foreign)} foreign dynamic symbols, e.g. {foreign[:5]}"
    print(f"{path}: CUDA runtime {runtime}, interface {lib.jht_cuda_abi()}, needs capability "
          f"{lib.jht_cuda_required_capability()}, {len(names)} exported symbols (all jht_cuda_*)")


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(args[0] if args else None, args[1] if len(args) > 1 else None)
