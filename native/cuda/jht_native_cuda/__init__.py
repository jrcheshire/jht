"""Native CUDA kernels for jaxht (``import jht``).

A compiled library (``libjht_native_cuda.so``, next to this file) that jht loads when this
package is installed and JAX has a CUDA backend; nothing here is meant to be called directly.
Install with ``pip install jaxht[cuda12]`` or ``jaxht[cuda13]`` (one of them, matching the
CUDA major version of your JAX), which pins this package to jht's own version.
"""

from pathlib import Path

__version__ = "0.8.2"  # must equal jht.__version__ (tests/test_api.py)


def library_path() -> Path:
    """Path of the compiled kernels."""
    return Path(__file__).with_name("libjht_native_cuda.so")
