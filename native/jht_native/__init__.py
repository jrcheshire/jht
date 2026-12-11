"""Native CPU kernels for jaxht (``import jht``).

A compiled library (``libjht_native.so``, next to this file) that jht loads when this
package is installed; nothing here is meant to be called directly. Install with
``pip install jaxht[native]``, which pins this package to jht's own version.
"""

from pathlib import Path

__version__ = "0.6.0"  # must equal jht.__version__ (tests/test_api.py)


def library_path() -> Path:
    """Path of the compiled kernels."""
    return Path(__file__).with_name("libjht_native.so")
