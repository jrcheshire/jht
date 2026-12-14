"""Opt-in to JAX's persistent on-disk compilation cache.

An on-grid synthesis at nside >= 1024 takes minutes to compile, mostly the unrolled
per-ring-length FFTs (see ``docs/performance.md``; :func:`jht.set_azimuth_fft_mode`
reduces it). The persistent cache writes each compiled executable to disk and reuses it
in later processes (keyed by jaxlib version, accelerator and program), so the compile is
paid once. Numerics are unchanged.

Like x64, this sets global JAX config, so the library never enables it itself: the entry
point opts in.
"""

from __future__ import annotations

import os

import jax

__all__ = ["enable_compilation_cache"]


def enable_compilation_cache(directory: str, *, min_compile_time_secs: float = 1.0) -> None:
    """Enable JAX's persistent on-disk compilation cache at ``directory``.

    Call once at program start, before the first transform compiles::

        import jht
        jht.enable_compilation_cache("~/.cache/jht-xla")

    Every compilation slower than ``min_compile_time_secs`` (default 1.0 s) is written to
    ``directory`` (``~`` expanded) and reused by later processes, so a large-nside
    synthesis compile (minutes; ``docs/performance.md``) is paid once. Sets global JAX
    config; numerics are unaffected.
    """
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser(directory))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", float(min_compile_time_secs))
