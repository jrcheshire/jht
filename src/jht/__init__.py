"""jht -- JAX spherical harmonic transforms on the HEALPix RING grid.

Forward and inverse transforms (map <-> a_lm) for spin-0 and spin-2 fields on HEALPix RING
maps, and synthesis / adjoint at arbitrary points for spin 0-3. GPU-capable and
differentiable under JAX's native autodiff; runtime dependencies are jax and numpy, with
optional native CPU and CUDA kernels (:func:`set_backend`). Validated to nside <= 4096 /
l_max <~ 6000.

Conventions (``docs/conventions.md``): healpy m-major triangular a_lm packing, orthonormal Y_lm
with the Condon-Shortley phase, HEALPix-internal (COSMO) polarization.

float64 is opt-in per entry point; library code never touches the global JAX config.
Enable it before creating any array::

    import jax
    jax.config.update("jax_enable_x64", True)

Quick start::

    import jax; jax.config.update("jax_enable_x64", True)
    import jht
    m = jht.synthesis(alm, nside, lmax, spin=0)        # a_lm -> map
    a = jht.analysis(m, nside, lmax, spin=0, niter=3)  # map -> a_lm (weighted)

See ``README.md`` for an overview and ``docs/`` for the documentation; the supported API is
``__all__`` (``docs/conventions.md``).
"""

from __future__ import annotations

from ._analysis import analysis, bare_analysis, map2alm
from ._backend import clear_plan_cache, get_backend, set_backend
from ._azimuth import (
    enable_looped_fft,
    get_azimuth_fft_mode,
    get_cap_chunk,
    set_azimuth_fft_mode,
    set_cap_chunk,
)
from ._cache import enable_compilation_cache
from ._recursion import get_ell_block, set_ell_block
from .diff import (
    adjoint_synthesis_general_real,
    adjoint_synthesis_vjp,
    analysis_real,
    bandpower,
    grid_to_sky_real,
    sky_to_grid_real,
    synthesis_general_real,
    synthesis_real,
    synthesis_vjp,
)
from .healpix import (
    LegendreTables,
    adjoint_synthesis,
    alm_metric_weight,
    alm_size,
    legendre_tables,
    legendre_tables_nbytes,
    synthesis,
)
from .masked import (
    SolveInfo,
    WienerPreconditioner,
    alm_to_real,
    constrained_realization,
    deconvolve,
    n_dof,
    pseudo_alm,
    real_to_alm,
    wiener,
    wiener_preconditioner,
)
from .offgrid import (
    PreparedPoints,
    adjoint_synthesis_general,
    grid_to_points,
    grid_to_sky,
    offgrid_grid_shape,
    points_to_grid,
    prepare_points,
    sky_to_grid,
    synthesis_general,
)
from .weights import pixel_weights, ring_weights

__version__ = "0.6.0"  # the single source; hatch reads it for pyproject
__author__ = "James Cheshire"
__email__ = "cheshire@caltech.edu"

__all__ = [
    "__version__",
    # core on-grid transforms
    "synthesis",  # S:  a_lm -> map
    "adjoint_synthesis",  # S^T: map -> a_lm, exact transpose (no quadrature weights)
    "legendre_tables",  # stored lambda tables (tables= on the on-grid transforms)
    "legendre_tables_nbytes",
    "LegendreTables",
    # off-grid (arbitrary points, NUFFT), spin 0-3
    "synthesis_general",  # a_lm -> field at arbitrary (theta, phi)
    "adjoint_synthesis_general",  # its exact transpose
    # off-grid in two stages, split at the NUFFT's oversampled grid
    "prepare_points",  # host side: fix stencil cells, group points by cell
    "PreparedPoints",
    "sky_to_grid",  # a_lm -> NUFFT grid (the point-independent half)
    "grid_to_points",  # NUFFT grid -> field at a prepared point set
    "points_to_grid",  # its exact transpose (spread); grids from point blocks add
    "grid_to_sky",  # exact transpose of sky_to_grid
    "offgrid_grid_shape",
    # analysis (approximate inverse): map -> a_lm
    "analysis",  # A0 + Jacobi iteration (canonical)
    "map2alm",  # healpy-idiom alias of `analysis`
    "bare_analysis",  # A0 = S^T W (the single-shot primitive)
    # quadrature weights
    "ring_weights",
    "pixel_weights",
    # partial-sky / masked
    "pseudo_alm",  # masked pseudo-a_lm (zero-fill)
    "deconvolve",  # cut-sky CG deconvolution
    "wiener",  # Wiener filter (Cl prior + N^-1)
    "constrained_realization",  # posterior draw
    "wiener_preconditioner",  # l-diagonal + exact low-l block M^-1 for wiener / CR
    "WienerPreconditioner",
    "SolveInfo",  # CG diagnostics (iterations, final relative residual)
    # differentiable (real-DOF) interface
    "synthesis_real",  # S o T^-1 : R^n -> map
    "analysis_real",  # T o analysis : map -> R^n
    "synthesis_general_real",  # S_g o T^-1 : R^n -> field at arbitrary points
    "adjoint_synthesis_general_real",  # T o S_g^T : field -> R^n (exact transpose)
    "sky_to_grid_real",  # sky_to_grid o T^-1 : R^n -> NUFFT grid
    "grid_to_sky_real",  # T o grid_to_sky : its exact transpose
    "bandpower",  # angular auto-power C_ell
    # reverse-only transforms: native AD's cotangents without the recursion tape (no jvp)
    "synthesis_vjp",
    "adjoint_synthesis_vjp",
    # real-DOF isometry T
    "alm_to_real",
    "real_to_alm",
    "n_dof",
    # a_lm layout / inner-product helpers
    "alm_size",
    "alm_metric_weight",  # the (2 - delta_m0) metric G
    # caches: release the native kernels' FFT plans; opt in to JAX's persistent compilation cache
    "clear_plan_cache",
    "enable_compilation_cache",
    # azimuth-FFT strategy: the looped / chirp-z polar-cap mode compiles O(1) kernels
    "set_azimuth_fft_mode",
    "get_azimuth_fft_mode",
    "enable_looped_fft",
    "set_cap_chunk",
    "get_cap_chunk",
    # l-block size of the Legendre contraction (memory vs passes over the accumulators)
    "set_ell_block",
    "get_ell_block",
    # JAX implementation or native kernels (CPU, CUDA)
    "set_backend",
    "get_backend",
]
