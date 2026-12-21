"""Public-API contract: ``jht.__all__`` is the supported dependency surface.

This guards the surface a downstream project pins against (``docs/conventions.md``): every
advertised name is importable and callable, the re-exports point at the real
implementations, and the top-level round trip works. Also: the version pins of the native
packages and the native libraries' load checks (version, interface, CUDA capability).
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import jht  # noqa: E402
from jht import _analysis, _azimuth, _backend, _cache, _recursion, diff, healpix, masked, offgrid, weights  # noqa: E402

EXPECTED = {
    "synthesis", "adjoint_synthesis", "analysis", "map2alm", "bare_analysis",
    "synthesis_general", "adjoint_synthesis_general",
    "prepare_points", "PreparedPoints", "sky_to_grid", "grid_to_points", "points_to_grid",
    "grid_to_sky", "offgrid_grid_shape",
    "ring_weights", "pixel_weights", "pseudo_alm", "deconvolve",
    "wiener", "constrained_realization",
    "wiener_preconditioner", "WienerPreconditioner", "SolveInfo",
    "synthesis_real", "analysis_real",
    "synthesis_general_real", "adjoint_synthesis_general_real",
    "sky_to_grid_real", "grid_to_sky_real",
    "bandpower", "synthesis_vjp", "adjoint_synthesis_vjp",
    "alm_to_real", "real_to_alm", "n_dof", "alm_size", "alm_metric_weight",
    "enable_compilation_cache",
    "set_azimuth_fft_mode", "get_azimuth_fft_mode", "enable_looped_fft",
    "set_ell_block", "get_ell_block",
    "legendre_tables", "legendre_tables_nbytes", "LegendreTables",
    "set_cap_chunk", "get_cap_chunk",
    "set_backend", "get_backend", "clear_plan_cache",
}


def test_version():
    assert jht.__version__ == "0.8.3"


def test_native_package_version_matches():
    """jaxht-native and jaxht-native-cuda12/13 are released with jaxht at the same version, and
    the `native` / `cuda12` / `cuda13` extras pin them (jht refuses another version)."""
    import re
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    init = (root / "native" / "jht_native" / "__init__.py").read_text()
    assert re.search(r'^__version__ = "([^"]+)"', init, re.M).group(1) == jht.__version__
    extras = tomllib.loads((root / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    assert extras["native"] == [f"jaxht-native=={jht.__version__}"]
    # the CUDA kernels' package (both CUDA majors build from native/cuda)
    init = (root / "native" / "cuda" / "jht_native_cuda" / "__init__.py").read_text()
    assert re.search(r'^__version__ = "([^"]+)"', init, re.M).group(1) == jht.__version__
    for major in (12, 13):
        assert extras[f"cuda{major}"] == [f"jaxht-native-cuda{major}=={jht.__version__}"]


def test_all_names_present_and_callable():
    advertised = set(jht.__all__) - {"__version__"}
    assert advertised == EXPECTED  # __all__ matches the documented surface exactly
    for name in advertised:
        assert hasattr(jht, name), f"jht.{name} missing"
        assert callable(getattr(jht, name)), f"jht.{name} not callable"


def test_reexports_are_the_real_objects():
    # re-export integrity (no accidental shadowing / stale copy)
    assert jht.synthesis is healpix.synthesis
    assert jht.adjoint_synthesis is healpix.adjoint_synthesis
    assert jht.synthesis_general is offgrid.synthesis_general
    assert jht.adjoint_synthesis_general is offgrid.adjoint_synthesis_general
    for name in ("prepare_points", "PreparedPoints", "sky_to_grid", "grid_to_points",
                 "points_to_grid", "grid_to_sky", "offgrid_grid_shape"):
        assert getattr(jht, name) is getattr(offgrid, name)
    assert jht.alm_size is healpix.alm_size
    assert jht.alm_metric_weight is healpix.alm_metric_weight
    for name in ("legendre_tables", "legendre_tables_nbytes", "LegendreTables"):
        assert getattr(jht, name) is getattr(healpix, name)
    assert jht.analysis is _analysis.analysis
    assert jht.map2alm is _analysis.map2alm
    assert jht.map2alm is jht.analysis  # map2alm is the back-compat alias of analysis
    assert jht.bare_analysis is _analysis.bare_analysis
    assert jht.ring_weights is weights.ring_weights
    assert jht.pixel_weights is weights.pixel_weights
    assert jht.pseudo_alm is masked.pseudo_alm
    assert jht.deconvolve is masked.deconvolve
    assert jht.wiener is masked.wiener
    assert jht.constrained_realization is masked.constrained_realization
    assert jht.wiener_preconditioner is masked.wiener_preconditioner
    assert jht.WienerPreconditioner is masked.WienerPreconditioner
    assert jht.SolveInfo is masked.SolveInfo
    assert jht.synthesis_real is diff.synthesis_real
    assert jht.analysis_real is diff.analysis_real
    assert jht.synthesis_general_real is diff.synthesis_general_real
    assert jht.adjoint_synthesis_general_real is diff.adjoint_synthesis_general_real
    assert jht.sky_to_grid_real is diff.sky_to_grid_real
    assert jht.grid_to_sky_real is diff.grid_to_sky_real
    assert jht.bandpower is diff.bandpower
    assert jht.synthesis_vjp is diff.synthesis_vjp
    assert jht.adjoint_synthesis_vjp is diff.adjoint_synthesis_vjp
    assert jht.enable_compilation_cache is _cache.enable_compilation_cache
    assert jht.set_azimuth_fft_mode is _azimuth.set_azimuth_fft_mode
    assert jht.get_azimuth_fft_mode is _azimuth.get_azimuth_fft_mode
    assert jht.enable_looped_fft is _azimuth.enable_looped_fft
    assert jht.set_ell_block is _recursion.set_ell_block
    assert jht.get_ell_block is _recursion.get_ell_block
    assert jht.set_backend is _backend.set_backend
    assert jht.get_backend is _backend.get_backend


def test_alm_metric_weight_is_read_only():
    """The cached metric cannot be modified in place by a caller."""
    w = jht.alm_metric_weight(4)
    assert not w.flags.writeable
    np.testing.assert_array_equal(w[:5], 1.0)
    np.testing.assert_array_equal(w[5:], 2.0)


def test_enable_compilation_cache_sets_config(tmp_path):
    """The opt-in helper flips the JAX persistent-cache config (keys can move across
    jax versions, so pin them); save/restore so it does not leak to other tests."""
    saved_dir = jax.config.jax_compilation_cache_dir
    saved_secs = jax.config.jax_persistent_cache_min_compile_time_secs
    try:
        jht.enable_compilation_cache(str(tmp_path), min_compile_time_secs=2.5)
        assert jax.config.jax_compilation_cache_dir == str(tmp_path)
        assert jax.config.jax_persistent_cache_min_compile_time_secs == 2.5
    finally:
        jax.config.update("jax_compilation_cache_dir", saved_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", saved_secs)


def test_top_level_roundtrip():
    nside, lmax = 16, 24
    rng = np.random.default_rng(0)
    a = (rng.standard_normal(jht.alm_size(lmax)) + 1j * rng.standard_normal(jht.alm_size(lmax))) / np.sqrt(2)
    a[: lmax + 1] = a[: lmax + 1].real  # real a_{l,0}
    a = jnp.asarray(a.astype(np.complex128))
    m = jht.synthesis(a, nside, lmax, spin=0)
    b = jht.map2alm(m, nside, lmax, spin=0, niter=3)
    assert float(jnp.max(jnp.abs(b - a))) < 1e-4  # weighted+iter tier (gate, not the ~1e-13 floor)


def test_native_refuses_other_jaxht_native_version(monkeypatch):
    """An installed jaxht-native of another version is not loaded."""
    import sys
    import types

    import pytest

    from jht import _native

    fake = types.ModuleType("jht_native")
    fake.__version__ = "0.0.1"
    fake.library_path = lambda: "/nonexistent/libjht_native.so"
    monkeypatch.setitem(sys.modules, "jht_native", fake)
    monkeypatch.delenv("JHT_NATIVE_LIB", raising=False)
    with pytest.raises(RuntimeError, match="does not match"):
        _native._library_path()


def test_native_unloadable_library_falls_back(monkeypatch):
    """A native library that cannot be loaded is reported and not used; it does not raise."""
    import pytest

    from jht import _native

    monkeypatch.setenv("JHT_NATIVE_LIB", "/nonexistent/libjht_native.so")
    monkeypatch.setattr(_native, "why_unavailable", _native.why_unavailable)  # restored after
    with pytest.warns(UserWarning, match="failed to load"):
        assert _native._load() is None
    assert "failed to load" in _native.why_unavailable


def test_native_backend_on_a_cuda_only_install(monkeypatch):
    """With the CUDA kernels alone, under "native" the off-grid stencil takes the native branch
    on a GPU (its CUDA branch only: nothing traces into the absent CPU library) and raises on
    CPU; with no library at all it raises on a GPU too."""
    import pytest

    from jht import _backend, _native, _native_cuda, offgrid

    monkeypatch.setattr(_native, "available", lambda: False)
    monkeypatch.setattr(_native, "why_unavailable", "not installed")
    monkeypatch.setattr(_native, "cuda_stencil", lambda kind="stencil_read": True)
    monkeypatch.setattr(_native_cuda, "kernel_degrees", lambda W: (13, 18))
    monkeypatch.setattr(_backend, "_cuda_available", lambda: True)
    monkeypatch.setattr(_backend, "_BACKEND", "native")
    plan = offgrid._prepare(8, 0, 1e-10).nplan
    g, x = jnp.zeros((plan.nr, plan.nm)), jnp.zeros(3)
    monkeypatch.setattr(_backend, "default_platform", lambda: "gpu")
    assert _backend.use_native("the off-grid read", plan, g, x, x) is True
    assert set(_native.stencil_branches(lambda *a: None, "stencil_read")) == {"cuda"}
    monkeypatch.setattr(_backend, "default_platform", lambda: "cpu")
    with pytest.raises(RuntimeError, match="unavailable"):
        _backend.use_native("the off-grid read", plan, g, x, x)
    monkeypatch.setattr(_native, "cuda_stencil", lambda kind="stencil_read": False)
    monkeypatch.setattr(_backend, "default_platform", lambda: "gpu")
    with pytest.raises(RuntimeError, match="unavailable"):
        _backend.use_native("the off-grid read", plan, g, x, x)


def test_native_refuses_a_library_of_another_interface(monkeypatch):
    """A library whose kernel interface version is not this jht's is reported and not used."""
    import ctypes

    import pytest

    from jht import _native

    if not _native.available():
        pytest.skip("native kernels not built")
    path = _native._library_path()
    monkeypatch.setattr(_native, "_library_path", lambda: path)
    monkeypatch.setattr(_native, "_ABI", _native._ABI + 1)
    monkeypatch.setattr(_native, "why_unavailable", _native.why_unavailable)  # restored after
    assert ctypes.cdll.LoadLibrary(str(path)).jht_native_abi() == _native._ABI - 1
    with pytest.warns(UserWarning, match="kernel interface"):
        assert _native._load() is None


def test_cuda_capability_check():
    """The CUDA loader's device check: a library that records the compute capability it needs
    is used only on devices that have it."""
    from jht._native_cuda import _capability_problem

    assert _capability_problem(0, -1) is None  # a development build: no requirement
    assert _capability_problem(80, 80) is None and _capability_problem(80, 90) is None
    assert "8.0 or newer (found 7.5)" in _capability_problem(80, 75)
    assert "could not be queried" in _capability_problem(80, -1)
