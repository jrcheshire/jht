"""Native NUFFT mode <-> grid kernels (``native/src/offgrid.cc``: ``jht_grid_place`` /
``jht_grid_extract``) against the JAX path (``_nufft._place_jax`` / ``_extract_jax`` with
``theta_last``).

The kernels deconvolve the centered modes by the NUFFT kernel's Fourier transform and place
them on the zero-padded oversampled grid (and back). Tolerances:

* ``GRID_TOL`` = 1e-15 of the largest value, native vs JAX: the native kernels multiply by
  ``1 / corr`` where the JAX path divides by ``corr`` (about an ulp per element; measured
  <= 1.8e-16); the zero pattern of the placed grid is exact;
* ``ADJ_TOL`` = 1e-14 on the ``|x| |y|`` scale for the transpose identity (the bilinear pairing
  ``sum x y``: the placement is a real matrix, its transpose the extraction);
* bitwise: the tables rebuilt from ``grid_key`` vs the plan's, ``jax.vjp`` / ``jax.jvp`` vs the
  kernels, batch vs loop, thread count.

Skipped unless the library is built (``pixi run build-native``).
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import textwrap

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import jht  # noqa: E402
from jht import _native, _nufft  # noqa: E402

pytestmark = pytest.mark.skipif(not _native.available(), reason="native kernels not built")

GRID_TOL = 1e-15
ADJ_TOL = 1e-14

# (Nk, Nm, eps): even and odd mode counts, tight and loose kernels, a tiny grid
PLANS = [(1080, 1025, 1e-10), (64, 33, 1e-10), (17, 16, 1e-6), (2, 3, 1e-6), (130, 257, 1e-12)]


@contextlib.contextmanager
def backend(name):
    old = jht.get_backend()
    jht.set_backend(name)
    try:
        yield
    finally:
        jht.set_backend(old)


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _modes(plan, rng, batch=()):
    shape = batch + (plan.Nm, plan.Nk)
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def _grid(plan, rng, batch=()):
    shape = batch + (plan.nk, plan.nm)
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


@pytest.mark.parametrize("key", PLANS)
def test_tables_match_the_plan(key):
    plan = _nufft.nufft_plan(*key)
    wk, wm, kb, mb = _native._grid_tables_np(_native.grid_key(plan))
    np.testing.assert_array_equal(wk, 1.0 / plan.corr_k)
    np.testing.assert_array_equal(wm, 1.0 / plan.corr_m)
    np.testing.assert_array_equal(kb, plan.kbins)
    np.testing.assert_array_equal(mb, plan.mbins)


@pytest.mark.parametrize("key", PLANS)
def test_place_and_extract_match_jax(key):
    plan = _nufft.nufft_plan(*key)
    rng = np.random.default_rng(1)
    c, g = _modes(plan, rng), _grid(plan, rng)
    got, want = _native.grid_place(plan, c), _nufft._place_jax(plan, c, True)
    assert _rel(got, want) <= GRID_TOL
    np.testing.assert_array_equal(np.asarray(got) == 0, np.asarray(want) == 0)
    assert _rel(_native.grid_extract(plan, g), _nufft._extract_jax(plan, g, True)) <= GRID_TOL


@pytest.mark.parametrize("key", PLANS)
def test_transpose_identity(key):
    plan = _nufft.nufft_plan(*key)
    rng = np.random.default_rng(2)
    c, g = _modes(plan, rng), _grid(plan, rng)
    lhs = jnp.sum(_native.grid_place(plan, c) * g)
    rhs = jnp.sum(c * _native.grid_extract(plan, g))
    scale = float(jnp.linalg.norm(c) * jnp.linalg.norm(g))
    assert float(jnp.abs(lhs - rhs)) / scale <= ADJ_TOL


def test_derivative_rules_are_the_kernels():
    """``jax.vjp`` of the placement is the extraction and vice versa; ``jax.jvp`` is the
    kernel on the tangent (bitwise)."""
    plan = _nufft.nufft_plan(*PLANS[1])
    rng = np.random.default_rng(3)
    c, g, t = _modes(plan, rng), _grid(plan, rng), _modes(plan, rng)
    _, vjp = jax.vjp(lambda c: _native.grid_place(plan, c), c)
    np.testing.assert_array_equal(vjp(g)[0], _native.grid_extract(plan, g))
    _, vjp = jax.vjp(lambda g: _native.grid_extract(plan, g), g)
    np.testing.assert_array_equal(vjp(c)[0], _native.grid_place(plan, c))
    _, tan = jax.jvp(lambda c: _native.grid_place(plan, c), (c,), (t,))
    np.testing.assert_array_equal(tan, _native.grid_place(plan, t))


def test_batch_and_vmap_bitwise():
    plan = _nufft.nufft_plan(*PLANS[1])
    rng = np.random.default_rng(4)
    c, g = _modes(plan, rng, (2, 3)), _grid(plan, rng, (2, 3))
    place, extract = _native.grid_place(plan, c), _native.grid_extract(plan, g)
    vplace = jax.vmap(jax.vmap(lambda x: _native.grid_place(plan, x)))(c)
    for i in range(2):
        for j in range(3):
            np.testing.assert_array_equal(place[i, j], _native.grid_place(plan, c[i, j]))
            np.testing.assert_array_equal(extract[i, j], _native.grid_extract(plan, g[i, j]))
    np.testing.assert_array_equal(vplace, place)


@pytest.mark.parametrize("name", ["native", "jax"])
def test_offgrid_stage_lowers_per_backend(name):
    """The θ-last mode <-> grid step of the NUFFT lowers to the native kernels on CPU under
    the native backend and to the JAX gather under the JAX one."""
    plan = _nufft.nufft_plan(*PLANS[1])
    rng = np.random.default_rng(5)
    c, g = _modes(plan, rng), _grid(plan, rng)
    with backend(name):
        place = jax.jit(lambda c: _nufft._modes_to_grid(plan, c, theta_last=True)).lower(c)
        extract = jax.jit(lambda g: _nufft._grid_to_modes(plan, g, theta_last=True)).lower(g)
    native = name == "native"
    assert ("jht_grid_place" in place.as_text()) == native
    assert ("jht_grid_extract" in extract.as_text()) == native


def test_thread_count_bitwise(tmp_path):
    """One native thread and the default pool give bitwise-equal results (subprocesses: the
    thread cap is read once per process)."""
    script = textwrap.dedent("""
        import sys, jax, numpy as np
        jax.config.update("jax_enable_x64", True)
        from jht import _native, _nufft
        plan = _nufft.nufft_plan(1080, 1025, 1e-10)
        rng = np.random.default_rng(6)
        c = rng.standard_normal((plan.Nm, plan.Nk)) + 1j * rng.standard_normal((plan.Nm, plan.Nk))
        g = rng.standard_normal((plan.nk, plan.nm)) + 1j * rng.standard_normal((plan.nk, plan.nm))
        np.savez(sys.argv[1], place=np.asarray(_native.grid_place(plan, c)),
                 extract=np.asarray(_native.grid_extract(plan, g)))
    """)
    res = {}
    for threads in ("1", None):
        env = dict(os.environ)
        env.pop("JHT_NATIVE_THREADS", None)
        if threads is not None:
            env["JHT_NATIVE_THREADS"] = threads
        path = tmp_path / f"out_{threads}.npz"
        subprocess.run([sys.executable, "-c", script, str(path)], env=env, check=True)
        res[threads] = np.load(path)
    for k in res["1"].files:
        np.testing.assert_array_equal(res["1"][k], res[None][k])
