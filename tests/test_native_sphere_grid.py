"""Native grid stage of the off-grid transforms (``native/src/sphere_grid.cc``,
``jht._native_grid``) against the JAX implementation (``jht.offgrid._legs_to_grid_jax`` /
``_grid_to_legs_jax``).

Tolerances, fixed before the measurements:

* ``GRID_TOL`` = 1e-14 of the largest value, native vs JAX: the same arithmetic through
  pocketfft instead of XLA's FFT (rounding ~eps log2(n) per transform);
* ``ADJ_TOL`` = 1e-15 on the ``|x| |y|`` scale, the transpose identity ``Re<S x, y> ==
  Re<x, A y>`` of the kernel pair;
* bitwise: ``jax.vjp`` / ``jax.jvp`` against the transpose and the kernel, batch against a
  loop, one thread against the pool.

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
from jht import _native, _native_grid, offgrid  # noqa: E402

pytestmark = [pytest.mark.skipif(not _native.available(), reason="native kernels not built"),
              pytest.mark.usefixtures("cpu_device")]  # the kernels, also on a GPU host

GRID_TOL = 1e-14
ADJ_TOL = 1e-15
SPINS = [0, 1, 2, 3]
CASES = [(3, 1e-10), (4, 1e-4), (13, 1e-10), (64, 1e-12), (200, 1e-10)]  # lmax <= 4: window wraps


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


def _legs(p, rng, batch=()):
    shape = batch + _native_grid._legs_shape(p)
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def _grid(p, rng, batch=()):
    shape = batch + (p.nplan.nr, p.nplan.nm)
    g = rng.standard_normal(shape)
    return jnp.asarray(g if p.spin == 0 else g + 1j * rng.standard_normal(shape))


def _kw(p):
    return dict(lmax=p.lmax, spin=p.spin, epsilon=p.epsilon)


@pytest.mark.parametrize("spin", SPINS)
@pytest.mark.parametrize("lmax,eps", CASES)
def test_kernels_match_jax(lmax, eps, spin):
    p = offgrid._prepare(lmax, spin, eps)
    rng = np.random.default_rng(lmax + spin)
    legs, g = _legs(p, rng), _grid(p, rng)
    got = _native_grid.legs_to_grid(legs, **_kw(p))
    assert got.dtype == (jnp.float64 if spin == 0 else jnp.complex128)
    assert _rel(got, offgrid._legs_to_grid_jax(p, legs)) <= GRID_TOL
    assert _rel(_native_grid.grid_to_legs(g, **_kw(p)), offgrid._grid_to_legs_jax(p, g)) <= GRID_TOL


@pytest.mark.parametrize("spin", SPINS)
@pytest.mark.parametrize("lmax,eps", CASES)
def test_transpose_identity(lmax, eps, spin):
    p = offgrid._prepare(lmax, spin, eps)
    rng = np.random.default_rng(10 + lmax + spin)
    legs, g = _legs(p, rng), _grid(p, rng)
    S = _native_grid.legs_to_grid(legs, **_kw(p))
    lhs = jnp.real(jnp.vdot(S, g))
    rhs = jnp.real(jnp.vdot(legs, _native_grid.grid_to_legs(g, **_kw(p))))
    assert float(jnp.abs(lhs - rhs) / (jnp.linalg.norm(S) * jnp.linalg.norm(g))) <= ADJ_TOL


@pytest.mark.parametrize("spin", [0, 2])
def test_derivative_rules(spin):
    """``jax.vjp`` is the conjugated transpose kernel (bitwise), and agrees with JAX's own
    transpose of the JAX implementation; ``jax.jvp`` is the kernel on the tangent."""
    p = offgrid._prepare(13, spin, 1e-10)
    rng = np.random.default_rng(20 + spin)
    legs, g, t = _legs(p, rng), _grid(p, rng), _legs(p, rng)
    synth = lambda x: _native_grid.legs_to_grid(x, **_kw(p))  # noqa: E731
    adj = lambda y: _native_grid.grid_to_legs(y, **_kw(p))  # noqa: E731
    _, vjp = jax.vjp(synth, legs)
    np.testing.assert_array_equal(vjp(g)[0], jnp.conj(adj(jnp.conj(g))))
    ref = jax.linear_transpose(lambda x: offgrid._legs_to_grid_jax(p, x), legs)(g)[0]
    assert _rel(vjp(g)[0], ref) <= GRID_TOL
    _, vjp_a = jax.vjp(adj, g)
    np.testing.assert_array_equal(vjp_a(legs)[0], jnp.conj(synth(jnp.conj(legs))))
    ref_a = jax.linear_transpose(lambda y: offgrid._grid_to_legs_jax(p, y), g)(legs)[0]
    assert _rel(vjp_a(legs)[0], ref_a) <= GRID_TOL
    _, tan = jax.jvp(synth, (legs,), (t,))
    np.testing.assert_array_equal(tan, synth(t))


def test_batch_and_vmap_bitwise():
    p = offgrid._prepare(13, 2, 1e-10)
    rng = np.random.default_rng(30)
    L, G = _legs(p, rng, (2, 3)), _grid(p, rng, (2, 3))
    synth = lambda x: _native_grid.legs_to_grid(x, **_kw(p))  # noqa: E731
    adj = lambda y: _native_grid.grid_to_legs(y, **_kw(p))  # noqa: E731
    S, A = synth(L), adj(G)
    for i in range(2):
        for j in range(3):
            np.testing.assert_array_equal(S[i, j], synth(L[i, j]))
            np.testing.assert_array_equal(A[i, j], adj(G[i, j]))
    np.testing.assert_array_equal(jax.vmap(jax.vmap(synth))(L), S)


@pytest.mark.parametrize("name", ["native", "jax"])
def test_offgrid_lowers_per_backend(name):
    """``sky_to_grid`` / ``grid_to_sky`` lower to the native kernels on CPU under the native
    backend, the JAX passes under the JAX one; with the kernels, a program still lowers for
    other platforms (to the JAX passes)."""
    lmax = 16
    rng = np.random.default_rng(40)
    alm = jnp.asarray(rng.standard_normal(jht.alm_size(lmax)) + 0j)
    p = offgrid._prepare(lmax, 0, 1e-10)
    g = _grid(p, rng)
    with backend(name):
        s2g = jax.jit(lambda a: jht.sky_to_grid(a, lmax=lmax)).trace(alm)
        g2s = jax.jit(lambda y: jht.grid_to_sky(y, lmax=lmax)).trace(g)
        native = name == "native"
        assert ("jht_sgrid_synth" in s2g.lower(lowering_platforms=("cpu",)).as_text()) == native
        assert ("jht_sgrid_adjoint" in g2s.lower(lowering_platforms=("cpu",)).as_text()) == native
        for t in (s2g, g2s):
            assert "jht_sgrid" not in t.lower(lowering_platforms=("cuda",)).as_text()
            t.lower(lowering_platforms=("cpu", "cuda"))


def test_fallback_lowering_matches_native():
    """The JAX implementation the primitives lower to off CPU, checked on CPU."""
    p = offgrid._prepare(13, 2, 1e-10)
    rng = np.random.default_rng(50)
    L, G = _legs(p, rng, (2,)), _grid(p, rng, (2,))
    assert _rel(_native_grid._synth_jax(L, **_kw(p)), _native_grid.legs_to_grid(L, **_kw(p))) <= GRID_TOL
    assert _rel(_native_grid._adj_jax(G, **_kw(p)), _native_grid.grid_to_legs(G, **_kw(p))) <= GRID_TOL


def test_input_validation():
    p = offgrid._prepare(13, 2, 1e-10)
    with pytest.raises(ValueError, match="legs must end in"):
        _native_grid.legs_to_grid(jnp.zeros((1, 2, 14, p.t_half), jnp.complex128), **_kw(p))
    with pytest.raises(ValueError, match="grid must end in"):
        _native_grid.grid_to_legs(jnp.zeros((p.nplan.nr + 1, p.nplan.nm), jnp.complex128), **_kw(p))


def test_thread_count_bitwise(tmp_path):
    """One native thread and the default pool give bitwise-equal results (subprocesses: the
    thread cap is read once per process)."""
    script = textwrap.dedent("""
        import sys, jax, numpy as np
        jax.config.update("jax_enable_x64", True)
        from jht import _native_grid, offgrid
        out = {}
        for spin in (0, 2):
            p = offgrid._prepare(200, spin, 1e-10)
            rng = np.random.default_rng(spin)
            shp = _native_grid._legs_shape(p)
            legs = rng.standard_normal(shp) + 1j * rng.standard_normal(shp)
            g = rng.standard_normal((p.nplan.nr, p.nplan.nm))
            g = g if spin == 0 else g + 1j * rng.standard_normal(g.shape)
            kw = dict(lmax=200, spin=spin, epsilon=1e-10)
            out[f"s{spin}"] = np.asarray(_native_grid.legs_to_grid(legs, **kw))
            out[f"a{spin}"] = np.asarray(_native_grid.grid_to_legs(g, **kw))
        np.savez(sys.argv[1], **out)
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
