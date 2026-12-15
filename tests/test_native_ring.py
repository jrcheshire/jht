"""Native ring stage (``native/src/ring.cc``) of the on-grid transforms against the JAX one.

The ring stage maps the half-grid spectra ``(nch, 2, M, T)`` to the RING map and back
(:func:`jht.healpix._ring_stage`). Tolerances:

* ``RING_TOL`` = 1e-12 of the largest output value, native vs JAX (measured <= 1.5e-14 to
  nside 512 / lmax 1537; the native phase ``(-1)^q e^{i pi r / N}`` is exact in m where the
  JAX ``exp(i m phi0)`` rounds its argument);
* ``ADJ_TOL`` = 1e-14 on the ``sum |x||y|`` scale for the transpose identities in JAX's
  pairing ``Re sum x y`` (the rules of :mod:`jht._native_ring`);
* bitwise: batch vs loop, repeated calls, thread count, looped vs unrolled FFT mode;
* geometry: exact.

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
from jht import _native  # noqa: E402
from jht.healpix import RingInfo, _prepare, _ring_stage, alm_size  # noqa: E402

pytestmark = [pytest.mark.skipif(not _native.available(), reason="native kernels not built"),
              pytest.mark.usefixtures("cpu_device")]  # the kernels, also on a GPU host

RING_TOL = 1e-12
ADJ_TOL = 1e-14

# lmax below, at and above the band-limit ceiling, up to 3 nside (m folds several times
# into the small polar rings), odd and even; lmax >= 4 nside, where m also wraps on the belt
# rings ((2, 9), (3, 13)); an nside that is not a power of two ((3, 8), (3, 13))
CASES = [(1, 1), (1, 3), (2, 1), (2, 5), (2, 6), (2, 9), (3, 8), (3, 13), (4, 2), (4, 9),
         (4, 12), (8, 4), (8, 17), (8, 24), (32, 47), (32, 96)]
# The ring stage's arithmetic is the same for every spin s > 0 (two channels, +s and -s):
# the CASES sweeps run spins 1 and 3 slow; the single-geometry tests run spin 1 fast.
SWEEP_SPINS = [0, 2, pytest.param(1, marks=pytest.mark.slow), pytest.param(3, marks=pytest.mark.slow)]
SPINS = [0, 2, 1, pytest.param(3, marks=pytest.mark.slow)]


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


def _args(nside, lmax, spin, seed, batch=()):
    rng = np.random.default_rng(seed)
    nch = 1 if spin == 0 else 2
    shape = batch + (nch, 2, lmax + 1, 2 * nside)
    F = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    tail = (12 * nside**2,) if spin == 0 else (2, 12 * nside**2)
    m = jnp.asarray(rng.standard_normal(batch + tail))
    return F, m


@pytest.mark.parametrize("nside", [1, 2, 3, 4, 7, 32])
def test_geometry_matches_ringinfo(nside):
    from jht._native_ring import ring_geometry

    geo = RingInfo(nside)
    g = np.asarray(ring_geometry(nside))
    np.testing.assert_array_equal(g[:, 0], geo.npix_ring)
    np.testing.assert_array_equal(g[:, 1], geo.startpix)
    shift = g[:, 2].astype(bool)
    np.testing.assert_array_equal(geo.phi0[shift], np.pi / geo.npix_ring[shift])
    np.testing.assert_array_equal(geo.phi0[~shift], 0.0)


@pytest.mark.parametrize("nside,lmax", CASES)
@pytest.mark.parametrize("spin", SWEEP_SPINS)
def test_ring_stage_matches_jax(nside, lmax, spin):
    from jht import _native_ring as NR

    F, m = _args(nside, lmax, spin, seed=nside * 100 + lmax)
    ring = _ring_stage(nside, lmax, spin)
    kw = dict(nside=nside, lmax=lmax, spin=spin)
    assert _rel(NR.synth_p.bind(F, minus_m0=False, **kw), ring.synth(F)) <= RING_TOL
    assert _rel(NR.adj_p.bind(m, **kw), ring.adj(m)) <= RING_TOL
    # minus_m0 (the transpose of the adjoint) against the JAX fallback lowering's form
    assert _rel(NR.synth_p.bind(F, minus_m0=True, **kw),
                NR._synth_jax(F, minus_m0=True, **kw)) <= RING_TOL


@pytest.mark.parametrize("spin", SPINS)
def test_fallback_lowering_matches_native(spin):
    """The cuda/rocm/tpu lowering (JAX ring stage) on a batch, against the native kernels."""
    from jht import _native_ring as NR

    nside, lmax = 8, 17
    F, m = _args(nside, lmax, spin, seed=11, batch=(3,))
    for fft_mode in ("unrolled", "looped"):
        mode = dict(fft_mode=fft_mode, cap_chunk="auto")
        for minus_m0 in (False, True):
            kw = dict(nside=nside, lmax=lmax, spin=spin, minus_m0=minus_m0, **mode)
            assert _rel(NR._synth_jax(F, **kw), NR.synth_p.bind(F, **kw)) <= RING_TOL
        kw = dict(nside=nside, lmax=lmax, spin=spin, **mode)
        assert _rel(NR._adj_jax(m, **kw), NR.adj_p.bind(m, **kw)) <= RING_TOL


@pytest.mark.parametrize("nside,lmax", CASES)
@pytest.mark.parametrize("spin", SWEEP_SPINS)
def test_transpose_identities(nside, lmax, spin):
    from jht import _native_ring as NR

    F, c = _args(nside, lmax, spin, seed=nside * 100 + lmax + 1)
    d, _ = _args(nside, lmax, spin, seed=nside * 100 + lmax + 2)
    kw = dict(nside=nside, lmax=lmax, spin=spin)
    for minus_m0 in (False, True):
        s = NR.synth_p.bind(F, minus_m0=minus_m0, **kw)
        (Tc,) = jax.linear_transpose(lambda f: NR.synth_p.bind(f, minus_m0=minus_m0, **kw), F)(c)
        lhs, rhs = jnp.sum(s * c), jnp.real(jnp.sum(F * Tc))
        assert abs(lhs - rhs) <= ADJ_TOL * jnp.sum(jnp.abs(s * c))
    a = NR.adj_p.bind(c, **kw)
    (Td,) = jax.linear_transpose(lambda v: NR.adj_p.bind(v, **kw), c)(d)
    lhs, rhs = jnp.real(jnp.sum(a * d)), jnp.sum(c * Td)
    assert abs(lhs - rhs) <= ADJ_TOL * jnp.sum(jnp.abs(a * d))


@pytest.mark.parametrize("spin", SPINS)
def test_batch_and_repeat_bitwise(spin):
    from jht import _native_ring as NR

    nside, lmax = 8, 17
    F, m = _args(nside, lmax, spin, seed=12, batch=(3,))
    kw = dict(nside=nside, lmax=lmax, spin=spin)
    s = NR.synth_p.bind(F, minus_m0=False, **kw)
    a = NR.adj_p.bind(m, **kw)
    vs = jax.vmap(lambda f: NR.synth_p.bind(f, minus_m0=False, **kw))(F)
    va = jax.vmap(lambda v: NR.adj_p.bind(v, **kw))(m)
    for i in range(3):
        np.testing.assert_array_equal(s[i], NR.synth_p.bind(F[i], minus_m0=False, **kw))
        np.testing.assert_array_equal(a[i], NR.adj_p.bind(m[i], **kw))
    np.testing.assert_array_equal(vs, s)
    np.testing.assert_array_equal(va, a)
    np.testing.assert_array_equal(NR.synth_p.bind(F, minus_m0=False, **kw), s)
    np.testing.assert_array_equal(NR.adj_p.bind(m, **kw), a)


def test_thread_count_bitwise(tmp_path):
    """One native thread and the default pool give bitwise-equal results (subprocesses: the
    thread cap is read once per process)."""
    script = textwrap.dedent("""
        import sys, jax, numpy as np
        jax.config.update("jax_enable_x64", True)
        from jht import _native_ring as NR
        out = {}
        for spin in (0, 2):
            rng = np.random.default_rng(13)
            nch = 1 if spin == 0 else 2
            F = rng.standard_normal((2, nch, 2, 48, 64)) + 1j * rng.standard_normal((2, nch, 2, 48, 64))
            m = rng.standard_normal((2, 12 * 32**2) if spin == 0 else (2, 2, 12 * 32**2))
            kw = dict(nside=32, lmax=47, spin=spin)
            out[f"s{spin}"] = np.asarray(NR.synth_p.bind(F, minus_m0=False, **kw))
            out[f"a{spin}"] = np.asarray(NR.adj_p.bind(m, **kw))
        np.savez(sys.argv[1], **out)
    """)
    res = {}
    for threads in ("1", None):
        env = dict(os.environ)
        env.pop("JHT_NATIVE_THREADS", None)
        env["JAX_PLATFORMS"] = "cpu"  # the native kernels, also on a GPU host
        if threads is not None:
            env["JHT_NATIVE_THREADS"] = threads
        path = tmp_path / f"out_{threads}.npz"
        subprocess.run([sys.executable, "-c", script, str(path)], env=env, check=True)
        res[threads] = np.load(path)
    for k in res["1"].files:
        np.testing.assert_array_equal(res["1"][k], res[None][k])


@pytest.mark.parametrize("spin", SPINS)
def test_transposes_of_transforms_native_vs_jax(spin):
    """The transposes of synthesis and of adjoint_synthesis (the adjoint's transpose runs the
    synthesis kernel with minus_m0), through ``jax.vjp``, native vs JAX. (``jax.vjp``, not
    ``jax.linear_transpose``, which fails at the recursion's ``lax.scan`` on either
    backend.)"""
    nside, lmax = 16, 23
    rng = np.random.default_rng(14)
    a_shape = (alm_size(lmax),) if spin == 0 else (2, alm_size(lmax))
    a = jnp.asarray(rng.standard_normal(a_shape) + 1j * rng.standard_normal(a_shape))
    m_shape = (12 * nside**2,) if spin == 0 else (2, 12 * nside**2)
    m = jnp.asarray(rng.standard_normal(m_shape))
    out = {}
    for name in ("native", "jax"):
        with backend(name):
            (ts,) = jax.vjp(lambda b: jht.synthesis(b, nside, lmax, spin), a)[1](m)
            (ta,) = jax.vjp(lambda v: jht.adjoint_synthesis(v, nside, lmax, spin), m)[1](a)
            out[name] = (ts, ta)
    for got, want in zip(out["native"], out["jax"]):
        assert _rel(got, want) <= RING_TOL


@pytest.mark.parametrize("spin", SPINS)
def test_native_ignores_fft_mode_bitwise(spin):
    nside, lmax = 16, 23
    rng = np.random.default_rng(15)
    a_shape = (alm_size(lmax),) if spin == 0 else (2, alm_size(lmax))
    a = jnp.asarray(rng.standard_normal(a_shape) + 1j * rng.standard_normal(a_shape))
    m_shape = (12 * nside**2,) if spin == 0 else (2, 12 * nside**2)
    m = jnp.asarray(rng.standard_normal(m_shape))
    old = jht.get_azimuth_fft_mode()
    out = {}
    try:
        with backend("native"):
            for mode in ("unrolled", "looped"):
                jht.set_azimuth_fft_mode(mode)
                out[mode] = (jht.synthesis(a, nside, lmax, spin),
                             jht.adjoint_synthesis(m, nside, lmax, spin))
    finally:
        jht.set_azimuth_fft_mode(old)
    for got, want in zip(out["looped"], out["unrolled"]):
        np.testing.assert_array_equal(got, want)


def test_transforms_use_the_native_ring_stage():
    a = jnp.zeros(alm_size(23), jnp.complex128)
    m = jnp.zeros(12 * 16**2)

    def jaxprs():
        return (str(jax.make_jaxpr(lambda a: jht.synthesis(a, 16, 23, 0))(a))
                + str(jax.make_jaxpr(lambda m: jht.adjoint_synthesis(m, 16, 23, 0))(m)))

    with backend("jax"):
        assert "jht_native_ring" not in jaxprs()
    with backend("native"):
        text = jaxprs()
        assert "jht_native_ring_synth" in text and "jht_native_ring_adjoint" in text


def test_cpu_program_does_not_trace_the_jax_ring_stage():
    """The JAX ring stage (~nside FFT ops) is the primitives' non-CPU lowering, traced only
    when lowering for those platforms: a native program's jaxpr holds no FFT."""
    a = jnp.zeros((2, alm_size(23)), jnp.complex128)
    m = jnp.zeros((2, 12 * 16**2))
    with backend("native"):
        text = (str(jax.make_jaxpr(lambda a: jht.synthesis(a, 16, 23, 2))(a))
                + str(jax.make_jaxpr(lambda m: jht.adjoint_synthesis(m, 16, 23, 2))(m)))
    assert "jht_native_ring" in text and " fft[" not in text  # the FFT op, not fft_mode=...


@pytest.mark.parametrize("spin", SPINS)
def test_adjoint_takes_any_real_map_dtype(spin):
    """A float32 or integer map goes through the native ring stage as float64, as under JAX."""
    nside, lmax = 4, 6
    rng = np.random.default_rng(31)
    shape = (12 * nside**2,) if spin == 0 else (2, 12 * nside**2)
    m = np.round(8 * rng.standard_normal(shape))  # integers: exact in every dtype below
    with backend("native"):
        want = np.asarray(jht.adjoint_synthesis(jnp.asarray(m), nside, lmax, spin))
        for dtype in (np.float32, np.int64):
            got = np.asarray(jht.adjoint_synthesis(jnp.asarray(m, dtype), nside, lmax, spin))
            np.testing.assert_array_equal(got, want)


def test_native_transform_builds_no_jax_ring_stage():
    """The JAX ring stage and its npix-sized index tables are built only where it runs: not
    when a transform is prepared on the native primitives."""
    nside, lmax = 6, 8  # a size no other test prepares
    before = _ring_stage.cache_info().misses
    _prepare.__wrapped__(nside, lmax, 0, native=True)
    assert _ring_stage.cache_info().misses == before
    _prepare.__wrapped__(nside, lmax, 0, native=False)
    assert _ring_stage.cache_info().misses == before + 1


def test_clear_plan_cache():
    """``jht.clear_plan_cache`` drops the kernels' FFT plans; transforms then rebuild them and
    give the same map."""
    nside, lmax = 8, 12
    rng = np.random.default_rng(41)
    a = jnp.asarray(rng.standard_normal(alm_size(lmax)) + 1j * rng.standard_normal(alm_size(lmax)))
    with backend("native"):
        first = np.asarray(jht.synthesis(a, nside, lmax, 0))
        assert jht.clear_plan_cache() >= nside  # at least the ring lengths 4 .. 4 nside
        assert jht.clear_plan_cache() == 0
        np.testing.assert_array_equal(np.asarray(jht.synthesis(a, nside, lmax, 0)), first)
        assert jht.clear_plan_cache() >= nside


def test_lowering_for_other_platforms():
    a = jnp.zeros((2, alm_size(23)), jnp.complex128)
    f = jax.jit(lambda a: jht.synthesis(a, 16, 23, 2))
    with backend("native"):
        traced = f.trace(a)
        assert "jht_ring_synth" in traced.lower(lowering_platforms=("cpu",)).as_text()
        assert "jht_ring_synth" not in traced.lower(lowering_platforms=("cuda",)).as_text()
        traced.lower(lowering_platforms=("cpu", "cuda"))  # every branch lowers everywhere
