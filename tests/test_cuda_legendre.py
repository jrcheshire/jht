"""Native CUDA Legendre kernels (``native/cuda/``) against the JAX contraction on the same GPU
and against the CPU kernels.

The gates and cases of ``tests/test_native_legendre.py`` (its tolerances and geometries are
imported from there), with the CUDA kernels in place of the CPU ones:

* the recursion alone (``lambda_table`` on the GPU): ``LAMBDA_TOL`` against the JAX recursion
  where both are well conditioned; toward the poles, worst error against 50-digit values at
  most ``WORST_RATIO`` times the JAX recursion's;
* the contraction (synthesis and adjoint, spin 0 .. 3): ``CONTRACT_TOL`` against the JAX
  contraction (theta >= 0.03) on every geometry, finite, zero where no order is active; one
  geometry (``range1000``) has orders that come into range and grow to significance, so the
  rescaling of values below the range is gated; one (``chunks1100``) has more rings than an
  adjoint block takes at once; one (``groups1100``) splits each order's rings over several
  adjoint blocks;
  ``ADJ_TOL`` for the transpose identity;
* synthesis: each output element is one thread's sum in a fixed order, so repeated calls, a
  batch against its members alone, and eager against compiled calls agree bitwise. Adjoint:
  ring groups add with atomics in a varying order, so those agree to ``FUSED_TOL``;
* the transforms built on it (on-grid spin 0 .. 3 with their derivatives, the off-grid
  harmonic stage spin 0 .. 3 and the off-grid transforms) against ``set_backend("jax")``.

The CUDA and CPU kernels share the recursion but build the rescaling product f in a different
order (a warp scan), so they agree to rounding, gated at ``CONTRACT_TOL`` / ``LAMBDA_TOL``.
Skipped unless JAX has a CUDA device and the library is built (``pixi run -e gpu
build-native-cuda``).
"""

from __future__ import annotations

import functools

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import test_native_legendre as TNL  # noqa: E402
import test_seeds as TS  # noqa: E402

import jht  # noqa: E402
from jht import _native, _native_cuda  # noqa: E402
from jht import _native_legendre as NL  # noqa: E402

pytestmark = pytest.mark.skipif(not _native_cuda.available(),
                                reason=f"native CUDA kernels unavailable "
                                       f"({_native_cuda.why_unavailable})")


@pytest.fixture(autouse=True)
def gpu_device():
    with jax.default_device(jax.devices("cuda")[0]):
        yield


def _cuda_table(x, ms, spin, lmax):
    return np.asarray(NL.lambda_table(x, ms, spin, lmax))


def _worst(x, ms, spin, lmax):
    """``TNL._worst`` with the CUDA recursion."""
    table = _cuda_table(x, ms, spin, lmax)
    assert np.all(np.isfinite(table))
    worst = 0.0
    for i, m in enumerate(ms):
        ref = TNL._jax_column(x, m, spin, lmax)
        assert not np.any(table[i, : max(m, abs(spin))]), (m, "nonzero below lmin")
        scale = np.max(np.abs(ref))
        if scale == 0.0:
            assert not np.any(table[i]), (m, "nonzero where JAX is zero")
            continue
        worst = max(worst, float(np.max(np.abs(table[i] - ref)) / scale))
    return worst


# --------------------------------------------------------------------------- #
# the recursion
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spin", [-3, -2, -1, 0, 1, 2, 3])
def test_lambda_matches_jax_to_lmax_1000(spin):
    ms = [0, 1, 2, 3, 17, 250, 999, 1000]
    assert _worst(np.cos(TNL.THETA), ms, spin, 1000) <= TNL.LAMBDA_TOL


@pytest.mark.parametrize("spin", [0, 2, -2, 3])
def test_lambda_matches_jax_at_lmax_4000(spin):
    ms = [0, 100, 2000, 3999, 4000]
    theta = np.array([0.05, 0.4, 1.1, 1.5707963267948966, 2.3, np.pi - 0.05])
    assert _worst(np.cos(theta), ms, spin, 4000) <= TNL.LAMBDA_TOL


@pytest.mark.parametrize("spin", [-2, 0, 2])
def test_lambda_at_the_poles(spin):
    x = np.array([1.0, -1.0])
    assert _worst(x, [0, 1, 2, 3, 50], spin, 64) <= TNL.LAMBDA_TOL


@pytest.mark.parametrize("nside", [1024, 4096, 8192])
def test_seeds_at_true_colatitude(nside):
    """The CUDA recursion's first row at the HEALPix rings against exact seeds, the ring
    logarithms from the geometry (``tests/test_seeds.py``)."""
    TS.check_kernel_seeds(nside)


def test_device_capability_is_reported():
    """The loaded library reports this machine's lowest GPU compute capability (the loader
    compares it with what the build needs)."""
    import ctypes

    lib = ctypes.cdll.LoadLibrary(str(_native_cuda._library_path()))
    assert lib.jht_cuda_lowest_device_capability() >= 80
    assert lib.jht_cuda_required_capability() in (0, 80)


def test_lambda_rejects_bad_orders():
    with pytest.raises(ValueError):
        NL.lambda_table(np.zeros(3), [9], 0, 8)


def test_lambda_toward_the_poles_vs_mpmath():
    """Worst error against 50-digit values per colatitude and l range: CUDA <= 2x JAX."""
    from pathlib import Path

    ref = np.load(Path(TNL.__file__).parent / "data" / "lambda_mpmath.npz")
    x, lg, lmax = ref["x"], ref["l_grid"], int(ref["lmax"])
    ms = [int(m) for m in ref["ms"]]
    cuts = (1000, 2000, 4000)
    worst = np.zeros((2, x.size, len(cuts)))  # (CUDA / JAX, theta, l range)
    for i, s in enumerate(int(v) for v in ref["spins"]):
        table = _cuda_table(x, ms, s, lmax)[:, lg, :]
        for j, m in enumerate(ms):
            jax_col = TNL._jax_column(x, m, s, lmax)[lg]
            for k in range(x.size):
                scale = ref["colmax"][i, j, k]
                if scale < TNL.VISIBLE:
                    continue
                truth = ref["values"][i, j, k]
                for n, got in enumerate((table[j, :, k], jax_col[:, k])):
                    err = np.abs(got - truth) / scale
                    for c, cut in enumerate(cuts):
                        worst[n, k, c] = max(worst[n, k, c], float(err[lg <= cut].max()))
    assert np.all(np.isfinite(worst)) and np.all(worst[1] > 0.0)
    ratio = worst[0] / worst[1]
    assert np.all(ratio <= TNL.WORST_RATIO), (np.arccos(x), ratio)


@pytest.mark.skipif(not _native.available(), reason="CPU kernels not built")
@pytest.mark.parametrize("spin", [0, 2, -3])
def test_lambda_matches_cpu_kernels(spin):
    x, ms, lmax = np.cos(TNL.THETA), [0, 1, 17, 250, 999], 1000
    with jax.default_device(jax.devices("cpu")[0]):
        want = TNL._native_table(x, ms, spin, lmax)  # lambda_table follows the default device
    got = _cuda_table(x, ms, spin, lmax)
    for i in range(len(ms)):
        scale = np.max(np.abs(want[i]))
        if scale > 0.0:
            assert np.max(np.abs(got[i] - want[i])) / scale <= TNL.LAMBDA_TOL


# --------------------------------------------------------------------------- #
# the contraction: synthesis and adjoint, spin 0 .. 3
# --------------------------------------------------------------------------- #
def _range_grid():
    """theta 0.05 .. 0.6: at lmax 1000 the orders m ~ 200 .. 600 start below the range (seed
    < ~5e-91) and grow to significance before lmax, so the rescaling is exercised."""
    return np.cos(np.linspace(0.05, 0.6, 200))


CASES = ([(f"{k}{lmax}-s{sp}", (lambda k=k, lmax=lmax, sp=sp: TNL._half_grid(k, lmax, sp)), lmax, sp)
          for k, lmax, sp in TNL.GEOMETRIES]
         + [(f"{c[0]}-s{c[3]}", c[1], c[2], c[3]) for c in TNL.FUSED_CASES]
         + [(f"range1000-s{sp}", _range_grid, 1000, sp) for sp in (0, 2)]
         # 1100 rings at lmax 1100: an adjoint block (one per order m here) walks several ring
         # chunks of 4 x 128 rings
         + [(f"chunks1100-s{sp}", (lambda: TNL._polar_grid(1100, 0.05)), 1100, sp)
            for sp in (0, 2)]
         # 1100 rings at lmax 40: few orders, so each order's rings split over several adjoint
         # blocks, which add with atomics (any GPU, default variant)
         + [(f"groups1100-s{sp}", (lambda: TNL._polar_grid(1100, 0.05)), 40, sp) for sp in (0, 2)])
IDS = [c[0] for c in CASES]


def _check(got, want):
    got, want = np.asarray(got), np.asarray(want)
    if not np.any(want):  # no order active (lmax < spin)
        assert not np.any(got)
        return
    assert np.all(np.isfinite(got))
    assert TNL._rel(got, want) <= TNL.CONTRACT_TOL


@pytest.mark.parametrize("name,make_x,lmax,spin", CASES, ids=IDS)
def test_synthesis_matches_jax(name, make_x, lmax, spin):
    kw, c, _ = TNL._fused_args(make_x, lmax, spin)
    _check(NL.synth_p.bind(c, **kw), NL._synth_jax(c, **kw))


@pytest.mark.parametrize("name,make_x,lmax,spin", CASES, ids=IDS)
def test_adjoint_matches_jax(name, make_x, lmax, spin):
    kw, _, V = TNL._fused_args(make_x, lmax, spin)
    _check(NL.adj_p.bind(V, **kw), NL._adj_jax(V, **kw))


@pytest.mark.parametrize("name,make_x,lmax,spin", CASES, ids=IDS)
def test_transpose_identity(name, make_x, lmax, spin):
    kw, c, V = TNL._fused_args(make_x, lmax, spin, seed=10)
    F = np.asarray(NL.synth_p.bind(c, **kw))
    G = np.asarray(NL.adj_p.bind(V, **kw))
    scale = np.sum(np.abs(F) * np.abs(np.asarray(V)))
    if scale == 0.0:
        return
    assert abs(np.sum(F * np.asarray(V)) - np.sum(np.asarray(c) * G)) / scale <= TNL.ADJ_TOL


@pytest.mark.skipif(not _native.available(), reason="CPU kernels not built")
@pytest.mark.parametrize("name,make_x,lmax,spin", CASES[:8], ids=IDS[:8])
def test_matches_cpu_kernels(name, make_x, lmax, spin):
    kw, c, V = TNL._fused_args(make_x, lmax, spin)
    cpu = jax.devices("cpu")[0]
    _check(NL.synth_p.bind(c, **kw), NL.synth_p.bind(jax.device_put(c, cpu), **kw))
    _check(NL.adj_p.bind(V, **kw), NL.adj_p.bind(jax.device_put(V, cpu), **kw))


@pytest.mark.parametrize("spin", [0, 2, 3])
def test_batch_repeat_eager(spin):
    """Synthesis: bitwise across batch sizes 1 .. 9 (batch tiles 1, 2, 4 and partial tiles),
    repeats, compiled vs eager and vmap. Adjoint: the same to FUSED_TOL (its ring groups add
    with atomics, in an order that varies)."""
    kw, c, V = TNL._fused_args(lambda: TNL._polar_grid(300), 120, spin, B=9)
    single_s = [np.asarray(NL.synth_p.bind(c[b: b + 1], **kw))[0] for b in range(9)]
    single_a = [np.asarray(NL.adj_p.bind(V[b: b + 1], **kw))[0] for b in range(9)]
    for B in (1, 2, 3, 4, 5, 9):
        got_s = np.asarray(NL.synth_p.bind(c[:B], **kw))
        got_a = np.asarray(NL.adj_p.bind(V[:B], **kw))
        for b in range(B):
            np.testing.assert_array_equal(got_s[b], single_s[b])
            assert TNL._rel(got_a[b], single_a[b]) <= TNL.FUSED_TOL
    np.testing.assert_array_equal(
        np.asarray(jax.jit(lambda c: NL.synth_p.bind(c, **kw))(c)), np.stack(single_s))
    np.testing.assert_array_equal(
        np.asarray(jax.vmap(lambda ci: NL.synth_p.bind(ci, **kw))(c[:, None])[:, 0]),
        np.stack(single_s))
    assert TNL._rel(jax.jit(lambda V: NL.adj_p.bind(V, **kw))(V), np.stack(single_a)) <= TNL.FUSED_TOL


def test_lmax_below_spin_is_zero():
    kw, c, V = TNL._fused_args(lambda: TNL._polar_grid(7), 1, 2)
    assert not np.any(np.asarray(NL.synth_p.bind(c, **kw)))
    assert not np.any(np.asarray(NL.adj_p.bind(V, **kw)))


def test_cuda_lowering_covers_the_contraction():
    a = jnp.zeros(TNL.alm_size(23), jnp.complex128)
    m = jnp.zeros((2, 12 * 16**2))

    def cuda_text(kind, arg):
        # a fresh function per call: JAX caches traces per function, and the backend is read
        # when tracing
        if kind == "synth":
            fn = lambda a: jht.synthesis(a, 16, 23, 2)  # noqa: E731
        else:
            fn = lambda m: jht.adjoint_synthesis(m, 16, 23, 2)  # noqa: E731
        return jax.jit(fn).trace(arg).lower(lowering_platforms=("cuda",)).as_text()

    synth2, adj2 = "synth", "adj"
    with TNL.backend("auto"):
        assert "jht_legendre_synth" in cuda_text(synth2, jnp.stack([a, a]))
        assert "jht_legendre_adjoint" in cuda_text(adj2, m)
    with TNL.backend("jax"):
        assert "jht_legendre_synth" not in cuda_text(synth2, jnp.stack([a, a]))
        assert "jht_legendre_adjoint" not in cuda_text(adj2, m)


@pytest.mark.parametrize("nside,lmax", [(16, 23), (32, 47), (64, 95)])
@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_transforms_vs_jax_backend(nside, lmax, spin):
    rng = np.random.default_rng(4)
    a, m = TNL._alm(rng, lmax, spin), TNL._maps(rng, nside, spin)
    out = {}
    for name in ("auto", "jax"):
        with TNL.backend(name):
            out[name] = (jht.synthesis(a, nside, lmax, spin),
                         jht.adjoint_synthesis(m, nside, lmax, spin),
                         jht.analysis(m, nside, lmax, spin))
    for got, want in zip(out["auto"], out["jax"]):
        assert TNL._rel(got, want) <= TNL.CONTRACT_TOL


@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_derivatives_vs_jax_backend(spin):
    """grad, jvp and a scanned reverse pass, CUDA kernels vs the JAX path."""
    nside, lmax = 16, 23
    rng = np.random.default_rng(6)
    a, da, m = TNL._alm(rng, lmax, spin), TNL._alm(rng, lmax, spin), TNL._maps(rng, nside, spin)
    w = jnp.asarray(rng.standard_normal(m.shape))

    def loss(a):
        return jnp.sum(w * jht.synthesis(a, nside, lmax, spin)) + jnp.sum(
            jnp.abs(jht.synthesis(a, nside, lmax, spin)) ** 2)

    def scanned(a):
        return jnp.sum(jax.lax.map(lambda s: jnp.sum(jht.synthesis(s * a, nside, lmax, spin) ** 2),
                                   jnp.arange(1.0, 3.0)))

    out = {}
    for name in ("auto", "jax"):
        with TNL.backend(name):
            out[name] = (jax.grad(loss)(a),
                         jax.jvp(lambda v: jht.adjoint_synthesis(v, nside, lmax, spin), (m,), (m,))[1],
                         jax.jvp(lambda b: jht.synthesis(b, nside, lmax, spin), (a,), (da,))[1],
                         jax.grad(scanned)(a))
    for got, want in zip(out["auto"], out["jax"]):
        assert TNL._rel(got, want) <= TNL.CONTRACT_TOL


@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_offgrid_harmonic_stage_vs_jax_backend(spin):
    from jht import offgrid

    lmax = 30
    rng = np.random.default_rng(5)
    p = offgrid._prepare(lmax, spin, 1e-10)
    a = TNL._alm(rng, lmax, spin)
    out = {}
    for name in ("auto", "jax"):
        with TNL.backend(name):
            legs = offgrid._alm_to_legs(p, a)
            out[name] = (legs, offgrid._legs_to_alm(p, legs))
    for got, want in zip(out["auto"], out["jax"]):
        assert TNL._rel(got, want) <= TNL.CONTRACT_TOL


@pytest.mark.parametrize("spin", [0, 2])
def test_offgrid_transforms_vs_jax_backend(spin):
    lmax = 64
    rng = np.random.default_rng(8)
    a = TNL._alm(rng, lmax, spin)
    loc = jnp.asarray(np.stack([np.arccos(rng.uniform(-1, 1, 500)),
                                rng.uniform(0, 2 * np.pi, 500)], axis=1))
    f = jnp.asarray(rng.standard_normal(500 if spin == 0 else (2, 500)))
    out = {}
    for name in ("auto", "jax"):
        with TNL.backend(name):
            out[name] = (jht.synthesis_general(a, loc, spin=spin, lmax=lmax),
                         jht.adjoint_synthesis_general(f, loc, spin=spin, lmax=lmax))
    for got, want in zip(out["auto"], out["jax"]):
        assert TNL._rel(got, want) <= TNL.CONTRACT_TOL


ADJ_VARIANTS = [(0, bt, r) for bt in (1, 2, 4) for r in (1, 2, 4)] + [
    (s, bt, r) for s in (1, 2, 3) for bt in (1, 2) for r in (1, 2, 4)]
_ADJ_GEOMS = ((_range_grid, 1000), (lambda: TNL._polar_grid(129, 0.2), 40))


@functools.lru_cache(maxsize=None)
def _adj_reference(spin, g):
    make_x, lmax = _ADJ_GEOMS[g]
    kw, _, V = TNL._fused_args(make_x, lmax, spin, B=5)
    return kw, V, np.asarray(NL._adj_jax(V, **kw))


@pytest.mark.parametrize("spin,bt,r", [
    v if v in ((0, 2, 2), (2, 2, 2)) else pytest.param(*v, marks=pytest.mark.slow)
    for v in ADJ_VARIANTS], ids=[f"s{s}-bt{b}-r{r}" for s, b, r in ADJ_VARIANTS])
def test_adjoint_variants(monkeypatch, spin, bt, r):
    """Every compiled adjoint variant ($JHT_CUDA_ADJOINT = "BT,R": batch tile, rings per thread)
    against JAX: a batch of 5 (partial tiles) on the range-crossing grid and on 129 rings (a
    partial ring chunk), each through a freshly compiled function (a CUDA graph captures the
    handler's choice)."""
    monkeypatch.setenv("JHT_CUDA_ADJOINT", f"{bt},{r}")
    for g in range(len(_ADJ_GEOMS)):
        kw, V, want = _adj_reference(spin, g)
        got = jax.jit(lambda V: NL.adj_p.bind(V, **kw))(V)
        _check(got, want)
