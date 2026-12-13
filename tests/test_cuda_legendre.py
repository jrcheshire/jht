"""Native CUDA Legendre kernels (``native/cuda/``) against the JAX contraction on the same GPU
and against the CPU kernels.

The gates and cases of ``tests/test_native_legendre.py`` (its tolerances and geometries are
imported from there), with the CUDA kernels in place of the CPU ones:

* the recursion alone (``lambda_table`` on the GPU): ``LAMBDA_TOL`` against the JAX recursion
  where both are well conditioned; toward the poles, worst error against 50-digit values at
  most ``WORST_RATIO`` times the JAX recursion's;
* the spin-0 synthesis contraction: ``CONTRACT_TOL`` against the JAX contraction (theta >=
  0.03) on every geometry; finite; zero where no order is active;
* each output element is one thread's sum in a fixed order, so repeated calls, a batch
  against its members alone, and eager against compiled calls agree bitwise.

The CUDA and CPU kernels share the recursion but build the rescaling product f in a different
order (a warp scan), so they agree to rounding, gated at ``CONTRACT_TOL`` / ``LAMBDA_TOL``.
Skipped unless JAX has a CUDA device and the library is built (``pixi run -e gpu
build-native-cuda``).
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import test_native_legendre as TNL  # noqa: E402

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
# spin-0 synthesis contraction
# --------------------------------------------------------------------------- #
SPIN0_CASES = ([(f"{k}{lmax}", (lambda k=k, lmax=lmax: TNL._half_grid(k, lmax, 0)), lmax)
                for k, lmax, s in TNL.GEOMETRIES if s == 0]
               + [(c[0], c[1], c[2]) for c in TNL.FUSED_CASES if c[3] == 0])


@pytest.mark.parametrize("name,make_x,lmax", SPIN0_CASES, ids=[c[0] for c in SPIN0_CASES])
def test_synthesis_matches_jax(name, make_x, lmax):
    kw, c, _ = TNL._fused_args(make_x, lmax, 0)
    got = np.asarray(NL.synth_p.bind(c, **kw))
    want = np.asarray(NL._synth_jax(c, **kw))
    assert np.all(np.isfinite(got))
    assert TNL._rel(got, want) <= TNL.CONTRACT_TOL


@pytest.mark.skipif(not _native.available(), reason="CPU kernels not built")
@pytest.mark.parametrize("name,make_x,lmax", SPIN0_CASES[:4], ids=[c[0] for c in SPIN0_CASES[:4]])
def test_synthesis_matches_cpu_kernels(name, make_x, lmax):
    kw, c, _ = TNL._fused_args(make_x, lmax, 0)
    got = np.asarray(NL.synth_p.bind(c, **kw))
    cpu = jax.devices("cpu")[0]
    want = np.asarray(NL.synth_p.bind(jax.device_put(c, cpu), **kw))
    assert TNL._rel(got, want) <= TNL.CONTRACT_TOL


def test_synthesis_repeat_batch_eager_bitwise():
    kw, c, _ = TNL._fused_args(lambda: TNL._polar_grid(300), 120, 0, B=4)
    eager = np.asarray(NL.synth_p.bind(c, **kw))
    np.testing.assert_array_equal(np.asarray(NL.synth_p.bind(c, **kw)), eager)
    np.testing.assert_array_equal(np.asarray(jax.jit(lambda c: NL.synth_p.bind(c, **kw))(c)),
                                  eager)
    for b in range(4):
        np.testing.assert_array_equal(np.asarray(NL.synth_p.bind(c[b: b + 1], **kw))[0], eager[b])
    vm = jax.vmap(lambda ci: NL.synth_p.bind(ci, **kw))(c[:, None])[:, 0]
    np.testing.assert_array_equal(np.asarray(vm), eager)


def test_cuda_lowering_covers_spin0_synthesis_only():
    f0 = jax.jit(lambda a: jht.synthesis(a, 16, 23, 0))
    f2 = jax.jit(lambda a: jht.synthesis(a, 16, 23, 2))
    a = jnp.zeros(TNL.alm_size(23), jnp.complex128)
    with TNL.backend("auto"):
        assert "jht_legendre_synth" in f0.trace(a).lower(lowering_platforms=("cuda",)).as_text()
        assert "jht_legendre_synth" not in f2.trace(jnp.stack([a, a])).lower(
            lowering_platforms=("cuda",)).as_text()
    with TNL.backend("jax"):
        assert "jht_legendre_synth" not in f0.trace(a).lower(
            lowering_platforms=("cuda",)).as_text()


@pytest.mark.parametrize("nside,lmax", [(16, 23), (32, 47), (64, 95)])
def test_synthesis_transform_vs_jax_backend(nside, lmax):
    rng = np.random.default_rng(4)
    a = TNL._alm(rng, lmax, 0)
    out = {}
    for name in ("auto", "jax"):
        with TNL.backend(name):
            out[name] = jht.synthesis(a, nside, lmax, 0)
    assert TNL._rel(out["auto"], out["jax"]) <= TNL.CONTRACT_TOL


def test_derivatives_vs_jax_backend():
    nside, lmax = 16, 23
    rng = np.random.default_rng(6)
    a, da = TNL._alm(rng, lmax, 0), TNL._alm(rng, lmax, 0)
    w = jnp.asarray(rng.standard_normal(12 * nside**2))

    def loss(a):
        return jnp.sum(w * jht.synthesis(a, nside, lmax, 0))

    out = {}
    for name in ("auto", "jax"):
        with TNL.backend(name):
            out[name] = (jax.grad(loss)(a),
                         jax.jvp(lambda b: jht.synthesis(b, nside, lmax, 0), (a,), (da,))[1])
    for got, want in zip(out["auto"], out["jax"]):
        assert TNL._rel(got, want) <= TNL.CONTRACT_TOL
