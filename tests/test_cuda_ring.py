"""Native CUDA ring stage (``native/cuda/ring.cu``: two kernels around XLA FFTs) against the
JAX ring stage on the same GPU and against the CPU kernels.

The gates of ``tests/test_native_ring.py`` (cases and tolerances imported from there):

* ``RING_TOL`` = 1e-12 of the largest output, CUDA vs JAX and CUDA vs the CPU kernels, on the
  same cases (lmax up to 3 nside, folding m several times into the small polar rings);
* ``ADJ_TOL`` = 1e-14 for the transpose identities of the primitives in JAX's pairing;
* repeated calls agree bitwise. Batch vs one map and compiled vs eager agree to ``FFT_TOL`` =
  1e-14, not bitwise: cuFFT may choose its algorithm by batch size and program.

Whole transforms (``synthesis``, ``adjoint_synthesis``, ``analysis``) and their derivatives
under ``set_backend("auto")`` (CUDA ring stage) agree with ``"jax"`` to ``CONTRACT_TOL``.
Skipped unless JAX has a CUDA device and the library is built (``pixi run -e gpu
build-native-cuda``).
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import test_native_ring as TNR  # noqa: E402

import jht  # noqa: E402
from jht import _native, _native_cuda  # noqa: E402
from jht import _native_ring as NR  # noqa: E402
from jht.healpix import _ring_stage, alm_size  # noqa: E402

pytestmark = pytest.mark.skipif(not _native_cuda.available(),
                                reason=f"native CUDA kernels unavailable "
                                       f"({_native_cuda.why_unavailable})")

FFT_TOL = 1e-14  # batch / compiled vs one map / eager: cuFFT algorithm choice only
CONTRACT_TOL = 1e-12  # whole transforms, "auto" vs "jax": the ring stage's RING_TOL tier


@pytest.fixture(autouse=True)
def gpu_device():
    with jax.default_device(jax.devices("cuda")[0]):
        yield


def _kw(nside, lmax, spin):
    return dict(nside=nside, lmax=lmax, spin=spin)


@pytest.mark.parametrize("nside,lmax", TNR.CASES)
@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_ring_stage_matches_jax(nside, lmax, spin):
    F, m = TNR._args(nside, lmax, spin, seed=nside * 100 + lmax)
    ring = _ring_stage(nside, lmax, spin)
    kw = _kw(nside, lmax, spin)
    got = NR.synth_p.bind(F, minus_m0=False, **kw)
    assert np.all(np.isfinite(np.asarray(got)))
    assert TNR._rel(got, ring.synth(F)) <= TNR.RING_TOL
    assert TNR._rel(NR.adj_p.bind(m, **kw), ring.adj(m)) <= TNR.RING_TOL
    assert TNR._rel(NR.synth_p.bind(F, minus_m0=True, **kw),
                    NR._synth_jax(F, minus_m0=True, **kw)) <= TNR.RING_TOL


@pytest.mark.parametrize("nside,lmax", [pytest.param(128, 191, marks=pytest.mark.slow),
                                        pytest.param(256, 383, marks=pytest.mark.slow),
                                        pytest.param(256, 768, marks=pytest.mark.slow)])
@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_ring_stage_matches_jax_large(nside, lmax, spin):
    F, m = TNR._args(nside, lmax, spin, seed=7)
    ring = _ring_stage(nside, lmax, spin, "looped")
    kw = _kw(nside, lmax, spin)
    assert TNR._rel(NR.synth_p.bind(F, minus_m0=False, **kw), ring.synth(F)) <= TNR.RING_TOL
    assert TNR._rel(NR.adj_p.bind(m, **kw), ring.adj(m)) <= TNR.RING_TOL


@pytest.mark.skipif(not _native.available(), reason="CPU kernels not built")
@pytest.mark.parametrize("nside,lmax", [(1, 3), (2, 6), (8, 24), (32, 47)])
@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_ring_stage_matches_cpu_kernels(nside, lmax, spin):
    F, m = TNR._args(nside, lmax, spin, seed=3)
    kw = _kw(nside, lmax, spin)
    cpu = jax.devices("cpu")[0]
    Fc, mc = jax.device_put(F, cpu), jax.device_put(m, cpu)
    for minus_m0 in (False, True):
        assert TNR._rel(NR.synth_p.bind(F, minus_m0=minus_m0, **kw),
                        NR.synth_p.bind(Fc, minus_m0=minus_m0, **kw)) <= TNR.RING_TOL
    assert TNR._rel(NR.adj_p.bind(m, **kw), NR.adj_p.bind(mc, **kw)) <= TNR.RING_TOL


@pytest.mark.parametrize("nside,lmax", TNR.CASES)
@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_transpose_identities(nside, lmax, spin):
    F, c = TNR._args(nside, lmax, spin, seed=nside * 100 + lmax + 1)
    d, _ = TNR._args(nside, lmax, spin, seed=nside * 100 + lmax + 2)
    kw = _kw(nside, lmax, spin)
    for minus_m0 in (False, True):
        s = NR.synth_p.bind(F, minus_m0=minus_m0, **kw)
        (Tc,) = jax.linear_transpose(lambda f: NR.synth_p.bind(f, minus_m0=minus_m0, **kw), F)(c)
        lhs, rhs = jnp.sum(s * c), jnp.real(jnp.sum(F * Tc))
        assert abs(lhs - rhs) <= TNR.ADJ_TOL * jnp.sum(jnp.abs(s * c))
    a = NR.adj_p.bind(c, **kw)
    (Td,) = jax.linear_transpose(lambda v: NR.adj_p.bind(v, **kw), c)(d)
    lhs, rhs = jnp.real(jnp.sum(a * d)), jnp.sum(c * Td)
    assert abs(lhs - rhs) <= TNR.ADJ_TOL * jnp.sum(jnp.abs(a * d))


@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_batch_repeat_eager(spin):
    nside, lmax = 8, 17
    F, m = TNR._args(nside, lmax, spin, seed=12, batch=(3,))
    kw = _kw(nside, lmax, spin)
    s = NR.synth_p.bind(F, minus_m0=False, **kw)
    a = NR.adj_p.bind(m, **kw)
    np.testing.assert_array_equal(NR.synth_p.bind(F, minus_m0=False, **kw), s)
    np.testing.assert_array_equal(NR.adj_p.bind(m, **kw), a)
    for i in range(3):
        assert TNR._rel(NR.synth_p.bind(F[i], minus_m0=False, **kw), s[i]) <= FFT_TOL
        assert TNR._rel(NR.adj_p.bind(m[i], **kw), a[i]) <= FFT_TOL
    assert TNR._rel(jax.vmap(lambda f: NR.synth_p.bind(f, minus_m0=False, **kw))(F), s) <= FFT_TOL
    assert TNR._rel(jax.jit(lambda f: NR.synth_p.bind(f, minus_m0=False, **kw))(F), s) <= FFT_TOL
    assert TNR._rel(jax.jit(lambda v: NR.adj_p.bind(v, **kw))(m), a) <= FFT_TOL


def test_cuda_lowering_covers_ring_stage():
    a = jnp.zeros(alm_size(23), jnp.complex128)

    def cuda_text(spin, alm, fn):
        f = jax.jit(lambda a: fn(a, 16, 23, spin))
        return f.trace(alm).lower(lowering_platforms=("cuda",)).as_text()

    m0 = jnp.zeros(12 * 16**2)
    with TNR.backend("auto"):
        assert "jht_ring_pre_synth" in cuda_text(0, a, jht.synthesis)
        assert "jht_ring_pre_synth" in cuda_text(2, jnp.stack([a, a]), jht.synthesis)
        for s in (1, 3):  # odd spins take the CUDA ring stage too
            assert "jht_ring_pre_synth" in cuda_text(s, jnp.stack([a, a]), jht.synthesis)
            assert "jht_ring_pre_adjoint" in cuda_text(s, jnp.stack([m0, m0]), jht.adjoint_synthesis)
        assert "jht_ring_pre_adjoint" in cuda_text(0, m0, jht.adjoint_synthesis)
    with TNR.backend("jax"):
        assert "jht_ring_pre_synth" not in cuda_text(0, a, jht.synthesis)


def _alm(rng, lmax, spin):
    shape = (alm_size(lmax),) if spin == 0 else (2, alm_size(lmax))
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def _maps(rng, nside, spin):
    return jnp.asarray(rng.standard_normal((12 * nside**2,) if spin == 0 else (2, 12 * nside**2)))


@pytest.mark.parametrize("nside,lmax", [(16, 23), (32, 47), (64, 95)])
@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_transforms_vs_jax_backend(nside, lmax, spin):
    rng = np.random.default_rng(4)
    a, m = _alm(rng, lmax, spin), _maps(rng, nside, spin)
    out = {}
    for name in ("auto", "jax"):
        with TNR.backend(name):
            out[name] = (jht.synthesis(a, nside, lmax, spin),
                         jht.adjoint_synthesis(m, nside, lmax, spin),
                         jht.analysis(m, nside, lmax, spin))
    for got, want in zip(out["auto"], out["jax"]):
        assert TNR._rel(got, want) <= CONTRACT_TOL


@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_derivatives_vs_jax_backend(spin):
    nside, lmax = 16, 23
    rng = np.random.default_rng(6)
    a, da, m = _alm(rng, lmax, spin), _alm(rng, lmax, spin), _maps(rng, nside, spin)
    w = jnp.asarray(rng.standard_normal(m.shape))

    def loss(a):
        return jnp.sum(w * jht.synthesis(a, nside, lmax, spin))

    def loss_adj(v):
        return jnp.sum(jnp.abs(jht.adjoint_synthesis(v, nside, lmax, spin)) ** 2)

    out = {}
    for name in ("auto", "jax"):
        with TNR.backend(name):
            out[name] = (jax.grad(loss)(a), jax.grad(loss_adj)(m),
                         jax.jvp(lambda b: jht.synthesis(b, nside, lmax, spin), (a,), (da,))[1])
    for got, want in zip(out["auto"], out["jax"]):
        assert TNR._rel(got, want) <= CONTRACT_TOL
