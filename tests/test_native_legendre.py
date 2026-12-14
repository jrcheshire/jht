"""Native Legendre / Wigner-d recursion (``native/src/legendre.cc``) against the JAX one.

The native recursion keeps each value as a mantissa and an integer power-of-two scale
(the JAX one renormalizes every step), so the two agree to rounding, not bitwise.
Tolerances:

* ``LAMBDA_TOL`` = 1e-12 of the largest value of each ``(m, s)`` column, against the JAX
  recursion where both are well conditioned: colatitudes ``theta >= 0.03`` from either pole
  to ``lmax`` 1000 (the scipy-gated range of ``tests/test_recursion.py``), ``theta >= 0.05``
  to ``lmax`` 4000;
* toward the poles (``theta`` 1e-6 .. 0.5, ``l <= 4000``), against 50-digit values
  (``tests/data/lambda_mpmath.npz``, from ``scripts/exploratory/lambda_mpmath_ref.py``):
  per colatitude and ``l`` range, the native recursion's worst error over the ``(s, m)``
  columns is at most ``WORST_RATIO`` = 2 times the JAX recursion's. Near ``x = 1`` the
  three-term recursion is close to a double root and both drift from the true values as
  ~l^3 (~1e-11 at l = 1000, ~2e-10 at l = 4000 and theta = 1e-6; ``DISCREPANCIES.md``):
  the gate is that the native recursion is as accurate as the JAX one there. Per column
  the two errors fluctuate independently, so the comparison is of worst cases.

Values below ~5e-91 are zero natively. Skipped unless the library is built
(``pixi run build-native``).
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.special import sph_harm_y  # noqa: E402

from jht import _native  # noqa: E402
from jht._recursion import normalized_legendre, spin_weighted_lambda  # noqa: E402

pytestmark = [pytest.mark.skipif(not _native.available(), reason="native kernels not built"),
              pytest.mark.usefixtures("cpu_device")]  # the kernels, also on a GPU host

LAMBDA_TOL = 1e-12
WORST_RATIO = 2.0
VISIBLE = 1e-60  # columns whose largest value is below this are ignored (native drops < ~5e-91)

THETA = np.linspace(0.03, np.pi - 0.03, 29)  # theta >= 0.03 from either pole


def _native_table(x, ms, spin, lmax):
    from jht import _native_legendre

    return np.asarray(_native_legendre.lambda_table(x, ms, spin, lmax))


def _jax_column(x, m, spin, lmax):
    """The JAX recursion's ``(lmax + 1, len(x))`` column, indexed by l from 0 (zero below lmin)."""
    col = np.asarray(spin_weighted_lambda(x, m, spin, lmax) if spin
                     else normalized_legendre(x, m, lmax))
    return np.concatenate([np.zeros((lmax + 1 - col.shape[0], col.shape[1])), col])


def _worst(x, ms, spin, lmax):
    """Largest |native - JAX| over each column, relative to the column's largest value; a
    column that is zero in JAX must be zero natively."""
    table = _native_table(x, ms, spin, lmax)
    assert np.all(np.isfinite(table))
    worst = 0.0
    for i, m in enumerate(ms):
        ref = _jax_column(x, m, spin, lmax)
        assert not np.any(table[i, : max(m, abs(spin))]), (m, "nonzero below lmin")
        scale = np.max(np.abs(ref))
        if scale == 0.0:
            assert not np.any(table[i]), (m, "nonzero where JAX is zero")
            continue
        worst = max(worst, float(np.max(np.abs(table[i] - ref)) / scale))
    return worst


@pytest.mark.parametrize("spin", [-3, -2, -1, 0, 1, 2, 3])
def test_lambda_matches_jax_to_lmax_1000(spin):
    ms = [0, 1, 2, 3, 17, 250, 999, 1000]
    assert _worst(np.cos(THETA), ms, spin, 1000) <= LAMBDA_TOL


@pytest.mark.parametrize("spin", [0, 2, -2, 3])
def test_lambda_matches_jax_at_lmax_4000(spin):
    ms = [0, 100, 2000, 3999, 4000]
    theta = np.array([0.05, 0.4, 1.1, 1.5707963267948966, 2.3, np.pi - 0.05])
    assert _worst(np.cos(theta), ms, spin, 4000) <= LAMBDA_TOL


@pytest.mark.parametrize("spin", [-2, 0, 2])
def test_lambda_at_the_poles(spin):
    """Exact poles: finite, and equal to the JAX values (zero except where the order
    survives at that pole)."""
    x = np.array([1.0, -1.0])
    ms = [0, 1, 2, 3, 50]
    assert _worst(x, ms, spin, 64) <= LAMBDA_TOL
    assert np.all(np.isfinite(_native_table(x, ms, spin, 64)))


@pytest.mark.parametrize("m", [0, 1, 2, 5, 10, 50, 100])
def test_lambda_spin0_vs_scipy(m):
    """The independent oracle of the recursion gate: ``Re Y_lm(theta, 0)`` from scipy, per l
    on the scale ``max(|Y|, 1)`` as in ``tests/test_recursion.py``, to l = 512."""
    lmax = 512
    theta = np.linspace(0.03, np.pi - 0.03, 23)
    lam = _native_table(np.cos(theta), [m], 0, lmax)[0]
    worst = 0.0
    for ell in range(m, lmax + 1):
        ref = np.real(sph_harm_y(ell, m, theta, 0.0))
        worst = max(worst, float(np.max(np.abs(lam[ell] - ref)) / max(np.max(np.abs(ref)), 1.0)))
    assert worst <= LAMBDA_TOL


def test_lambda_toward_the_poles_vs_mpmath():
    """Worst error against 50-digit values per colatitude and l range: native <= 2x JAX."""
    from pathlib import Path

    ref = np.load(Path(__file__).parent / "data" / "lambda_mpmath.npz")
    x, lg, lmax = ref["x"], ref["l_grid"], int(ref["lmax"])
    ms = [int(m) for m in ref["ms"]]
    cuts = (1000, 2000, 4000)
    worst = np.zeros((2, x.size, len(cuts)))  # (native / JAX, theta, l range)
    for i, s in enumerate(int(v) for v in ref["spins"]):
        table = _native_table(x, ms, s, lmax)[:, lg, :]  # (m, l, theta)
        for j, m in enumerate(ms):
            jax_col = _jax_column(x, m, s, lmax)[lg]  # (l, theta)
            for k in range(x.size):
                scale = ref["colmax"][i, j, k]
                if scale < VISIBLE:
                    continue
                truth = ref["values"][i, j, k]
                for n, got in enumerate((table[j, :, k], jax_col[:, k])):
                    err = np.abs(got - truth) / scale
                    for c, cut in enumerate(cuts):
                        worst[n, k, c] = max(worst[n, k, c], float(err[lg <= cut].max()))
    assert np.all(np.isfinite(worst)) and np.all(worst[1] > 0.0)
    ratio = worst[0] / worst[1]
    assert np.all(ratio <= WORST_RATIO), (np.arccos(x), ratio)


def test_lambda_rejects_bad_arguments():
    from jht import _native_legendre

    with pytest.raises(ValueError):
        _native_legendre.lambda_table(np.zeros(3), [0], 4, 8)
    with pytest.raises(Exception):
        _native_legendre.lambda_table(np.zeros(3), [9], 0, 8)  # m > lmax: the kernel refuses
    with pytest.raises(ValueError, match="lmax must be >= .spin."):
        _native_legendre.lambda_table(np.zeros(3), [0], 2, 1)  # the first row is l = |spin|


# --------------------------------------------------------------------------- #
# The half-grid contraction (synthesis / adjoint kernels) and the transforms built on it.
#
# CONTRACT_TOL = 1e-12 of the largest output against the JAX contraction, on the grids the
# transforms use (HEALPix north half with the equator, Clenshaw-Curtis north half); ADJ_TOL =
# 1e-14 for the transpose identity on the scale sum |f| |v| of its rounding. A batch is one
# kernel call; one map may run the fused path and a batch the buffered one (legendre.cc), which
# agree to FUSED_TOL (below), so batch and loop agree to that; repeated calls agree bitwise
# (each order m is one task).
# --------------------------------------------------------------------------- #
import contextlib  # noqa: E402
import warnings  # noqa: E402

import jax.numpy as jnp  # noqa: E402

import jht  # noqa: E402
from jht import offgrid  # noqa: E402
from jht._recursion import build_recursion_plan  # noqa: E402
from jht.healpix import RingInfo, alm_size  # noqa: E402

CONTRACT_TOL = 1e-12
ADJ_TOL = 1e-14


@contextlib.contextmanager
def backend(name):
    old = jht.get_backend()
    jht.set_backend(name)
    try:
        yield
    finally:
        jht.set_backend(old)


def _rel(a, b):
    return float(jnp.max(jnp.abs(jnp.asarray(a) - jnp.asarray(b))) / jnp.max(jnp.abs(jnp.asarray(b))))


def _half_grid(kind, lmax, spin):
    if kind == "healpix":
        nside = (lmax + 1) * 2 // 3  # lmax = 1.5 nside - 1
        return RingInfo(nside).z[: 2 * nside]
    p = offgrid._prepare(lmax, spin, 1e-10)
    return p.x_cc[: p.t_half]


GEOMETRIES = [("healpix", 11, 0), ("healpix", 23, 0), ("healpix", 47, 2), ("healpix", 23, 2),
              ("cc", 12, 0), ("cc", 23, 1), ("cc", 30, 2), ("cc", 31, 3)]


def _random(rng, *shape):
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def _contract_args(kind, lmax, spin, seed=0):
    from jht import _native_legendre as NL

    x = _half_grid(kind, lmax, spin)
    rng = np.random.default_rng(seed)
    M, T = lmax + 1, x.shape[0]
    plans = (build_recursion_plan(x, spin, lmax), build_recursion_plan(x, -spin, lmax))
    if spin == 0:
        def synth(c, native):
            return NL.synth_eo(plans[0], jnp.asarray(x), c[0], native=native)

        def adj(V, native):
            return (NL.adjoint_eo(plans[0], jnp.asarray(x), *V, native=native),)

        return synth, adj, [_random(rng, M, M)], [_random(rng, M, T) for _ in range(2)]

    def synth(c, native):
        return NL.synth_ns(*plans, jnp.asarray(x), *c, native=native)

    def adj(V, native):
        return NL.adjoint_ns(*plans, jnp.asarray(x), *V, native=native)

    return synth, adj, [_random(rng, M, M) for _ in range(2)], [_random(rng, M, T) for _ in range(4)]


@pytest.mark.parametrize("kind,lmax,spin", GEOMETRIES)
def test_contraction_matches_jax(kind, lmax, spin):
    synth, adj, c, V = _contract_args(kind, lmax, spin)
    for got, want in zip(synth(c, True), synth(c, False)):
        assert _rel(got, want) <= CONTRACT_TOL
    for got, want in zip(adj(V, True), adj(V, False)):
        assert _rel(got, want) <= CONTRACT_TOL


@pytest.mark.parametrize("kind,lmax,spin", GEOMETRIES)
def test_contraction_transpose_identity(kind, lmax, spin):
    synth, adj, c, V = _contract_args(kind, lmax, spin, seed=1)
    F, G = synth(c, True), adj(V, True)
    lhs = sum(jnp.sum(f * v) for f, v in zip(F, V))
    rhs = sum(jnp.sum(ci * g) for ci, g in zip(c, G))
    scale = sum(jnp.sum(jnp.abs(f) * jnp.abs(v)) for f, v in zip(F, V))
    assert float(jnp.abs(lhs - rhs) / scale) <= ADJ_TOL


@pytest.mark.parametrize("spin", [0, 2])
def test_contraction_batch_and_repeat(spin):
    from jht import _native_legendre as NL

    lmax, x = 23, _half_grid("healpix", 23, spin)
    kw = dict(spin=spin, lmax=lmax, x=NL._Colat(x))
    rng = np.random.default_rng(2)
    nch, M, T = (1 if spin == 0 else 2), lmax + 1, x.shape[0]
    c = _random(rng, 3, nch, M, M)
    V = _random(rng, 3, nch, 2, M, T)
    synth = jax.vmap(lambda ci: NL.synth_p.bind(ci, **kw))
    adj = jax.vmap(lambda Vi: NL.adj_p.bind(Vi, **kw))
    Fb, Gb = synth(c), adj(V)
    for b in range(3):
        assert _rel(Fb[b], NL.synth_p.bind(c[b], **kw)) <= FUSED_TOL
        assert _rel(Gb[b], NL.adj_p.bind(V[b], **kw)) <= FUSED_TOL
    assert bool(jnp.all(synth(c) == Fb)) and bool(jnp.all(adj(V) == Gb))


def test_contraction_lmax_below_spin_is_zero():
    synth, adj, c, V = _contract_args("healpix", 1, 2)  # no order is active: lmin = 2 > lmax
    assert all(not bool(jnp.any(f)) for f in synth(c, True))
    assert all(not bool(jnp.any(g)) for g in adj(V, True))


def test_fallback_lowering_matches_native():
    """The JAX contraction the primitives lower to off CPU, checked on CPU."""
    from jht import _native_legendre as NL

    for spin in (0, 2):
        lmax, x = 23, _half_grid("healpix", 23, spin)
        kw = dict(spin=spin, lmax=lmax, x=NL._Colat(x))
        rng = np.random.default_rng(3)
        nch, M, T = (1 if spin == 0 else 2), lmax + 1, x.shape[0]
        c, V = _random(rng, 2, nch, M, M), _random(rng, 2, nch, 2, M, T)
        assert _rel(NL._synth_jax(c, **kw), NL.synth_p.bind(c, **kw)) <= CONTRACT_TOL
        assert _rel(NL._adj_jax(V, **kw), NL.adj_p.bind(V, **kw)) <= CONTRACT_TOL


def _alm(rng, lmax, spin):
    shape = (alm_size(lmax),) if spin == 0 else (2, alm_size(lmax))
    return _random(rng, *shape)


def _maps(rng, nside, spin):
    shape = (12 * nside**2,) if spin == 0 else (2, 12 * nside**2)
    return jnp.asarray(rng.standard_normal(shape))


@pytest.mark.parametrize("nside,lmax", [(16, 23), (32, 47)])
@pytest.mark.parametrize("spin", [0, 2])
def test_transforms_native_vs_jax(nside, lmax, spin):
    rng = np.random.default_rng(4)
    a, m = _alm(rng, lmax, spin), _maps(rng, nside, spin)
    out = {}
    for name in ("native", "jax"):
        with backend(name):
            out[name] = (jht.synthesis(a, nside, lmax, spin),
                         jht.adjoint_synthesis(m, nside, lmax, spin),
                         jht.analysis(m, nside, lmax, spin))
    for got, want in zip(out["native"], out["jax"]):
        assert _rel(got, want) <= CONTRACT_TOL


@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_offgrid_harmonic_stage_native_vs_jax(spin):
    lmax = 30
    rng = np.random.default_rng(5)
    p = offgrid._prepare(lmax, spin, 1e-10)
    a = _alm(rng, lmax, spin)
    out = {}
    for name in ("native", "jax"):
        with backend(name):
            legs = offgrid._alm_to_legs(p, a)
            out[name] = (legs, offgrid._legs_to_alm(p, legs))
    for got, want in zip(out["native"], out["jax"]):
        assert _rel(got, want) <= CONTRACT_TOL


@pytest.mark.parametrize("spin", [0, 2])
def test_derivatives_native_vs_jax(spin):
    """grad (reverse), jvp (forward) and a scanned reverse pass through the native kernels."""
    nside, lmax = 16, 23
    rng = np.random.default_rng(6)
    a, da, m = _alm(rng, lmax, spin), _alm(rng, lmax, spin), _maps(rng, nside, spin)
    w = jnp.asarray(rng.standard_normal(m.shape))

    def loss(a):
        return jnp.sum(w * jht.synthesis(a, nside, lmax, spin)) + jnp.sum(
            jnp.abs(jht.synthesis(a, nside, lmax, spin)) ** 2)

    def scanned(a):  # reverse mode through a scan of transforms (the lax.map pattern)
        return jnp.sum(jax.lax.map(lambda s: jnp.sum(jht.synthesis(s * a, nside, lmax, spin) ** 2),
                                   jnp.arange(1.0, 3.0)))

    out = {}
    for name in ("native", "jax"):
        with backend(name):
            out[name] = (jax.grad(loss)(a),
                         jax.jvp(lambda v: jht.adjoint_synthesis(v, nside, lmax, spin), (m,), (m,))[1],
                         jax.jvp(lambda b: jht.synthesis(b, nside, lmax, spin), (a,), (da,))[1],
                         jax.grad(scanned)(a))
    for got, want in zip(out["native"], out["jax"]):
        assert _rel(got, want) <= CONTRACT_TOL


def test_backend_switch_takes_effect_after_compiling():
    a = jnp.zeros(alm_size(23), jnp.complex128)

    def jaxpr():
        return str(jax.make_jaxpr(lambda a: jht.synthesis(a, 16, 23, 0))(a))

    with backend("jax"):
        assert "jht_native_legendre_synth" not in jaxpr()
    with backend("native"):
        assert "jht_native_legendre_synth" in jaxpr()
    with backend("jax"):
        assert "jht_native_legendre_synth" not in jaxpr()


def test_stored_tables_unused_natively_warn_once():
    from jht import healpix

    rng = np.random.default_rng(7)
    a = _alm(rng, 23, 0)
    tables = jht.legendre_tables(16, 23, 0)
    healpix._warned_tables_unused.clear()
    with backend("native"):
        with pytest.warns(UserWarning, match="does not read stored tables"):
            got = jht.synthesis(a, 16, 23, 0, tables=tables)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            jht.synthesis(a, 16, 23, 0, tables=tables)  # once per process
        assert _rel(got, jht.synthesis(a, 16, 23, 0)) == 0.0


def test_lowering_for_other_platforms():
    a = jnp.zeros((2, alm_size(23)), jnp.complex128)
    f = jax.jit(lambda a: jht.synthesis(a, 16, 23, 2))
    with backend("native"):
        traced = f.trace(a)
        assert "jht_legendre_synth" in traced.lower(lowering_platforms=("cpu",)).as_text()
        cuda = traced.lower(lowering_platforms=("cuda",)).as_text()
        from jht import _native_cuda  # the CUDA kernels take the call where they are loaded

        assert ("jht_legendre_synth" in cuda) == _native_cuda.covers("legendre_synth", 2)
        traced.lower(lowering_platforms=("cpu", "cuda"))  # every branch lowers everywhere


# --------------------------------------------------------------------------- #
# The fused and the buffered path of the contraction kernels (legendre_kernels.inc), forced by
# $JHT_NATIVE_LEGENDRE_KERNEL, against each other and against JAX.
#
# Both paths evaluate the same recursion values (same arithmetic) and differ at most in the
# order of the contraction sums: FUSED_TOL = 1e-13 of the largest output. Against JAX,
# CONTRACT_TOL with colatitudes theta >= 0.03 (nearer the poles both recursions drift as ~l^3;
# the 50-digit gate above covers that range). The geometries cover many ring blocks; a
# polar-first grid whose 128 rings in theta 0.03 .. 0.05 are silent for m >~ 70 (the early
# exit); the same toward the south pole, where the +s recursion of a pair comes into range
# before the -s one (the reverse of the north); an unsorted grid; ring counts that are not a
# multiple of the vector width or block; small lmax (below one two-l step, lmax = spin).
# --------------------------------------------------------------------------- #
FUSED_TOL = 1e-13


def _polar_grid(T, theta_min=0.03):
    return np.cos(np.linspace(theta_min, np.pi / 2, T))  # |x| non-increasing: polar first


def _clustered_grid():
    """Polar first; the 128 rings in theta 0.03 .. 0.05 silent at high m."""
    return np.cos(np.concatenate([np.linspace(0.03, 0.05, 128), np.linspace(0.06, np.pi / 2, 172)]))


FUSED_GEOMETRIES = [
    ("healpix383", lambda: _half_grid("healpix", 383, 0), 383, (0, 2)),
    ("cc255", lambda: _half_grid("cc", 255, 1), 255, (1, 3)),
    ("polar300", lambda: _polar_grid(300), 300, (0, 2)),
    ("clustered300", _clustered_grid, 300, (0, 3)),
    ("south300", lambda: -_clustered_grid(), 300, (1, 2)),  # x < 0: -s ready before +s
    ("unsorted300", lambda: np.random.default_rng(8).permutation(_polar_grid(300)), 300, (0, 2)),
    ("rings1", lambda: _polar_grid(1, 0.7), 40, (0, 2)),
    ("rings3", lambda: _polar_grid(3), 40, (0, 1)),
    ("rings129", lambda: _polar_grid(129, 0.2), 40, (0, 3)),
    ("lmax0", lambda: _polar_grid(5), 0, (0,)),
    ("lmax1", lambda: _polar_grid(5), 1, (0,)),
    ("lmax2", lambda: _polar_grid(5), 2, (0, 2)),
    ("lmax3", lambda: _polar_grid(5), 3, (1, 3)),
]
FUSED_CASES = [(g[0], g[1], g[2], s) for g in FUSED_GEOMETRIES for s in g[3]]


def _kernel_out(monkeypatch, kernel, fn, *args):
    monkeypatch.setenv("JHT_NATIVE_LEGENDRE_KERNEL", kernel)
    try:
        return np.asarray(fn(*args))
    finally:
        monkeypatch.delenv("JHT_NATIVE_LEGENDRE_KERNEL")


def _fused_args(make_x, lmax, spin, B=1, seed=9):
    from jht import _native_legendre as NL

    x = np.asarray(make_x(), dtype=np.float64)
    kw = dict(spin=spin, lmax=lmax, x=NL._Colat(x))
    rng = np.random.default_rng(seed)
    nch, M, T = (1 if spin == 0 else 2), lmax + 1, x.shape[0]
    return kw, _random(rng, B, nch, M, M), _random(rng, B, nch, 2, M, T)


@pytest.mark.parametrize("name,make_x,lmax,spin", FUSED_CASES, ids=[f"{c[0]}-s{c[3]}" for c in FUSED_CASES])
def test_fused_synthesis_matches_buffered_and_jax(monkeypatch, name, make_x, lmax, spin):
    from jht import _native_legendre as NL

    kw, c, _ = _fused_args(make_x, lmax, spin)
    fused = _kernel_out(monkeypatch, "fused", lambda: NL.synth_p.bind(c, **kw))
    buffered = _kernel_out(monkeypatch, "buffered", lambda: NL.synth_p.bind(c, **kw))
    want = np.asarray(NL._synth_jax(c, **kw))
    if not np.any(want):  # no order active (lmax < spin)
        assert not np.any(fused)
        return
    assert np.all(np.isfinite(fused))
    # bitwise: each ring's sums take the same steps in the same order in both forms (with
    # AVX-512 also across vector widths: the fused spin-0 synthesis runs at 8 doubles)
    np.testing.assert_array_equal(fused, buffered)
    assert _rel(fused, want) <= CONTRACT_TOL


@pytest.mark.parametrize("name,make_x,lmax,spin", FUSED_CASES, ids=[f"{c[0]}-s{c[3]}" for c in FUSED_CASES])
def test_fused_adjoint_matches_buffered_and_jax(monkeypatch, name, make_x, lmax, spin):
    from jht import _native_legendre as NL

    kw, _, V = _fused_args(make_x, lmax, spin)
    fused = _kernel_out(monkeypatch, "fused", lambda: NL.adj_p.bind(V, **kw))
    buffered = _kernel_out(monkeypatch, "buffered", lambda: NL.adj_p.bind(V, **kw))
    want = np.asarray(NL._adj_jax(V, **kw))
    if not np.any(want):  # no order active (lmax < spin)
        assert not np.any(fused)
        return
    assert np.all(np.isfinite(fused))
    assert _rel(fused, buffered) <= FUSED_TOL
    assert _rel(fused, want) <= CONTRACT_TOL


@pytest.mark.parametrize("name,make_x,lmax,spin", FUSED_CASES, ids=[f"{c[0]}-s{c[3]}" for c in FUSED_CASES])
def test_fused_transpose_identity(monkeypatch, name, make_x, lmax, spin):
    from jht import _native_legendre as NL

    kw, c, V = _fused_args(make_x, lmax, spin, seed=10)
    F = _kernel_out(monkeypatch, "fused", lambda: NL.synth_p.bind(c, **kw))
    G = _kernel_out(monkeypatch, "fused", lambda: NL.adj_p.bind(V, **kw))
    scale = np.sum(np.abs(F) * np.abs(np.asarray(V)))
    if scale == 0.0:
        return
    assert abs(np.sum(F * np.asarray(V)) - np.sum(np.asarray(c) * G)) / scale <= ADJ_TOL


@pytest.mark.parametrize("spin", [0, 2])
def test_fused_batch_bitwise(monkeypatch, spin):
    """A batch of 1, 2, 3 or 5 maps gives each member the bits of the member alone."""
    from jht import _native_legendre as NL

    kw, c, V = _fused_args(lambda: _polar_grid(150), 60, spin, B=5)
    for prim, arg in ((NL.synth_p, c), (NL.adj_p, V)):
        single = [_kernel_out(monkeypatch, "fused", lambda b=b: prim.bind(arg[b : b + 1], **kw))
                  for b in range(5)]
        for B in (1, 2, 3, 5):
            got = _kernel_out(monkeypatch, "fused", lambda B=B: prim.bind(arg[:B], **kw))
            for b in range(B):
                np.testing.assert_array_equal(got[b], single[b][0])
