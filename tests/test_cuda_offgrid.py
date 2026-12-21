"""Native CUDA off-grid stencil (``native/cuda/offgrid.cu``) against the JAX implementation on
the same GPU and against the CPU kernels.

The cases and tolerances of ``tests/test_native.py`` (imported from there), with the CUDA
kernels in place of the CPU ones:

* ``VALUE_TOL`` for values (read and spread) against the JAX stencil and the CPU kernels, every
  stencil width, real and complex, periodic and windowed grids, grid nodes, points beyond the
  period, dense clumps (many points per sort tile: several spread blocks per tile), sparse and
  dense tiles in one call (the direct and shared-memory paths of the read and the spread), a
  grid narrower than the shared patch; ``ADJ_TOL`` for the transpose identity;
* ``POINT_DERIV_TOL`` for derivative weights (orders 1, 2), gradients in the points through
  the read and the spread, and, near the support edge, against the exact derivative;
* unusable points: NaN from the read and nothing from the spread, the other points as without
  them;
* each read output is one thread's sum in a fixed order, so repeated calls, eager against
  compiled calls and a ``vmap`` batch against its members agree bitwise; the spread adds with
  atomics in a varying order, so those agree to ``VALUE_TOL``;
* a prepared tile order (``prepare_points``): the read bitwise equal to the sorting call's, the
  spread to ``VALUE_TOL``, also for a wrong order; the two-stage transforms use it;
* the public transforms (spin 0 .. 3) under ``"native"`` against ``set_backend("jax")``.

Skipped unless JAX has a CUDA device and the library is built (``pixi run -e gpu
build-native-cuda``).
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
import test_native as TN  # noqa: E402
from _es_reference import near_edge_points, read_dx  # noqa: E402

import jht  # noqa: E402
from jht import _native, _native_cuda, _nufft, offgrid  # noqa: E402

pytestmark = pytest.mark.skipif(not _native.cuda_stencil("stencil_spread"),
                                reason=f"native CUDA kernels unavailable "
                                       f"({_native_cuda.why_unavailable})")

VALUE_TOL, POINT_DERIV_TOL, ADJ_TOL, TWO_PI = (TN.VALUE_TOL, TN.POINT_DERIV_TOL, TN.ADJ_TOL,
                                               TN.TWO_PI)
_rel, _data, backend = TN._rel, TN._data, TN.backend


@pytest.fixture(autouse=True)
def gpu_device():
    with jax.default_device(jax.devices("cuda")[0]):
        yield


def _gpu(a):
    return jax.device_put(a, jax.devices("cuda")[0])


def _cpu(a):
    return jax.device_put(a, jax.devices("cpu")[0])


def _plan_points(eps, window, n, seed, lmax=24):
    """A periodic or windowed plan and points for it (``test_native``'s point sets)."""
    if window:
        plan = offgrid._prepare(lmax, 0, eps).nplan
        return plan, TN._window_points(plan, n, seed)
    plan = TN._plan(eps, lmax)
    return plan, TN._points(plan, n, seed)


def _against_cpu(fn, *args):
    """``fn`` run on the CPU kernels (None when they are not loaded)."""
    if not _native.available():
        return None
    with jax.default_device(jax.devices("cpu")[0]):
        return fn(*(_cpu(a) for a in args))


def test_degrees_match_the_cpu_library():
    for W in range(4, 20):
        got = _native_cuda.kernel_degrees(W)
        assert (got is None) == (W not in (6, 8, 10, 12, 14, 16))
        if _native.available():
            assert got == _native._cpu_degrees(W)


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("eps", TN.EPSILONS)
def test_read_matches_jax_and_cpu(eps, complex_, window):
    plan, (x, y) = _plan_points(eps, window, 3000, 1)
    rng = np.random.default_rng(2)
    g = _gpu(_data(rng, (plan.nr, plan.nm), complex_))
    x, y = _gpu(x), _gpu(y)
    read = jax.jit(lambda g, x, y: _native.read(plan, g, x, y))
    got = read(g, x, y)
    assert got.dtype == g.dtype and next(iter(got.devices())).platform == "gpu"
    assert "jht_cuda_read" in read.lower(g, x, y).as_text()
    assert _rel(got, _nufft._interp_points_jax(plan, g, x, y)) <= VALUE_TOL
    cpu = _against_cpu(lambda g, x, y: _native.read(plan, g, x, y), g, x, y)
    if cpu is not None:
        assert _rel(_cpu(got), cpu) <= VALUE_TOL


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("eps", [1e-4, 1e-10])
def test_read_derivative_weights(eps, complex_, window):
    plan, (x, y) = _plan_points(eps, window, 500, 3)
    g = _gpu(_data(np.random.default_rng(4), (2, plan.nr, plan.nm), complex_))
    x, y = _gpu(x), _gpu(y)
    p = _native._params(plan)
    for order in (1, 2):
        got = _native.read(plan, g, x, y, order=order)
        assert _rel(got, _native._read_jax(g, x, y, **p, order=order)) <= POINT_DERIV_TOL


@pytest.mark.parametrize("eps", [1e-4, 1e-10])
def test_point_derivative_near_support_edge(eps):
    plan = TN._plan(eps)
    rng = np.random.default_rng(27)
    x, y = near_edge_points(plan, 40, rng)
    g = _data(rng, (plan.nk, plan.nm), False)
    got = _native.read(plan, _gpu(g), _gpu(jnp.asarray(x)), _gpu(jnp.asarray(y)), order=1)
    assert _rel(_cpu(got), jnp.asarray(read_dx(plan, np.asarray(g), x, y))) <= POINT_DERIV_TOL


def test_points_outside_the_window_read_nan():
    plan = offgrid._prepare(24, 0, 1e-10).nplan
    x, y = TN._window_points(plan, 3000, 33)
    d = TWO_PI / plan.nk
    xb = jnp.concatenate([x, jnp.asarray([-2.0 * d - 1e-9, np.pi + d + 1e-9, 4.0, -3.0])])
    yb = jnp.concatenate([y, jnp.asarray([1.0, 2.0, 3.0, 4.0])])
    g = _gpu(_data(np.random.default_rng(34), (plan.nr, plan.nm), True))
    f = np.asarray(_native.read(plan, g, _gpu(xb), _gpu(yb)))
    assert np.all(np.isnan(f[-4:])) and np.all(np.isfinite(f[:-4]))
    np.testing.assert_array_equal(f[:-4], np.asarray(_native.read(plan, g, _gpu(x), _gpu(y))))


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
def test_unusable_coordinates_read_nan(complex_, window):
    plan = offgrid._prepare(24, 0, 1e-10).nplan if window else TN._plan(1e-10)
    rng = np.random.default_rng(21)
    n = 12
    x = np.asarray(rng.uniform(0.4, 2.7, n))
    y = np.asarray(rng.uniform(0.0, TWO_PI, n))
    bad = np.array([1, 3, 4, 6, 9, 10])
    y[bad[:5]] = [np.nan, np.inf, -np.inf, 1e30, -1e300]
    x[bad[5]] = np.nan
    good = np.setdiff1d(np.arange(n), bad)
    g = _gpu(_data(rng, (plan.nr, plan.nm), complex_))
    out = np.asarray(_native.read(plan, g, _gpu(x), _gpu(y)))
    assert np.all(np.isnan(out[bad]))
    np.testing.assert_array_equal(
        out[good], np.asarray(_native.read(plan, g, _gpu(x[good]), _gpu(y[good]))))


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
def test_dense_clumps(window, complex_):
    """Uniform points and two dense clumps (thousands of points in one sort tile), one across
    the phi wrap."""
    plan = offgrid._prepare(24, 0, 1e-10).nplan if window else TN._plan(1e-10)
    x, y = TN._clumped_points(plan, 20000, 35, window)
    g = _gpu(_data(np.random.default_rng(37), (plan.nr, plan.nm), complex_))
    x, y = _gpu(x), _gpu(y)
    assert _rel(_native.read(plan, g, x, y), _nufft._interp_points_jax(plan, g, x, y)) <= VALUE_TOL


def test_many_tiles():
    """A larger grid (many sort tiles) and 2e5 points, against the JAX stencil."""
    plan, (x, y) = _plan_points(1e-10, True, 100000, 41, lmax=300)
    g = _gpu(_data(np.random.default_rng(42), (plan.nr, plan.nm), True))
    x, y = _gpu(x), _gpu(y)
    assert _rel(_native.read(plan, g, x, y), _nufft._interp_points_jax(plan, g, x, y)) <= VALUE_TOL


def test_read_is_bitwise_repeatable_eager_and_compiled():
    plan, (x, y) = _plan_points(1e-10, True, 20000, 5)
    g = _gpu(_data(np.random.default_rng(6), (plan.nr, plan.nm), True))
    x, y = _gpu(x), _gpu(y)
    read = jax.jit(lambda g, x, y: _native.read(plan, g, x, y))
    a = np.asarray(read(g, x, y))
    np.testing.assert_array_equal(a, np.asarray(read(g, x, y)))
    np.testing.assert_array_equal(a, np.asarray(_native.read(plan, g, x, y)))


@pytest.mark.parametrize("complex_", [False, True])
def test_vmap_matches_loop(complex_):
    plan = TN._plan(1e-10)
    x, y = TN._points(plan, 5000, 13)
    rng = np.random.default_rng(14)
    G = _gpu(_data(rng, (3, plan.nk, plan.nm), complex_))
    X, Y = _gpu(jnp.stack([x, y, x])), _gpu(jnp.stack([y, x, x]))
    x, y = _gpu(x), _gpu(y)
    read = lambda g, x, y: _native.read(plan, g, x, y)  # noqa: E731

    def same(batched, looped):
        np.testing.assert_array_equal(np.asarray(batched), np.asarray(jnp.stack(looped)))

    same(jax.jit(jax.vmap(read, (0, None, None)))(G, x, y), [read(g, x, y) for g in G])
    same(jax.jit(jax.vmap(read, (None, 0, 0)))(G[0], X, Y),
         [read(G[0], a, b) for a, b in zip(X, Y, strict=True)])
    same(jax.jit(jax.vmap(read))(G, X, Y), [read(*a) for a in zip(G, X, Y, strict=True)])


@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_public_transforms_match_jax_backend(spin):
    """The off-grid transforms, two-stage and one-call, values and pointing gradient, under
    ``"native"`` (CUDA stencil, CUDA Legendre) against ``"jax"`` on the same GPU."""
    lmax = 24
    rng = np.random.default_rng(15 + spin)
    n = jht.alm_size(lmax)
    alm = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    alm = alm if spin == 0 else np.stack([alm, rng.standard_normal(n) + 1j * rng.standard_normal(n)])
    alm = _gpu(jnp.asarray(alm))
    loc_np = np.stack([rng.uniform(0, np.pi, 3000), rng.uniform(0, TWO_PI, 3000)], 1)
    loc = _gpu(jnp.asarray(loc_np))
    points = jht.prepare_points(loc_np, lmax=lmax)
    field = _gpu(jnp.asarray(rng.standard_normal((3000,) if spin == 0 else (2, 3000))))

    def run():
        grid = jht.sky_to_grid(alm, spin=spin, lmax=lmax)
        return (
            jax.jit(lambda a, pts: jht.synthesis_general(a, pts, spin=spin, lmax=lmax))(alm, loc),
            jax.jit(lambda f, pts: jht.adjoint_synthesis_general(f, pts, spin=spin, lmax=lmax))(
                field, loc),
            jax.jit(lambda g, p, pts: jht.grid_to_points(g, p, pts, spin=spin))(grid, points, loc),
            jax.jit(lambda f, p, pts: jht.points_to_grid(f, p, pts, spin=spin))(field, points, loc),
            jax.grad(lambda pts: jnp.sum(jht.synthesis_general(alm, pts, spin=spin, lmax=lmax) ** 2))(
                loc),
            jht.synthesis_general(alm, loc, spin=spin, lmax=lmax),  # eager
        )

    with backend("native"):
        got = run()
    with backend("jax"):
        want = run()
    for i in (0, 1, 2, 3, 5):
        assert _rel(got[i], want[i]) <= VALUE_TOL
    assert _rel(got[4], want[4]) <= POINT_DERIV_TOL


def test_lowering_per_platform():
    lmax = 16
    rng = np.random.default_rng(24)
    alm = jnp.asarray(rng.standard_normal(jht.alm_size(lmax)) + 0j)
    loc = jnp.asarray(np.stack([rng.uniform(0, np.pi, 50), rng.uniform(0, TWO_PI, 50)], 1))
    f = jax.jit(lambda a, pts: jht.synthesis_general(a, pts, lmax=lmax))
    with backend("native"):
        traced = f.trace(alm, loc)
        assert "jht_cuda_read" in traced.lower(lowering_platforms=("cuda",)).as_text()
        traced.lower(lowering_platforms=("cpu", "cuda"))  # every branch lowers everywhere


def _adjoint_gap(v, f, spread, g):
    """The transpose identity's relative gap: <v, read g> against <spread v, g>."""
    lhs, rhs = jnp.sum(v * f), jnp.sum(spread * g)
    return float(jnp.abs(lhs - rhs) / jnp.sum(jnp.abs(v) * jnp.abs(f)))


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("eps", TN.EPSILONS)
def test_spread_matches_jax_and_cpu(eps, complex_, window):
    plan, (x, y) = _plan_points(eps, window, 3000, 51)
    rng = np.random.default_rng(52)
    v = _gpu(_data(rng, x.shape, complex_))
    g = _gpu(_data(rng, (plan.nr, plan.nm), complex_))
    x, y = _gpu(x), _gpu(y)
    spread = jax.jit(lambda v, x, y: _native.spread(plan, v, x, y))
    got = spread(v, x, y)
    assert got.dtype == v.dtype and got.shape == (plan.nr, plan.nm)
    assert "jht_cuda_spread" in spread.lower(v, x, y).as_text()
    assert _rel(got, _nufft._spread_points_jax(plan, v, x, y)) <= VALUE_TOL
    assert _adjoint_gap(v, _native.read(plan, g, x, y), got, g) <= ADJ_TOL
    cpu = _against_cpu(lambda v, x, y: _native.spread(plan, v, x, y), v, x, y)
    if cpu is not None:
        assert _rel(_cpu(got), cpu) <= VALUE_TOL


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("eps", [1e-4, 1e-10])
def test_spread_derivative_weights(eps, complex_, window):
    plan, (x, y) = _plan_points(eps, window, 500, 53)
    v = _gpu(_data(np.random.default_rng(54), (2, x.shape[0]), complex_))
    x, y = _gpu(x), _gpu(y)
    p = _native._params(plan)
    for order in (1, 2):
        got = _native.spread(plan, v, x, y, order=order)
        assert _rel(got, _native._spread_jax(v, x, y, **p, order=order)) <= POINT_DERIV_TOL


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("eps", [1e-4, 1e-10])
def test_gradients_match_jax(eps, complex_):
    """Gradients in the data and the points through the read and the spread, and a JVP."""
    plan = TN._plan(eps)
    x, y = TN._points(plan, 300, 7)
    rng = np.random.default_rng(8)
    g, v = _gpu(_data(rng, (plan.nk, plan.nm), complex_)), _gpu(_data(rng, x.shape, complex_))
    x, y = _gpu(x), _gpu(y)

    def read_loss(read):
        return lambda g, x, y: jnp.sum(jnp.abs(read(plan, g, x, y)) ** 2 * jnp.cos(x))

    def spread_loss(spread):
        return lambda v, x, y: jnp.sum(jnp.abs(spread(plan, v, x, y)) ** 2)

    for loss, ref, args in (
        (read_loss(_native.read), read_loss(_nufft._interp_points_jax), (g, x, y)),
        (spread_loss(_native.spread), spread_loss(_nufft._spread_points_jax), (v, x, y)),
    ):
        got = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(*args)
        want = jax.grad(ref, argnums=(0, 1, 2))(*args)
        assert _rel(got[0], want[0]) <= VALUE_TOL
        assert _rel(got[1], want[1]) <= POINT_DERIV_TOL
        assert _rel(got[2], want[2]) <= POINT_DERIV_TOL
    tangents = (0.3 * g, _gpu(rng.standard_normal(x.shape)), _gpu(rng.standard_normal(x.shape)))
    got = jax.jvp(lambda *a: _native.read(plan, *a), (g, x, y), tangents)[1]
    want = jax.jvp(lambda *a: _nufft._interp_points_jax(plan, *a), (g, x, y), tangents)[1]
    assert _rel(got, want) <= POINT_DERIV_TOL


def test_forward_and_reverse_jacobians_agree():
    plan = TN._plan(1e-10)
    x, y = TN._points(plan, 6, 9)
    g = _gpu(_data(np.random.default_rng(10), (plan.nk, plan.nm), False))
    x, y = _gpu(x), _gpu(y)

    def f(x, y):
        return _native.spread(plan, _native.read(plan, g, x, y) ** 2, x, y)[:5, :5]

    fwd = jax.jacfwd(f, argnums=(0, 1))(x, y)
    rev = jax.jacrev(f, argnums=(0, 1))(x, y)
    for a, b in zip(fwd, rev, strict=True):
        assert _rel(a, b) <= VALUE_TOL


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
def test_unusable_points_spread_nothing(complex_, window):
    """Points with NaN, infinite or out-of-range coordinates, or (windowed) a stencil outside
    the window, add nothing: the grid is the spread of the other points."""
    plan = offgrid._prepare(24, 0, 1e-10).nplan if window else TN._plan(1e-10)
    rng = np.random.default_rng(55)
    n = 3000
    x = np.asarray(rng.uniform(0.4, 2.7, n))
    y = np.asarray(rng.uniform(0.0, TWO_PI, n))
    bad = np.arange(6) * 7 + 3
    y[bad[:5]] = [np.nan, np.inf, -np.inf, 1e30, -1e300]
    x[bad[5]] = np.nan
    if window:
        x[bad[0] + 1] = -3.0  # stencil outside the window
        bad = np.append(bad, bad[0] + 1)
    good = np.setdiff1d(np.arange(n), bad)
    v = _data(rng, (n,), complex_)
    got = np.asarray(_native.spread(plan, _gpu(v), _gpu(x), _gpu(y)))
    assert np.all(np.isfinite(got))
    want = _native.spread(plan, _gpu(v[good]), _gpu(x[good]), _gpu(y[good]))
    assert _rel(jnp.asarray(got), want) <= VALUE_TOL


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
def test_spread_dense_clumps(window, complex_):
    """Uniform points and two dense clumps (thousands of points in one tile: several spread
    blocks add into the same grid cells), one across the phi wrap; repeatable to rounding."""
    plan = offgrid._prepare(24, 0, 1e-10).nplan if window else TN._plan(1e-10)
    x, y = TN._clumped_points(plan, 20000, 35, window)
    v = _gpu(_data(np.random.default_rng(36), x.shape, complex_))
    g = _gpu(_data(np.random.default_rng(37), (plan.nr, plan.nm), complex_))
    x, y = _gpu(x), _gpu(y)
    spread = jax.jit(lambda v, x, y: _native.spread(plan, v, x, y))
    got = spread(v, x, y)
    assert _rel(got, _nufft._spread_points_jax(plan, v, x, y)) <= VALUE_TOL
    assert _rel(spread(v, x, y), got) <= VALUE_TOL
    assert _adjoint_gap(v, _native.read(plan, g, x, y), got, g) <= ADJ_TOL


def test_spread_many_tiles():
    plan, (x, y) = _plan_points(1e-10, True, 100000, 56, lmax=300)
    v = _gpu(_data(np.random.default_rng(57), x.shape, True))
    x, y = _gpu(x), _gpu(y)
    assert _rel(_native.spread(plan, v, x, y), _nufft._spread_points_jax(plan, v, x, y)) <= VALUE_TOL


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
def test_sparse_and_dense_tiles(window, complex_):
    """One call with tiles of a few points (read from and added onto the grid directly) and
    tiles of thousands (read and added through the shared-memory patch), on a grid of many
    tiles: the read and the spread."""
    plan = offgrid._prepare(300, 0, 1e-10).nplan if window else TN._plan(1e-10, lmax=300)
    n = 2000
    ntiles = -(-plan.nr // 32) * -(-plan.nm // 32)
    assert n / ntiles < 4
    x, y = TN._clumped_points(plan, n, 62, window)
    v = _gpu(_data(np.random.default_rng(63), x.shape, complex_))
    g = _gpu(_data(np.random.default_rng(64), (plan.nr, plan.nm), complex_))
    x, y = _gpu(x), _gpu(y)
    got = _native.spread(plan, v, x, y)
    assert _rel(got, _nufft._spread_points_jax(plan, v, x, y)) <= VALUE_TOL
    f = _native.read(plan, g, x, y)
    assert _rel(f, _nufft._interp_points_jax(plan, g, x, y)) <= VALUE_TOL
    assert _adjoint_gap(v, f, got, g) <= ADJ_TOL


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
def test_prepared_tile_order(window, complex_):
    """A prepared tile order (the kernels skip their sort): the read bitwise equal to the
    sorting call's, the spread to rounding; a wrong order (every point listed under tile 0)
    gives the same values; a tile table of the wrong length is refused."""
    lmax = 300
    plan = offgrid._prepare(lmax, 0, 1e-10).nplan if window else TN._plan(1e-10, lmax=lmax)
    x, y = TN._clumped_points(plan, 2000, 65, window)
    sk = (np.ceil(np.asarray(x) * (plan.nk / TWO_PI)).astype(np.int64) - plan.W // 2)
    sk = sk - plan.k0 if plan.window else sk % plan.nk
    sm = (np.ceil(np.asarray(y) * (plan.nm / TWO_PI)).astype(np.int64) - plan.W // 2) % plan.nm
    order, start = _nufft._tile_order(sk, sm, plan.nr, plan.nm)
    n = x.shape[0]
    wrong = (np.arange(n, dtype=np.int32), np.r_[0, np.full(start.size - 1, n)].astype(np.int32))
    rng = np.random.default_rng(66)
    g = _gpu(_data(rng, (plan.nr, plan.nm), complex_))
    v = _gpu(_data(rng, (n,), complex_))
    x, y = _gpu(x), _gpu(y)
    f0 = np.asarray(_native.read(plan, g, x, y))
    s0 = _native.spread(plan, v, x, y)
    for tiles in ((order, start), wrong):
        tiles = tuple(_gpu(jnp.asarray(t)) for t in tiles)
        read = jax.jit(lambda g, x, y, t: _native.read(plan, g, x, y, tiles=t))
        assert "jht_cuda_read_sorted" in read.lower(g, x, y, tiles).as_text()
        np.testing.assert_array_equal(np.asarray(read(g, x, y, tiles)), f0)
        assert _rel(_native.spread(plan, v, x, y, tiles=tiles), s0) <= VALUE_TOL
    with pytest.raises(Exception, match="tile order does not match"):
        jax.block_until_ready(_native.read(plan, g, x, y, tiles=(_gpu(jnp.asarray(order)),
                                                                 _gpu(jnp.asarray(start[:-1])))))


def test_two_stage_uses_the_prepared_order():
    """grid_to_points / points_to_grid on prepared points lower to the sorted kernels."""
    lmax = 24
    rng = np.random.default_rng(67)
    loc = np.stack([rng.uniform(0, np.pi, 500), rng.uniform(0, TWO_PI, 500)], 1)
    pts = jht.prepare_points(loc, lmax=lmax)
    grid = _gpu(jnp.asarray(rng.standard_normal(jht.offgrid_grid_shape(lmax))))
    field = _gpu(jnp.asarray(rng.standard_normal(500)))
    with backend("native"):
        read = jax.jit(lambda g, p, xy: jht.grid_to_points(g, p, xy))
        spread = jax.jit(lambda f, p, xy: jht.points_to_grid(f, p, xy))
        assert "jht_cuda_read_sorted" in read.lower(grid, pts, _gpu(jnp.asarray(loc))).as_text()
        assert "jht_cuda_spread_sorted" in spread.lower(field, pts, _gpu(jnp.asarray(loc))).as_text()


@pytest.mark.parametrize("complex_", [False, True])
def test_grid_narrower_than_the_patch(complex_):
    """A periodic grid of fewer columns and rows than the spread's shared patch (tile + W - 1):
    the patch wraps onto the same cells more than once."""
    plan = _nufft.nufft_plan(8, 5, 1e-4)
    assert _native.supports(plan) and plan.nm < 32 + plan.W - 1
    x, y = TN._points(plan, 2000, 58)
    rng = np.random.default_rng(59)
    v, g = _gpu(_data(rng, x.shape, complex_)), _gpu(_data(rng, (plan.nk, plan.nm), complex_))
    x, y = _gpu(x), _gpu(y)
    assert _rel(_native.spread(plan, v, x, y), _nufft._spread_points_jax(plan, v, x, y)) <= VALUE_TOL
    assert _rel(_native.read(plan, g, x, y), _nufft._interp_points_jax(plan, g, x, y)) <= VALUE_TOL


@pytest.mark.parametrize("complex_", [False, True])
def test_spread_vmap_matches_loop(complex_):
    plan = TN._plan(1e-10)
    x, y = TN._points(plan, 5000, 60)
    rng = np.random.default_rng(61)
    V = _gpu(_data(rng, (3, x.shape[0]), complex_))
    X, Y = _gpu(jnp.stack([x, y, x])), _gpu(jnp.stack([y, x, x]))
    x, y = _gpu(x), _gpu(y)
    spread = lambda v, x, y: _native.spread(plan, v, x, y)  # noqa: E731
    got = jax.jit(jax.vmap(spread, (0, None, None)))(V, x, y)
    assert _rel(got, jnp.stack([spread(v, x, y) for v in V])) <= VALUE_TOL
    got = jax.jit(jax.vmap(spread))(V, X, Y)
    assert _rel(got, jnp.stack([spread(*a) for a in zip(V, X, Y, strict=True)])) <= VALUE_TOL
