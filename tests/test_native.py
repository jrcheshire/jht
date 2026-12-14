"""Native CPU off-grid kernels (``jht._native``) against the JAX implementation.

Tolerances, fixed before the measurements:

* ``VALUE_TOL`` (relative to the largest value) -- the kernels sum in a different order
  and evaluate the ES kernel as fitted polynomials within ~2e-15 of it;
* ``POINT_DERIV_TOL`` -- derivatives in the points use fits of the kernel's derivative
  (~6e-15 of its scale) and its exact derivative at the edge taps, against a derivative
  whose scale is ~beta times the values';
* ``ADJ_TOL`` -- the transpose identity, on the scale sum |v| |f| of its rounding.

Near the kernel's support edge, where its derivative is singular, pointing derivatives
are also checked against the exact derivative (``tests/_es_reference.py``).

Batching (``vmap``) is checked bitwise against a loop: per grid, the batched kernel sums
in the same order. Skipped unless the library is built (``pixi run build-native``).
"""

import contextlib

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import jht  # noqa: E402
from _es_reference import near_edge_points, read_dx  # noqa: E402
from jht import _native, _nufft, offgrid  # noqa: E402

pytestmark = [pytest.mark.skipif(not _native.available(), reason="native kernels not built"),
              pytest.mark.usefixtures("cpu_device")]  # the kernels, also on a GPU host

VALUE_TOL = 1e-13
POINT_DERIV_TOL = 1e-12
ADJ_TOL = 1e-14
TWO_PI = 2.0 * np.pi
EPSILONS = (1e-4, 1e-6, 1e-8, 1e-10, 1e-12)  # stencil widths 6, 8, 10, 14, 16


@contextlib.contextmanager
def backend(name):
    old = jht.get_backend()
    jht.set_backend(name)
    try:
        yield
    finally:
        jht.set_backend(old)


def _plan(eps, lmax=24):
    """The periodic NUFFT plan of the off-grid modes at ``(lmax, eps)``."""
    return _nufft.nufft_plan(offgrid._prepare(lmax, 0, eps).ntheta_d, 2 * lmax + 1, eps)


def _points(plan, n, seed):
    """Random points, grid nodes, points near the periodic edges and outside [0, 2pi)."""
    rng = np.random.default_rng(seed)
    rand = rng.uniform(0.0, TWO_PI, (n, 2))
    nodes = np.stack([TWO_PI * rng.integers(0, plan.nk, n) / plan.nk,
                      TWO_PI * rng.integers(0, plan.nm, n) / plan.nm], 1)
    edge = np.array([[0.0, 0.0], [TWO_PI - 1e-15, TWO_PI - 1e-15], [1e-13, TWO_PI - 1e-13],
                     [-0.05, 0.03], [TWO_PI + 0.02, -0.4], [np.pi, 0.0], [-7.0, 13.0]])
    loc = np.concatenate([rand, nodes, edge])
    return jnp.asarray(loc[:, 0]), jnp.asarray(loc[:, 1])


def _data(rng, shape, complex_):
    a = rng.standard_normal(shape)
    return jnp.asarray(a + 1j * rng.standard_normal(shape) if complex_ else a)


def _rel(a, b):
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("eps", EPSILONS)
def test_read_and_spread_match_jax(eps, complex_):
    plan = _plan(eps)
    x, y = _points(plan, 400, 1)
    rng = np.random.default_rng(2)
    g, v = _data(rng, (plan.nk, plan.nm), complex_), _data(rng, x.shape, complex_)
    read = jax.jit(lambda g, x, y: _native.read(plan, g, x, y))(g, x, y)
    spread = jax.jit(lambda v, x, y: _native.spread(plan, v, x, y))(v, x, y)
    assert read.dtype == g.dtype and spread.dtype == v.dtype
    assert _rel(read, _nufft._interp_points_jax(plan, g, x, y)) <= VALUE_TOL
    assert _rel(spread, _nufft._spread_points_jax(plan, v, x, y)) <= VALUE_TOL


def _window_points(plan, n, seed):
    """Points whose k stencils lie in a windowed plan's rows: theta in [0, pi], the poles,
    the margins beyond them, grid nodes; phi anywhere (periodic)."""
    rng = np.random.default_rng(seed)
    d = TWO_PI / plan.nk
    x = np.concatenate([rng.uniform(0.0, np.pi, n), d * rng.integers(0, plan.nk // 2 + 1, n),
                        [0.0, np.pi, -1.9 * d, np.pi + 0.99 * d, -1e-15]])
    y = np.concatenate([rng.uniform(-1.0, TWO_PI + 1.0, 2 * n), [0.0, TWO_PI - 1e-15, 3.0, 7.0, -0.1]])
    return jnp.asarray(x), jnp.asarray(y)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("eps", [1e-4, 1e-10])
@pytest.mark.parametrize("npts", [300, 6000])  # unsorted and tile-sorted
def test_window_read_and_spread_match_jax(eps, complex_, npts):
    plan = offgrid._prepare(24, 0, eps).nplan
    assert plan.window
    x, y = _window_points(plan, npts, 31)
    assert bool(jnp.all(_nufft.in_window(plan, x)))
    rng = np.random.default_rng(32)
    g, v = _data(rng, (plan.nr, plan.nm), complex_), _data(rng, x.shape, complex_)
    read = jax.jit(lambda g, x, y: _native.read(plan, g, x, y))(g, x, y)
    spread = jax.jit(lambda v, x, y: _native.spread(plan, v, x, y))(v, x, y)
    assert spread.shape == (plan.nr, plan.nm)
    assert _rel(read, _nufft._interp_points_jax(plan, g, x, y)) <= VALUE_TOL
    assert _rel(spread, _nufft._spread_points_jax(plan, v, x, y)) <= VALUE_TOL
    lhs, rhs = jnp.sum(v * read), jnp.sum(spread * g)
    assert float(jnp.abs(lhs - rhs) / jnp.sum(jnp.abs(v) * jnp.abs(read))) <= ADJ_TOL
    for order in (1, 2):
        got = _native.read(plan, g, x, y, order=order)
        want = _native._read_jax(g, x, y, **_native._params(plan), order=order)
        assert _rel(got, want) <= POINT_DERIV_TOL


@pytest.mark.parametrize("npts", [300, 6000])
def test_window_points_outside_read_nan_and_spread_nothing(npts):
    plan = offgrid._prepare(24, 0, 1e-10).nplan
    x, y = _window_points(plan, npts, 33)
    d = TWO_PI / plan.nk
    bad = jnp.asarray([-2.0 * d - 1e-9, np.pi + d + 1e-9, 4.0, -3.0])
    xb = jnp.concatenate([x, bad])
    yb = jnp.concatenate([y, jnp.asarray([1.0, 2.0, 3.0, 4.0])])
    rng = np.random.default_rng(34)
    g = _data(rng, (plan.nr, plan.nm), True)
    v = _data(rng, xb.shape, True)
    f = _native.read(plan, g, xb, yb)
    assert bool(jnp.all(jnp.isnan(f[-4:]))) and bool(jnp.all(jnp.isfinite(f[:-4])))
    np.testing.assert_array_equal(np.asarray(f[:-4]), np.asarray(_native.read(plan, g, x, y)))
    assert _rel(_native.spread(plan, v, xb, yb), _native.spread(plan, v[:-4], x, y)) <= VALUE_TOL


def _clumped_points(plan, n, seed, window):
    """Uniform points and two dense clumps (many spread chunks in one tile row), one at
    phi ~ 0 (the periodic wrap); theta within the window on a windowed plan."""
    rng = np.random.default_rng(seed)
    top = np.pi if window else TWO_PI
    x = np.concatenate([rng.uniform(0.0, top, n), 1.0 + 1e-3 * rng.random(n),
                        top - 1e-4 * rng.random(n) if not window else np.pi - 1e-4 * rng.random(n)])
    y = np.concatenate([rng.uniform(0.0, TWO_PI, n), 2.0 + 1e-3 * rng.random(n),
                        TWO_PI - 1e-4 * rng.random(n)])
    return jnp.asarray(x), jnp.asarray(y)


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("window", [False, True])
def test_spread_chunks_dense_and_uniform(window, complex_):
    """Many spread chunks: uniform points and dense clumps (chunks sharing tile rows), at the
    periodic wraps / the window's poles: against the JAX spread; bitwise repeatable."""
    plan = offgrid._prepare(24, 0, 1e-10).nplan if window else _plan(1e-10)
    x, y = _clumped_points(plan, 20000, 35, window)
    v = _data(np.random.default_rng(36), x.shape, complex_)
    spread = jax.jit(lambda v, x, y: _native.spread(plan, v, x, y))
    got = spread(v, x, y)
    assert _rel(got, _nufft._spread_points_jax(plan, v, x, y)) <= VALUE_TOL
    np.testing.assert_array_equal(np.asarray(got), np.asarray(spread(v, x, y)))
    g = _data(np.random.default_rng(37), got.shape, complex_)
    f = _native.read(plan, g, x, y)
    lhs, rhs = jnp.sum(v * f), jnp.sum(got * g)
    assert float(jnp.abs(lhs - rhs) / jnp.sum(jnp.abs(v) * jnp.abs(f))) <= ADJ_TOL


@pytest.mark.parametrize("complex_", [False, True])
def test_spread_is_transpose_of_read(complex_):
    plan = _plan(1e-10)
    x, y = _points(plan, 20000, 3)  # above the size at which the kernels sort the points
    rng = np.random.default_rng(4)
    g, v = _data(rng, (plan.nk, plan.nm), complex_), _data(rng, x.shape, complex_)
    f = _native.read(plan, g, x, y)
    lhs, rhs = jnp.sum(v * f), jnp.sum(_native.spread(plan, v, x, y) * g)
    assert float(jnp.abs(lhs - rhs) / jnp.sum(jnp.abs(v) * jnp.abs(f))) <= ADJ_TOL


def test_spread_is_repeatable():
    plan = _plan(1e-10)
    x, y = _points(plan, 20000, 5)
    v = _data(np.random.default_rng(6), x.shape, True)
    spread = jax.jit(lambda v: _native.spread(plan, v, x, y))
    np.testing.assert_array_equal(np.asarray(spread(v)), np.asarray(spread(v)))


@pytest.mark.parametrize("complex_", [False, True])
@pytest.mark.parametrize("eps", [1e-4, 1e-10])
def test_derivatives_match_jax(eps, complex_):
    plan = _plan(eps)
    x, y = _points(plan, 300, 7)
    rng = np.random.default_rng(8)
    g, v = _data(rng, (plan.nk, plan.nm), complex_), _data(rng, x.shape, complex_)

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
    tangents = (0.3 * g, jnp.asarray(rng.standard_normal(x.shape)),
                jnp.asarray(rng.standard_normal(x.shape)))
    got = jax.jvp(lambda *a: _native.read(plan, *a), (g, x, y), tangents)[1]
    want = jax.jvp(lambda *a: _nufft._interp_points_jax(plan, *a), (g, x, y), tangents)[1]
    assert _rel(got, want) <= POINT_DERIV_TOL


@pytest.mark.parametrize("eps", [1e-4, 1e-10])
def test_point_derivative_near_support_edge(eps):
    """Points a few ulps from grid nodes, where an edge tap sits next to the support edge
    and the kernel's derivative is singular: against the exact derivative."""
    plan = _plan(eps)
    rng = np.random.default_rng(27)
    x, y = near_edge_points(plan, 40, rng)
    g = _data(rng, (plan.nk, plan.nm), False)
    got = _native.read(plan, g, jnp.asarray(x), jnp.asarray(y), order=1)
    want = read_dx(plan, g, x, y)
    assert _rel(got, jnp.asarray(want)) <= POINT_DERIV_TOL


def test_forward_and_reverse_jacobians_agree():
    plan = _plan(1e-10)
    x, y = _points(plan, 6, 9)
    g = _data(np.random.default_rng(10), (plan.nk, plan.nm), False)

    def f(x, y):
        return _native.spread(plan, _native.read(plan, g, x, y) ** 2, x, y)[:5, :5]

    fwd = jax.jacfwd(f, argnums=(0, 1))(x, y)
    rev = jax.jacrev(f, argnums=(0, 1))(x, y)
    for a, b in zip(fwd, rev, strict=True):
        assert _rel(a, b) <= VALUE_TOL


def _interior_points(plan, n, seed):
    """Random points away from the grid nodes (where the kernel's derivative is singular)."""
    rng = np.random.default_rng(seed)
    cell = lambda size: (rng.integers(0, size, n) + rng.uniform(0.2, 0.8, n)) / size  # noqa: E731
    return jnp.asarray(TWO_PI * cell(plan.nk)), jnp.asarray(TWO_PI * cell(plan.nm))


@pytest.mark.parametrize("complex_", [False, True])
def test_second_point_derivatives_run_the_jax_stencil(complex_):
    """A derivative of the derivative weights in the points (a Hessian in the pointing) is
    taken by the JAX stencil: it matches the JAX implementation's, for the read and for the
    spread; ``"native"`` raises instead."""
    plan = _plan(1e-10)
    x, y = _interior_points(plan, 6, 11)
    rng = np.random.default_rng(12)
    g = _data(rng, (plan.nk, plan.nm), complex_)
    v = _data(rng, (x.shape[0],), complex_)
    w = _data(rng, (plan.nk, plan.nm), False)  # a fixed functional of the spread grid

    def hessians(read, spread):
        fr = lambda x, y: jnp.sum(jnp.abs(read(plan, g, x, y)) ** 2)  # noqa: E731
        fs = lambda x, y: jnp.sum(w * jnp.real(spread(plan, v, x, y)))  # noqa: E731
        return [jax.hessian(f, argnums=(0, 1))(x, y) for f in (fr, fs)]

    with backend("auto"):  # the session backend may be "native", which raises here (below)
        got = hessians(_native.read, _native.spread)
    want = hessians(_nufft._interp_points_jax, _nufft._spread_points_jax)
    for a, b in zip(jax.tree.leaves(got), jax.tree.leaves(want), strict=True):
        assert float(jnp.max(jnp.abs(b))) > 0.0
        assert _rel(a, b) <= POINT_DERIV_TOL
    with backend("native"), pytest.raises(NotImplementedError, match="second derivatives"):
        jax.hessian(lambda x: jnp.sum(_native.read(plan, g, x, y)))(x)


@pytest.mark.parametrize("spin", [0, 2])
def test_pointing_hessian_of_the_transforms(spin):
    """``jax.hessian`` in the pointing through ``synthesis_general`` and its adjoint under the
    default backend, against the JAX backend's."""
    lmax = 12
    rng = np.random.default_rng(15 + spin)
    K = jht.alm_size(lmax)
    shape = (K,) if spin == 0 else (2, K)
    alm = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    loc = jnp.asarray(np.stack([rng.uniform(0.3, 2.8, 5), rng.uniform(0.0, TWO_PI, 5)], 1))
    v = jnp.asarray(rng.standard_normal((5,) if spin == 0 else (2, 5)))
    c = jnp.asarray(rng.standard_normal(shape))

    def hessians():
        fs = lambda loc: jnp.sum(jht.synthesis_general(alm, loc, spin=spin, lmax=lmax) ** 2)  # noqa: E731
        fa = lambda loc: jnp.sum(c * jnp.real(  # noqa: E731
            jht.adjoint_synthesis_general(v, loc, spin=spin, lmax=lmax)))
        return [np.asarray(jax.hessian(f)(loc)) for f in (fs, fa)]

    with backend("auto"):
        got = hessians()
    with backend("jax"):
        want = hessians()
    for a, b in zip(got, want, strict=True):
        assert np.max(np.abs(b)) > 0.0
        assert _rel(a, b) <= POINT_DERIV_TOL


@pytest.mark.parametrize("window", [False, True])
@pytest.mark.parametrize("complex_", [False, True])
def test_unusable_coordinates_read_nan_and_spread_nothing(complex_, window):
    """A point with a NaN, infinite or out-of-range coordinate reads NaN and adds nothing to
    the spread; the other points are as without it (bitwise)."""
    plan = offgrid._prepare(24, 0, 1e-10).nplan if window else _plan(1e-10)
    rng = np.random.default_rng(21)
    n = 12
    x = np.asarray(rng.uniform(0.4, 2.7, n))
    y = np.asarray(rng.uniform(0.0, TWO_PI, n))
    bad = np.array([1, 3, 4, 6, 9, 10])
    y[bad[:5]] = [np.nan, np.inf, -np.inf, 1e30, -1e300]
    x[bad[5]] = np.nan
    good = np.setdiff1d(np.arange(n), bad)
    g = _data(rng, (plan.nr, plan.nm), complex_)
    v = _data(rng, (n,), complex_)
    out = np.asarray(_native.read(plan, g, x, y))
    assert np.all(np.isnan(out[bad]))
    np.testing.assert_array_equal(out[good], np.asarray(_native.read(plan, g, x[good], y[good])))
    grid = np.asarray(_native.spread(plan, v, x, y))
    assert np.all(np.isfinite(grid))
    np.testing.assert_array_equal(grid, np.asarray(_native.spread(plan, v[good], x[good], y[good])))


@pytest.mark.parametrize("complex_", [False, True])
def test_vmap_matches_loop(complex_):
    plan = _plan(1e-10)
    x, y = _points(plan, 5000, 13)
    rng = np.random.default_rng(14)
    G = _data(rng, (3, plan.nk, plan.nm), complex_)
    V = _data(rng, (3, x.shape[0]), complex_)
    X = jnp.stack([x, y, x])
    Y = jnp.stack([y, x, x])
    read = lambda g, x, y: _native.read(plan, g, x, y)  # noqa: E731
    spread = lambda v, x, y: _native.spread(plan, v, x, y)  # noqa: E731

    def same(batched, looped):
        np.testing.assert_array_equal(np.asarray(batched), np.asarray(jnp.stack(looped)))

    same(jax.jit(jax.vmap(read, (0, None, None)))(G, x, y), [read(g, x, y) for g in G])
    same(jax.jit(jax.vmap(read, (None, 0, 0)))(G[0], X, Y),
         [read(G[0], a, b) for a, b in zip(X, Y, strict=True)])
    same(jax.jit(jax.vmap(read))(G, X, Y), [read(*a) for a in zip(G, X, Y, strict=True)])
    same(jax.jit(jax.vmap(spread, (0, None, None)))(V, x, y), [spread(v, x, y) for v in V])
    same(jax.jit(jax.vmap(spread))(V, X, Y), [spread(*a) for a in zip(V, X, Y, strict=True)])


@pytest.mark.parametrize("spin", [0, 1, 2, 3])
def test_public_transforms_match_jax_backend(spin):
    lmax = 24
    rng = np.random.default_rng(15 + spin)
    n = jht.alm_size(lmax)
    alm = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    alm = alm if spin == 0 else np.stack([alm, rng.standard_normal(n) + 1j * rng.standard_normal(n)])
    alm = jnp.asarray(alm)
    loc = jnp.asarray(np.stack([rng.uniform(0, np.pi, 3000), rng.uniform(0, TWO_PI, 3000)], 1))
    points = jht.prepare_points(np.asarray(loc), lmax=lmax)
    field = jnp.asarray(rng.standard_normal((3000,) if spin == 0 else (2, 3000)))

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
        )

    with backend("native"):
        got = run()
    with backend("jax"):
        want = run()
    for a, b in zip(got[:4], want[:4], strict=True):
        assert _rel(a, b) <= VALUE_TOL
    assert _rel(got[4], want[4]) <= POINT_DERIV_TOL


def test_real_dof_wrappers_match_jax_backend():
    lmax = 24
    rng = np.random.default_rng(20)
    x = jnp.asarray(rng.standard_normal(jht.n_dof(lmax, 2)))
    loc = jnp.asarray(np.stack([rng.uniform(0, np.pi, 500), rng.uniform(0, TWO_PI, 500)], 1))
    f = jnp.asarray(rng.standard_normal((2, 500)))

    def run():
        return (jht.synthesis_general_real(x, loc, spin=2, lmax=lmax),
                jht.adjoint_synthesis_general_real(f, loc, spin=2, lmax=lmax))

    with backend("native"):
        got = run()
    with backend("jax"):
        want = run()
    for a, b in zip(got, want, strict=True):
        assert _rel(a, b) <= VALUE_TOL


def test_backend_switch():
    assert jht.get_backend() in ("auto", "jax", "native")
    with pytest.raises(ValueError, match="unknown backend"):
        jht.set_backend("cuda")
    plan = _plan(1e-10)
    x, y = _points(plan, 50, 21)
    g = _data(np.random.default_rng(22), (plan.nk, plan.nm), False)
    with backend("jax"):
        np.testing.assert_array_equal(np.asarray(_nufft._interp_points(plan, g, x, y)),
                                      np.asarray(_nufft._interp_points_jax(plan, g, x, y)))
    g32 = g.astype(jnp.float32)
    with backend("auto"):  # float32: the JAX implementation
        np.testing.assert_array_equal(np.asarray(_nufft._interp_points(plan, g32, x, y)),
                                      np.asarray(_nufft._interp_points_jax(plan, g32, x, y)))
    with backend("native"), pytest.raises(RuntimeError, match="float64 / complex128"):
        _nufft._interp_points(plan, g32, x, y)
    tiny = _nufft.nufft_plan(8, 5, 1e-10)  # W = 14 on a 10-column grid: not covered
    assert not _native.supports(tiny)
    with backend("native"), pytest.raises(RuntimeError, match="stencil width"):
        _nufft._interp_points(tiny, jnp.zeros((tiny.nk, tiny.nm)), x, y)


def test_prepared_points_native_branch():
    lmax = 24
    rng = np.random.default_rng(23)
    loc = np.stack([rng.uniform(0, np.pi, 200), rng.uniform(0, TWO_PI, 200)], 1)
    points = jht.prepare_points(loc, lmax=lmax, store_weights=True)
    grid = jht.sky_to_grid(jnp.asarray(rng.standard_normal(jht.alm_size(lmax)) + 0j), lmax=lmax)
    with backend("native"):
        with pytest.raises(RuntimeError, match="without loc"):
            jht.grid_to_points(grid, points)
        stale = jnp.asarray(loc).at[0, 0].add(0.5)
        with pytest.raises(ValueError, match="outside the grid cells"):
            jht.grid_to_points(grid, points, stale)
        traced = jax.jit(lambda pts: jht.grid_to_points(grid, points, pts))(stale)
        assert bool(jnp.all(jnp.isnan(traced)))
    with backend("auto"):  # stored weights: the JAX implementation
        assert jht.grid_to_points(grid, points).shape == (200,)


def test_lowering_for_other_platforms():
    lmax = 16
    rng = np.random.default_rng(24)
    alm = jnp.asarray(rng.standard_normal(jht.alm_size(lmax)) + 0j)
    loc = jnp.asarray(np.stack([rng.uniform(0, np.pi, 50), rng.uniform(0, TWO_PI, 50)], 1))
    f = jax.jit(lambda a, pts: jht.synthesis_general(a, pts, lmax=lmax))
    with backend("native"):
        traced = f.trace(alm, loc)
        assert "jht_read" in traced.lower(lowering_platforms=("cpu",)).as_text()
        assert "jht_read" not in traced.lower(lowering_platforms=("cuda",)).as_text()
        traced.lower(lowering_platforms=("cpu", "cuda"))  # every branch lowers everywhere


def test_fallback_lowering_matches_native():
    """The JAX implementation the primitives lower to off CPU, checked on CPU."""
    plan = _plan(1e-10)
    x, y = _points(plan, 300, 25)
    rng = np.random.default_rng(26)
    g, v = _data(rng, (2, plan.nk, plan.nm), True), _data(rng, (2, x.shape[0]), True)
    p = _native._params(plan)
    for order, tol in ((0, VALUE_TOL), (1, POINT_DERIV_TOL), (2, POINT_DERIV_TOL)):
        assert _rel(_native._read_jax(g, x, y, **p, order=order),
                    _native.read(plan, g, x, y, order=order)) <= tol
        assert _rel(_native._spread_jax(v, x, y, **p, order=order),
                    _native.spread(plan, v, x, y, order=order)) <= tol


def test_spread_thread_count_bitwise(tmp_path):
    """The spread with one native thread and with the default pool: bitwise equal, on the
    periodic and the windowed grid (subprocesses: the thread cap is read once per process)."""
    import os
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent("""
        import sys, jax, numpy as np
        jax.config.update("jax_enable_x64", True)
        sys.path.insert(0, sys.argv[2])
        from test_native import _clumped_points, _plan
        from jht import _native, offgrid
        out = {}
        for window in (False, True):
            plan = offgrid._prepare(24, 0, 1e-10).nplan if window else _plan(1e-10)
            x, y = _clumped_points(plan, 20000, 38, window)
            v = np.random.default_rng(39).standard_normal((2, x.shape[0]))
            out[f"w{int(window)}"] = np.asarray(_native.spread(plan, v[0] + 1j * v[1], x, y))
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
        subprocess.run([sys.executable, "-c", script, str(path), os.path.dirname(__file__)],
                       env=env, check=True)
        res[threads] = np.load(path)
    for k in res["1"].files:
        np.testing.assert_array_equal(res["1"][k], res[None][k])
