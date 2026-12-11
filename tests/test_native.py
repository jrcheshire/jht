"""Native CPU off-grid kernels (``jht._native``) against the JAX implementation.

Tolerances, fixed before the measurements:

* ``VALUE_TOL`` (relative to the largest value) -- the kernels sum in a different order
  and evaluate the ES kernel as fitted polynomials within ~2e-15 of it;
* ``POINT_DERIV_TOL`` -- derivatives in the points use the fits' exact derivatives, whose
  error is at most ~D^2 times the fit's (D = 13 at the default epsilon): ~3e-13;
* ``ADJ_TOL`` -- the transpose identity, on the scale sum |v| |f| of its rounding.

Pointing derivatives are compared with the JAX path away from the kernel's support edge,
where the JAX path's lose accuracy (DISCREPANCIES.md); near the edge, with the exact
derivative.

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
from jht import _native, _nufft, offgrid  # noqa: E402

pytestmark = pytest.mark.skipif(not _native.available(), reason="native kernels not built")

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
    return offgrid._prepare(lmax, 0, eps).nplan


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


def _generic(plan, x, y, margin=1e-6):
    """The points farther than ``margin`` grid cells from a node on both axes: away from
    the kernel's support edge, where the JAX path's pointing derivative loses accuracy
    (DISCREPANCIES.md)."""
    fk = np.asarray(x) * (plan.nk / TWO_PI)
    fm = np.asarray(y) * (plan.nm / TWO_PI)
    keep = (np.abs(fk - np.round(fk)) > margin) & (np.abs(fm - np.round(fm)) > margin)
    return x[keep], y[keep]


def _es_exact(t, beta, W, derivative=False):
    """The ES kernel (or d/dt) in the stable form: 1 - z^2 = a (2 - a), a = 2 (W/2 - |t|) / W."""
    a = 2.0 * (W / 2 - np.abs(t)) / W
    inside = a > 0
    q = np.where(inside, a * (2.0 - a), 1.0)
    psi = np.exp(beta * (np.sqrt(q) - 1.0))
    if derivative:
        psi = -np.sign(t) * psi * beta * (1.0 - a) / np.sqrt(q) * (2.0 / W)
    return np.where(inside, psi, 0.0)


def _read_dx_reference(plan, g, x, y):
    """d/dx of the stencil read, from the exact kernel (``_es_exact``), in NumPy."""
    W = plan.W
    out = np.zeros(x.shape, dtype=np.asarray(g).dtype)
    for i, (xi, yi) in enumerate(zip(np.asarray(x), np.asarray(y), strict=True)):
        uk, um = xi * (plan.nk / TWO_PI), yi * (plan.nm / TWO_PI)
        bk, bm = int(np.ceil(uk)) - W // 2, int(np.ceil(um)) - W // 2
        tk = uk - (bk + np.arange(W)).astype(float)  # rounded as jht rounds t
        tm = um - (bm + np.arange(W)).astype(float)
        dk = _es_exact(tk, plan.beta_k, W, derivative=True) * (plan.nk / TWO_PI)
        wm = _es_exact(tm, plan.beta_m, W)
        patch = np.asarray(g)[np.ix_((bk + np.arange(W)) % plan.nk, (bm + np.arange(W)) % plan.nm)]
        out[i] = dk @ patch @ wm
    return out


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
    x, y = _generic(plan, *_points(plan, 300, 7))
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
    nodes = TWO_PI * rng.integers(0, plan.nk, 40) / plan.nk
    x = np.concatenate([nodes, np.nextafter(nodes, 10.0), np.nextafter(np.nextafter(nodes, 10.0), 10.0),
                        np.nextafter(nodes, -10.0)])
    y = rng.uniform(0.0, TWO_PI, x.size)
    g = _data(rng, (plan.nk, plan.nm), False)
    got = _native.read(plan, g, jnp.asarray(x), jnp.asarray(y), order=1)
    want = _read_dx_reference(plan, g, x, y)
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


def test_second_point_derivatives_raise():
    plan = _plan(1e-10)
    x, y = _points(plan, 4, 11)
    g = _data(np.random.default_rng(12), (plan.nk, plan.nm), False)
    with pytest.raises(NotImplementedError, match="second derivatives"):
        jax.hessian(lambda x: jnp.sum(_native.read(plan, g, x, y)))(x)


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
    """The JAX implementation the primitives lower to off CPU, checked on CPU (derivative
    orders away from the support edge: DISCREPANCIES.md)."""
    plan = _plan(1e-10)
    x, y = _generic(plan, *_points(plan, 300, 25))
    rng = np.random.default_rng(26)
    g, v = _data(rng, (2, plan.nk, plan.nm), True), _data(rng, (2, x.shape[0]), True)
    p = _native._params(plan)
    for order, tol in ((0, VALUE_TOL), (1, POINT_DERIV_TOL), (2, POINT_DERIV_TOL)):
        assert _rel(_native._read_jax(g, x, y, **p, order=order),
                    _native.read(plan, g, x, y, order=order)) <= tol
        assert _rel(_native._spread_jax(v, x, y, **p, order=order),
                    _native.spread(plan, v, x, y, order=order)) <= tol
