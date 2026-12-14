"""The off-grid grid stage (``jht.offgrid``: theta and phi passes) and its theta window.

The grid holds the rows ``k0 .. k0 + nr - 1`` of the oversampled double-Fourier-sphere
period. Gates:

* ``sky_to_grid`` / ``grid_to_sky`` against the full-torus reference
  (``tests/_offgrid_reference.py``): ``GRID_TOL`` = 1e-13 of the largest value, spin 0-3,
  lmax down to 3 (at lmax <= 4 the window wraps the period). The two compute the same sums by
  different FFT routes (measured <= 2.2e-15);
* each pass and its transpose: the adjoint identity at ``ADJ_TOL`` = 1e-14 on the
  ``|x| |y|`` scale;
* the theta domain: ``[0, pi]`` and a cell beyond each pole are accepted (finite, against
  the exact direct sum); further out raises when concrete and gives NaN when traced, for
  ``synthesis_general``, its adjoint and ``prepare_points``.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import _offgrid_reference as ref  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from test_offgrid import FWD_TOL, _direct, _rand_alm  # noqa: E402

from jht import offgrid  # noqa: E402
from jht.healpix import alm_size  # noqa: E402

GRID_TOL = 1e-13
ADJ_TOL = 1e-14
SPINS = [0, 1, 2, 3]
TWO_PI = 2.0 * np.pi


def _rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _alm(lmax, spin, seed):
    """Random alm with every coefficient set (incl. l < spin and Im a_l0: the transforms
    are linear in all of them)."""
    rng = np.random.default_rng(seed)
    shape = (alm_size(lmax),) if spin == 0 else (2, alm_size(lmax))
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def _grid(lmax, spin, seed):
    rng = np.random.default_rng(seed)
    shape = offgrid.offgrid_grid_shape(lmax)
    g = rng.standard_normal(shape)
    return jnp.asarray(g if spin == 0 else g + 1j * rng.standard_normal(shape))


@pytest.mark.parametrize("spin", SPINS)
@pytest.mark.parametrize("lmax", [3, 4, 13, 64, 256])
def test_grid_stage_matches_torus_reference(spin, lmax):
    plan = offgrid._prepare(lmax, spin, 1e-10).nplan
    if lmax <= 4:
        assert plan.nr > plan.nk  # the window wraps the period
    alm = _alm(lmax, spin, lmax + spin)
    g = offgrid.sky_to_grid(alm, spin=spin, lmax=lmax)
    assert g.shape == offgrid.offgrid_grid_shape(lmax) == (plan.nr, plan.nm)
    assert g.dtype == (jnp.float64 if spin == 0 else jnp.complex128)
    assert _rel(g, ref.sky_to_grid(alm, spin=spin, lmax=lmax)) <= GRID_TOL
    U = _grid(lmax, spin, lmax + spin + 1)
    assert _rel(offgrid.grid_to_sky(U, spin=spin, lmax=lmax),
                ref.grid_to_sky(U, spin=spin, lmax=lmax)) <= GRID_TOL


def _pair(f, ft, x, y):
    """``Re<f(x), y>`` vs ``Re<x, ft(y)>`` relative to ``|f(x)| |y|``."""
    fx = f(x)
    lhs = jnp.real(jnp.vdot(fx, y))
    rhs = jnp.real(jnp.vdot(x, ft(y)))
    return float(jnp.abs(lhs - rhs) / (jnp.linalg.norm(fx) * jnp.linalg.norm(y)))


def _cplx(rng, shape):
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


@pytest.mark.parametrize("spin", SPINS)
@pytest.mark.parametrize("lmax", [3, 13, 40])
def test_passes_are_transposes(spin, lmax):
    p = offgrid._prepare(lmax, spin, 1e-10)
    plan = p.nplan
    R = lmax + 1 if spin == 0 else 2 * lmax + 1
    rng = np.random.default_rng(lmax + 10 * spin)
    rows, U = _cplx(rng, (R, p.ntheta_s)), _cplx(rng, (R, plan.nr))
    assert _pair(lambda x: offgrid._theta_pass(p, x), lambda y: offgrid._theta_pass_adjoint(p, y),
                 rows, U) <= ADJ_TOL
    T = _cplx(rng, (R, plan.nk))
    assert _pair(lambda x: offgrid._window(plan, x), lambda y: offgrid._window_adjoint(plan, y),
                 T, U) <= ADJ_TOL
    g = _grid(lmax, spin, 3)
    assert _pair(lambda x: offgrid._phi_pass(p, x), lambda y: offgrid._phi_pass_adjoint(p, y),
                 U, g) <= ADJ_TOL


# --------------------------------------------------------------------------- #
# the theta domain
# --------------------------------------------------------------------------- #
LMAX = 24


def _cell(lmax=LMAX):
    return TWO_PI / offgrid._prepare(lmax, 0, 1e-10).nplan.nk


def _edge_loc():
    """Poles (np.pi rounds up a hair in the stencil's scaling), and points inside the margin
    of a cell beyond each pole."""
    d = _cell()
    # (not theta ~ 1e-9: the direct-sum oracle takes cos(theta), which rounds to 1 there)
    th = [0.0, np.pi, -1e-15, np.pi + 1e-15, -0.9 * d, np.pi + 0.9 * d, -1.9 * d, 1e-4, 2.0]
    rng = np.random.default_rng(1)
    return np.stack([np.asarray(th), rng.uniform(0, TWO_PI, len(th))], 1)


def _reflected(loc, spin):
    """The point in ``[0, pi]`` a theta past a pole stands for, and the field's sign there:
    ``F(-theta, phi) = (-1)^s F(theta, phi + pi)`` (double Fourier sphere)."""
    th, ph = loc[:, 0], loc[:, 1]
    out = (th < 0) | (th > np.pi)
    th2 = np.where(th < 0, -th, np.where(th > np.pi, TWO_PI - th, th))
    return np.stack([th2, np.where(out, ph + np.pi, ph)], 1), np.where(out, (-1.0) ** spin, 1.0)


@pytest.mark.parametrize("spin", [0, 1, 2])
def test_theta_margin_is_accepted(spin):
    """Theta within a cell beyond a pole gives the field of the reflected point."""
    alm, loc = _rand_alm(LMAX, 2, spin), _edge_loc()
    f = np.asarray(offgrid.synthesis_general(alm, loc, spin=spin, lmax=LMAX))
    loc2, sign = _reflected(loc, spin)
    assert np.max(np.abs(f - sign * np.asarray(_direct(alm, loc2, LMAX, spin)))) <= FWD_TOL
    f_jit = jax.jit(lambda a, x: offgrid.synthesis_general(a, x, spin=spin, lmax=LMAX))(
        jnp.asarray(alm), jnp.asarray(loc))
    assert np.all(np.isfinite(np.asarray(f_jit)))
    offgrid.prepare_points(loc, lmax=LMAX)


@pytest.mark.parametrize("theta", ["north", "south", "far"])
def test_theta_outside_raises_or_poisons(theta):
    d = _cell()
    bad = {"north": -2.0 * d - 1e-9, "south": np.pi + d + 1e-9, "far": 4.0}[theta]
    loc = _edge_loc()
    loc[3, 0] = bad
    alm = _rand_alm(LMAX, 3, 2)
    v = np.random.default_rng(4).standard_normal((2, loc.shape[0]))
    with pytest.raises(ValueError, match="1 of 9 points have theta outside"):
        offgrid.synthesis_general(alm, loc, spin=2, lmax=LMAX)
    with pytest.raises(ValueError, match="theta outside"):
        offgrid.adjoint_synthesis_general(v, loc, spin=2, lmax=LMAX)
    with pytest.raises(ValueError, match="theta outside"):
        offgrid.prepare_points(loc, lmax=LMAX)
    f = jax.jit(lambda a, x: offgrid.synthesis_general(a, x, spin=2, lmax=LMAX))(
        jnp.asarray(alm), jnp.asarray(loc))
    b = jax.jit(lambda u, x: offgrid.adjoint_synthesis_general(u, x, spin=2, lmax=LMAX))(
        jnp.asarray(v), jnp.asarray(loc))
    assert np.all(np.isnan(np.asarray(f))) and np.all(np.isnan(np.asarray(b)))


@pytest.mark.parametrize("phi", [np.nan, np.inf, -np.inf, 1e30])
def test_unusable_phi_raises_or_poisons(phi):
    """A non-finite phi (or one beyond the stencil's range) is refused like a theta outside
    the grid: a concrete one raises, a traced one makes the whole output NaN."""
    loc = _edge_loc()
    loc[3, 1] = phi
    alm = _rand_alm(LMAX, 3, 2)
    v = np.random.default_rng(4).standard_normal((2, loc.shape[0]))
    with pytest.raises(ValueError, match="1 of 9 points have a non-finite phi"):
        offgrid.synthesis_general(alm, loc, spin=2, lmax=LMAX)
    with pytest.raises(ValueError, match="non-finite phi"):
        offgrid.adjoint_synthesis_general(v, loc, spin=2, lmax=LMAX)
    with pytest.raises(ValueError, match="non-finite phi"):
        offgrid.prepare_points(loc, lmax=LMAX)
    f = jax.jit(lambda a, x: offgrid.synthesis_general(a, x, spin=2, lmax=LMAX))(
        jnp.asarray(alm), jnp.asarray(loc))
    b = jax.jit(lambda u, x: offgrid.adjoint_synthesis_general(u, x, spin=2, lmax=LMAX))(
        jnp.asarray(v), jnp.asarray(loc))
    assert np.all(np.isnan(np.asarray(f))) and np.all(np.isnan(np.asarray(b)))


def test_windowed_plan_has_no_torus_tables():
    """The windowed plan's grid is built by the theta / phi passes: it holds no per-cell fill
    tables (9 B per cell of the torus), and the periodic grid build refuses it."""
    from jht import _nufft

    plan = offgrid._prepare(8, 0, 1e-10).nplan
    assert plan.window and plan.fill_src is None and plan.fill_mask is None
    with pytest.raises(ValueError, match="windowed"):
        _nufft._modes_to_grid(plan, jnp.zeros((plan.Nk, plan.Nm), jnp.complex128))
    assert ref.torus_plan(8, 1e-10).fill_src is not None
