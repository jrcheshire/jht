"""Reverse-mode memory of the on-grid transforms.

* ``synthesis_vjp`` / ``adjoint_synthesis_vjp`` return native AD's values and
  cotangents to ``ALG_TOL`` (non-physical inputs included; not bitwise, since GPU
  compilation can fuse the two graphs differently) and block forward mode;
* their gradient graphs keep no recursion table holding every active (l, m) cell (any
  layout with trailing dim T = 2 nside, e.g. the blocked, triangle-folded
  ``(n_blocks, K, ceil(M/2), T)``), also inside a scanned body;
* the default save-nothing checkpoint around each kernel keeps forward mode working
  and stops a scanned body from hoisting extra recursion tables on the native path.
"""

from __future__ import annotations

import re

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import jht  # noqa: E402
from jht._recursion import _fold_np  # noqa: E402
from jht.diff import adjoint_synthesis_vjp, synthesis_vjp  # noqa: E402
from jht.healpix import adjoint_synthesis, alm_size, synthesis  # noqa: E402


@pytest.fixture(autouse=True)
def _jax_backend():
    """Pin the JAX implementation: these tests measure the JAX contraction's reverse-mode
    tape (the native kernels have their own tests)."""
    old = jht.get_backend()
    jht.set_backend("jax")
    yield
    jht.set_backend(old)

ALG_TOL = 1e-12  # a-priori, as tests/test_grad.py
NSIDE, LMAX, NSIM = 16, 24, 4
# K small enough that a per-block working stack (K, ceil(M/2), T) is far below an all-cell
# tape; "auto" would give K = 32, one block covering every l at this fixture.
ELL_BLOCK = 5


@pytest.fixture(autouse=True)
def _pin_ell_block():
    old = jht.get_ell_block()
    jht.set_ell_block(ELL_BLOCK)
    yield
    jht.set_ell_block(old)


def _rand_alm(rng, spin, n=None):
    shape = (alm_size(LMAX),) if spin == 0 else (2, alm_size(LMAX))
    if n is not None:
        shape = (n, *shape)
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


def _rand_map(rng, spin):
    npix = 12 * NSIDE**2
    return jnp.asarray(rng.standard_normal(npix if spin == 0 else (2, npix)))


def _rel(x, ref):
    return float(jnp.max(jnp.abs(x - ref)) / jnp.max(jnp.abs(ref)))


# --------------------------------------------------------------------------- #
# the wrappers are native AD, numerically
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("spin", [0, 2, 1, pytest.param(3, marks=pytest.mark.slow)])
def test_synthesis_vjp_matches_native(spin):
    rng = np.random.default_rng(100 + spin)
    a, v = _rand_alm(rng, spin), _rand_map(rng, spin)
    y_w, vjp_w = jax.vjp(lambda z: synthesis_vjp(z, NSIDE, LMAX, spin), a)
    y_n, vjp_n = jax.vjp(lambda z: synthesis(z, NSIDE, LMAX, spin), a)
    assert _rel(y_w, y_n) <= ALG_TOL
    assert _rel(vjp_w(v)[0], vjp_n(v)[0]) <= ALG_TOL


@pytest.mark.parametrize("spin", [0, 2, 1, pytest.param(3, marks=pytest.mark.slow)])
def test_adjoint_synthesis_vjp_matches_native(spin):
    rng = np.random.default_rng(110 + spin)
    m, c = _rand_map(rng, spin), _rand_alm(rng, spin)
    y_w, vjp_w = jax.vjp(lambda z: adjoint_synthesis_vjp(z, NSIDE, LMAX, spin), m)
    y_n, vjp_n = jax.vjp(lambda z: adjoint_synthesis(z, NSIDE, LMAX, spin), m)
    assert _rel(y_w, y_n) <= ALG_TOL
    assert _rel(vjp_w(c)[0], vjp_n(c)[0]) <= ALG_TOL


# --------------------------------------------------------------------------- #
# forward mode: blocked on the wrappers, intact on the (checkpointed) default path
# --------------------------------------------------------------------------- #
def test_vjp_wrappers_block_forward_mode():
    rng = np.random.default_rng(120)
    a, m = _rand_alm(rng, 0), _rand_map(rng, 0)
    with pytest.raises(TypeError):
        jax.jvp(lambda z: synthesis_vjp(z, NSIDE, LMAX, 0), (a,), (a,))
    with pytest.raises(TypeError):
        jax.jvp(lambda z: adjoint_synthesis_vjp(z, NSIDE, LMAX, 0), (m,), (m,))


@pytest.mark.parametrize("spin", [0, 2])
def test_native_forward_mode_survives_checkpoint(spin):
    rng = np.random.default_rng(130 + spin)
    a, t = _rand_alm(rng, spin), _rand_alm(rng, spin)
    _, tangent = jax.jvp(lambda z: synthesis(z, NSIDE, LMAX, spin), (a,), (t,))
    assert _rel(tangent, synthesis(t, NSIDE, LMAX, spin)) <= ALG_TOL  # linear map


# --------------------------------------------------------------------------- #
# memory gates: all-l recursion tables in the gradient graph
# --------------------------------------------------------------------------- #
def _table_count(fn, *args) -> int:
    """Distinct HLO values that can hold a recursion table for every active (l, m) cell.

    Shape ``(..., 2 nside)`` whose other dims multiply to at least the spin-2 triangle's
    active-cell count: ``(lmax+1, M, T)`` unblocked, ``(n_blocks, K, R, T)`` blocked and
    folded.  The per-block working stack ``(K, R, T)`` and the ``(M, T)`` accumulators
    do not count.
    """
    need = int(_fold_np(LMAX, 2).active.sum())
    pat = re.compile(rf"(c128|f64)\[((?:\d+,)*\d+),{2 * NSIDE}\]")
    txt = jax.jit(fn).lower(*args).compile().as_text()
    names = set()
    for line in txt.splitlines():
        hit = pat.search(line)
        if hit and int(np.prod([int(d) for d in hit.group(2).split(",")])) >= need:
            m = re.match(r"\s*%?([A-Za-z_0-9.-]+) =", line)
            if m:
                names.add(m.group(1))
    return len(names)


def _synth_loss(transform):
    return lambda a: jnp.sum(transform(a, NSIDE, LMAX, 2) ** 2)


def _scan_loss(transform):
    # the knob enters after the transform, which is what invites JAX to hoist it
    def loss(s, A):
        return jnp.sum(jax.lax.map(lambda a: jnp.sum((transform(a, NSIDE, LMAX, 2) * s) ** 2), A))

    return loss


def test_synthesis_vjp_grad_keeps_no_recursion_table():
    a = _rand_alm(np.random.default_rng(140), 2)
    loss = _synth_loss(synthesis_vjp)
    assert _table_count(lambda z: jax.grad(loss)(z), a) == 0


def test_adjoint_synthesis_vjp_grad_keeps_no_recursion_table():
    m = _rand_map(np.random.default_rng(141), 2)
    loss = lambda z: jnp.sum(jnp.abs(adjoint_synthesis_vjp(z, NSIDE, LMAX, 2)) ** 2)  # noqa: E731
    assert _table_count(lambda z: jax.grad(loss)(z), m) == 0


def test_synthesis_vjp_in_sim_scan_hoists_no_recursion_table():
    A = _rand_alm(np.random.default_rng(142), 2, NSIM)
    loss = _scan_loss(synthesis_vjp)
    assert _table_count(lambda s, X: jax.grad(loss)(s, X), 1.0, A) == 0


def test_native_grad_in_sim_scan_hoists_no_recursion_table():
    """The default checkpoint stops a scanned body hoisting the recursion out of the loop.

    Without the checkpoint (``healpix._opaque``) this fixture counts 16 tables, as does
    the wrapper scan gate above."""
    A = _rand_alm(np.random.default_rng(143), 2, NSIM)
    loss = _scan_loss(synthesis)
    assert _table_count(lambda s, X: jax.grad(loss)(s, X), 1.0, A) == 0


def test_native_grad_wrt_alm_keeps_recursion_tape():
    """Native AD w.r.t. the alm does keep tables (18 at this fixture, with or without the
    per-kernel checkpoint): the pattern behind the zero counts above is live, and the
    wrappers' zero comes from their custom_vjp."""
    a = _rand_alm(np.random.default_rng(144), 2)
    loss = _synth_loss(synthesis)
    assert _table_count(lambda z: jax.grad(loss)(z), a) > 0
