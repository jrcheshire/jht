"""Working memory of the compiled off-grid reads.

A read gathers a ``W x W`` stencil of grid values per point and sums it against
separable weights. Compiled, gather, product, and sum fuse into one loop, so the read
holds no per-point ``(W, W)`` block: its temporary memory stays below one float64
``(N, W, W)`` array. Gated for ``synthesis_general`` (spin 0 and 2) and ``grid_to_points``
(spin 0 and 2). The spin-0 grid is real; the JAX read gathers from its complex cast,
since XLA's gather of a real grid does not fuse.

The case this guards: a real-by-complex product split into real and imaginary parts
gives the gather two consumers, and XLA then builds the full ``(N, W, W, 2)`` index
tensor (about four times the fused read's memory).
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from jht.diff import sky_to_grid_real, synthesis_general_real  # noqa: E402
from jht.masked import n_dof  # noqa: E402
from jht.offgrid import _prepare, grid_to_points, prepare_points  # noqa: E402

LMAX, N, EPS = 16, 4096, 1e-10


def _loc(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([np.arccos(rng.uniform(-1, 1, N)), rng.uniform(0, 2 * np.pi, N)], -1)


def _block_bytes(spin: int) -> int:
    """Bytes of one float64 ``(N, W, W)`` array: the per-point stencil blocks."""
    W = _prepare(LMAX, spin, EPS).nplan.W
    return 8 * N * W * W


def _temp_bytes(f, *args) -> int:
    return jax.jit(f).lower(*args).compile().memory_analysis().temp_size_in_bytes


@pytest.mark.parametrize("spin", [0, 2])
def test_synthesis_general_read_is_fused(spin):
    x = jnp.asarray(np.random.default_rng(1).standard_normal(n_dof(LMAX, spin)))
    loc = jnp.asarray(_loc())
    temp = _temp_bytes(
        lambda x, loc: synthesis_general_real(x, loc, spin=spin, lmax=LMAX, epsilon=EPS), x, loc
    )
    assert temp < _block_bytes(spin), (temp, _block_bytes(spin))


@pytest.mark.parametrize("spin", [0, 2])
def test_prepared_read_is_fused(spin):
    loc = _loc()
    points = prepare_points(loc, lmax=LMAX, epsilon=EPS)
    x = jnp.asarray(np.random.default_rng(1).standard_normal(n_dof(LMAX, spin)))
    grid = sky_to_grid_real(x, spin=spin, lmax=LMAX, epsilon=EPS)
    temp = _temp_bytes(
        lambda g, p, loc: grid_to_points(g, p, loc, spin=spin), grid, points, jnp.asarray(loc)
    )
    assert temp < _block_bytes(spin), (temp, _block_bytes(spin))
