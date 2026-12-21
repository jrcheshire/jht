"""2D NUFFT with the ES kernel: the stencil and grid engine of :mod:`jht.offgrid`.

Type 2 (uniform Fourier modes -> nonuniform points) and its exact transpose, type 1, plus
prepared point sets (:class:`PreparedPoints`). Both are differentiable in the point
coordinates under JAX's native autodiff: the integer stencil base is frozen with
``stop_gradient`` (it is locally constant), so the gradient flows through the smooth kernel
weights, with no custom rule. On CPU the read and spread take the native kernels when
:mod:`jht._backend` selects them.

The kernel is the "exponential of semicircle" ``psi(t) = exp(beta (sqrt(1 - (2t/W)^2) - 1))``
(Barnett, Magland & af Klinteberg 2019, arXiv:1808.06736).

Convention: modes are centered, ``k = -N//2 .. -N//2 + N - 1``; points ``x, y`` live on the
``[0, 2pi)`` torus. ``nufft2d2`` evaluates ``f_j = sum_{k,m} c[k,m] exp(i (k x_j + m y_j))``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import _backend

TWO_PI = 2.0 * np.pi

# Achievable accuracy -> (kernel width W, oversampling sigma), from scripts/offgrid_sweep.py.
# A request takes the cheapest (smallest W) entry that meets it.
_KERNEL_DB: dict[float, tuple[int, float]] = {
    1e-4: (6, 2.0),
    1e-6: (8, 2.0),
    1e-8: (10, 2.0),
    1e-10: (14, 2.0),
    1e-12: (16, 2.0),
}


def _eps_to_w_sigma(eps: float) -> tuple[int, float]:
    # The loosest key that meets the request (the cheapest kernel); for a request tighter
    # than every key, the most accurate kernel.
    ok = [e for e in _KERNEL_DB if e <= eps * 1.0000001]
    return _KERNEL_DB[max(ok)] if ok else _KERNEL_DB[min(_KERNEL_DB)]


def _next_size(n: float) -> int:
    """Next even FFT-friendly size (a 2,3,5-smooth integer) >= n."""
    n = int(np.ceil(n))
    if n % 2:
        n += 1
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 2


def _beta(W: int, sigma: float) -> float:
    """ES kernel shape parameter for width ``W`` at oversampling ``sigma``."""
    return float(np.pi * W * (1.0 - 0.5 / sigma))


def _es_kernel(t, beta: float, W: int):
    """ES window ``exp(beta(sqrt(1-(2t/W)^2)-1))``; 0 outside ``|t| < W/2``.

    The support boundary ``|t| = W/2`` is excluded and the sqrt argument is where-guarded:
    a point exactly on a grid node (theta in {0, pi}, phi = 0, ...) puts a stencil tap
    exactly on the boundary, where ``d/dz sqrt(1-z^2)`` is infinite, and excluding it keeps
    the gradient with respect to the point finite.  The value changes by at most
    ``psi(W/2) = e^-beta`` (7.2e-7 at W=6, 4.6e-15 at W=14), below the accuracy of every
    entry of ``_KERNEL_DB``.

    ``1 - z^2`` is formed as ``(W/2 - t)(W/2 + t) / (W/2)^2``: near either edge the
    vanishing factor is an exact subtraction, so the derivative, singular there, keeps its
    accuracy (``1 - z^2`` from a rounded ``z`` loses its digits within ~1e-8 of the edge).
    The form is smooth in ``t``, so higher derivatives hold at ``t = 0`` too.
    """
    h = 0.5 * W
    q = (h - t) * (h + t) / (h * h)
    inside = q > 0.0
    val = jnp.exp(beta * (jnp.sqrt(jnp.where(inside, q, 1.0)) - 1.0))
    return jnp.where(inside, val, 0.0)


def _correction(N: int, n: int, W: int, beta: float) -> np.ndarray:
    """Continuous-FT deconvolution factor ``K^(k)`` for centered modes (real, even)."""
    ks = np.arange(-(N // 2), -(N // 2) + N)
    t, wq = np.polynomial.legendre.leggauss(2 * W + 24)
    t, wq = t * (W / 2.0), wq * (W / 2.0)
    psi = np.exp(beta * (np.sqrt(np.clip(1.0 - (2.0 * t / W) ** 2, 0.0, 1.0)) - 1.0))
    u = TWO_PI / n
    return (psi[None, :] * np.cos(ks[:, None] * u * t[None, :]) * wq[None, :]).sum(1)


class NufftPlan(NamedTuple):
    """Static (host-side) tables of a 2D NUFFT at ``(Nk, Nm, eps)``.

    The grid is periodic on both axes (``window`` False), or holds the rows
    ``k0 .. k0 + nr - 1`` of the ``k`` period without wrapping (``window`` True: the
    off-grid theta window, :func:`jht.offgrid.offgrid_grid_shape`). A windowed grid's
    stencils index rows ``base - k0 + a``; a stencil that leaves the window is clamped to
    its edge, and the caller rejects such points (``in_window``).
    """

    Nk: int
    Nm: int
    nk: int  # oversampled grid size (theta/k axis): the period
    nm: int  # oversampled grid size (phi/m axis)
    W: int
    beta_k: float
    beta_m: float
    corr_k: np.ndarray  # (Nk,)
    corr_m: np.ndarray  # (Nm,)
    kbins: np.ndarray  # (Nk,)  centered modes mod nk
    mbins: np.ndarray  # (Nm,)  centered modes mod nm
    # periodic plans only (None on a windowed plan, whose grid _modes_to_grid does not build)
    fill_src: np.ndarray | None  # (nk*nm,) gather index: oversampled cell -> source mode in c.ravel()
    fill_mask: np.ndarray | None  # (nk*nm,) True where a centered mode lands on this cell
    window: bool  # rows k0 .. k0 + nr - 1 of the k period, unwrapped
    k0: int  # first stored row (0 for the periodic grid)
    nr: int  # stored rows (nk for the periodic grid)


@lru_cache(maxsize=None)
def nufft_plan(Nk: int, Nm: int, eps: float, window: bool = False) -> NufftPlan:
    """The plan for ``Nk x Nm`` centered modes at accuracy ``eps`` (cached). ``window``: store
    only the k rows ``-W/2 - 1 .. nk/2 + W/2``, the stencils of coordinates ``x`` in
    ``(-2 dk, pi + dk]`` (``dk = 2 pi / nk``)."""
    W, sigma = _eps_to_w_sigma(eps)
    nk, nm = _next_size(sigma * Nk), _next_size(sigma * Nm)
    bk, bm = _beta(W, sigma), _beta(W, sigma)
    kbins = np.arange(-(Nk // 2), -(Nk // 2) + Nk) % nk
    mbins = np.arange(-(Nm // 2), -(Nm // 2) + Nm) % nm
    # Inverse fill index, so _modes_to_grid builds the oversampled grid by a gather: an
    # fp64 / complex scatter is far slower on GPU.  Centered modes at sigma >= 2 do not
    # collide on the oversampled grid, so the gather reproduces the scatter exactly
    # (checked below).  A windowed plan's grid is built by the off-grid theta / phi passes,
    # so it carries no fill tables (9 B per cell of the nk x nm torus).
    fill_src = fill_mask = None
    if not window:
        dest = (kbins[:, None] * nm + mbins[None, :]).ravel()
        if np.unique(dest).size != Nk * Nm:
            raise ValueError("NUFFT grid-build indices collide; gather build invalid")
        flat = np.full(nk * nm, -1, dtype=np.int64)
        flat[dest] = np.arange(Nk * Nm)
        fill_src, fill_mask = np.where(flat >= 0, flat, 0), flat >= 0
    k0, nr = (-(W // 2) - 1, nk // 2 + W + 2) if window else (0, nk)
    return NufftPlan(
        Nk, Nm, nk, nm, W, bk, bm,
        _correction(Nk, nk, W, bk),
        _correction(Nm, nm, W, bm),
        kbins, mbins,
        fill_src, fill_mask, bool(window), k0, nr,
    )


def in_window(plan: NufftPlan, x):
    """True where the stencil of k-coordinate ``x`` lies inside a windowed plan's rows: the
    base ``ceil(x nk / 2pi) - W/2`` (computed as :func:`_stencil` does) in
    ``[k0, k0 + nr - W]``."""
    c = jnp.ceil(x * (plan.nk / TWO_PI))
    lo = plan.k0 + plan.W // 2
    return (c >= lo) & (c <= lo + plan.nr - plan.W)


_MAX_CELLS = 2.0**30  # coordinates further from 0 are refused (coord_ok)


def coord_ok(coord, n: int):
    """True where ``coord`` is a position the stencil can use on an axis of ``n`` cells per
    period: finite, and within 2^30 cells of 0, so that its un-wrapped stencil base is an
    exact integer that fits the prepared points' int32. False for NaN and inf."""
    return jnp.abs(coord * (n / TWO_PI)) < _MAX_CELLS


def _rows(plan: NufftPlan, ell):
    """Grid rows of the un-wrapped k indices ``ell``: modulo ``nk``, or (windowed) offset by
    ``k0`` and clamped into the window."""
    if plan.window:
        return jnp.clip(ell - plan.k0, 0, plan.nr - 1)
    return ell % plan.nk


def _stencil_base(coord, n: int, W: int, beta: float):
    """``(ell, weights)``, both ``(Npts, W)``: the un-wrapped grid indices and kernel weights
    of the W-wide ES stencil (``W`` even; odd raises ``ValueError``); see :func:`_stencil`."""
    if W % 2:
        raise ValueError(f"stencil width must be even; got {W}")
    xi = coord * (n / TWO_PI)
    base = jax.lax.stop_gradient(jnp.ceil(xi)).astype(jnp.int64) - W // 2
    off = jnp.arange(W)
    ell = base[:, None] + off[None, :]  # (Npts, W) un-wrapped grid indices
    return ell, _es_kernel(xi[:, None] - ell, beta, W)


def _stencil(coord, n: int, W: int, beta: float):
    """``(idx mod n, weights)``, both ``(Npts, W)``, of the W-wide ES stencil (``W`` even).

    The base is ``stop_gradient``-frozen (locally constant); the weights are smooth in
    ``coord``, so native AD gives the analytic derivative with respect to the point.

    The base is ``ceil(xi) - W/2`` with the grid coordinate ``xi`` a single product.  The
    indices and the weights must use the same base, and a compiler may evaluate a shared
    floating-point expression more than once, fused or reordered differently each time:
    for a point on a grid node (``xi`` an integer), two evaluations of a longer expression
    such as ``coord * n / 2pi - W/2`` can round to either side of the integer and move the
    indices by one cell but not the weights.  One correctly rounded multiply evaluates only
    one way.
    """
    ell, w = _stencil_base(coord, n, W, beta)
    return ell % n, w


def _modes_to_grid(plan: NufftPlan, coeffs):
    """Centered modes ``(Nk, Nm)`` -> the oversampled periodic grid ``(nk, nm)``.

    Deconvolves by the kernel's Fourier transform, places the modes on the oversampled
    grid and inverse-FFTs (unnormalized): ``g[a, b] = sum_{k,m} c[k,m] e^{2 pi i (ka/nk + mb/nm)}``
    with ``c = coeffs / corr``.  Hermitian adjoint: :func:`_grid_to_modes`.
    """
    if plan.fill_src is None:
        raise ValueError("_modes_to_grid builds the periodic grid: the plan is windowed")
    ck, cm = jnp.asarray(plan.corr_k), jnp.asarray(plan.corr_m)
    c = coeffs / ck[:, None] / cm[None, :]
    # A gather by the plan's inverse fill index (a scatter is far slower on GPU)
    C = jnp.where(
        jnp.asarray(plan.fill_mask), c.ravel()[jnp.asarray(plan.fill_src)], 0.0 + 0.0j
    ).reshape(plan.nk, plan.nm)
    return jnp.fft.ifft2(C) * (plan.nk * plan.nm)


def _grid_to_modes(plan: NufftPlan, g):
    """Hermitian adjoint of :func:`_modes_to_grid`: oversampled grid -> centered modes."""
    C = jnp.fft.fft2(g)
    ck, cm = jnp.asarray(plan.corr_k), jnp.asarray(plan.corr_m)
    kb, mb = jnp.asarray(plan.kbins), jnp.asarray(plan.mbins)
    return C[kb[:, None], mb[None, :]] / ck[:, None] / cm[None, :]


def _stencil_sum(wk, wm, gg):
    """``sum_ab wk_a wm_b gg[a, b]`` per point: real weights ``(N, W)``, gathered grid
    values ``(N, W, W)``.

    The weights take the grid's dtype before the product, so a complex grid is multiplied
    once, as complex.  A mixed real-complex ``jnp.multiply`` (JAX >= 0.12.1) splits into
    real and imaginary parts, which gives the gather two consumers; XLA then materializes
    the ``(N, W, W, 2)`` gather indices instead of fusing gather, product and sum.
    """
    w = (wk[:, :, None] * wm[:, None, :]).astype(gg.dtype)
    return jnp.sum(w * gg, axis=(1, 2))


def _interp_points(plan: NufftPlan, g, x, y):
    """Stencil interpolation of the grid ``g`` at the points: ``sum_ab wk_a wm_b g[a, b]``.

    On CPU and CUDA the native kernels when :mod:`jht._backend` selects them and they are
    loaded there, else :func:`_interp_points_jax`; the platform is chosen when the program is
    lowered."""
    if _backend.use_native("the off-grid read", plan, g, x, y):
        from . import _native

        return jax.lax.platform_dependent(
            g, x, y,
            **_native.stencil_branches(lambda g, x, y: _native.read(plan, g, x, y), "stencil_read"),
            default=lambda g, x, y: _interp_points_jax(plan, g, x, y),
        )
    return _interp_points_jax(plan, g, x, y)


def _complex_read(read):
    """Decorator: read a real grid through its complex cast.  XLA's CPU gather of a real grid
    does not fuse into the stencil sum and materializes ``(N, W, W)``; a complex gather
    fuses.  The cast costs one grid-sized temporary."""

    def wrapped(plan, g, *args):
        if jnp.iscomplexobj(g):
            return read(plan, g, *args)
        return jnp.real(read(plan, g.astype(jnp.result_type(g.dtype, jnp.complex64)), *args))

    wrapped.__doc__ = read.__doc__
    return wrapped


@_complex_read
def _interp_points_jax(plan: NufftPlan, g, x, y):
    """:func:`_interp_points` in JAX."""
    ek, wk = _stencil_base(x, plan.nk, plan.W, plan.beta_k)
    lm, wm = _stencil(y, plan.nm, plan.W, plan.beta_m)
    lk = _rows(plan, ek)
    gg = g[lk[:, :, None], lm[:, None, :]]  # (Npts, W, W)
    return _stencil_sum(wk, wm, gg)


_WINDOW_DIMS = jax.lax.ScatterDimensionNumbers(
    update_window_dims=(1, 2), inserted_window_dims=(), scatter_dims_to_operand_dims=(0, 1)
)


def _fold_axis(gp, n: int, axis: int):
    """Fold a padded periodic axis of length ``n + W - 1`` back onto ``0..n-1``."""
    length = gp.shape[axis]
    if length <= 2 * n:  # one wrap: the tail adds onto the head
        head = jax.lax.slice_in_dim(gp, 0, length - n, axis=axis)
        tail = jax.lax.slice_in_dim(gp, n, length, axis=axis)
        rest = jax.lax.slice_in_dim(gp, length - n, n, axis=axis)
        return jnp.concatenate([head + tail, rest], axis=axis)
    reps = -(-length // n)  # W > n (tiny grids): pad to a multiple of n and sum the wraps
    pad = [(0, 0)] * gp.ndim
    pad[axis] = (0, reps * n - length)
    gp = jnp.pad(gp, pad)
    shape = gp.shape[:axis] + (reps, n) + gp.shape[axis + 1 :]
    return gp.reshape(shape).sum(axis=axis)


def _block_starts(plan: NufftPlan, ek0, em0):
    """``(G, 2)`` block starts on the stored grid from un-wrapped stencil bases: the k start
    modulo ``nk`` (periodic) or offset into the window (clamped), the m start modulo ``nm``."""
    sk = jnp.clip(ek0 - plan.k0, 0, plan.nr - plan.W) if plan.window else ek0 % plan.nk
    return jnp.stack([sk, em0 % plan.nm], axis=1)


def _spread_blocks(plan: NufftPlan, blocks, starts):
    """Add ``(G, W, W)`` blocks onto the stored ``(nr, nm)`` grid at ``starts`` (G, 2).

    One window write per block on a grid padded by ``W - 1`` along each periodic axis (so no
    window wraps), then the padding is folded back.  ``starts`` must lie in ``[0, nk) x [0,
    nm)`` (periodic) or ``[0, nr - W] x [0, nm)`` (windowed).
    """
    W = plan.W
    rows = plan.nr if plan.window else plan.nk + W - 1
    gp = jnp.zeros((rows, plan.nm + W - 1), dtype=blocks.dtype)
    gp = jax.lax.scatter_add(
        gp, starts, blocks, _WINDOW_DIMS, mode=jax.lax.GatherScatterMode.PROMISE_IN_BOUNDS
    )
    if not plan.window:
        gp = _fold_axis(gp, plan.nk, 0)
    return _fold_axis(gp, plan.nm, 1)


def _scatter_cells(plan: NufftPlan, blocks, lk, lm):
    """Add per-point ``(N, W, W)`` blocks onto the grid cell by cell (``lk``, ``lm``:
    ``(N, W)`` stored-grid indices).  The spread used off CPU, where its atomic adds are
    faster than the window and grouped forms (``docs/performance.md``)."""
    g = jnp.zeros((plan.nr, plan.nm), dtype=blocks.dtype)
    return g.at[lk[:, :, None], lm[:, None, :]].add(blocks)


def _spread_points(plan: NufftPlan, vals, x, y):
    """Transpose of :func:`_interp_points`: spread point values onto the grid. Real
    ``vals`` give a real grid.

    On CPU and CUDA the native kernels when :mod:`jht._backend` selects them and they are
    loaded there, else :func:`_spread_points_jax`; the platform is chosen when the program is
    lowered."""
    if _backend.use_native("the off-grid spread", plan, vals, x, y):
        from . import _native

        return jax.lax.platform_dependent(
            vals, x, y,
            **_native.stencil_branches(lambda v, x, y: _native.spread(plan, v, x, y),
                                       "stencil_spread"),
            default=lambda v, x, y: _spread_points_jax(plan, v, x, y),
        )
    return _spread_points_jax(plan, vals, x, y)


def _spread_points_jax(plan: NufftPlan, vals, x, y):
    """:func:`_spread_points` in JAX: on CPU one ``(W, W)`` window write per point
    (:func:`_spread_blocks`), elsewhere the per-cell scatter-add (:func:`_scatter_cells`);
    the platform is chosen when the program is lowered, and the two agree to roundoff.
    """
    ek, wk = _stencil_base(x, plan.nk, plan.W, plan.beta_k)
    em, wm = _stencil_base(y, plan.nm, plan.W, plan.beta_m)
    vals = jnp.asarray(vals)
    blocks = (wk[:, :, None] * wm[:, None, :]) * vals[:, None, None]
    return jax.lax.platform_dependent(
        blocks, ek, em,
        cpu=lambda b, k, m: _spread_blocks(plan, b, _block_starts(plan, k[:, 0], m[:, 0])),
        default=lambda b, k, m: _scatter_cells(plan, b, _rows(plan, k), m % plan.nm),
    )


def nufft2d2(plan: NufftPlan, coeffs, x, y):
    """Type-2: ``f_j = sum_{k,m} coeffs[k,m] exp(i(k x_j + m y_j))`` on a periodic plan.

    ``coeffs`` (Nk, Nm) complex (centered modes); ``x, y`` (Npts,) on ``[0,2pi)``.
    """
    return _interp_points(plan, _modes_to_grid(plan, coeffs), x, y)


def nufft2d1(plan: NufftPlan, vals, x, y):
    """Type-1: ``coeffs[k,m] = sum_j vals_j exp(-i(k x_j + m y_j))``, the transpose of type-2."""
    return _grid_to_modes(plan, _spread_points(plan, vals, x, y))


# --------------------------------------------------------------------------- #
# prepared point sets: stencil bases fixed on the host, points grouped by base cell
# --------------------------------------------------------------------------- #
@jax.tree_util.register_pytree_node_class
class PreparedPoints:
    """A point set prepared for one NUFFT grid (see :func:`jht.prepare_points`).

    Array leaves (passed to compiled code as arguments, never baked in as constants):

    * ``base`` ``(N, 2)`` int32: each point's un-wrapped stencil base on the (k, m)
      axes, ``ceil(coord * n / 2pi) - W/2``;
    * ``buckets``: a tuple of ``(slots (G, K) int32, starts (G, 2) int32)``, one per
      group size ``K``.  A group is up to ``K`` points sharing one base cell; ``slots``
      index the points (``N`` pads a short group: it addresses an appended zero row),
      ``starts`` is the cell on the stored grid (:func:`_block_starts`);
    * ``wk``, ``wm`` ``(N, W)`` float64 kernel weights, or ``None`` unless stored;
    * ``tile_order`` ``(N,)`` int32 and ``tile_start`` ``(ntiles + 1,)`` int32: the points
      in order of their :data:`CUDA_TILE` x :data:`CUDA_TILE` tile of the stored grid
      (the CUDA stencil kernels' sort, done once here) and each tile's first point.

    Static: ``plan_key = (Nk, Nm, eps, window)`` of the :func:`nufft_plan` it was prepared
    for, and ``npts``.
    """

    def __init__(self, base, buckets, wk, wm, tile_order, tile_start, *,
                 plan_key: tuple[int, int, float, bool], npts: int):
        self.base, self.buckets, self.wk, self.wm = base, buckets, wk, wm
        self.tile_order, self.tile_start = tile_order, tile_start
        self.plan_key, self.npts = plan_key, npts

    @property
    def plan(self) -> NufftPlan:
        return nufft_plan(*self.plan_key)

    @property
    def stores_weights(self) -> bool:
        return self.wk is not None

    def tree_flatten(self):
        return ((self.base, self.buckets, self.wk, self.wm, self.tile_order, self.tile_start),
                (self.plan_key, self.npts))

    @classmethod
    def tree_unflatten(cls, aux, children):
        plan_key, npts = aux
        return cls(*children, plan_key=plan_key, npts=npts)

    def __repr__(self) -> str:
        sizes = ", ".join(f"{s.shape[0]}x{s.shape[1]}" for s, _ in self.buckets)
        pl = self.plan
        return (f"PreparedPoints(npts={self.npts}, grid={pl.nk}x{pl.nm}, W={pl.W}, "
                f"groups=[{sizes}], stored_weights={self.stores_weights})")


def _group_cells(cell: np.ndarray, k_max: int):
    """Host-side grouping of points by cell id: ``[(K, slots (G, K), first_point (G,))]``.

    Each cell's run (stable order) is cut into chunks of at most ``k_max`` points; a chunk
    of ``r`` points goes to the bucket ``K = min(next_pow2(r), k_max)``, so padding is
    below 2x at any density.  Slots are padded with ``N``.
    """
    n = cell.size
    order = np.argsort(cell, kind="stable")
    sc = cell[order]
    first = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
    run = np.diff(np.r_[first, n])
    rank = np.arange(n) - np.repeat(first, run)
    chunk_of_cell = rank // k_max
    pos = rank % k_max
    new_chunk = pos == 0
    chunk = np.cumsum(new_chunk) - 1  # global chunk id per sorted point
    chunk_size = np.minimum(k_max, np.repeat(run, run) - chunk_of_cell * k_max)[new_chunk]
    chunk_k = np.minimum(k_max, 1 << np.ceil(np.log2(chunk_size)).astype(np.int64))
    out = []
    for K in np.unique(chunk_k):
        sel = np.flatnonzero(chunk_k == K)
        local = np.full(chunk_k.size, -1, dtype=np.int64)
        local[sel] = np.arange(sel.size)
        in_b = local[chunk] >= 0
        slots = np.full((sel.size, int(K)), n, dtype=np.int32)
        slots[local[chunk[in_b]], pos[in_b]] = order[in_b]
        out.append((int(K), slots, slots[:, 0]))
    return out


def prepare_points_plan(
    plan_key: tuple, x, y, *, group_size: int, store_weights: bool
) -> PreparedPoints:
    """Prepare points ``x, y`` (torus coordinates) for ``nufft_plan(*plan_key)``, on the
    host.  Raises ``ValueError`` for ``group_size < 1``, a non-finite coordinate or one
    beyond 2^30 cells, and on a windowed plan a k stencil outside the window."""
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1; got {group_size}")
    plan = nufft_plan(*plan_key)
    W = plan.W
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    for name, c, n in (("x", x, plan.nk), ("y", y, plan.nm)):
        bad = ~(np.abs(c * (n / TWO_PI)) < _MAX_CELLS)
        if np.any(bad):
            raise ValueError(f"{int(np.sum(bad))} of {c.size} points have a non-finite {name} "
                             "coordinate or one beyond 2^30 grid cells from 0")
    # The same correctly rounded product as _stencil: the in-call weights use this base.
    bk = np.ceil(x * (plan.nk / TWO_PI)).astype(np.int64) - W // 2
    bm = np.ceil(y * (plan.nm / TWO_PI)).astype(np.int64) - W // 2
    if plan.window:
        sk = bk - plan.k0
        bad = (sk < 0) | (sk > plan.nr - W)
        if np.any(bad):
            raise ValueError(f"{int(np.sum(bad))} of {x.size} points have a k stencil outside "
                             f"the grid window (x outside (-2, nk/2 + 1] cells)")
    else:
        sk = bk % plan.nk
    sm = bm % plan.nm
    buckets = tuple(
        (jnp.asarray(slots), jnp.asarray(np.stack([sk[p], sm[p]], axis=1).astype(np.int32)))
        for _, slots, p in _group_cells(sk * plan.nm + sm, group_size)
    )
    base = jnp.asarray(np.stack([bk, bm], axis=1).astype(np.int32))
    tile_order, tile_start = _tile_order(sk, sm, plan.nr, plan.nm)
    wk = wm = None
    if store_weights:
        weights = jax.jit(_weights_from_base, static_argnums=(2, 3, 4))
        wk = weights(jnp.asarray(x), base[:, 0], plan.nk, W, plan.beta_k)
        wm = weights(jnp.asarray(y), base[:, 1], plan.nm, W, plan.beta_m)
    return PreparedPoints(base, buckets, wk, wm, jnp.asarray(tile_order), jnp.asarray(tile_start),
                          plan_key=plan_key, npts=x.size)


CUDA_TILE = 32  # tile edge of the CUDA stencil kernels' point order (kTile, native/cuda/offgrid.cu)


def _tile_order(sk, sm, nr: int, nm: int):
    """The CUDA stencil kernels' point order, on the host: points stably sorted by the
    :data:`CUDA_TILE` tile of their stencil base ``(sk, sm)`` on the stored grid, and each
    tile's first point, ``((N,), (ntiles + 1,))`` int32. The kernels check the tile size
    against the grid and read a point in the wrong tile directly, so a mismatch costs speed
    only."""
    ntm = -(-nm // CUDA_TILE)
    ntiles = -(-nr // CUDA_TILE) * ntm
    key = (sk // CUDA_TILE) * ntm + sm // CUDA_TILE
    order = np.argsort(key, kind="stable").astype(np.int32)
    start = np.zeros(ntiles + 1, np.int64)
    np.cumsum(np.bincount(key, minlength=ntiles), out=start[1:])
    return order, start.astype(np.int32)


def _weights_from_base(coord, base, n: int, W: int, beta: float):
    """``(N, W)`` kernel weights at the given (prepared) un-wrapped stencil bases."""
    xi = coord * (n / TWO_PI)
    ell = base[:, None].astype(jnp.int64) + jnp.arange(W)[None, :]
    return _es_kernel(xi[:, None] - ell, beta, W)


def _in_prepared_cell(coord, base, n: int, W: int):
    """True where ``coord`` still lies in the cell its base was prepared for.

    The prepared stencil covers ``base .. base + W - 1``; it is the exact stencil iff
    ``xi - base - W/2`` is in ``[-1, 0]`` (at either end the dropped tap has zero weight).
    The bounds are widened by a few ulps of ``xi``: a compiled program may round ``xi``
    differently from the host (fused multiply-add), so a point on a grid node can land
    just outside.  A point that close to the boundary drops at most a tap of weight
    ``~psi(W/2) = e^-beta``, the same as :func:`_es_kernel` already discards.
    """
    xi = coord * (n / TWO_PI)
    d = xi - (base.astype(coord.dtype) + W // 2)
    tol = 8.0 * jnp.finfo(coord.dtype).eps * (jnp.abs(xi) + W)
    return (d >= -1.0 - tol) & (d <= tol)


@_complex_read
def _interp_prepared(plan: NufftPlan, g, wk, wm, base):
    """:func:`_interp_points` with the stencil bases and weights supplied."""
    off = jnp.arange(plan.W)
    lk = _rows(plan, base[:, 0, None] + off[None, :])
    lm = (base[:, 1, None] + off[None, :]) % plan.nm
    gg = g[lk[:, :, None], lm[:, None, :]]
    return _stencil_sum(wk, wm, gg)


def _spread_grouped(plan: NufftPlan, vals, wk, wm, buckets):
    """Transpose of :func:`_interp_prepared`, one block write per group of points.

    Per group, ``block[a, b] = sum_k v_k wk_k[a] wm_k[b]`` (an elementwise product then a
    reduction, which XLA parallelizes over the cores); all blocks then go through one
    :func:`_spread_blocks`.
    """
    W = plan.W
    vals = jnp.asarray(vals)
    dtype = jnp.result_type(vals, wk)
    if not buckets:
        return jnp.zeros((plan.nr, plan.nm), dtype=dtype)
    A = jnp.concatenate([wk * vals[:, None], jnp.zeros((1, W), dtype)])
    M = jnp.concatenate([wm, jnp.zeros((1, W), wm.dtype)])
    blocks = [jnp.sum(A[s][:, :, :, None] * M[s][:, :, None, :], axis=1) for s, _ in buckets]
    starts = [st for _, st in buckets]
    return _spread_blocks(plan, jnp.concatenate(blocks), jnp.concatenate(starts))


def _spread_prepared_cells(plan: NufftPlan, vals, wk, wm, base):
    """Transpose of :func:`_interp_prepared` by the per-cell scatter-add (off CPU)."""
    off = jnp.arange(plan.W)
    lk = _rows(plan, base[:, 0, None] + off[None, :])
    lm = (base[:, 1, None] + off[None, :]) % plan.nm
    blocks = (wk[:, :, None] * wm[:, None, :]) * jnp.asarray(vals)[:, None, None]
    return _scatter_cells(plan, blocks, lk, lm)


def _spread_prepared(plan: NufftPlan, vals, wk, wm, base, buckets):
    """Transpose of :func:`_interp_prepared`: the grouped spread on CPU
    (:func:`_spread_grouped`), the per-cell scatter-add elsewhere
    (:func:`_spread_prepared_cells`), chosen when the program is lowered."""
    return jax.lax.platform_dependent(
        jnp.asarray(vals), wk, wm, base, buckets,
        cpu=lambda v, a, b, _base, bk: _spread_grouped(plan, v, a, b, bk),
        default=lambda v, a, b, bs, _bk: _spread_prepared_cells(plan, v, a, b, bs),
    )
