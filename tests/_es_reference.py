"""Reference ES kernel and stencil-read derivative for the off-grid tests, in NumPy."""

import numpy as np

TWO_PI = 2.0 * np.pi


def es_exact(t, beta, W, derivative=False):
    """The ES kernel (or d/dt) with 1 - z^2 = a (2 - a), a = 2 (W/2 - |t|) / W: accurate up
    to the support edge, where the derivative is singular."""
    a = 2.0 * (W / 2 - np.abs(t)) / W
    inside = a > 0
    q = np.where(inside, a * (2.0 - a), 1.0)
    psi = np.exp(beta * (np.sqrt(q) - 1.0))
    if derivative:
        psi = -np.sign(t) * psi * beta * (1.0 - a) / np.sqrt(q) * (2.0 / W)
    return np.where(inside, psi, 0.0)


def read_dx(plan, g, x, y):
    """d/dx of the stencil read of grid ``g`` at the points, from :func:`es_exact`."""
    W = plan.W
    out = np.zeros(np.shape(x), dtype=np.asarray(g).dtype)
    for i, (xi, yi) in enumerate(zip(np.asarray(x), np.asarray(y), strict=True)):
        uk, um = xi * (plan.nk / TWO_PI), yi * (plan.nm / TWO_PI)
        bk, bm = int(np.ceil(uk)) - W // 2, int(np.ceil(um)) - W // 2
        tk = uk - (bk + np.arange(W)).astype(float)  # rounded as jht rounds t
        tm = um - (bm + np.arange(W)).astype(float)
        dk = es_exact(tk, plan.beta_k, W, derivative=True) * (plan.nk / TWO_PI)
        wm = es_exact(tm, plan.beta_m, W)
        patch = np.asarray(g)[np.ix_((bk + np.arange(W)) % plan.nk, (bm + np.arange(W)) % plan.nm)]
        out[i] = dk @ patch @ wm
    return out


def near_edge_points(plan, n, rng):
    """Grid nodes on the first axis and their 1-2 ulp neighbours (an edge tap next to the
    support edge), random on the second."""
    nodes = TWO_PI * rng.integers(0, plan.nk, n) / plan.nk
    up = np.nextafter(nodes, 10.0)
    x = np.concatenate([nodes, up, np.nextafter(up, 10.0), np.nextafter(nodes, -10.0)])
    return x, rng.uniform(0.0, TWO_PI, x.size)
