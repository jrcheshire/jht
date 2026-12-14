"""Check and time the native CPU off-grid kernels (``jht._native``) against the JAX path.

    pixi run build-native
    pixi run python scripts/bench_native.py [--lmax 256] [--eps 1e-10]

Per point set (uniform on the torus; random in a band in x, as a small patch; a
time-ordered scan; points on grid nodes), 2^20 and 2^22 points, real and complex grids:
native vs JAX read and spread (max |difference| / max |JAX|; JAX at 2^20 only), the
transpose identity <read(g), v> = <g, spread(v)>, bitwise repeatability of the spread, and
best-of steady-state times, on the periodic grid. Then times ducc0's whole off-grid
transform at 2^22 points as the reference, and prints ``all checks pass`` or the failures
against the 1e-13 gate.
"""

import argparse
import os
import time

import ducc0
import jax
import jax.numpy as jnp
import numpy as np

from jht import _native, _nufft, offgrid

jax.config.update("jax_enable_x64", True)

TOL = 1e-13


def best(f, *args, reps=5):
    jax.block_until_ready(f(*args))
    t = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        t = min(t, time.perf_counter() - t0)
    return t


def points(kind, n, plan, rng):
    if kind == "uniform":
        return rng.uniform(0, 2 * np.pi, n), rng.uniform(0, 2 * np.pi, n)
    if kind == "band":
        return rng.uniform(2.3, 2.9, n), rng.uniform(0, 2 * np.pi, n)
    if kind == "scan":  # time-ordered sweeps: 1 rad back and forth, slow drift across
        i = np.arange(n)
        sweep = np.abs((i / 4000.0) % 2.0 - 1.0)
        return 2.3 + 0.6 * i / n, 2.0 + sweep
    i, j = rng.integers(0, plan.nk, n), rng.integers(0, plan.nm, n)
    return i * (2 * np.pi / plan.nk), j * (2 * np.pi / plan.nm)


def rel(a, b):
    return float(jnp.max(jnp.abs(a - b)) / jnp.max(jnp.abs(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmax", type=int, default=256)
    ap.add_argument("--eps", type=float, default=1e-10)
    a = ap.parse_args()
    assert _native.available(), "build the library first: pixi run bash native/build.sh"
    p = offgrid._prepare(a.lmax, 0, a.eps)
    plan = _nufft.nufft_plan(p.ntheta_d, 2 * a.lmax + 1, a.eps)  # the periodic grid
    print(f"jax {jax.__version__}  lmax {a.lmax}  grid {plan.nk}x{plan.nm}  W {plan.W}  "
          f"cpus {os.cpu_count()}  gate {TOL:g}")
    rng = np.random.default_rng(1)
    g_r = jnp.asarray(rng.standard_normal((plan.nk, plan.nm)))
    g_c = g_r + 1j * jnp.asarray(rng.standard_normal((plan.nk, plan.nm)))

    j_read = jax.jit(lambda g, x, y: _nufft._interp_points_jax(plan, g, x, y))
    j_spread = jax.jit(lambda v, x, y: _nufft._spread_points_jax(plan, v, x, y))
    n_read = jax.jit(lambda g, x, y: _native.read(plan, g, x, y))
    n_spread = jax.jit(lambda v, x, y: _native.spread(plan, v, x, y))

    failed = []
    print(f"{'points':<8} {'grid':<8} {'N':>8} | {'read':>8} {'spread':>8} {'adjoint':>8} "
          f"{'repeat':>6} | {'JAX rd':>8} {'nat rd':>8} {'JAX sp':>8} {'nat sp':>8}  (s)")
    for kind in ("uniform", "band", "scan", "nodes"):
        for n in (1 << 20, 1 << 22):
            x, y = (jnp.asarray(c) for c in points(kind, n, plan, rng))
            for label, g in (("real", g_r), ("complex", g_c)):
                v = jnp.asarray(rng.standard_normal(n))
                if label == "complex":
                    v = v + 1j * jnp.asarray(rng.standard_normal(n))
                f_n, s_n = n_read(g, x, y), n_spread(v, x, y)
                # The spread is the plain (bilinear) transpose of the read; the scale of
                # the identity's rounding is sum |v f|, not |<v, f>| (which cancels).
                lhs, rhs = jnp.sum(v * f_n), jnp.sum(s_n * g)
                adj = float(jnp.abs(lhs - rhs) / jnp.sum(jnp.abs(v) * jnp.abs(f_n)))
                rep = bool(jnp.all(n_spread(v, x, y) == s_n))
                t_nr, t_ns = best(n_read, g, x, y), best(n_spread, v, x, y)
                if n <= 1 << 20:  # the JAX spread materializes (N, W, W) blocks
                    e_r, e_s = rel(f_n, j_read(g, x, y)), rel(s_n, j_spread(v, x, y))
                    t_jr, t_js = best(j_read, g, x, y), best(j_spread, v, x, y)
                    errs = f"{e_r:8.1e} {e_s:8.1e}"
                    jt = (f"{t_jr:8.3f}", f"{t_js:8.3f}")
                    if max(e_r, e_s) > TOL:
                        failed.append((kind, label, n, e_r, e_s))
                else:
                    errs, jt = f"{'-':>8} {'-':>8}", (f"{'-':>8}", f"{'-':>8}")
                if adj > TOL or not rep:
                    failed.append((kind, label, n, "adjoint/repeat", adj, rep))
                print(f"{kind:<8} {label:<8} {n:>8} | {errs} {adj:8.1e} {str(rep):>6} | "
                      f"{jt[0]} {t_nr:8.3f} {jt[1]} {t_ns:8.3f}", flush=True)

    # Reference: ducc0's whole off-grid transform (its own grid synthesis included).
    n = 1 << 22
    x, y = points("uniform", n, plan, rng)
    loc = np.stack([np.arccos(np.cos(x)), y], axis=1)
    nalm = (a.lmax + 1) * (a.lmax + 2) // 2
    alm = (rng.standard_normal((1, nalm)) + 1j * rng.standard_normal((1, nalm)))
    alm[:, : a.lmax + 1] = alm[:, : a.lmax + 1].real
    for nt in (1, os.cpu_count()):
        def syn():
            return ducc0.sht.synthesis_general(alm=alm, loc=loc, spin=0, lmax=a.lmax,
                                               epsilon=a.eps, nthreads=nt)
        m = syn()

        def adj():
            return ducc0.sht.adjoint_synthesis_general(map=m, loc=loc, spin=0, lmax=a.lmax,
                                                       epsilon=a.eps, nthreads=nt)
        print(f"ducc0 spin 0, 2^22 uniform, {nt:>2} threads: synthesis {best(syn):.3f} s, "
              f"adjoint {best(adj):.3f} s")
    print("FAILED: " + repr(failed) if failed else "all checks pass")


if __name__ == "__main__":
    main()
