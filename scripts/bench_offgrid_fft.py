"""Time the off-grid stage's FFTs in XLA against pocketfft (scipy.fft) and ducc0 (CPU).

    pixi run python scripts/bench_offgrid_fft.py [--threads 1] [--lmax 512 1000 2000]
        [--spin 2] [--reps 10] [--out results.jsonl]

Per ``lmax`` (grids of ``offgrid._prepare(lmax, spin, 1e-10)``): the DFS theta FFT
(``(ntheta_d, 2 lmax + 1)`` complex, along theta; ``offgrid._coeffs_to_Fkm`` and its
adjoint) and the oversampled NUFFT grid FFT (``(nk, nm)`` complex, 2-D;
``_nufft._modes_to_grid`` / ``_grid_to_modes``), each forward and inverse, by
``jnp.fft`` under ``jax.jit``, ``scipy.fft`` (pocketfft, the library the native ring stage
vendors) and ``ducc0.fft.c2c``; best-of steady-state times, the largest relative
difference from XLA, and the whole point-independent stage (``sky_to_grid`` /
``grid_to_sky``) for scale. ``--threads N`` as in ``bench_legendre.py`` (XLA: only ``N =
1`` is enforced); fixed per process.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=0, choices=[0, 1], help="0 = all cores")
    ap.add_argument("--lmax", nargs="+", type=int, default=[512, 1000, 2000])
    ap.add_argument("--spin", type=int, default=2)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--out", default=None, help="append one JSON line per lmax")
    return ap.parse_args()


A = _args()
if A.threads == 1:  # before JAX starts its CPU client
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_cpu_multi_thread_eigen=false"
    os.environ["JHT_NATIVE_THREADS"] = "1"

import ducc0  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import scipy.fft  # noqa: E402

import jht  # noqa: E402
from jht import healpix, offgrid  # noqa: E402


def best(f, *args, reps):
    jax.block_until_ready(f(*args))
    t = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        t = min(t, time.perf_counter() - t0)
    return t


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def run(lmax, rng):
    nth = A.threads or os.cpu_count()
    p = offgrid._prepare(lmax, A.spin, 1e-10)
    nk, nm = p.nplan.nk, p.nplan.nm
    D = rng.standard_normal((p.ntheta_d, 2 * lmax + 1)) + 1j * rng.standard_normal(
        (p.ntheta_d, 2 * lmax + 1))
    G = rng.standard_normal((nk, nm)) + 1j * rng.standard_normal((nk, nm))
    Dj, Gj = jnp.asarray(D), jnp.asarray(G)
    out = dict(lmax=lmax, spin=A.spin, threads=nth, dfs=[p.ntheta_d, 2 * lmax + 1],
               grid=[nk, nm], backend=jht.get_backend())
    cases = {  # name: (xla fn, xla arg, scipy fn, ducc fn, numpy arg)
        "dfs_fwd": (lambda a: jnp.fft.fft(a, axis=0), Dj,
                    lambda: scipy.fft.fft(D, axis=0, workers=nth),
                    lambda: ducc0.fft.c2c(D, axes=(0,), forward=True, nthreads=nth)),
        "dfs_inv": (lambda a: jnp.fft.ifft(a, axis=0), Dj,
                    lambda: scipy.fft.ifft(D, axis=0, workers=nth),
                    lambda: ducc0.fft.c2c(D, axes=(0,), forward=False, inorm=2, nthreads=nth)),
        "grid_fwd": (jnp.fft.fft2, Gj,
                     lambda: scipy.fft.fft2(G, workers=nth),
                     lambda: ducc0.fft.c2c(G, axes=(0, 1), forward=True, nthreads=nth)),
        "grid_inv": (jnp.fft.ifft2, Gj,
                     lambda: scipy.fft.ifft2(G, workers=nth),
                     lambda: ducc0.fft.c2c(G, axes=(0, 1), forward=False, inorm=2, nthreads=nth)),
    }
    for name, (xf, xa, sf, df) in cases.items():
        xj = jax.jit(xf)
        ref = np.asarray(xj(xa))
        out[name + "_xla_s"] = best(xj, xa, reps=A.reps)
        out[name + "_pocketfft_s"] = best(sf, reps=A.reps)
        out[name + "_ducc_s"] = best(df, reps=A.reps)
        out[name + "_pocketfft_vs_xla"] = rel(sf(), ref)
        out[name + "_ducc_vs_xla"] = rel(df(), ref)
    # the whole point-independent stage, for scale
    ncomp = 1 if A.spin == 0 else 2
    alm = rng.standard_normal((ncomp, healpix.alm_size(lmax))) + 0j
    alm = jnp.asarray(alm[0] if A.spin == 0 else alm)
    s2g = jax.jit(lambda a: offgrid.sky_to_grid(a, spin=A.spin, lmax=lmax))
    grid = s2g(alm)
    g2s = jax.jit(lambda g: offgrid.grid_to_sky(g, spin=A.spin, lmax=lmax))
    out["sky_to_grid_s"] = best(s2g, alm, reps=A.reps)
    out["grid_to_sky_s"] = best(g2s, grid, reps=A.reps)
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**30 if sys.platform == "darwin" else 2**20)
    return out


def main():
    rng = np.random.default_rng(0)
    for lmax in A.lmax:
        r = run(lmax, rng)
        print(f"lmax {lmax:5d} spin {r['spin']} thr {r['threads']:2d} [{r['backend']}]  "
              f"DFS {r['dfs'][0]}x{r['dfs'][1]}  grid {r['grid'][0]}x{r['grid'][1]}")
        for name in ("dfs_fwd", "dfs_inv", "grid_fwd", "grid_inv"):
            print(f"  {name:8s}  xla {1e3 * r[name + '_xla_s']:8.2f}  pocketfft "
                  f"{1e3 * r[name + '_pocketfft_s']:8.2f}  ducc0 {1e3 * r[name + '_ducc_s']:8.2f} ms"
                  f"  (vs xla {r[name + '_pocketfft_vs_xla']:.1e} / {r[name + '_ducc_vs_xla']:.1e})")
        print(f"  stage     sky_to_grid {1e3 * r['sky_to_grid_s']:8.2f}  grid_to_sky "
              f"{1e3 * r['grid_to_sky_s']:8.2f} ms  | RSS {r['peak_rss_gb']:.2f} GB", flush=True)
        if A.out:
            with open(A.out, "a") as f:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
