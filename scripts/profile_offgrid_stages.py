"""Per-stage times of jht's off-grid transforms on the default device (CPU or GPU).

    pixi run python scripts/profile_offgrid_stages.py [--threads 1] [--lmax 1000 2000]
        [--spins 0 2] [--npts 1000000 ...] [--backend auto] [--reps 5] [--out results.jsonl]

Per ``(lmax, spin, npts)``, best-of steady-state times of each stage, jitted on its own (the
points are arguments of the compiled calls):

* ``legendre`` -- alm -> the half-grid Legendre output (``offgrid._alm_to_legs``: tri -> dense
  channels and the contraction), and its transpose ``legendre_adj``;
* ``grid`` -- Legendre output -> the oversampled grid (``offgrid._legs_to_grid``: the theta
  and phi passes), and ``grid_adj``;
* ``read`` / ``spread`` -- the stencil read of the grid at ``npts`` uniform points and its
  transpose;
* ``sky_to_grid`` / ``grid_to_sky`` and ``synthesis_general`` / ``adjoint`` whole, for scale.

Prints the times per case (ms), the peak host RSS and the device's peak memory in use so far
(where reported); ``--out`` appends one JSON line per case. ``--threads N`` as in
``bench_legendre.py`` (XLA: only ``N = 1`` is enforced; CPU); fixed per process.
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
    ap.add_argument("--lmax", nargs="+", type=int, default=[1000, 2000])
    ap.add_argument("--spins", nargs="+", type=int, default=[0, 2])
    ap.add_argument("--npts", nargs="+", type=int, default=[1_000_000])
    ap.add_argument("--backend", default="auto", choices=["auto", "jax", "native"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=None, help="append one JSON line per case")
    return ap.parse_args()


A = _args()
if A.threads == 1:  # before JAX starts its CPU client
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_cpu_multi_thread_eigen=false"
    os.environ["JHT_NATIVE_THREADS"] = "1"

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import jht  # noqa: E402
from jht import _nufft, healpix, offgrid  # noqa: E402

EPS = 1e-10


def best(f, *args, reps):
    jax.block_until_ready(f(*args))
    t = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        t = min(t, time.perf_counter() - t0)
    return t


def run(lmax, spin, npts, rng):
    p = offgrid._prepare(lmax, spin, EPS)
    plan = p.nplan
    ncomp = 1 if spin == 0 else 2
    alm = rng.standard_normal((ncomp, healpix.alm_size(lmax))) + 1j * rng.standard_normal(
        (ncomp, healpix.alm_size(lmax)))
    alm = jnp.asarray(alm[0] if spin == 0 else alm)
    th = np.arccos(rng.uniform(-1, 1, npts))
    loc = jnp.asarray(np.stack([th, rng.uniform(0, 2 * np.pi, npts)], 1))
    field = jnp.asarray(rng.standard_normal((ncomp, npts)))
    field = field[0] if spin == 0 else field
    vals = field if spin == 0 else field[0] + 1j * field[1]

    legs = jax.jit(lambda a: offgrid._alm_to_legs(p, a))(alm)
    grid = jax.jit(lambda v: offgrid._legs_to_grid(p, v))(legs)
    stages = {
        "legendre": (lambda a: offgrid._alm_to_legs(p, a), (alm,)),
        "grid": (lambda v: offgrid._legs_to_grid(p, v), (legs,)),
        "read": (lambda g, loc: _nufft._interp_points(plan, g, loc[:, 0], loc[:, 1]), (grid, loc)),
        "spread": (lambda v, loc: _nufft._spread_points(plan, v, loc[:, 0], loc[:, 1]),
                   (vals, loc)),
        "grid_adj": (lambda g: offgrid._grid_to_legs(p, g), (grid,)),
        "legendre_adj": (lambda v: offgrid._legs_to_alm(p, v), (legs,)),
        "sky_to_grid": (lambda a: offgrid.sky_to_grid(a, spin=spin, lmax=lmax), (alm,)),
        "grid_to_sky": (lambda g: offgrid.grid_to_sky(g, spin=spin, lmax=lmax), (grid,)),
        "synthesis": (lambda a, loc: offgrid.synthesis_general(a, loc, spin=spin, lmax=lmax),
                      (alm, loc)),
        "adjoint": (lambda f, loc: offgrid.adjoint_synthesis_general(f, loc, spin=spin, lmax=lmax),
                    (field, loc)),
    }
    dev = jax.devices()[0]
    out = dict(lmax=lmax, spin=spin, npts=npts, threads=A.threads or os.cpu_count(),
               backend=jht.get_backend(), grid=[plan.nr, plan.nm], device=dev.device_kind,
               platform=dev.platform)
    for name, (f, args) in stages.items():
        out[name + "_s"] = best(jax.jit(f), *args, reps=A.reps)
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**30 if sys.platform == "darwin" else 2**20)
    out["device_peak_gb"] = (dev.memory_stats() or {}).get("peak_bytes_in_use", 0) / 1e9
    return out


def main():
    jht.set_backend(A.backend)
    rng = np.random.default_rng(0)
    for lmax in A.lmax:
        for spin in A.spins:
            for npts in A.npts:
                r = run(lmax, spin, npts, rng)
                print(f"lmax {lmax:5d} spin {spin} thr {r['threads']:2d} [{r['backend']}] "
                      f"{r['device']} grid {r['grid'][0]}x{r['grid'][1]} npts {r['npts']}")
                for name in ("legendre", "grid", "read", "spread", "grid_adj", "legendre_adj",
                             "sky_to_grid", "grid_to_sky", "synthesis", "adjoint"):
                    print(f"  {name:14s} {1e3 * r[name + '_s']:9.2f} ms")
                print(f"  peak RSS {r['peak_rss_gb']:.2f} GB, device peak {r['device_peak_gb']:.2f} GB",
                      flush=True)
                if A.out:
                    with open(A.out, "a") as f:
                        f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
