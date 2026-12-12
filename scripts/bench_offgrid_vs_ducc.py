"""Time jht's off-grid transforms against ducc0's at the same points and thread count (CPU).

    pixi run python scripts/bench_offgrid_vs_ducc.py [--threads 1] [--lmax 1000 2000]
        [--npts 100000 1000000 10000000] [--spins 0 2] [--reps 3] [--out results.jsonl]

Per ``(lmax, npts, spin)``: best-of steady-state time of ``jht.synthesis_general`` /
``adjoint_synthesis_general`` (jitted, points as an argument) and of ducc0's
``synthesis_general`` / ``adjoint_synthesis_general`` at ``epsilon = 1e-10``, uniform random
points on the sphere; the largest relative difference of the two forwards, and the process
peak RSS. ``--threads N`` as in ``bench_legendre.py`` (XLA: only ``N = 1`` is
enforced); fixed per process.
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
    ap.add_argument("--npts", nargs="+", type=int, default=[100_000, 1_000_000, 10_000_000])
    ap.add_argument("--spins", nargs="+", type=int, default=[0, 2])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None, help="append one JSON line per case")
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

import jht  # noqa: E402
from jht import healpix  # noqa: E402

EPS = 1e-10


def best(f, *args, reps):
    jax.block_until_ready(f(*args))
    t = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        t = min(t, time.perf_counter() - t0)
    return t


def run(lmax, npts, spin, rng):
    nth = A.threads or os.cpu_count()
    ncomp = 1 if spin == 0 else 2
    n = healpix.alm_size(lmax)
    alm = rng.standard_normal((ncomp, n)) + 1j * rng.standard_normal((ncomp, n))
    alm[:, : lmax + 1] = alm[:, : lmax + 1].real
    loc = np.stack([np.arccos(rng.uniform(-1, 1, npts)), rng.uniform(0, 2 * np.pi, npts)], 1)
    field = rng.standard_normal((ncomp, npts))

    a_j = jnp.asarray(alm[0] if spin == 0 else alm)
    v_j = jnp.asarray(field[0] if spin == 0 else field)
    loc_j = jnp.asarray(loc)
    syn = jax.jit(lambda a, L: jht.synthesis_general(a, L, spin=spin, lmax=lmax, epsilon=EPS))
    adj = jax.jit(lambda v, L: jht.adjoint_synthesis_general(v, L, spin=spin, lmax=lmax, epsilon=EPS))

    def dsyn():
        return ducc0.sht.experimental.synthesis_general(
            alm=alm, spin=spin, lmax=lmax, loc=loc, epsilon=EPS, nthreads=nth)

    def dadj():
        return ducc0.sht.experimental.adjoint_synthesis_general(
            map=field, spin=spin, lmax=lmax, loc=loc, epsilon=EPS, nthreads=nth)

    out = dict(lmax=lmax, npts=npts, spin=spin, threads=nth, backend=jht.get_backend())
    out["jht_synth_s"] = best(syn, a_j, loc_j, reps=A.reps)
    out["jht_adjoint_s"] = best(adj, v_j, loc_j, reps=A.reps)
    out["ducc_synth_s"] = best(dsyn, reps=A.reps)
    out["ducc_adjoint_s"] = best(dadj, reps=A.reps)
    f_j = np.asarray(syn(a_j, loc_j)).reshape(ncomp, npts)
    f_d = dsyn()
    out["synth_vs_ducc"] = float(np.max(np.abs(f_j - f_d)) / np.max(np.abs(f_d)))
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**30 if sys.platform == "darwin" else 2**20)
    return out


def main():
    rng = np.random.default_rng(0)
    for lmax in A.lmax:
        for npts in A.npts:
            for spin in A.spins:
                r = run(lmax, npts, spin, rng)
                print(f"lmax {lmax:5d} npts {npts:9d} spin {spin} thr {r['threads']:2d} "
                      f"[{r['backend']}]  jht synth {1e3 * r['jht_synth_s']:9.1f} adj "
                      f"{1e3 * r['jht_adjoint_s']:9.1f} ms | ducc synth {1e3 * r['ducc_synth_s']:9.1f} "
                      f"adj {1e3 * r['ducc_adjoint_s']:9.1f} ms | ratio "
                      f"{r['jht_synth_s'] / r['ducc_synth_s']:5.2f} / "
                      f"{r['jht_adjoint_s'] / r['ducc_adjoint_s']:5.2f} | vs ducc "
                      f"{r['synth_vs_ducc']:.1e} | RSS {r['peak_rss_gb']:.2f} GB", flush=True)
                if A.out:
                    with open(A.out, "a") as f:
                        f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
