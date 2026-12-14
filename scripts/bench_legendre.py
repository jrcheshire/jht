"""Time jht's on-grid transforms and their Legendre contraction against ducc0 (CPU).

    pixi run python scripts/bench_legendre.py [--threads 1] [--cases 128:192 512:768]
        [--spins 0 2] [--batch 1] [--backend jax|native] [--out results.jsonl]
    pixi run python scripts/bench_legendre.py --offgrid 2000 --spins 0 1 2 3 [--threads 1]

Per ``(nside, lmax, spin)``: best-of steady-state time of jht's ``synthesis`` and
``adjoint_synthesis`` (whole transform: contraction, FFTs, ring assembly), of the bare
half-grid Legendre contraction alone, and of ducc0's ``synthesis`` / ``adjoint_synthesis``
and its Legendre stage alone (``alm2leg`` / ``leg2alm``, one map) on the same HEALPix
geometry at the same thread count; plus jht vs ducc0 agreement and
the process peak RSS. ``--batch B`` transforms ``B`` maps per call (``vmap`` for jht, a
loop over ducc0 calls). ``--threads N`` limits XLA's CPU pool (and the native kernels) to
``N`` threads (XLA: only ``N = 1`` is enforced, through
``--xla_cpu_multi_thread_eigen=false``); it is fixed per process, so compare thread
counts in separate runs.

``--offgrid LMAX`` instead times the off-grid harmonic stage's bare contraction (one sky,
the north half of its Clenshaw-Curtis grid) for each of ``--spins`` (0..3), next to ducc0's
Legendre stage on the same colatitudes.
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
    ap.add_argument("--cases", nargs="+", default=["128:192", "512:768"], help="nside:lmax")
    ap.add_argument("--spins", nargs="+", type=int, default=[0, 2])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--backend", default="jax", choices=["auto", "jax", "native"])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default=None, help="append one JSON line per case")
    ap.add_argument("--offgrid", type=int, default=None, metavar="LMAX",
                    help="instead: the off-grid harmonic stage's contraction (Clenshaw-Curtis "
                         "north half) at this lmax, for --spins (0..3)")
    return ap.parse_args()


A = _args()
if A.threads:  # before JAX starts its CPU client
    if A.threads == 1:  # XLA has no pool-size flag; this keeps its CPU kernels single-threaded
        os.environ["XLA_FLAGS"] = (
            os.environ.get("XLA_FLAGS", "") + " --xla_cpu_multi_thread_eigen=false"
        )
    os.environ["JHT_NATIVE_THREADS"] = str(A.threads)

import ducc0  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import jht  # noqa: E402
from jht import healpix, offgrid  # noqa: E402
from jht import _backend  # noqa: E402
from jht._native_legendre import adjoint_eo, adjoint_ns, synth_eo, synth_ns  # noqa: E402
from jht._recursion import build_recursion_plan  # noqa: E402


def best(f, *args, reps):
    jax.block_until_ready(f(*args))
    t = np.inf
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        t = min(t, time.perf_counter() - t0)
    return t


def rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(np.asarray(b))))


def random_alm(rng, lmax, ncomp):
    n = healpix.alm_size(lmax)
    a = rng.standard_normal((ncomp, n)) + 1j * rng.standard_normal((ncomp, n))
    a[:, : lmax + 1] = a[:, : lmax + 1].real  # m = 0 real
    return a


def contraction_fns(nside, lmax, spin):
    """Jitted bare half-grid contractions (synthesis, adjoint), on the backend the transforms
    use (JAX: at the transform's ell block)."""
    geo = healpix.RingInfo(nside)
    x, vers = geo.z[: 2 * nside], geo.versine[:, : 2 * nside]
    kb = jht.get_ell_block()
    xj = jnp.asarray(x)
    nat = _backend.use_native_legendre("bench_legendre")
    if spin == 0:
        plan = build_recursion_plan(x, 0, lmax, vers)
        syn = jax.jit(lambda c: synth_eo(plan, xj, c, kb, native=nat))
        adj = jax.jit(lambda vn, vs: adjoint_eo(plan, xj, vn, vs, kb, native=nat))
        return syn, adj, 1
    pp, pm = build_recursion_plan(x, 2, lmax, vers), build_recursion_plan(x, -2, lmax, vers)
    syn = jax.jit(lambda cp, cm: synth_ns(pp, pm, xj, cp, cm, kb, native=nat))
    adj = jax.jit(lambda a, b, c, d: adjoint_ns(pp, pm, xj, a, b, c, d, kb, native=nat))
    return syn, adj, 2


def run_case(nside, lmax, spin, rng):
    B = A.batch
    nthreads = A.threads or os.cpu_count()
    ncomp = 1 if spin == 0 else 2
    alms = np.stack([random_alm(rng, lmax, ncomp) for _ in range(B)])  # (B, ncomp, K)
    if spin == 0:
        alms = alms[:, 0]
    syn1 = lambda a: jht.synthesis(a, nside, lmax, spin)  # noqa: E731
    adj1 = lambda m: jht.adjoint_synthesis(m, nside, lmax, spin)  # noqa: E731
    syn = jax.jit(jax.vmap(syn1))
    adj = jax.jit(jax.vmap(adj1))
    a_j = jnp.asarray(alms)
    maps = syn(a_j)
    out = dict(nside=nside, lmax=lmax, spin=spin, batch=B, threads=nthreads,
               backend=jht.get_backend())
    out["jht_synth_s"] = best(syn, a_j, reps=A.reps)
    out["jht_adjoint_s"] = best(adj, maps, reps=A.reps)

    # bare contraction, one map (dense coefficients / per-m ring data of the right shapes)
    csyn, cadj, nin = contraction_fns(nside, lmax, spin)
    M, T = lmax + 1, 2 * nside
    dense = [jnp.asarray(rng.standard_normal((M, M)) + 1j * rng.standard_normal((M, M)))
             for _ in range(nin)]
    ring = [jnp.asarray(rng.standard_normal((M, T)) + 1j * rng.standard_normal((M, T)))
            for _ in range(2 * nin)]
    out["contract_synth_s"] = best(csyn, *dense, reps=A.reps)
    out["contract_adjoint_s"] = best(cadj, *ring, reps=A.reps)

    # ducc0 on the same geometry and threads
    info = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    geo = dict(theta=info["theta"], nphi=info["nphi"], phi0=info["phi0"],
               ringstart=info["ringstart"])
    a_np = alms.reshape(B, ncomp, -1)
    m_np = np.asarray(maps).reshape(B, ncomp, -1)

    def dsyn():
        return [ducc0.sht.experimental.synthesis(alm=a_np[b], lmax=lmax, mmax=lmax, spin=spin,
                                                 nthreads=nthreads, **geo) for b in range(B)]

    def dadj():
        return [ducc0.sht.experimental.adjoint_synthesis(map=m_np[b], lmax=lmax, mmax=lmax, spin=spin,
                                                         nthreads=nthreads, **geo)
                for b in range(B)]

    out["ducc_synth_s"] = best(dsyn, reps=A.reps)
    out["ducc_adjoint_s"] = best(dadj, reps=A.reps)

    # ducc0's Legendre stage alone, one map, on the half-grid colatitudes (ducc0 pairs
    # north/south rings itself, so this is the counterpart of the bare contraction)
    th = np.arccos(np.asarray(healpix.RingInfo(nside).z[: 2 * nside]))
    leg = ducc0.sht.experimental.alm2leg(alm=a_np[0], lmax=lmax, theta=th, spin=spin,
                                         nthreads=nthreads)
    out["ducc_alm2leg_s"] = best(lambda: ducc0.sht.experimental.alm2leg(
        alm=a_np[0], lmax=lmax, theta=th, spin=spin, nthreads=nthreads), reps=A.reps)
    out["ducc_leg2alm_s"] = best(lambda: ducc0.sht.experimental.leg2alm(
        leg=leg, lmax=lmax, theta=th, spin=spin, nthreads=nthreads), reps=A.reps)
    out["synth_vs_ducc"] = rel(np.asarray(maps).reshape(B, ncomp, -1), np.stack(dsyn()))
    adj_j = np.asarray(adj(maps)).reshape(B, ncomp, -1)
    adj_d = np.stack(dadj())
    out["adjoint_vs_ducc"] = rel(adj_j, adj_d)
    out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**30 if sys.platform == "darwin" else 2**20)
    return out


def run_offgrid(lmax, spin, rng):
    """The off-grid harmonic stage's bare contraction (native primitives or the JAX
    contraction, per ``--backend``) and ducc0's Legendre stage on the same colatitudes."""
    nthreads = A.threads or os.cpu_count()
    p = offgrid._prepare(lmax, spin, 1e-10)
    x = np.asarray(p.x_cc[: p.t_half])
    M, T, nch = lmax + 1, len(x), 1 if spin == 0 else 2
    out = dict(offgrid=True, lmax=lmax, spin=spin, rings=T, threads=nthreads,
               backend=jht.get_backend())
    c = rng.standard_normal((nch, M, M)) + 1j * rng.standard_normal((nch, M, M))
    c = jnp.asarray(np.where(np.arange(M)[None, None, :] >= np.arange(M)[None, :, None], c, 0))
    V = jnp.asarray(rng.standard_normal((nch, 2, M, T)) + 1j * rng.standard_normal((nch, 2, M, T)))
    xj = jnp.asarray(x)
    nat = _backend.use_native_legendre("bench_legendre")
    kb = jht.get_ell_block()
    pp = p.plan_pos  # the transform's own plans (CC-ring versine)
    if spin == 0:
        syn = jax.jit(lambda c: jnp.stack(synth_eo(pp, xj, c[0], kb, native=nat)))
        adj = jax.jit(lambda V: adjoint_eo(pp, xj, V[0, 0], V[0, 1], kb, native=nat))
    else:
        pm = p.plan_neg
        syn = jax.jit(lambda c: jnp.stack(synth_ns(pp, pm, xj, c[0], c[1], kb, native=nat)))
        adj = jax.jit(lambda V: jnp.stack(adjoint_ns(pp, pm, xj, V[0, 0], V[0, 1], V[1, 0],
                                                     V[1, 1], kb, native=nat)))
    out["contract_synth_s"] = best(syn, c, reps=A.reps)
    out["contract_adjoint_s"] = best(adj, V, reps=A.reps)
    th = np.arccos(x)
    alm = rng.standard_normal((nch, healpix.alm_size(lmax))) + 0j
    leg = ducc0.sht.experimental.alm2leg(alm=alm, lmax=lmax, theta=th, spin=spin,
                                         nthreads=nthreads)
    out["ducc_alm2leg_s"] = best(lambda: ducc0.sht.experimental.alm2leg(
        alm=alm, lmax=lmax, theta=th, spin=spin, nthreads=nthreads), reps=A.reps)
    out["ducc_leg2alm_s"] = best(lambda: ducc0.sht.experimental.leg2alm(
        leg=leg, lmax=lmax, theta=th, spin=spin, nthreads=nthreads), reps=A.reps)
    return out


def main():
    jht.set_backend(A.backend)
    rng = np.random.default_rng(0)
    if A.offgrid is not None:
        for spin in A.spins:
            r = run_offgrid(A.offgrid, spin, rng)
            print(f"offgrid lmax {r['lmax']:5d} spin {spin} rings {r['rings']} thr {r['threads']:2d} "
                  f"[{r['backend']}]  contract synth {1e3 * r['contract_synth_s']:9.2f} adj "
                  f"{1e3 * r['contract_adjoint_s']:9.2f} ms | ducc leg "
                  f"{1e3 * r['ducc_alm2leg_s']:8.2f} / {1e3 * r['ducc_leg2alm_s']:8.2f} ms",
                  flush=True)
            if A.out:
                with open(A.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
        return
    for case in A.cases:
        nside, lmax = (int(v) for v in case.split(":"))
        for spin in A.spins:
            r = run_case(nside, lmax, spin, rng)
            print(f"nside {nside:5d} lmax {lmax:5d} spin {spin} B {r['batch']} "
                  f"thr {r['threads']:2d} [{r['backend']}]  "
                  f"jht synth {1e3 * r['jht_synth_s']:9.2f} adj {1e3 * r['jht_adjoint_s']:9.2f} ms | "
                  f"contract synth {1e3 * r['contract_synth_s']:9.2f} adj "
                  f"{1e3 * r['contract_adjoint_s']:9.2f} ms | "
                  f"ducc leg {1e3 * r['ducc_alm2leg_s']:8.2f} / {1e3 * r['ducc_leg2alm_s']:8.2f} ms | "
                  f"ducc synth {1e3 * r['ducc_synth_s']:8.2f} adj {1e3 * r['ducc_adjoint_s']:8.2f} ms | "
                  f"vs ducc {r['synth_vs_ducc']:.1e} / {r['adjoint_vs_ducc']:.1e} | "
                  f"RSS {r['peak_rss_gb']:.2f} GB", flush=True)
            if A.out:
                with open(A.out, "a") as f:
                    f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
