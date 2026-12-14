"""Time every compiled variant of the CUDA adjoint contraction (``$JHT_CUDA_ADJOINT`` =
"BT,R": batch tile, rings per thread) on the default (CUDA) device, to choose the defaults in
``native/cuda/legendre.cu``. Each variant runs through a freshly compiled function (a CUDA graph
captures the handler's choice). One JSON line per case to ``--out`` (and stdout).

    pixi run -e gpu python scripts/tune_cuda_adjoint.py --nside 256 512 1024 2048 \\
        --spins 0 2 --batch 1 8 --out tune_adjoint.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from jht import _native_legendre as NL  # noqa: E402
from jht.healpix import RingInfo  # noqa: E402

VARIANTS = {0: [(bt, r) for bt in (1, 2, 4) for r in (1, 2, 4)],
            2: [(bt, r) for bt in (1, 2) for r in (1, 2, 4)]}


def _time(fn, arg, reps):
    jax.block_until_ready(fn(arg))
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(arg))
        ts.append(time.perf_counter() - t0)
    return 1e3 * min(ts), 1e3 * statistics.median(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--nside", nargs="+", type=int, default=[256, 512, 1024])
    ap.add_argument("--spins", nargs="+", type=int, default=[0, 2])
    ap.add_argument("--batch", nargs="+", type=int, default=[1, 8])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    dev = jax.devices()[0]
    rng = np.random.default_rng(0)
    for nside in args.nside:
        lmax = 3 * nside // 2 - 1
        geo = RingInfo(nside)
        x = geo.z[: 2 * nside]
        for spin in args.spins:
            nch = 1 if spin == 0 else 2
            kw = dict(spin=spin, lmax=lmax, x=NL._Colat(x, geo.versine[:, : 2 * nside]))
            for B in args.batch:
                shape = (B, nch, 2, lmax + 1, 2 * nside)
                V = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
                best = None
                for bt, r in VARIANTS[0 if spin == 0 else 2]:
                    os.environ["JHT_CUDA_ADJOINT"] = f"{bt},{r}"
                    fn = jax.jit(lambda V, kw=kw: NL.adj_p.bind(V, **kw))
                    tb, tm = _time(fn, V, args.reps)
                    rec = dict(nside=nside, lmax=lmax, spin=spin, batch=B, bt=bt, r=r,
                               best_ms=round(tb, 3), median_ms=round(tm, 3),
                               device=dev.device_kind)
                    best = rec if best is None or tb < best["best_ms"] else best
                    print(json.dumps(rec), flush=True)
                    if args.out:
                        with open(args.out, "a") as fh:
                            fh.write(json.dumps(rec) + "\n")
                print(f"# best nside {nside} spin {spin} batch {B}: bt {best['bt']} r {best['r']} "
                      f"{best['best_ms']} ms", flush=True)
    os.environ.pop("JHT_CUDA_ADJOINT", None)


if __name__ == "__main__":
    main()
