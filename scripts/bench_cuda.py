"""Time the native kernels against the JAX path on the default device, in one process.

Kinds (spin 0 unless ``--spins``):

* ``contraction``: the half-grid Legendre synthesis contraction alone, the primitive
  (``jht._native_legendre.synth_p``: native kernels where they cover the call) against its
  JAX implementation (``_synth_jax``);
* ``ring`` / ``ring_adj``: the ring stage alone, synthesis / adjoint: the primitive
  (``jht._native_ring``: native kernels) against the JAX ring stage at ``--fft-mode``;
* ``synthesis`` / ``adjoint``: the whole ``jht.synthesis`` / ``jht.adjoint_synthesis`` under
  ``set_backend("auto")`` and ``("jax")``;
* ``offgrid`` / ``offgrid_adj``: ``jht.synthesis_general`` / ``adjoint_synthesis_general`` at
  ``--npts`` uniform random points (an argument of the compiled call, as a caller's pointing
  would be), both backends;
* ``offgrid_prepared`` / ``offgrid_prepared_adj``: the same through the two-stage interface on
  points prepared once (``prepare_points``, outside the timed call): ``grid_to_points
  (sky_to_grid(alm), points, loc)`` / ``grid_to_sky(points_to_grid(field, points, loc))``,
  both backends (on a CUDA device the stencil then takes the prepared tile order);
* ``read`` / ``spread``: the off-grid stencil alone on a grid of the transforms' shape (real for
  spin 0, complex otherwise): the primitive (``jht._native.read`` / ``spread``: native kernels)
  against the JAX stencil the transforms use there (``_nufft._interp_points_jax`` /
  ``_spread_points_jax``).

The off-grid and stencil kinds run at ``--lmax`` (default: the on-grid ``3 nside / 2 - 1`` of
each ``--nside``) and each ``--npts``.

``peak_gb`` is the device's peak memory in use so far in the process (where reported): run one
nside per process for per-size peaks.

Batches (``--batch``) are ``vmap``-ed. Each case is compiled, then timed ``--reps`` times
(``block_until_ready``); one JSON line per case and path to ``--out`` (and stdout). On a CPU
device "native" is the CPU kernels (``JHT_NATIVE_THREADS`` sets their threads), on a CUDA device
the CUDA kernels.

    pixi run -e gpu python scripts/bench_cuda.py --nside 256 512 1024 2048 --batch 1 8 \\
        --out bench_cuda.jsonl
    pixi run -e gpu python scripts/bench_cuda.py --kinds offgrid offgrid_adj read spread \\
        --lmax 1000 2000 4000 --npts 1000000 10000000 --spins 0 2
    JAX_PLATFORMS=cpu pixi run python scripts/bench_cuda.py --kinds synthesis ...  # CPU reference
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import jht  # noqa: E402
from jht import _native, _nufft, offgrid  # noqa: E402
from jht import _native_legendre as NL  # noqa: E402
from jht import _native_ring as NR  # noqa: E402
from jht.healpix import RingInfo, _ring_stage, alm_size  # noqa: E402


def _time(fn, args, reps):
    t0 = time.perf_counter()
    jax.block_until_ready(fn(*args))
    first = time.perf_counter() - t0
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn(*args))
        ts.append(time.perf_counter() - t0)
    return first, 1e3 * min(ts), 1e3 * statistics.median(ts)


def _rand(rng, shape):
    return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))


OFFGRID_KINDS = ("offgrid", "offgrid_adj", "offgrid_prepared", "offgrid_prepared_adj", "read",
                 "spread")


def _loc(rng, npts):
    return jnp.asarray(np.stack([np.arccos(rng.uniform(-1, 1, npts)),
                                 rng.uniform(0, 2 * np.pi, npts)], axis=1))


def cases(kind, nside, spin, batch, fft_mode, rng, npts=10**6, lmax=None):
    """(path, jitted fn, args) for one case."""
    if lmax is None:
        lmax = 3 * nside // 2 - 1 if nside > 1 else 1
    if kind == "contraction":
        geo = RingInfo(nside)
        x = geo.z[: 2 * nside]
        nch = 1 if spin == 0 else 2
        kw = dict(spin=spin, lmax=lmax, x=NL._Colat(x, geo.versine[:, : 2 * nside]))
        c = _rand(rng, (batch, nch, lmax + 1, lmax + 1))
        yield "native", jax.jit(lambda c: NL.synth_p.bind(c, **kw)), (c,)
        yield "jax", jax.jit(lambda c: NL._synth_jax(c, **kw)), (c,)
    elif kind in ("ring", "ring_adj"):
        nch = 1 if spin == 0 else 2
        ring = _ring_stage(nside, lmax, spin, fft_mode)
        kw = dict(nside=nside, lmax=lmax, spin=spin)
        if kind == "ring":
            F = _rand(rng, (batch, nch, 2, lmax + 1, 2 * nside))
            yield "native", jax.jit(lambda F: NR.synth_p.bind(F, minus_m0=False, **kw)), (F,)
            yield "jax", jax.jit(jax.vmap(ring.synth)), (F,)
        else:
            tail = (12 * nside**2,) if spin == 0 else (2, 12 * nside**2)
            m = jnp.asarray(rng.standard_normal((batch,) + tail))
            yield "native", jax.jit(lambda m: NR.adj_p.bind(m, **kw)), (m,)
            yield "jax", jax.jit(jax.vmap(ring.adj)), (m,)
    elif kind in ("synthesis", "adjoint"):
        if kind == "synthesis":
            shape = (batch, alm_size(lmax)) if spin == 0 else (batch, 2, alm_size(lmax))
            x = _rand(rng, shape)

            def op(a):
                return jht.synthesis(a, nside, lmax, spin)
        else:
            tail = (12 * nside**2,) if spin == 0 else (2, 12 * nside**2)
            x = jnp.asarray(rng.standard_normal((batch,) + tail))

            def op(m):
                return jht.adjoint_synthesis(m, nside, lmax, spin)
        for path, backend in (("native", "auto"), ("jax", "jax")):
            jht.set_backend(backend)
            # a fresh jit, traced at its first call (in _time) while this backend is set
            yield path, jax.jit(jax.vmap(op)), (x,)
        jht.set_backend("auto")
    elif kind in ("offgrid", "offgrid_adj"):
        loc = _loc(rng, npts)
        if kind == "offgrid":
            shape = (batch, alm_size(lmax)) if spin == 0 else (batch, 2, alm_size(lmax))
            x = _rand(rng, shape)

            def op(a, loc):
                return jht.synthesis_general(a, loc, spin=spin, lmax=lmax)
        else:
            x = jnp.asarray(rng.standard_normal((batch, npts) if spin == 0 else (batch, 2, npts)))

            def op(f, loc):
                return jht.adjoint_synthesis_general(f, loc, spin=spin, lmax=lmax)
        for path, backend in (("native", "auto"), ("jax", "jax")):
            jht.set_backend(backend)
            yield path, jax.jit(jax.vmap(op, (0, None))), (x, loc)
        jht.set_backend("auto")
    elif kind in ("offgrid_prepared", "offgrid_prepared_adj"):
        loc = _loc(rng, npts)
        points = jht.prepare_points(np.asarray(loc), lmax=lmax)
        if kind == "offgrid_prepared":
            shape = (batch, alm_size(lmax)) if spin == 0 else (batch, 2, alm_size(lmax))
            x = _rand(rng, shape)

            def op(a, points, loc):
                return jht.grid_to_points(jht.sky_to_grid(a, spin=spin, lmax=lmax), points, loc,
                                          spin=spin)
        else:
            x = jnp.asarray(rng.standard_normal((batch, npts) if spin == 0 else (batch, 2, npts)))

            def op(f, points, loc):
                return jht.grid_to_sky(jht.points_to_grid(f, points, loc, spin=spin), spin=spin,
                                       lmax=lmax)
        for path, backend in (("native", "auto"), ("jax", "jax")):
            jht.set_backend(backend)
            yield path, jax.jit(jax.vmap(op, (0, None, None))), (x, points, loc)
        jht.set_backend("auto")
    elif kind in ("read", "spread"):
        loc = _loc(rng, npts)
        plan = offgrid._prepare(lmax, spin, 1e-10).nplan
        grid_shape = (batch, plan.nr, plan.nm)
        if kind == "read":
            data = (jnp.asarray(rng.standard_normal(grid_shape)) if spin == 0
                    else _rand(rng, grid_shape))
            native = lambda g, loc: _native.read(plan, g, loc[:, 0], loc[:, 1])  # noqa: E731
            ref = lambda g, loc: _nufft._interp_points_jax(plan, g, loc[:, 0], loc[:, 1])  # noqa: E731
        else:
            data = (jnp.asarray(rng.standard_normal((batch, npts))) if spin == 0
                    else _rand(rng, (batch, npts)))
            native = lambda v, loc: _native.spread(plan, v, loc[:, 0], loc[:, 1])  # noqa: E731
            ref = lambda v, loc: _nufft._spread_points_jax(plan, v, loc[:, 0], loc[:, 1])  # noqa: E731
        yield "native", jax.jit(jax.vmap(native, (0, None))), (data, loc)
        yield "jax", jax.jit(jax.vmap(ref, (0, None))), (data, loc)
    else:
        raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--kinds", nargs="+",
                    default=["contraction", "ring", "ring_adj", "synthesis", "adjoint"])
    ap.add_argument("--nside", nargs="+", type=int, default=[256, 512])
    ap.add_argument("--spins", nargs="+", type=int, default=[0])
    ap.add_argument("--batch", nargs="+", type=int, default=[1])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--npts", nargs="+", type=int, default=[10**6],
                    help="points of the off-grid and stencil kinds")
    ap.add_argument("--lmax", nargs="+", type=int, default=None,
                    help="band limits of the off-grid and stencil kinds (default: from --nside)")
    ap.add_argument("--fft-mode", default="looped", choices=["looped", "unrolled"])
    ap.add_argument("--paths", nargs="+", default=["native", "jax"], choices=["native", "jax"],
                    help="paths to time (e.g. native only: the JAX path on CPU at large nside)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    jht.set_azimuth_fft_mode(args.fft_mode)
    dev = jax.devices()[0]
    rng = np.random.default_rng(0)
    for kind in args.kinds:
        sizes = [(n, 3 * n // 2 - 1, None) for n in args.nside]
        if kind in OFFGRID_KINDS:
            lmaxs = args.lmax or [lm for _, lm, _ in sizes]
            sizes = [(None, lm, p) for lm in lmaxs for p in args.npts]
        for nside, lmax, npts in sizes:
            for spin in args.spins:
                for batch in args.batch:
                    for path, fn, fargs in cases(kind, nside, spin, batch, args.fft_mode, rng,
                                                 npts, lmax):
                        if path not in args.paths:
                            continue
                        rec = dict(kind=kind, nside=nside, lmax=lmax, npts=npts, spin=spin,
                                   batch=batch, path=path, fft_mode=args.fft_mode,
                                   device=dev.device_kind, platform=dev.platform,
                                   backend=jht.get_backend())
                        try:
                            first, best, med = _time(fn, fargs, args.reps)
                        except Exception as e:  # e.g. RESOURCE_EXHAUSTED: record, go on
                            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                        else:
                            rec.update(first_s=round(first, 3), best_ms=round(best, 3),
                                       median_ms=round(med, 3))
                        stats = dev.memory_stats() or {}
                        rec["peak_gb"] = round(stats.get("peak_bytes_in_use", 0) / 1e9, 2)
                        print(json.dumps(rec), flush=True)
                        if args.out:
                            with open(args.out, "a") as fh:
                                fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
