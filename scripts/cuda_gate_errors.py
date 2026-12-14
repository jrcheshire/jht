"""Measure the errors of the CUDA kernels reported in docs/validation.md.

Over the geometries of tests/test_cuda_legendre.py and tests/test_cuda_ring.py (plus three
larger ring-stage cases), computes the worst relative error of the CUDA contraction
(synthesis, adjoint; spin 0 .. 3) and ring stage (spin 0, 2) against the JAX implementation
on the GPU and against the CPU kernels, and the transpose residuals. Needs a CUDA device,
the CUDA kernels and (for the CPU columns) the CPU kernels. Prints the synthesis error per
contraction case, then the worst value of each quantity::

    pixi run -e gpu python scripts/cuda_gate_errors.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import test_cuda_legendre as TCL  # noqa: E402
import test_native_legendre as TNL  # noqa: E402
import test_native_ring as TNR  # noqa: E402

from jht import _native  # noqa: E402
from jht import _native_legendre as NL  # noqa: E402
from jht import _native_ring as NR  # noqa: E402
from jht.healpix import _ring_stage  # noqa: E402


def rel(a, b):
    a, b = np.asarray(a), np.asarray(b)
    scale = np.max(np.abs(b))
    return 0.0 if scale == 0 else float(np.max(np.abs(a - b)) / scale)


def main():
    gpu, cpu = jax.devices("cuda")[0], jax.devices("cpu")[0]
    cpu_ok = _native.available()
    worst = dict(synth_jax=0.0, adj_jax=0.0, synth_cpu=0.0, adj_cpu=0.0, transpose=0.0,
                 ring_jax=0.0, ring_cpu=0.0, ring_transpose=0.0)
    with jax.default_device(gpu):
        for name, make_x, lmax, spin in TCL.CASES:
            kw, c, V = TNL._fused_args(make_x, lmax, spin)
            F, G = NL.synth_p.bind(c, **kw), NL.adj_p.bind(V, **kw)
            worst["synth_jax"] = max(worst["synth_jax"], rel(F, NL._synth_jax(c, **kw)))
            worst["adj_jax"] = max(worst["adj_jax"], rel(G, NL._adj_jax(V, **kw)))
            if cpu_ok:
                worst["synth_cpu"] = max(worst["synth_cpu"],
                                         rel(F, NL.synth_p.bind(jax.device_put(c, cpu), **kw)))
                worst["adj_cpu"] = max(worst["adj_cpu"],
                                       rel(G, NL.adj_p.bind(jax.device_put(V, cpu), **kw)))
            Fn, Gn, Vn, cn = (np.asarray(a) for a in (F, G, V, c))
            scale = np.sum(np.abs(Fn) * np.abs(Vn))
            if scale > 0:
                worst["transpose"] = max(worst["transpose"],
                                         abs(np.sum(Fn * Vn) - np.sum(cn * Gn)) / scale)
            print(f"{name}: synth {rel(F, NL._synth_jax(c, **kw)):.1e}", flush=True)
        for nside, lmax in TNR.CASES + [(128, 191), (256, 383), (256, 768)]:
            for spin in (0, 2):
                F, m = TNR._args(nside, lmax, spin, seed=nside * 100 + lmax)
                ring = _ring_stage(nside, lmax, spin, "looped")
                kw = dict(nside=nside, lmax=lmax, spin=spin)
                s = NR.synth_p.bind(F, minus_m0=False, **kw)
                a = NR.adj_p.bind(m, **kw)
                worst["ring_jax"] = max(worst["ring_jax"], rel(s, ring.synth(F)), rel(a, ring.adj(m)))
                if cpu_ok:
                    worst["ring_cpu"] = max(
                        worst["ring_cpu"],
                        rel(s, NR.synth_p.bind(jax.device_put(F, cpu), minus_m0=False, **kw)),
                        rel(a, NR.adj_p.bind(jax.device_put(m, cpu), **kw)))
                (Tc,) = jax.linear_transpose(lambda f: NR.synth_p.bind(f, minus_m0=False, **kw), F)(m)
                sn, mn = np.asarray(s), np.asarray(m)
                lhs, rhs = np.sum(sn * mn), np.real(np.sum(np.asarray(F) * np.asarray(Tc)))
                worst["ring_transpose"] = max(worst["ring_transpose"],
                                              abs(lhs - rhs) / np.sum(np.abs(sn * mn)))
    for k, v in worst.items():
        print(f"{k:16s} {v:.2e}")


if __name__ == "__main__":
    main()
