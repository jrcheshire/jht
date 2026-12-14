"""Masked (partial-sky) analysis sweep, CPU, float64.

For a ladder of polar-cap masks (binary, and one apodized), prints per ``(spin, mask)``
the sky fraction and the max-abs a_lm error against the input of:

* ``pseudo``: ``pseudo_alm`` of the masked map (weighted, ``niter=3``), i.e. the
  mode-coupling bias of the cut;
* ``deconv``: the cut-sky CG ``deconvolve`` of the masked map.

``--wiener`` instead adds white noise (``--noise``) and compares ``wiener`` (matched Cl
prior, inverse noise ``mask / sigma^2``) with the unregularized ``deconvolve``.
Characterisation, not a gate (gates: ``tests/test_masked.py``); source of the tables in
``docs/masked.md``. Run::

    pixi run python scripts/masked_sweep.py
    pixi run python scripts/masked_sweep.py --nside 64 --lmax 48
    pixi run python scripts/masked_sweep.py --wiener [--noise 0.1]
"""

from __future__ import annotations

import argparse

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402

from jht.healpix import alm_size, synthesis  # noqa: E402
from jht.masked import deconvolve, pseudo_alm, wiener  # noqa: E402

# (label, th_cut, apod_width); width=0 -> binary cap
MASKS = [
    ("binary t<0.2", 0.2, 0.0),
    ("binary t<0.4", 0.4, 0.0),
    ("binary t<0.6", 0.6, 0.0),
    ("binary t<0.8", 0.8, 0.0),
    ("apod  t<0.4", 0.4, 0.4),
]


def _lvals(lmax: int) -> np.ndarray:
    return np.concatenate([np.arange(m, lmax + 1) for m in range(lmax + 1)])


def _rand_alm(lmax: int, spin: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lv = _lvals(lmax)

    def one() -> np.ndarray:
        a = (rng.standard_normal(alm_size(lmax)) + 1j * rng.standard_normal(alm_size(lmax))).astype(complex)
        a[: lmax + 1] = a[: lmax + 1].real
        a[lv < abs(spin)] = 0.0
        return a

    return one() if spin == 0 else np.stack([one(), one()])


def _mvals(lmax: int) -> np.ndarray:
    return np.concatenate([np.full(lmax + 1 - m, m) for m in range(lmax + 1)])


def _mask(nside: int, th_cut: float, width: float) -> np.ndarray:
    import healpy as hp

    th = hp.pix2ang(nside, np.arange(12 * nside**2))[0]
    if width == 0.0:
        m = np.ones(12 * nside**2)
        m[th < th_cut] = 0.0
        return m
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.clip((th - th_cut) / width, 0.0, 1.0)))
    return np.where(th < th_cut, 0.0, ramp)


def _cl_from_alm(a: np.ndarray, lmax: int) -> np.ndarray:
    """Empirical (matched) signal spectrum C_l = sum_m (2-d_m0)|a_lm|^2 / (2l+1)."""
    ls = _lvals(lmax)
    w = np.where(_mvals(lmax) == 0, 1.0, 2.0)
    cl = np.array([np.sum(w[ls == ell] * np.abs(a[ls == ell]) ** 2) / (2 * ell + 1) for ell in range(lmax + 1)])
    return np.maximum(cl, 1e-12)


def sweep_one(nside: int, lmax: int, spin: int, th_cut: float, width: float, max_iter: int) -> dict:
    mask = _mask(nside, th_cut, width)
    a = _rand_alm(lmax, spin, seed=spin)
    m = np.asarray(synthesis(np.asarray(a), nside, lmax, spin=spin))
    mm = m * (mask if spin == 0 else mask[None, :])
    ps = np.asarray(pseudo_alm(m, mask, nside, lmax, spin=spin, niter=3))
    dec = np.asarray(deconvolve(mm, mask, nside, lmax, spin=spin, max_iter=max_iter, tol=1e-11))
    return dict(
        fsky=float(np.mean(mask > 0)),
        pseudo=float(np.max(np.abs(ps - a))),
        deconv=float(np.max(np.abs(dec - a))),
    )


def sweep_wiener_one(nside: int, lmax: int, spin: int, th_cut: float, width: float, noise: float, max_iter: int) -> dict:
    """Max-abs a_lm error of the Wiener mean and of the unregularized deconvolution on a
    noisy masked sky: white noise ``sigma=noise``, a matched ``Cl`` prior and inverse
    noise ``N^-1 = mask/sigma^2`` for the Wiener solve."""
    mask = _mask(nside, th_cut, width)
    a = _rand_alm(lmax, spin, seed=spin)
    sky = np.asarray(synthesis(np.asarray(a), nside, lmax, spin=spin))
    rng = np.random.default_rng(100 + spin)
    data = sky + noise * rng.standard_normal(sky.shape)
    data = data * (mask if spin == 0 else mask[None, :])
    ninv = mask / noise**2
    if spin == 0:
        cl = _cl_from_alm(a, lmax)
    else:
        cl = (_cl_from_alm(a[0], lmax), _cl_from_alm(a[1], lmax))
    w = np.asarray(wiener(data, cl, nside, lmax, spin=spin, inv_noise=ninv, max_iter=max_iter, tol=1e-10))
    d = np.asarray(deconvolve(data, mask, nside, lmax, spin=spin, reg=0.0, max_iter=max_iter, tol=1e-10))
    return dict(fsky=float(np.mean(mask > 0)), wiener=float(np.max(np.abs(w - a))), deconv=float(np.max(np.abs(d - a))))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nside", type=int, default=32)
    ap.add_argument("--lmax", type=int, default=24)
    ap.add_argument("--max-iter", type=int, default=1500)
    ap.add_argument("--wiener", action="store_true", help="noisy Wiener-vs-deconvolve MSE comparison")
    ap.add_argument("--noise", type=float, default=0.1, help="white-noise sigma for the --wiener sweep")
    args = ap.parse_args()

    print(f"jht masked-analysis sweep (CPU, float64, jax {jax.__version__})")

    if args.wiener:
        print(f"nside={args.nside} lmax={args.lmax} noise-sigma={args.noise}; max-abs a_lm error vs truth\n")
        hdr = f"{'spin':>4} {'mask':>13} {'fsky':>6} {'deconv':>10} {'wiener':>10}"
        print(hdr)
        print("-" * len(hdr))
        for spin in (0, 2):
            for label, th_cut, width in MASKS:
                r = sweep_wiener_one(args.nside, args.lmax, spin, th_cut, width, args.noise, args.max_iter)
                print(f"{spin:>4} {label:>13} {r['fsky']:>6.3f} {r['deconv']:>10.1e} {r['wiener']:>10.1e}", flush=True)
        return

    print(f"nside={args.nside} lmax={args.lmax}; max-abs a_lm error vs ground truth\n")
    hdr = f"{'spin':>4} {'mask':>13} {'fsky':>6} {'pseudo':>10} {'deconv':>10}"
    print(hdr)
    print("-" * len(hdr))
    for spin in (0, 2):
        for label, th_cut, width in MASKS:
            r = sweep_one(args.nside, args.lmax, spin, th_cut, width, args.max_iter)
            print(
                f"{spin:>4} {label:>13} {r['fsky']:>6.3f} {r['pseudo']:>10.1e} {r['deconv']:>10.1e}",
                flush=True,
            )


if __name__ == "__main__":
    main()
