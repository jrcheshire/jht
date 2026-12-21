"""Head-to-head benchmark of HEALPix spherical harmonic transforms: jht against other codes.

Three subcommands:

``inputs``  writes the shared ground truth per size (numpy + ducc0 + healpy):
    ``DIR/n{nside}/``: ``alm`` (healpy-packed, lmax = 2 nside - 1, m = 0 real), ``map_ref``
    (its ducc0 synthesis), ``v`` (random map, the gradient's cotangent), ``d`` (random a_lm,
    the gradient's test direction; ``meta.json`` holds ``<S d, v>``), ``alm_bl`` / ``map_bl``
    (a_lm band-limited at lmax = nside and its map, for the analysis round trip),
    ``gauss_ref`` (``alm`` synthesized on the Gauss-Legendre grid ``lmax + 1`` x
    ``2 lmax + 2``). ``DIR/off_l{lmax}_p{npts}/``: ``alm``, ``loc`` (uniform random points,
    ``(npts, 2)`` theta, phi), ``ref`` (ducc0 ``synthesis_general`` at epsilon 1e-13).

``case``    one measurement in this process: ``--lib`` on ``--kind`` at one size. Times the
    setup (plans, tables, kernels), the first call (compile) and the median of steady calls
    (synchronized), records peak device memory (the library's own counter and the process's
    use per ``nvidia-smi``) and peak host RSS, and the error against the ground truth; appends
    one JSON line to ``--out``.

``run``     the driver: one ``case`` subprocess per (lib, kind, size) of a matrix, each with
    the Python of its library's environment (``--py flavor=path``) and a timeout. A library's
    ladder stops at its first failure (out of memory, timeout); failures are recorded as a
    ``status`` line, never dropped.

Kinds: ``synth`` (spin-0 synthesis, lmax = 2 nside - 1), ``grad`` (the gradient of
``<S a, v>`` with respect to a_lm, checked as the directional derivative along ``d``),
``analysis`` (map -> a_lm of a map band-limited at lmax = nside; error on l <= nside),
``offgrid`` (spin-0 synthesis at arbitrary points), ``gauss`` (synthesis on a Gauss-Legendre
grid: the reference codes without a HEALPix transform).

    python hth.py inputs --out DIR --nside 256 512 1024 2048 --offgrid 1000:1000000 ...
    python hth.py case --lib jht --kind synth --nside 256 --inputs DIR --out res.jsonl
    python hth.py run --matrix gpu --inputs DIR --out res.jsonl --py jax=... --py torch=...
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
import warnings

import numpy as np

POLAR_RINGS = 16  # rings excluded at each pole for the "away from the poles" error


# --------------------------------------------------------------------------- #
# a_lm layouts
# --------------------------------------------------------------------------- #
def hp_index(lmax: int):
    """``(l, m)`` of every healpy-packed index (m-major)."""
    ls = np.concatenate([np.arange(m, lmax + 1) for m in range(lmax + 1)])
    ms = np.concatenate([np.full(lmax + 1 - m, m) for m in range(lmax + 1)])
    return ls, ms


def hp_to_lm(alm: np.ndarray, lmax: int, nl: int, nm: int, m_sign: bool = False) -> np.ndarray:
    """healpy-packed -> dense ``(nl, nm)`` array indexed ``[l, m]`` (torch-harmonics / cuHPX);
    ``m_sign`` multiplies by ``(-1)^m``."""
    ls, ms = hp_index(lmax)
    out = np.zeros((nl, nm), dtype=np.complex128)
    keep = (ls < nl) & (ms < nm)
    out[ls[keep], ms[keep]] = alm[keep] * (np.where(ms[keep] % 2, -1.0, 1.0) if m_sign else 1.0)
    return out


def lm_to_hp(a: np.ndarray, lmax: int, m_sign: bool = False) -> np.ndarray:
    """Inverse of :func:`hp_to_lm` onto healpy packing at ``lmax`` (missing entries zero)."""
    ls, ms = hp_index(lmax)
    out = np.zeros(ls.size, dtype=np.complex128)
    keep = (ls < a.shape[0]) & (ms < a.shape[1])
    out[keep] = a[ls[keep], ms[keep]] * (np.where(ms[keep] % 2, -1.0, 1.0) if m_sign else 1.0)
    return out


def hp_truncate(alm: np.ndarray, lmax_from: int, lmax_to: int) -> np.ndarray:
    """The healpy-packed coefficients with ``l <= lmax_to`` of an ``lmax_from`` array."""
    ls, ms = hp_index(lmax_from)
    return alm[(ls <= lmax_to) & (ms <= lmax_to)]


def random_alm(rng, lmax: int) -> np.ndarray:
    """Unit-variance complex a_lm of a real field (m = 0 real), healpy-packed."""
    k = (lmax + 1) * (lmax + 2) // 2
    a = (rng.standard_normal(k) + 1j * rng.standard_normal(k)) / np.sqrt(2)
    a[: lmax + 1] = a[: lmax + 1].real * np.sqrt(2)
    return a


# --------------------------------------------------------------------------- #
# ground truth
# --------------------------------------------------------------------------- #
def _ducc_hp(nside):
    import ducc0

    return ducc0.healpix.Healpix_Base(nside, "RING").sht_info()


def cmd_inputs(args):
    import ducc0

    nthreads = os.cpu_count()
    for nside in args.nside:
        lmax = 2 * nside - 1
        d = os.path.join(args.out, f"n{nside}")
        if os.path.exists(os.path.join(d, "done")):
            print(f"inputs nside {nside}: present", flush=True)
            _gradref(d, nside, nthreads)
            continue
        os.makedirs(d, exist_ok=True)
        rng = np.random.default_rng(nside)
        info = _ducc_hp(nside)
        sy = ducc0.sht.experimental.synthesis

        alm = random_alm(rng, lmax)
        dvec = random_alm(rng, lmax)
        v = rng.standard_normal(12 * nside**2)
        map_ref = sy(alm=alm[None], lmax=lmax, spin=0, nthreads=nthreads, **info)[0]
        sd = sy(alm=dvec[None], lmax=lmax, spin=0, nthreads=nthreads, **info)[0]
        alm_bl = random_alm(rng, nside)
        map_bl = sy(alm=alm_bl[None], lmax=nside, spin=0, nthreads=nthreads, **info)[0]
        gauss_ref = ducc0.sht.experimental.synthesis_2d(
            alm=alm[None], spin=0, lmax=lmax, geometry="GL", ntheta=lmax + 1, nphi=2 * lmax + 2,
            nthreads=nthreads)[0]
        for name, arr in [("alm", alm), ("d", dvec), ("v", v), ("map_ref", map_ref),
                          ("alm_bl", alm_bl), ("map_bl", map_bl), ("gauss_ref", gauss_ref)]:
            np.save(os.path.join(d, f"{name}.npy"), arr)
        meta = dict(nside=nside, lmax=lmax, dir_ref=float(np.dot(sd, v)), ducc0=ducc0.__version__)
        with open(os.path.join(d, "meta.json"), "w") as f:
            json.dump(meta, f)
        open(os.path.join(d, "done"), "w").close()  # written last: the directory is complete
        print(f"inputs nside {nside} lmax {lmax}: done", flush=True)
        _gradref(d, nside, nthreads)

    for spec in args.offgrid:
        lmax, npts = map(int, spec.split(":"))
        d = os.path.join(args.out, f"off_l{lmax}_p{npts}")
        if os.path.exists(os.path.join(d, "done")):
            print(f"inputs off-grid lmax {lmax} npts {npts}: present", flush=True)
            continue
        os.makedirs(d, exist_ok=True)
        rng = np.random.default_rng(lmax + npts)
        alm = random_alm(rng, lmax)
        loc = np.stack([np.arccos(rng.uniform(-1, 1, npts)), rng.uniform(0, 2 * np.pi, npts)], 1)
        ref = ducc0.sht.experimental.synthesis_general(
            alm=alm[None], spin=0, lmax=lmax, loc=loc, epsilon=1e-13, nthreads=nthreads)[0]
        for name, arr in [("alm", alm), ("loc", loc), ("ref", ref)]:
            np.save(os.path.join(d, f"{name}.npy"), arr)
        open(os.path.join(d, "done"), "w").close()
        print(f"inputs off-grid lmax {lmax} npts {npts}: done", flush=True)


def _ver(dist: str) -> str:
    """Installed version of a distribution (from its metadata), or "?"."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(dist)
    except PackageNotFoundError:
        return "?"


def _gradref(d, nside, nthreads):
    """Add the reference gradient of ``<S a, v>``: ``gref`` = ducc0's adjoint synthesis of ``v``
    (the imaginary part at m = 0 dropped), and ``gradref.json`` with ``<S gref, v>``, which is
    positive (no cancellation), so the gradient check along ``gref`` is well conditioned."""
    if os.path.exists(os.path.join(d, "gradref.json")):
        return
    import ducc0

    lmax = 2 * nside - 1
    info = _ducc_hp(nside)
    v = np.load(os.path.join(d, "v.npy"))
    b = ducc0.sht.experimental.adjoint_synthesis(map=v[None], lmax=lmax, spin=0, nthreads=nthreads, **info)[0]
    b[: lmax + 1] = b[: lmax + 1].real
    sb = ducc0.sht.experimental.synthesis(alm=b[None], lmax=lmax, spin=0, nthreads=nthreads, **info)[0]
    np.save(os.path.join(d, "gref.npy"), b)
    with open(os.path.join(d, "gradref.json"), "w") as f:  # written last
        json.dump(dict(dir_ref=float(np.dot(sb, v))), f)


def load(dirname, *names):
    return [np.load(os.path.join(dirname, f"{n}.npy")) for n in names]


# --------------------------------------------------------------------------- #
# adapters: make(kind, size, inputs) -> Case
# --------------------------------------------------------------------------- #
class Case:
    """One prepared measurement: ``call()`` runs the timed operation and returns its result,
    ``sync(r)`` waits for it, ``fetch(r)`` converts it to the kind's standard form (host)."""

    def __init__(self, call, sync=lambda r: r, fetch=np.asarray, params=None):
        self.call, self.sync, self.fetch = call, sync, fetch
        self.params = params or {}


def _jax_setup(platform_cpu: bool):
    import jax

    jax.config.update("jax_enable_x64", True)
    warnings.filterwarnings("ignore", message=".*band-limit ceiling.*")
    return jax


def _jax_sync(r):
    import jax

    return jax.block_until_ready(r)


def make_jht(kind, size, inp, variant, backend):
    jax = _jax_setup(False)
    import jax.numpy as jnp

    import jht

    jht.set_backend(backend)
    from jht import _native

    params = dict(jaxht=_ver("jaxht"), jaxht_native=_ver("jaxht-native"), native_cpu=_native.available(),
                  jaxht_cuda=_ver("jaxht-native-cuda12"), jax=_ver("jax"), backend=backend, device=str(jax.devices()[0]))
    if kind == "offgrid":
        alm, loc = (jnp.asarray(a) for a in load(inp, "alm", "loc"))
        lmax = size
        if variant == "prepared":  # two-stage on points prepared once, outside the timed call
            t0 = time.perf_counter()
            pts = jht.prepare_points(np.asarray(loc), lmax=lmax, epsilon=1e-10)
            prep_s = time.perf_counter() - t0
            f = jax.jit(lambda a, p, x: jht.grid_to_points(
                jht.sky_to_grid(a, spin=0, lmax=lmax, epsilon=1e-10), p, x))
            return Case(lambda: f(alm, pts, loc), _jax_sync, np.asarray,
                        dict(params, epsilon=1e-10, setup="prepared once (prepare_points)",
                             prepare_s=round(prep_s, 3)))
        f = jax.jit(lambda a, x: jht.synthesis_general(a, x, spin=0, lmax=lmax, epsilon=1e-10))
        return Case(lambda: f(alm, loc), _jax_sync, np.asarray,
                    dict(params, epsilon=1e-10, setup="per call"))
    nside = size
    lmax = 2 * nside - 1
    if kind == "synth":
        alm = jnp.asarray(load(inp, "alm")[0])
        f = jax.jit(lambda a: jht.synthesis(a, nside, lmax))
        return Case(lambda: f(alm), _jax_sync, np.asarray, params)
    if kind == "grad":
        alm, v = (jnp.asarray(a) for a in load(inp, "alm", "v"))
        synth = jht.synthesis_vjp if variant == "vjp" else jht.synthesis
        g = jax.jit(jax.grad(lambda a: jnp.sum(v * synth(a, nside, lmax))))

        def contract(r):  # JAX's complex gradient is dL/dRe - i dL/dIm: dL[d] = Re(g d)
            gr = np.asarray(r)
            return lambda d: float(np.real(np.sum(gr * d)))

        return Case(lambda: g(alm), _jax_sync, contract,
                    dict(params, ad="synthesis_vjp" if variant == "vjp" else "native"))
    if kind == "analysis":
        m = jnp.asarray(load(inp, "map_bl")[0])
        niter = int(variant or 3)
        f = jax.jit(lambda x: jht.analysis(x, nside, nside, niter=niter))
        return Case(lambda: f(m), _jax_sync, np.asarray, dict(params, niter=niter, lmax=nside))
    raise NotImplementedError


def make_ducc0(kind, size, inp, variant):
    import ducc0

    nt = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    # its pool is sized from OMP_NUM_THREADS / DUCC0_NUM_THREADS at import and caps nthreads
    ducc0.misc.resize_thread_pool(nt)
    params = dict(ducc0=_ver("ducc0"), nthreads=nt, pool=ducc0.misc.thread_pool_size())
    ex = ducc0.sht.experimental
    if kind == "offgrid":
        alm, loc = load(inp, "alm", "loc")
        return Case(lambda: ex.synthesis_general(alm=alm[None], spin=0, lmax=size, loc=loc,
                                                 epsilon=1e-10, nthreads=nt)[0],
                    params=dict(params, epsilon=1e-10))
    nside = size
    lmax = 2 * nside - 1
    info = _ducc_hp(nside)
    if kind == "synth":
        alm = load(inp, "alm")[0]
        return Case(lambda: ex.synthesis(alm=alm[None], lmax=lmax, spin=0, nthreads=nt, **info)[0],
                    params=params)
    if kind == "grad":  # ducc0 has no autodiff: its hand-written VJP, the adjoint synthesis
        v = load(inp, "v")[0]
        _, ms = hp_index(lmax)
        G = np.where(ms == 0, 1.0, 2.0)  # <S d, v> = Re sum G conj(b) d, b the adjoint of v
        return Case(lambda: ex.adjoint_synthesis(map=v[None], lmax=lmax, spin=0, nthreads=nt, **info)[0],
                    fetch=lambda b: (lambda d: float(np.sum(G * np.real(d * np.conj(b))))),
                    params=dict(params, ad="adjoint_synthesis"))
    if kind == "analysis":
        m = load(inp, "map_bl")[0]
        maxiter, eps = 50, 1e-12
        return Case(lambda: ex.pseudo_analysis(map=m[None], lmax=nside, spin=0, maxiter=maxiter,
                                               epsilon=eps, nthreads=nt, **info)[0][0],
                    params=dict(params, method="pseudo_analysis", maxiter=maxiter, epsilon=eps))
    if kind == "gauss":
        alm = load(inp, "alm")[0]
        return Case(lambda: ex.synthesis_2d(alm=alm[None], spin=0, lmax=lmax, geometry="GL",
                                            ntheta=lmax + 1, nphi=2 * lmax + 2, nthreads=nt)[0],
                    params=params)
    raise NotImplementedError


def make_healpy(kind, size, inp, variant):
    import healpy as hp

    nside = size
    lmax = 2 * nside - 1
    params = dict(healpy=_ver("healpy"), omp_threads=os.environ.get("OMP_NUM_THREADS"))
    if kind == "synth":
        alm = load(inp, "alm")[0]
        return Case(lambda: hp.alm2map(alm, nside, lmax=lmax, mmax=lmax), params=params)
    if kind == "analysis":
        m = load(inp, "map_bl")[0]
        it = int(variant or 3)
        return Case(lambda: hp.map2alm(m, lmax=nside, mmax=nside, iter=it, use_weights=True),
                    params=dict(params, iter=it, use_weights=True))
    raise NotImplementedError


def make_s2fft(kind, size, inp, variant, method):
    jax = _jax_setup(False)
    import jax.numpy as jnp
    import s2fft
    from s2fft.sampling.reindex import flm_2d_to_hp_fast, flm_hp_to_2d_fast

    nside = size
    L = 2 * nside  # s2fft's HEALPix FFT asserts L >= 2 nside
    params = dict(s2fft=_ver("s2fft"), jax=_ver("jax"), method=method, L=L, device=str(jax.devices()[0]))
    if method == "precompute":
        from s2fft.precompute_transforms import construct as pc_construct
        from s2fft.precompute_transforms import spherical as pc

        if kind == "synth" or kind == "grad":
            kernel = pc_construct.spin_spherical_kernel_jax(L, 0, reality=True, sampling="healpix",
                                                            nside=nside, forward=False)

            def inv(flm):
                return pc.inverse(flm, L, 0, kernel, sampling="healpix", reality=True, method="jax",
                                  nside=nside)
        else:
            kernel = pc_construct.spin_spherical_kernel_jax(L, 0, reality=True, sampling="healpix",
                                                            nside=nside, forward=True)

            def fwd(f, it):
                return pc.forward(f, L, 0, kernel, sampling="healpix", reality=True, method="jax",
                                  nside=nside, iter=it)
    else:
        def inv(flm):
            return s2fft.inverse(flm, L, spin=0, nside=nside, sampling="healpix", method=method,
                                 reality=True)

        def fwd(f, it):
            return s2fft.forward(f, L, spin=0, nside=nside, sampling="healpix", method=method,
                                 reality=True, iter=it)

    if kind == "synth":
        flm = flm_hp_to_2d_fast(jnp.asarray(load(inp, "alm")[0]), L)
        f = jax.jit(lambda a: jnp.real(inv(a)))
        return Case(lambda: f(flm), _jax_sync, np.asarray, params)
    if kind == "grad":
        alm, v = load(inp, "alm", "v")
        flm = flm_hp_to_2d_fast(jnp.asarray(alm), L)
        vj = jnp.asarray(v)
        g = jax.jit(jax.grad(lambda a: jnp.sum(vj * jnp.real(inv(a)))))

        def contract(r):  # in s2fft's 2-D layout; JAX's convention: dL[d] = Re(g d)
            gr = np.asarray(r)
            return lambda d: float(np.real(np.sum(gr * np.asarray(flm_hp_to_2d_fast(jnp.asarray(d), L)))))

        return Case(lambda: g(flm), _jax_sync, contract, dict(params, ad="native"))
    if kind == "analysis":
        m = jnp.asarray(load(inp, "map_bl")[0])
        it = int(variant or 0)
        # s2fft's precompute forward with iter > 0 calls jnp.nonzero without a static size, so it
        # cannot run under an outer jit; it runs as s2fft calls it
        outer_jit = not (method == "precompute" and it > 0)
        f = jax.jit(lambda x: fwd(x, it)) if outer_jit else (lambda x: fwd(x, it))
        return Case(lambda: f(m), _jax_sync,
                    lambda r: hp_truncate(np.asarray(flm_2d_to_hp_fast(jnp.asarray(r), L)), L - 1, nside),
                    dict(params, iter=it, outer_jit=outer_jit))
    raise NotImplementedError


def _torch():
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def sync(r):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return r

    return torch, dev, sync


def _torch_fetch(r):
    return r.detach().cpu().numpy()


def make_torch_sht(kind, size, inp, variant, lib):
    """torch-harmonics (HEALPix grid) and cuHPX: both take ``[l, m]`` complex coefficients with
    a non-inclusive ``lmax`` / ``mmax``."""
    torch, dev, sync = _torch()
    nside = size
    L = 2 * nside
    if lib == "cuhpx":
        import cuhpx

        m_sign = CUHPX_M_SIGN
        params = dict(cuhpx=_ver("cuhpx"), m_sign=m_sign)

        def isht_for(nl):
            return cuhpx.iSHTCUDA(nside, lmax=nl, mmax=nl)

        def sht_for(nl, it):
            return cuhpx.SHTCUDA(nside, lmax=nl, mmax=nl, quad_weights="ring")
    else:
        import torch_harmonics as th

        m_sign = False
        grid = th.as_grid("healpix", nside=nside)
        params = dict(torch_harmonics=_ver("torch-harmonics"))

        def isht_for(nl):
            return th.InverseRealSHT(grid, lmax=nl, mmax=nl).to(dev)

        def sht_for(nl, it):
            return th.RealSHT(grid, lmax=nl, mmax=nl, iter=it).to(dev)

    params.update(torch=torch.__version__, device=str(dev))
    if kind in ("synth", "grad"):
        isht = isht_for(L)
        alm = load(inp, "alm")[0]
        a = torch.from_numpy(hp_to_lm(alm, L - 1, L, L, m_sign)).to(dev)
        if kind == "synth":
            def call():
                with torch.no_grad():
                    return isht(a)

            return Case(call, sync, _torch_fetch, params)
        vt = torch.from_numpy(load(inp, "v")[0]).to(dev)
        a.requires_grad_(True)

        def call():
            loss = torch.sum(vt * isht(a))
            return torch.autograd.grad(loss, a)[0]

        def contract(r):  # torch's complex gradient is dL/dRe + i dL/dIm: dL[d] = Re(conj(g) d)
            gr = np.conj(_torch_fetch(r))
            return lambda d: float(np.real(np.sum(gr * hp_to_lm(d, L - 1, L, L, m_sign))))

        return Case(call, sync, contract, dict(params, ad="autograd"))
    if kind == "analysis":
        it = int(variant or 0)
        sht = sht_for(nside + 1, it)
        m = torch.from_numpy(load(inp, "map_bl")[0]).to(dev)

        def call():
            with torch.no_grad():
                return sht(m)

        return Case(call, sync, lambda r: lm_to_hp(_torch_fetch(r), nside, m_sign),
                    dict(params, iter=it, lmax=nside))
    raise NotImplementedError


# cuHPX's csphase=True coefficients are healpy's times (-1)^m (deneb single-mode test, 2026-12-14);
# the smoke run checks it against ducc0, and HTH_CUHPX_M_SIGN=0 turns the factor off
CUHPX_M_SIGN = os.environ.get("HTH_CUHPX_M_SIGN", "1") == "1"


def make_shtns(kind, size, inp, variant, gpu):
    import shtns

    nside = size
    lmax = 2 * nside - 1
    if kind != "gauss":
        raise NotImplementedError
    if gpu and shtns._shtns.__name__ != "_shtns_cuda":  # its wrapper falls back to the CPU module
        raise RuntimeError(f"shtns loaded {shtns._shtns.__name__}, not its CUDA module")
    sh = shtns.sht(lmax, lmax)  # orthonormal, Condon-Shortley phase, healpy (m-major) packing
    flags = shtns.sht_gauss | shtns.SHT_THETA_CONTIGUOUS | (shtns.SHT_ALLOW_GPU if gpu else 0)
    sh.set_grid(nlat=lmax + 1, nphi=2 * lmax + 2, flags=flags)
    alm = load(inp, "alm")[0]
    params = dict(shtns=_ver("shtns"), gpu=gpu, nlat=sh.nlat, nphi=sh.nphi)
    if gpu:
        import cupy as cp

        a = cp.asarray(alm)
        return Case(lambda: sh.synth(a), lambda r: (cp.cuda.Device().synchronize(), r)[1],
                    lambda r: cp.asnumpy(r).T, params)  # theta-contiguous: (nphi, nlat)
    return Case(lambda: sh.synth(alm), fetch=lambda r: np.asarray(r).T, params=params)


def make_cunusht(kind, size, inp, variant):
    import cunusht
    import cupy as cp

    if kind != "offgrid":
        raise NotImplementedError
    lmax = size
    alm, loc = load(inp, "alm", "loc")
    eps = 1e-10
    t = cunusht.get_transformer(backend="GPU")(geominfo_deflection=("gl", {"lmax": lmax}),
                                               nuFFTtype=2, epsilon=eps)
    a, x = cp.asarray(alm), cp.asarray(loc)
    out = cp.empty(loc.shape[0], dtype=cp.float64)
    params = dict(epsilon=eps, cunusht=_ver("cunusht"), cufinufft=_ver("cufinufft"))

    def synth():
        return t.nusht2d2(lmax=lmax, mmax=lmax, alm=a, loc=x, pointmap=out, epsilon=eps)

    if variant == "setpts":  # cuFINUFFT's point setup (setpts: the sort) inside every call
        def call():
            t.set_pts(x.T)  # nusht2d2 then finds its points current and does not redo it
            return synth()

        params["setup"] = "per call (set_pts)"
    else:  # nusht2d2 redoes setpts only when loc changes: the same loc every call reuses it
        call = synth
        params["setup"] = "cached (same loc every call)"
    return Case(call, lambda r: (cp.cuda.Device().synchronize(), r)[1], cp.asnumpy, params)


# lib id -> (environment flavor, platform, factory(kind, size, inputs, variant))
LIBS = {
    "jht": ("jax", "gpu", lambda k, s, i, v: make_jht(k, s, i, v, "auto")),
    "jht-jax": ("jax", "gpu", lambda k, s, i, v: make_jht(k, s, i, v, "jax")),
    "jht-cpu": ("jax", "cpu", lambda k, s, i, v: make_jht(k, s, i, v, "auto")),
    "jht-jax-cpu": ("jax", "cpu", lambda k, s, i, v: make_jht(k, s, i, v, "jax")),
    "ducc0": ("jax", "cpu", make_ducc0),
    "healpy": ("jax", "cpu", make_healpy),
    "s2fft": ("jax", "gpu", lambda k, s, i, v: make_s2fft(k, s, i, v, "jax")),
    "s2fft-cuda": ("jax", "gpu", lambda k, s, i, v: make_s2fft(k, s, i, v, "jax_cuda")),
    "s2fft-precompute": ("jax", "gpu", lambda k, s, i, v: make_s2fft(k, s, i, v, "precompute")),
    "s2fft-cpu": ("jax", "cpu", lambda k, s, i, v: make_s2fft(k, s, i, v, "jax")),
    "torch-harmonics": ("torch", "gpu", lambda k, s, i, v: make_torch_sht(k, s, i, v, "th")),
    "cuhpx": ("cuhpx", "gpu", lambda k, s, i, v: make_torch_sht(k, s, i, v, "cuhpx")),
    "shtns": ("cunusht", "gpu", lambda k, s, i, v: make_shtns(k, s, i, v, True)),
    "shtns-cpu": ("cunusht", "cpu", lambda k, s, i, v: make_shtns(k, s, i, v, False)),
    "cunusht": ("cunusht", "gpu", make_cunusht),
}


# --------------------------------------------------------------------------- #
# one case
# --------------------------------------------------------------------------- #
def _gpu_used_gb():
    """This process's GPU memory per nvidia-smi (what its allocators hold), or None."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.splitlines():
        pid, mib = (s.strip() for s in line.split(","))
        if pid == str(os.getpid()):
            return round(float(mib) / 1024, 3)
    return None


def _lib_peak_gb(flavor):
    try:
        if flavor == "jax":
            import jax

            s = jax.devices()[0].memory_stats() or {}
            return round(s["peak_bytes_in_use"] / 1e9, 3) if "peak_bytes_in_use" in s else None
        if flavor in ("torch", "cuhpx"):
            import torch

            return round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001  (a counter we cannot read is recorded as missing)
        return None
    return None


def _rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (2**30 if sys.platform == "darwin" else 2**20), 3)


def _errors(kind, got, inp, size):
    """The case's error against the ground truth."""
    if kind == "synth":
        ref = load(inp, "map_ref")[0]
        e = np.abs(got.reshape(-1) - ref)
        k = 2 * POLAR_RINGS * (POLAR_RINGS + 1)  # pixels in the first POLAR_RINGS rings
        sc = np.max(np.abs(ref))
        return dict(err_max=float(e.max() / sc), err_rms=float(np.sqrt(np.mean(e**2) / np.mean(ref**2))),
                    err_max_nonpolar=float(e[k:-k].max() / sc))
    if kind == "gauss":
        ref = load(inp, "gauss_ref")[0]
        e = np.abs(got - ref)
        return dict(err_max=float(e.max() / np.max(np.abs(ref))))
    if kind == "offgrid":
        ref = load(inp, "ref")[0]
        e = np.abs(got - ref)
        return dict(err_max=float(e.max() / np.max(np.abs(ref))),
                    err_rms=float(np.sqrt(np.mean(e**2) / np.mean(ref**2))))
    if kind == "grad":  # got: contraction of the gradient with a healpy-packed direction
        with open(os.path.join(inp, "meta.json")) as f:
            ref = json.load(f)["dir_ref"]
        out = dict(err_dir=float(abs(got(load(inp, "d")[0]) - ref) / abs(ref)))
        if os.path.exists(os.path.join(inp, "gradref.json")):
            with open(os.path.join(inp, "gradref.json")) as f:
                ref = json.load(f)["dir_ref"]
            out["err_grad"] = float(abs(got(load(inp, "gref")[0]) - ref) / abs(ref))
        return out
    if kind == "analysis":
        ref = load(inp, "alm_bl")[0]
        e = np.abs(got - ref)
        return dict(err_max=float(e.max()), err_rms=float(np.sqrt(np.mean(e**2))))
    raise NotImplementedError


def cmd_case(args):
    name, _, variant = args.lib.partition(":")
    flavor, plat, factory = LIBS[name]
    size = args.size
    inp = os.path.join(args.inputs, f"off_l{size}_p{args.npts}" if args.kind == "offgrid" else f"n{size}")
    rec = dict(lib=args.lib, kind=args.kind, size=size, npts=args.npts if args.kind == "offgrid" else None,
               host=platform.node(), time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    t0 = time.perf_counter()
    case = factory(args.kind, size, inp, variant)
    rec["t_setup_s"] = time.perf_counter() - t0
    dev = str(case.params.get("device", ""))
    if plat == "gpu" and dev.startswith("cpu"):  # a GPU library that fell back to the CPU
        raise RuntimeError(f"{args.lib} runs on {dev}, not a GPU")
    if name == "jht-cpu" and not case.params.get("native_cpu"):  # the native CPU kernels must load
        raise RuntimeError("jht-cpu: jht's native CPU kernels are not available")
    t0 = time.perf_counter()
    r = case.sync(case.call())
    rec["t_first_s"] = time.perf_counter() - t0
    # steady state: enough calls for ~args.budget seconds, at least 3 and at most 50
    t0 = time.perf_counter()
    r = case.sync(case.call())
    one = time.perf_counter() - t0
    reps = int(min(50, max(3, args.budget / max(one, 1e-6))))
    ts = [one]
    for _ in range(reps - 1):
        t0 = time.perf_counter()
        r = case.sync(case.call())
        ts.append(time.perf_counter() - t0)
    rec.update(t_median_ms=1e3 * statistics.median(ts), t_min_ms=1e3 * min(ts), reps=len(ts))
    rec["gpu_used_gb"] = _gpu_used_gb()
    rec["lib_peak_gb"] = _lib_peak_gb(flavor)
    rec.update(_errors(args.kind, case.fetch(r), inp, size))
    rec["host_rss_gb"] = _rss_gb()
    rec["ncpu"] = os.cpu_count()
    rec["ncpu_affinity"] = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    rec["params"] = case.params
    rec["status"] = "ok"
    line = json.dumps(rec)
    print(line, flush=True)
    with open(args.out, "a") as f:
        f.write(line + "\n")


# --------------------------------------------------------------------------- #
# matrices and the driver
# --------------------------------------------------------------------------- #
LADDER = [256, 512, 1024, 2048]
GPU_SYNTH = ["jht", "jht-jax", "s2fft", "s2fft-cuda", "s2fft-precompute", "cuhpx", "torch-harmonics"]
CPU_SYNTH = ["jht-cpu", "jht-jax-cpu", "ducc0", "healpy"]
OFFGRID = [(lmax, npts) for lmax in (1000, 2000, 4000) for npts in (10**6, 10**7)]


def matrix(name):
    """``(lib, kind, size, npts)`` tuples, each library's ladder ascending."""
    out = []
    if name in ("gpu", "all"):
        for lib in GPU_SYNTH:
            out += [(lib, "synth", n, None) for n in LADDER + [4096]]
        for lib in ["jht", "jht:vjp", "jht-jax", "jht-jax:vjp", "s2fft", "s2fft-cuda", "s2fft-precompute", "cuhpx",
                    "torch-harmonics"]:
            out += [(lib, "grad", n, None) for n in LADDER]
        for lib in ["jht", "s2fft", "s2fft:3", "s2fft-precompute", "s2fft-precompute:3", "cuhpx",
                    "torch-harmonics", "torch-harmonics:3"]:
            out += [(lib, "analysis", n, None) for n in LADDER]
        for lib in ["jht", "jht:prepared", "jht-jax", "cunusht", "cunusht:setpts"]:
            out += [(lib, "offgrid", lm, p) for lm, p in OFFGRID]
        out += [("shtns", "gauss", n, None) for n in LADDER]
    if name == "redo":  # after job 1225168: the CPU matrix again, and the JAX path's synthesis_vjp gradient
        out += [("jht-jax:vjp", "grad", n, None) for n in LADDER]
    if name in ("cpu", "all", "redo"):
        for lib in CPU_SYNTH:
            out += [(lib, "synth", n, None) for n in LADDER + [4096]]
        for lib in ["jht-cpu", "ducc0"]:
            out += [(lib, "grad", n, None) for n in LADDER]
        for lib in ["jht-cpu", "ducc0", "healpy"]:
            out += [(lib, "analysis", n, None) for n in LADDER]
        out += [(lib, "offgrid", lm, p) for lib in ("jht-cpu", "ducc0") for lm, p in OFFGRID]
        out += [(lib, "gauss", n, None) for lib in ("shtns-cpu", "ducc0") for n in LADDER]
    if name == "smoke":  # small sizes, every library and variant its environments provide
        small = [32, 64]
        for lib in LIBS:
            out += [(lib, k, n, None) for k in ("synth", "grad", "analysis", "gauss") for n in small]
            out += [(lib, "offgrid", 128, 20000)]
        for lib, kind in [("jht:vjp", "grad"), ("s2fft:3", "analysis"), ("s2fft-precompute:3", "analysis"),
                          ("torch-harmonics:3", "analysis")]:
            out += [(lib, kind, n, None) for n in small]
        out += [(lib, "offgrid", 128, 20000) for lib in ("jht:prepared", "cunusht:setpts")]
    return out


def cmd_run(args):
    pys = dict(p.split("=", 1) for p in args.py)
    only = set(args.libs) if args.libs else None
    failed = set()  # (lib, kind) whose ladder stopped
    for lib, kind, size, npts in matrix(args.matrix):
        name = lib.partition(":")[0]
        flavor, plat, _ = LIBS[name]
        if (only and name not in only) or (lib, kind) in failed or f"{name}@{kind}" in args.skip:
            continue
        if flavor not in pys:
            print(f"skip {lib} {kind} {size}: no --py {flavor}=...", flush=True)
            continue
        env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false")
        if plat == "cpu":
            env["JAX_PLATFORMS"] = "cpu"
            env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [pys[flavor], os.path.abspath(__file__), "case", "--lib", lib, "--kind", kind,
               "--size", str(size), "--inputs", args.inputs, "--out", args.out,
               "--budget", str(args.budget)] + (["--npts", str(npts)] if npts else [])
        t0 = time.perf_counter()
        try:
            p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=args.timeout)
            status = None if p.returncode == 0 else ("oom" if _looks_oom(p.stderr) else
                                                    "n/a" if "NotImplementedError" in p.stderr else "error")
            tail = p.stderr.strip().splitlines()[-15:]
            rc = p.returncode
        except subprocess.TimeoutExpired:
            status, tail, rc = "timeout", [], None
        if status:
            rec = dict(lib=lib, kind=kind, size=size, npts=npts, status=status, returncode=rc,
                       wall_s=time.perf_counter() - t0, stderr_tail=tail)
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            if status != "n/a":
                failed.add((lib, kind))


# smoke gate: catches convention errors (O(1): 0.8-6 measured for cuHPX's wrong (-1)^m), not
# accuracy, which is recorded per case (cuHPX's own gradient check is ~1e-2)
GATE_TOL = 0.1


def _gate_error(r):
    """The error a smoke record is gated on (None: not gated)."""
    k = r["kind"]
    if k == "grad":
        return r.get("err_grad", r.get("err_dir"))
    if k in ("synth", "offgrid"):
        return r.get("err_rms")
    if k == "gauss":
        return r.get("err_max")
    return None  # analysis: its accuracy is a result


def cmd_gate(args):
    """Decide, per library (id without variant) and kind, whether the timed matrices run it.

    A (library, kind) fails when a smoke case failed (error, out of memory, timeout) or its
    gated error is not below ``GATE_TOL``. Prints the libraries with at least one passing
    kind; ``--skip-out`` gets the failed ``lib@kind`` pairs; reasons go to stderr.
    """
    recs = [json.loads(line) for f in args.smoke for line in open(f)]
    bad, ok = {}, set()
    for r in recs:
        key = (r["lib"].partition(":")[0], r["kind"])
        if r["status"] in ("error", "oom", "timeout"):
            bad.setdefault(key, f"{r['size']}: {r['status']} {(r.get('stderr_tail') or [''])[-1][:120]}")
        elif r["status"] == "ok":
            e = _gate_error(r)
            if e is not None and not e < GATE_TOL:
                bad.setdefault(key, f"{r['size']}: error {e:.1e}")
            else:
                ok.add(key)
    for (n, k), why in sorted(bad.items()):
        print(f"gate: {n} {k} excluded ({why})", file=sys.stderr)
    if args.skip_out:
        with open(args.skip_out, "w") as f:
            f.write(" ".join(f"{n}@{k}" for n, k in sorted(bad)) + "\n")
    print(" ".join(sorted({n for n, k in ok if (n, k) not in bad})))


def _looks_oom(err: str) -> bool:
    err = err.lower()
    return any(s in err for s in ("out of memory", "resource_exhausted", "cudaerrormemoryallocation",
                                  "memoryerror", "cannot allocate memory"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("inputs")
    a.add_argument("--out", required=True)
    a.add_argument("--nside", type=int, nargs="*", default=[])
    a.add_argument("--offgrid", nargs="*", default=[], help="lmax:npts")
    a.set_defaults(fn=cmd_inputs)
    c = sub.add_parser("case")
    c.add_argument("--lib", required=True, help=f"one of {sorted(LIBS)}, optionally :variant")
    c.add_argument("--kind", required=True, choices=["synth", "grad", "analysis", "offgrid", "gauss"])
    c.add_argument("--size", type=int, required=True, help="nside (lmax for --kind offgrid)")
    c.add_argument("--npts", type=int)
    c.add_argument("--inputs", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--budget", type=float, default=3.0, help="seconds of steady calls")
    c.set_defaults(fn=cmd_case)
    r = sub.add_parser("run")
    r.add_argument("--matrix", required=True, choices=["gpu", "cpu", "all", "smoke", "redo"])
    r.add_argument("--inputs", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--py", action="append", default=[], help="flavor=python (jax, torch, cuhpx, cunusht)")
    r.add_argument("--libs", nargs="*", help="restrict to these libraries")
    r.add_argument("--skip", nargs="*", default=[], help="lib@kind pairs not to run")
    r.add_argument("--timeout", type=float, default=3600.0)
    r.add_argument("--budget", type=float, default=3.0)
    r.set_defaults(fn=cmd_run)
    g = sub.add_parser("gate")
    g.add_argument("smoke", nargs="+", help="smoke JSONL files")
    g.add_argument("--skip-out", help="write the failed lib@kind pairs here")
    g.set_defaults(fn=cmd_gate)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
