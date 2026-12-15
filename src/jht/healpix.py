"""HEALPix RING geometry, the a_lm layout, and the on-grid transforms.

Conventions (checked against healpy / ducc0; pinned in ``docs/conventions.md``):

* a_lm: healpy m-major triangular packing, ``idx(l,m) = m*(2*lmax+1-m)//2 + l``,
  only ``m >= 0`` stored, size ``(lmax+1)(lmax+2)/2``.
* orthonormal Y_lm with the Condon-Shortley phase (``map = sum a_lm Y_lm``).
* spin s > 0 (1, 2 or 3): a_lm are (E, B) and maps the real and imaginary parts (Q, U) of
  the spin-s field, polarization HEALPix-internal (COSMO); no pixel window (healpy
  ``pixwin=False``).

:func:`synthesis` is ``S: a_lm -> map``. :func:`adjoint_synthesis` is its exact transpose
``S^T`` (unweighted, not the weighted analysis): the operator a linear solve needs and,
up to the ``(2 - delta_m0)`` metric, the cotangent of synthesis.

Each transform is a Legendre contraction over the north half-grid (:mod:`jht._recursion`,
or the native kernels) and a ring stage: per-ring phases, the m-fold, and the azimuthal
FFTs batched by ring length. Kernels are ``jit``-compiled and cached per
``(nside, lmax, spin)`` and global setting (:func:`_prepare`), so repeated calls (e.g.
the iteration in :func:`jht.analysis`) reuse one compiled kernel. :mod:`jht._reference`
is an eager oracle for the same transforms. Library code does not enable x64; callers
opt in per entry point.
"""

from __future__ import annotations

import dataclasses
import warnings
from functools import lru_cache
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ._azimuth import (
    build_cap_plan,
    cap_adjoint,
    cap_gather_mask,
    cap_synth,
    get_azimuth_fft_mode,
    get_cap_chunk,
)
from . import _backend
from ._native_legendre import adjoint_eo, adjoint_ns, synth_eo, synth_ns
from ._native_ring import ring_adjoint, ring_synth
from ._recursion import (
    _fold_np,
    build_recursion_plan,
    get_ell_block,
    lambda_blocks_one,
    lambda_blocks_two,
    resolve_ell_block,
)


# --------------------------------------------------------------------------- #
# a_lm layout (healpy)
# --------------------------------------------------------------------------- #
def alm_size(lmax: int) -> int:
    """Number of healpy-packed a_lm for band limit ``lmax``: ``(lmax+1)(lmax+2)/2``."""
    return (lmax + 1) * (lmax + 2) // 2


def alm_column_base(m: int, lmax: int) -> int:
    """Start index of the contiguous column ``a_{l,m}, l = m..lmax``."""
    return m * (2 * lmax + 1 - m) // 2 + m


@lru_cache(maxsize=None)
def alm_metric_weight(lmax: int) -> np.ndarray:
    """Per-mode inner-product weight ``G = 2 - delta_{m0}``, shape ``(alm_size(lmax),)``.

    Only ``m >= 0`` is stored; a real field's ``m < 0`` half follows by conjugate
    symmetry, so the a_lm inner product (and power) weighs ``m=0`` by 1 and ``m>0`` by 2.
    :func:`adjoint_synthesis` is the transpose of :func:`synthesis` in this metric
    (``<S a, v>_map == <a, S^T v>_alm``), and it relates JAX's native VJP to the adjoint:

        ``jax.vjp(synthesis)(v) == G * conj(adjoint_synthesis(v))``

    exactly for spin 0; for spin s > 0 exactly at ``m>0``, the ``m=0`` modes carrying an
    extra E/B-mixing term (``docs/conventions.md``).
    """
    ms = np.concatenate([np.full(lmax + 1 - m, m) for m in range(lmax + 1)])
    w = np.where(ms == 0, 1.0, 2.0)
    w.setflags(write=False)  # cached: an in-place change would reach every later caller
    return w


def _tri_dense_maps(lmax: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Index maps between healpy-triangular a_lm and the dense ``(M, lmax+1)`` grid.

    Returns ``(gather_idx, valid_mask, pack_idx)``:
    * ``gather_idx[m,l]`` -> flat triangular index (0 where invalid), for
      ``tri_to_dense`` (alm -> dense, a gather);
    * ``valid_mask[m,l]`` -> True where ``l >= m``;
    * ``pack_idx[k]`` -> flat dense index ``m*M + l`` of triangular entry ``k``, for
      ``dense_to_tri`` (dense -> alm) as the gather ``dense.ravel()[pack_idx]``; a
      scatter there is far slower in fp64 on GPU (``docs/architecture.md``).
    """
    M = lmax + 1
    gather = np.zeros((M, M), dtype=np.int64)
    valid = np.zeros((M, M), dtype=bool)
    pack = np.zeros(alm_size(lmax), dtype=np.int64)
    for m in range(M):
        base = alm_column_base(m, lmax)
        ells = np.arange(m, lmax + 1)
        idx = base + (ells - m)
        gather[m, m:] = idx
        valid[m, m:] = True
        pack[idx] = m * M + ells
    return gather, valid, pack


# --------------------------------------------------------------------------- #
# RING geometry
# --------------------------------------------------------------------------- #
class RingInfo:
    """Per-ring HEALPix RING geometry for one ``nside`` (NumPy, static).

    Rings are indexed ``0 .. nrings-1`` north to south (``nrings = 4*nside - 1``). Per ring:
    ``z`` (``cos theta``), ``versine`` ``(2, nrings)`` = ``(1 - z, 1 + z)`` (in the polar
    caps formed from the ring index, not from ``z``), ``npix_ring``, ``phi0``
    (azimuth of the first pixel) and ``startpix``. Also ``nside`` and ``npix``.
    """

    def __init__(self, nside: int):
        i = np.arange(1, 4 * nside, dtype=np.int64)  # 1-based ring index
        npr = np.empty(i.shape, dtype=np.int64)
        z = np.empty(i.shape, dtype=np.float64)
        phi0 = np.empty(i.shape, dtype=np.float64)

        north = i < nside
        south = i > 3 * nside
        equ = ~north & ~south

        # versine (1 - z, 1 + z): in a polar cap the small one is t = i^2 / (3 nside^2), which
        # 1 - z from a float64 z holds only to ~1e-16 nside^2 / i^2 relative; the recursion
        # seeds take it from here (_recursion.ring_logs).
        versine = np.empty((2,) + i.shape, dtype=np.float64)

        npr[north] = 4 * i[north]
        t = i[north] ** 2 / (3.0 * nside**2)
        z[north] = 1.0 - t
        versine[:, north] = t, 2.0 - t
        phi0[north] = np.pi / (4.0 * i[north])

        ii = 4 * nside - i[south]
        npr[south] = 4 * ii
        t = ii**2 / (3.0 * nside**2)
        z[south] = -(1.0 - t)
        versine[:, south] = 2.0 - t, t
        phi0[south] = np.pi / (4.0 * ii)

        ieq = i[equ]
        npr[equ] = 4 * nside
        z[equ] = 4.0 / 3.0 - 2.0 * ieq / (3.0 * nside)
        versine[:, equ] = 1.0 - z[equ], 1.0 + z[equ]
        phi0[equ] = np.where((ieq - nside) % 2 == 0, np.pi / (4.0 * nside), 0.0)

        self.nside = nside
        self.npix = 12 * nside**2
        self.z = z
        self.versine = versine  # (2, nrings): 1 - z, 1 + z
        self.npix_ring = npr
        self.phi0 = phi0
        self.startpix = np.concatenate([[0], np.cumsum(npr)[:-1]])
        self.nrings = len(i)


class _RingGroup(NamedTuple):
    """Rings sharing a length ``N`` (statically batched into one FFT)."""

    N: int
    ring_idx: np.ndarray  # (n_g,) ring indices into the (nrings,) arrays
    pix_idx: np.ndarray  # (n_g, N) flat pixel indices in the map
    k_plus: np.ndarray  # (M,)   +m fold-in columns  (m mod N)
    k_minus: np.ndarray  # (M-1,) -m fold-in columns  ((-m) mod N), m>=1
    g_plus: np.ndarray  # (M,)   +m gather columns    (m mod N)
    g_minus: np.ndarray  # (M,)   -m gather columns    ((-m) mod N)


def _ring_groups(geo: RingInfo, lmax: int) -> list[_RingGroup]:
    m_pos = np.arange(lmax + 1)
    groups = []
    for N in np.unique(geo.npix_ring):
        N = int(N)
        ring_idx = np.flatnonzero(geo.npix_ring == N)
        pix_idx = geo.startpix[ring_idx][:, None] + np.arange(N)[None, :]
        groups.append(
            _RingGroup(
                N=N,
                ring_idx=ring_idx,
                pix_idx=pix_idx,
                k_plus=m_pos % N,
                k_minus=(-m_pos[1:]) % N,
                g_plus=m_pos % N,
                g_minus=(-m_pos) % N,
            )
        )
    return groups


# --------------------------------------------------------------------------- #
# prepared (cached) transform kernels
# --------------------------------------------------------------------------- #
def _check_spin(spin: int) -> None:
    """Raise ``NotImplementedError`` unless ``spin`` is an on-grid spin (0, 1, 2 or 3)."""
    if spin not in (0, 1, 2, 3):
        raise NotImplementedError(f"spin={spin} unsupported (0, 1, 2, 3)")


class _Prepared(NamedTuple):
    synth: Callable[..., jax.Array]  # (alm, lam) -> map; lam None = run the recursion
    adj: Callable[..., jax.Array]  # (map, lam) -> alm


def _opaque(fn):
    """Wrap a transform kernel in a save-nothing ``jax.checkpoint``.

    Under ``grad`` of a scanned body (e.g. ``lax.map`` over sims), JAX partial-evaluates
    the body and hoists work that depends only on loop constants out of the loop. The
    Legendre recursion depends only on the grid, so without a boundary its stacked per-l
    output ``(lmax+1, lmax+1, 2 nside)`` becomes a loop constant. The checkpoint keeps
    each kernel one unit, so the backward recomputes it per transform instead. Forward
    mode is unaffected.
    """
    return jax.checkpoint(fn, policy=jax.checkpoint_policies.nothing_saveable)


@lru_cache(maxsize=None)
def _prepare(
    nside: int,
    lmax: int,
    spin: int,
    fft_mode: str = "unrolled",
    ell_block: int | str = "auto",
    cap_chunk: int | str = "auto",
    native: bool = False,
) -> _Prepared:
    # ``fft_mode``, ``ell_block``, ``cap_chunk`` and ``native`` are cache-key arguments:
    # synthesis / adjoint_synthesis read the process-global settings and pass them in, so
    # changing one compiles a fresh kernel instead of returning a stale one. Never read a
    # global setting inside this cached body: the key would not see it. ``native``: the
    # Legendre contraction and the ring stage run the platform's native kernels (CPU or
    # CUDA) where loaded (``jht._native_legendre``, ``jht._native_ring``); other platforms
    # keep the JAX implementation.
    _check_spin(spin)
    # cached, so each warning fires once per key, not per call
    if not getattr(jax.config, "jax_enable_x64", True):  # getattr: the attr is dynamic (mypy)
        warnings.warn(
            "jht: jax_enable_x64 is OFF -- transforms will silently run in float32 "
            "(~1e-5 accuracy tier, far below the documented float64 contract). "
            'Enable it before creating any array: jax.config.update("jax_enable_x64", True).',
            stacklevel=2,
        )
    if 2 * lmax > 3 * nside:  # lmax > 1.5*nside, in exact integer arithmetic
        warnings.warn(
            f"jht: lmax={lmax} exceeds the HEALPix band-limit ceiling 1.5*nside "
            f"(= {1.5 * nside:g} for nside={nside}); the transform is validated up to "
            "the ceiling (to nside=4096), accuracy above it is not (see docs/validation.md).",
            stacklevel=2,
        )
    geo = RingInfo(nside)
    # Static tables stay NumPy, not jnp: _prepare is cached, and a device array first built
    # under a jit / grad / lax.scan trace is a tracer that leaks (UnexpectedTracerError)
    # when the returned closures run under a later trace.
    gather, valid, pack = _tri_dense_maps(lmax)
    # ring stage: with ``native``, the ``jht._native_ring`` primitives build the JAX ring
    # stage (and its npix-sized index tables) only when lowered for a platform without
    # kernels; fft_mode / cap_chunk apply to the JAX ring stage only
    ring = None if native else _ring_stage(nside, lmax, spin, fft_mode, cap_chunk)
    rkw = dict(nside=nside, lmax=lmax, spin=spin, native=native, fft_mode=fft_mode,
               cap_chunk=cap_chunk)
    # the recursion runs on the north half + equator: rings 0..2*nside-1
    x_half = geo.z[: 2 * nside]
    vers = geo.versine[:, : 2 * nside]

    def tri_to_dense(alm):  # (K,) -> (M, lmax+1)
        return jnp.where(valid, alm[gather], 0.0 + 0.0j)

    def dense_to_tri(b_dense):  # (M, lmax+1) -> (K,): gather, not scatter (fp64 GPU)
        return b_dense.ravel()[pack]

    if spin == 0:
        plan = build_recursion_plan(x_half, 0, lmax, vers)

        @jax.jit
        def synth(alm, lam):
            Ftot, Fsig = synth_eo(plan, x_half, tri_to_dense(alm), ell_block, lam, native=native)
            return ring_synth(ring, jnp.stack([Ftot, Fsig])[None], **rkw)

        @jax.jit
        def adj(m, lam):
            V = ring_adjoint(ring, m, **rkw)  # (1, 2, M, T)
            return dense_to_tri(adjoint_eo(plan, x_half, V[0, 0], V[0, 1], ell_block, lam,
                                           native=native))

        return _Prepared(_opaque(synth), _opaque(adj))

    plan_p = build_recursion_plan(x_half, spin, lmax, vers)
    plan_m = build_recursion_plan(x_half, -spin, lmax, vers)
    # +s a = -(aE + i aB), -s a = -sigma (aE - i aB), sigma = (-1)^s (docs/conventions.md)
    sigma = float((-1) ** spin)

    @jax.jit
    def synth_s(alm2d, lam):  # (2, K) -> (2, npix)
        aE = tri_to_dense(alm2d[0])
        aB = tri_to_dense(alm2d[1])
        FpN, FpS, FmN, FmS = synth_ns(
            plan_p, plan_m, x_half, -(aE + 1j * aB), -sigma * (aE - 1j * aB), ell_block, lam,
            native=native,
        )
        return ring_synth(ring, jnp.stack([jnp.stack([FpN, FpS]), jnp.stack([FmN, FmS])]), **rkw)

    @jax.jit
    def adj_s(maps2d, lam):  # (2, npix) -> (2, K)
        V = ring_adjoint(ring, maps2d, **rkw)  # (2, 2, M, T)
        p, m = adjoint_ns(
            plan_p, plan_m, x_half, V[0, 0], V[0, 1], V[1, 0], V[1, 1], ell_block, lam,
            native=native,
        )
        aE = 0.5 * (-p - sigma * m)
        aB = 0.5 * (1j * p - 1j * sigma * m)
        return jnp.stack([dense_to_tri(aE), dense_to_tri(aB)])

    return _Prepared(_opaque(synth_s), _opaque(adj_s))


# --------------------------------------------------------------------------- #
# ring stage (JAX): half-grid spectra <-> map
# --------------------------------------------------------------------------- #
class _RingStage(NamedTuple):
    synth: Callable[[jax.Array], jax.Array]  # F (nch, 2, M, T) -> map
    adj: Callable[[jax.Array], jax.Array]  # map -> V (nch, 2, M, T)


@lru_cache(maxsize=None)
def _ring_stage(
    nside: int, lmax: int, spin: int, fft_mode: str = "unrolled", cap_chunk: int | str = "auto"
) -> _RingStage:
    """The JAX ring stage of the on-grid transforms, between half-grid spectra and the map.

    ``synth(F)``: ``F`` is ``(nch, 2, M, T)`` complex (``nch`` = 1 for spin 0, 2 for spin
    s > 0 with channels +s, -s; ``T = 2*nside`` north rings, equator last), the half-grid
    contraction's output: per channel the north and south sums (spin 0: ``F_total``,
    ``F_signed``). The south ring ``4*nside-2-t`` takes ``(-1)^m`` times the south sum of
    ring ``t`` (the equator's south slot is unused). Each ring's spectrum is multiplied by
    ``e^{i m phi0}``, folded into the ring length (``+m`` and the conjugate ``-m`` half,
    ``m >= 1``; for spin s > 0 the ``-m`` half is the conjugate of the -s channel) and
    inverse FFT'd. Returns the RING-order map: ``(npix,)`` real, or ``(2, npix)`` (Q, U).

    ``adj(map)``: the adjoint used by :func:`adjoint_synthesis` (forward FFT per ring,
    ``e^{-i m phi0}``, south rings times ``(-1)^m``), returning ``(nch, 2, M, T)`` with a
    zero south slot at the equator.

    ``fft_mode`` / ``cap_chunk`` select the azimuth-FFT strategy (:mod:`jht._azimuth`).
    Static tables are NumPy; per-(m, ring) phases are built in-trace.
    """
    geo = RingInfo(nside)
    npix = geo.npix
    groups = _ring_groups(geo, lmax)

    # per-(m, ring) azimuth phase e^{i m phi0_r}, built in-trace so the (M, nrings) table is
    # a runtime buffer, not an embedded constant per use
    m_pos = np.arange(lmax + 1)

    def phase_table():  # (M, nrings)
        z = 1j * jnp.asarray(m_pos, dtype=jnp.float64)[:, None] * jnp.asarray(geo.phi0)[None, :]
        return jax.lax.optimization_barrier(jnp.exp(z))

    # Assembly: the groups' ring values are concatenated in group order (``buf``) and put in
    # map-pixel / ring-column order by one static permutation gather (``pix_to_buf`` /
    # ``ring_to_col``), not ~nside per-group fp64 complex scatters, which exceed the GPU
    # compiler's (ptxas) limits at nside=2048. Each ring keeps its exact length-N FFT.
    buf_pix = np.concatenate([g.pix_idx.ravel() for g in groups])  # (npix,) permutation
    pix_to_buf = np.empty(npix, dtype=np.int64)
    pix_to_buf[buf_pix] = np.arange(npix)
    ring_order = np.concatenate([g.ring_idx for g in groups])  # (nrings,) permutation
    ring_to_col = np.empty(geo.nrings, dtype=np.int64)
    ring_to_col[ring_order] = np.arange(geo.nrings)

    # Rings 0..2*nside-1 are the north half and equator; ring 4*nside-2-r is the south
    # reflection of north ring r (r = 0..2*nside-2); the equator is its own reflection.
    t_half = 2 * nside
    south_src = np.arange(t_half - 1)  # north non-equator half indices
    south_tgt = 4 * nside - 2 - south_src  # their south full-ring indices
    sign_m = ((-1.0) ** np.arange(lmax + 1))[:, None]  # (M, 1)

    def build_full(Ftot, Fsig):  # (M, t_half) x2 -> (M, nrings) full F
        F = jnp.zeros((lmax + 1, geo.nrings), dtype=jnp.complex128)
        F = F.at[:, :t_half].set(Ftot, unique_indices=True)
        return F.at[:, south_tgt].set(sign_m * Fsig[:, south_src], unique_indices=True)

    def fold_south(V):  # (M, nrings) -> Vn (north half), Vs = (-1)^m V_south
        Vs = jnp.zeros((lmax + 1, t_half), dtype=jnp.complex128)
        Vs = Vs.at[:, south_src].set(V[:, south_tgt], unique_indices=True)
        return V[:, :t_half], sign_m * Vs

    # Looped mode: the polar-cap FFTs run as one common-length chirp-z ``lax.scan``
    # (jht._azimuth) and the per-length loop keeps only the belt. nside=1 has no caps (one
    # group) and stays unrolled.
    looped = fft_mode == "looped" and len(groups) > 1
    if looped:
        cap_plan = build_cap_plan(geo, groups[:-1], lmax, cap_chunk)
        azimuth_groups = groups[-1:]  # belt only; caps handled by the chirp-z scan
    else:
        azimuth_groups = groups

    if spin == 0:

        def synth(F):  # (1, 2, M, T) -> (npix,)
            G = build_full(F[0, 0], F[0, 1]) * phase_table()  # (M, nrings)
            cols = [jnp.real(cap_synth(cap_plan, G, G))] if looped else []
            for g in azimuth_groups:
                Cp = G[:, g.ring_idx]  # (M, n_g)
                D = jnp.zeros((g.ring_idx.size, g.N), dtype=jnp.complex128)
                D = D.at[:, g.k_plus].add(Cp.T)
                D = D.at[:, g.k_minus].add(jnp.conj(Cp[1:].T))
                cols.append(jnp.real(jnp.fft.ifft(D, axis=1) * g.N).ravel())  # (n_g*N,)
            return jnp.concatenate(cols)[pix_to_buf]  # one gather, not ~nside scatters

        def adj(m):  # (npix,) -> (1, 2, M, T)
            cols = []
            if looped:
                g_in, cmask = cap_gather_mask(cap_plan)
                vg = (m[g_in] * cmask).astype(jnp.complex128)  # (n_cap,2,n_out)
                cols.append(cap_adjoint(cap_plan, vg)[0])  # (M, n_cap*2)
            conj_phase = jnp.conj(phase_table())
            for g in azimuth_groups:
                fr = jnp.fft.fft(m[g.pix_idx], axis=1)  # (n_g, N)
                ph = conj_phase[:, g.ring_idx].T  # (n_g, M)
                cols.append((fr[:, g.g_plus] * ph).T)  # (M, n_g)
            V = jnp.concatenate(cols, axis=1)[:, ring_to_col]  # (M, nrings), one gather
            Vn, Vs = fold_south(V)
            return jnp.stack([Vn, Vs])[None]

        return _RingStage(synth, adj)

    _check_spin(spin)

    def synth2(F):  # (2, 2, M, T) -> (2, npix)
        phase = phase_table()
        Fp = build_full(F[0, 0], F[0, 1]) * phase
        Fm = build_full(F[1, 0], F[1, 1]) * phase
        cols = [cap_synth(cap_plan, Fp, Fm)] if looped else []
        for g in azimuth_groups:
            Cp = Fp[:, g.ring_idx]
            Cm = Fm[:, g.ring_idx]
            D = jnp.zeros((g.ring_idx.size, g.N), dtype=jnp.complex128)
            D = D.at[:, g.k_plus].add(Cp.T)
            D = D.at[:, g.k_minus].add(jnp.conj(Cm[1:].T))
            cols.append((jnp.fft.ifft(D, axis=1) * g.N).ravel())  # complex (n_g*N,)
        qu = jnp.concatenate(cols)[pix_to_buf]  # (npix,) complex, one gather
        return jnp.stack([jnp.real(qu), jnp.imag(qu)])

    def adj2(maps2d):  # (2, npix) -> (2, 2, M, T)
        colsp = []
        colsm = []
        if looped:
            g_in, cmask = cap_gather_mask(cap_plan)
            QpiU = (maps2d[0] + 1j * maps2d[1])[g_in] * cmask  # (n_cap,2,n_out)
            QmiU = (maps2d[0] - 1j * maps2d[1])[g_in] * cmask
            Vc = cap_adjoint(cap_plan, jnp.concatenate([QpiU, QmiU], axis=1))  # (2, M, n_cap*2)
            colsp.append(Vc[0])
            colsm.append(Vc[1])
        conj_phase = jnp.conj(phase_table())
        for g in azimuth_groups:
            W = jnp.fft.fft(maps2d[0][g.pix_idx] + 1j * maps2d[1][g.pix_idx], axis=1)  # (n_g, N)
            ph = conj_phase[:, g.ring_idx].T  # (n_g, M)
            colsp.append((W[:, g.g_plus] * ph).T)  # (M, n_g)
            colsm.append((jnp.conj(W[:, g.g_minus]) * ph).T)  # (M, n_g)
        Vp = jnp.concatenate(colsp, axis=1)[:, ring_to_col]  # (M, nrings), one gather
        Vm = jnp.concatenate(colsm, axis=1)[:, ring_to_col]
        Vpn, Sp = fold_south(Vp)
        Vmn, Sm = fold_south(Vm)
        return jnp.stack([jnp.stack([Vpn, Sp]), jnp.stack([Vmn, Sm])])

    return _RingStage(synth2, adj2)


# --------------------------------------------------------------------------- #
# stored Legendre tables
# --------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True)
class LegendreTables:
    """Stored lambda tables for one ``(nside, lmax, spin)``, from :func:`legendre_tables`.

    A pytree: ``lam`` (``(lam,)`` for spin 0, ``(lam_p, lam_m)`` for spin s > 0, each
    ``(nb, K, R, T)`` float64) are its leaves; ``nside``, ``lmax``, ``spin`` and the
    l-block ``ell_block`` (= ``K``) are static metadata.  Pass it to the transforms as
    ``tables=``, and into any ``jit`` / ``lax.scan`` as an argument, never as a
    closed-over value: a closed-over array is compiled into the program as a constant
    (one copy per use, loaded outside JAX's GPU memory pool).
    """

    lam: tuple
    nside: int
    lmax: int
    spin: int
    ell_block: int


jax.tree_util.register_dataclass(
    LegendreTables, data_fields=["lam"], meta_fields=["nside", "lmax", "spin", "ell_block"]
)


def _table_block(nside: int, lmax: int, spin: int, ell_block: int | str | None) -> int:
    fold = _fold_np(lmax, abs(spin))
    setting = get_ell_block() if ell_block is None else ell_block
    return resolve_ell_block(setting, fold.R, 2 * nside, 1 if spin == 0 else 2)


def legendre_tables_nbytes(
    nside: int, lmax: int, spin: int = 0, ell_block: int | str | None = None
) -> int:
    """Device bytes of :func:`legendre_tables` for these arguments.

    ``8 * n_tab * nb * K * R * T`` with ``n_tab`` = 1 (spin 0) or 2 (spin s > 0),
    ``R = ceil((lmax+1)/2)`` folded rows, ``T = 2*nside`` half-grid colatitudes,
    ``K`` the l-block (``ell_block``, default the current :func:`jht.set_ell_block`
    setting) and ``nb = ceil(S/K)`` blocks over the ``S ~ lmax+2`` folded steps.
    About 2.5 GB per table at ``nside=512, lmax=768``.
    """
    _check_spin(spin)
    fold = _fold_np(lmax, spin)
    K = _table_block(nside, lmax, spin, ell_block)
    nb = -(-fold.S // K)
    return 8 * (1 if spin == 0 else 2) * nb * K * fold.R * 2 * nside


@lru_cache(maxsize=None)
def _table_builder(nside: int, lmax: int, spin: int, K: int) -> Callable[[], tuple]:
    geo = RingInfo(nside)
    x_half, vers = geo.z[: 2 * nside], geo.versine[:, : 2 * nside]
    if spin == 0:
        plan = build_recursion_plan(x_half, 0, lmax, vers)
        return jax.jit(lambda: (lambda_blocks_one(plan, x_half, K),))
    plan_p = build_recursion_plan(x_half, spin, lmax, vers)
    plan_m = build_recursion_plan(x_half, -spin, lmax, vers)
    return jax.jit(lambda: tuple(lambda_blocks_two(plan_p, plan_m, x_half, K)))


def legendre_tables(
    nside: int, lmax: int, spin: int = 0, ell_block: int | str | None = None
) -> LegendreTables:
    """Precompute the Legendre (spin 0) or Wigner-d (spin s > 0) tables the transforms use.

    With ``tables=`` the on-grid transforms (:func:`synthesis`,
    :func:`adjoint_synthesis`, :func:`jht.analysis`) read lambda from these tables
    instead of running the l-recursion on every call: the table holds the values the
    recursion produces, and the contraction is unchanged. Use it when one
    ``(nside, lmax, spin)`` is transformed many times and the memory is available; the
    size is :func:`legendre_tables_nbytes` (gigabytes from nside 512; spin s > 0 holds two
    tables). Only the JAX contraction reads them: the native kernels recompute the
    recursion and warn once that the tables go unused.

    ``ell_block`` fixes the table's l-block ``K`` (default: the current
    :func:`jht.set_ell_block` setting); the transforms then contract in blocks of that
    ``K``. Called eagerly the result is a concrete device array; called inside a ``jit``
    it is built in-trace. Pass it into jitted code as an argument.
    """
    _check_spin(spin)
    K = _table_block(nside, lmax, spin, ell_block)
    lam = _table_builder(int(nside), int(lmax), int(spin), K)()
    return LegendreTables(tuple(lam), int(nside), int(lmax), int(spin), K)


def _tracer_type() -> type:
    from jax._src.core import Tracer

    return Tracer


def _under_jit() -> bool:
    """True while staging a jaxpr (``jit``, ``lax.scan`` / ``map`` bodies)."""
    from jax._src import core as _core

    f = getattr(_core, "unsafe_am_i_under_a_jit", None) or getattr(
        _core, "unsafe_am_i_under_a_jit_DO_NOT_USE", None
    )
    return bool(f()) if f is not None else False


_warned_tables_unused: list[bool] = []


def _native_for(what: str, tables: Any) -> bool:
    """Whether the transform's Legendre contraction runs natively (:mod:`jht._backend`).

    Warns once per process when stored ``tables`` would go unused because the default
    device's native kernels (CPU or CUDA) run the contraction."""
    native = _backend.use_native_legendre(what)
    if native and tables is not None and not _warned_tables_unused:
        platform = _backend.default_platform()
        from . import _native, _native_cuda

        if (platform == "cpu" and _native.available()) or (
                platform == "gpu" and _native_cuda.covers("legendre_synth", 0)):
            _warned_tables_unused.append(True)
            warnings.warn(
                "jht: the native Legendre contraction recomputes the recursion and does not "
                "read stored tables (tables=); they are used only by the JAX implementation "
                '(jht.set_backend("jax")).',
                stacklevel=3,
            )
    return native


def _lam_arg(tables: Any, nside: int, lmax: int, spin: int):
    """Validate ``tables`` for one transform; return the contraction's ``lam`` argument."""
    if tables is None:
        return None
    if not isinstance(tables, LegendreTables):
        raise TypeError(f"tables must be a jht.LegendreTables, got {type(tables).__name__}")
    if (tables.nside, tables.lmax, tables.spin) != (nside, lmax, spin):
        raise ValueError(
            f"tables are for (nside, lmax, spin) = {(tables.nside, tables.lmax, tables.spin)}, "
            f"transform is {(nside, lmax, spin)}"
        )
    if _under_jit() and not all(isinstance(a, _tracer_type()) for a in tables.lam):
        raise ValueError(
            "concrete Legendre tables inside a jit / lax.scan trace would be compiled in as "
            "constants; pass the LegendreTables into the jitted function as an argument"
        )
    return tables.lam[0] if spin == 0 else tuple(tables.lam)


# --------------------------------------------------------------------------- #
# public transforms
# --------------------------------------------------------------------------- #
def synthesis(alm, nside: int, lmax: int, spin: int = 0, *, tables=None) -> jax.Array:
    """Synthesis ``S: a_lm -> map`` on the HEALPix RING grid.

    Parameters
    ----------
    alm : complex array
        healpy-packed coefficients (conventions in the module docstring): shape
        ``(alm_size(lmax),)`` for ``spin=0``, ``(2, alm_size(lmax))`` (E, B) for
        ``spin`` 1, 2 or 3 (modes with ``l < spin`` do not enter). Any other shape raises
        ``ValueError``.
    nside, lmax : int
        HEALPix resolution and band limit; validated up to ``lmax = 1.5*nside`` (warns
        above it).
    spin : int
        ``0`` (a scalar field, e.g. temperature), or ``1``, ``2``, ``3`` (a spin-s field;
        ``2`` is polarization Q/U). Other values raise ``NotImplementedError``.
    tables : LegendreTables, optional
        Stored tables from :func:`legendre_tables` for this ``(nside, lmax, spin)``;
        read in place of the l-recursion.

    Returns
    -------
    map : real array, ``(12 nside**2,)`` for ``spin=0`` or ``(2, 12 nside**2)``
        (Q, U: the real and imaginary parts of the spin-s field) for ``spin > 0``, in RING
        order.
    """
    alm = jnp.asarray(alm)
    expect = (alm_size(lmax),) if spin == 0 else (2, alm_size(lmax))
    if alm.shape != expect:
        raise ValueError(
            f"alm shape {alm.shape} != expected {expect} for lmax={lmax}, spin={spin} "
            "(a wrong-size alm would otherwise be silently clamped by the gather)"
        )
    lam = _lam_arg(tables, nside, lmax, spin)
    native = _native_for("synthesis", tables)
    prep = _prepare(
        nside, lmax, spin, get_azimuth_fft_mode(), get_ell_block(), get_cap_chunk(), native
    )
    return prep.synth(alm, lam)


def adjoint_synthesis(m, nside: int, lmax: int, spin: int = 0, *, tables=None) -> jax.Array:
    """Exact transpose ``S^T = Y^H : map -> a_lm`` of :func:`synthesis`.

    ``b_{l,m} = sum_p conj(Y_{l,m}(p)) m_p``, with no quadrature weights: not the
    approximate inverse (:func:`jht.analysis`) but the operator a linear solve needs. It
    satisfies

        adjoint_synthesis(v) == (Npix / 4pi) * healpy.map2alm(v, iter=0)   (no weights)

    and ``<S a, v>_map == <a, S^T v>_alm`` in the ``(2 - delta_{m0})``-weighted a_lm inner
    product (:func:`alm_metric_weight`); the spin-s adjoint carries the factor 1/2 that
    makes this hold.

    ``m``: real map, ``(npix,)`` for ``spin=0`` or ``(2, npix)`` (Q, U) for ``spin > 0``,
    RING order, ``npix = 12 nside**2``; any other shape raises ``ValueError``. ``nside``,
    ``lmax``, ``spin``, ``tables``: as in :func:`synthesis`. Returns complex healpy-packed
    a_lm, ``(alm_size(lmax),)`` or ``(2, alm_size(lmax))`` (E, B).
    """
    m = jnp.asarray(m)
    npix = 12 * nside * nside
    expect = (npix,) if spin == 0 else (2, npix)
    if m.shape != expect:
        raise ValueError(
            f"map shape {m.shape} != expected {expect} for nside={nside}, spin={spin} "
            "(a wrong-size map would otherwise be silently clamped by the gather)"
        )
    lam = _lam_arg(tables, nside, lmax, spin)
    native = _native_for("adjoint_synthesis", tables)
    prep = _prepare(
        nside, lmax, spin, get_azimuth_fft_mode(), get_ell_block(), get_cap_chunk(), native
    )
    return prep.adj(m, lam)
