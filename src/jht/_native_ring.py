"""Native CPU ring stage (``native/src/ring.cc``) of the on-grid transforms, through the XLA FFI.

The ring stage sits between the half-grid Legendre contraction and the HEALPix map: north /
south assembly, the azimuth phase ``e^{i m phi0}``, folding m into each ring's length, the
per-ring FFT and the pixel layout. :func:`ring_synth` / :func:`ring_adjoint` take the
arguments and return the values of :func:`jht.healpix._ring_stage`'s ``synth`` / ``adj``;
with ``native=True`` they bind the primitives below, which lower to the native kernels on CPU,
to the CUDA ring stage (``native/cuda/ring.cu``: two kernels around XLA FFTs, see
:func:`_synth_cuda`) on a CUDA GPU where :mod:`jht._native_cuda` is loaded, and to the JAX
ring stage (at the given ``fft_mode`` / ``cap_chunk``) elsewhere. The JAX ring stage is then
traced only when lowering for those platforms, so a CPU program does not pay its ~nside-op
Python trace.

Two primitives carry the kernels. ``synth_p``: spectra ``(*batch, nch, 2, M, T)`` complex ->
map ``(*batch, npix)`` (spin 0) or ``(*batch, 2, npix)`` (spin s > 0); ``adj_p``: map -> spectra.
Both are real-linear (they conjugate the ``-m`` half and take real parts), so their transposes
in JAX's pairing ``Re sum x y`` are not each other:

* ``transpose(synth)(c) = D * conj(adj(c))``, ``D`` a static per-(channel, m) weight: spin 0
  ``2 - delta_m0``, spin s > 0 ``1`` (+s channel) and ``[m >= 1]`` (-s channel);
* ``transpose(adj)(d) = synth(conj(d))`` with the ``m = 0`` term of the ``-m`` half included
  (``minus_m0=True``), times 1/2 for spin 0; with ``minus_m0=True``, ``D`` is 2 (spin 0) or 1.

JVP: the primitive on the tangent; batching: one call over the batch. The library is loaded
and registered by :mod:`jht._native`.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from . import _native, _native_cuda


def _nch(spin: int) -> int:
    return 1 if spin == 0 else 2


def _map_tail(spin: int, nside: int) -> tuple[int, ...]:
    npix = 12 * nside * nside
    return (npix,) if spin == 0 else (2, npix)


def ring_geometry(nside: int) -> jax.Array:
    """``(4 nside - 1, 3)`` int64: ring length, first pixel and half-pixel shift (``phi0 =
    pi / N``) of each ring, as the native kernels compute them (for tests)."""
    _native._require()
    out = jax.ShapeDtypeStruct((4 * nside - 1, 3), jnp.int64)
    return jax.ffi.ffi_call("jht_ring_geometry", out)(nside=np.int64(nside))


# --------------------------------------------------------------------------- #
# implementations
# --------------------------------------------------------------------------- #
def _synth_impl(F, *, nside, lmax, spin, minus_m0, fft_mode="unrolled", cap_chunk="auto"):
    _native._require()
    batch = F.shape[:-4]
    B = math.prod(batch)
    out = jax.ffi.ffi_call(
        "jht_ring_synth", jax.ShapeDtypeStruct((B, _nch(spin), 12 * nside * nside), jnp.float64)
    )(F.reshape((B,) + F.shape[-4:]), nside=np.int64(nside), lmax=np.int64(lmax),
      spin=np.int64(spin), minus_m0=np.int64(int(minus_m0)))
    return out.reshape(batch + _map_tail(spin, nside))


def _adj_impl(m, *, nside, lmax, spin, fft_mode="unrolled", cap_chunk="auto"):
    _native._require()
    tail = _map_tail(spin, nside)
    batch = m.shape[: m.ndim - len(tail)]
    B = math.prod(batch)
    nch = _nch(spin)
    out = jax.ffi.ffi_call(
        "jht_ring_adjoint",
        jax.ShapeDtypeStruct((B, nch, 2, lmax + 1, 2 * nside), jnp.complex128),
    )(m.reshape((B, nch, 12 * nside * nside)), nside=np.int64(nside), lmax=np.int64(lmax),
      spin=np.int64(spin))
    return out.reshape(batch + out.shape[1:])


def _cuda_buckets(nside: int) -> list[tuple[int, int]]:
    """Polar-cap rings of the CUDA ring stage in Bluestein buckets (``make_plan`` of
    ``native/cuda/ring.cu``): ``(rings, L)`` per bucket j = 0, 1, ..., holding the north and
    south rings of every i in ``(2^(j-1), 2^j]`` (j = 0: i = 1), ``i < nside``, at FFT length
    ``L = 8 * 2^j`` (>= 2N - 1 for their lengths N = 4i)."""
    out: list[tuple[int, int]] = []
    j = 0
    while True:
        lo = 1 if j == 0 else 2 ** (j - 1) + 1
        hi = min(2**j, nside - 1)
        if lo > hi:
            return out
        out.append((2 * (hi - lo + 1), 8 * 2**j))
        j += 1


def _cuda_ffts(belt, buckets, filters, inverse: bool):
    """The FFTs between the CUDA ring kernels: the belt (``ifft`` for the synthesis, ``fft`` for
    the adjoint) and each bucket's circular convolution ``ifft(fft(a) fft(h))``."""
    belt = jnp.fft.ifft(belt, axis=-1) if inverse else jnp.fft.fft(belt, axis=-1)
    conv = [jnp.fft.ifft(jnp.fft.fft(a, axis=-1) * jnp.fft.fft(h, axis=-1), axis=-1)
            for a, h in zip(buckets, filters)]
    return belt, conv


def _pre_shapes(B: int, nside: int):
    bks = _cuda_buckets(nside)
    c128 = jnp.complex128
    return ([jax.ShapeDtypeStruct((B, 2 * nside + 1, 4 * nside), c128)]
            + [jax.ShapeDtypeStruct((B, n, L), c128) for n, L in bks]
            + [jax.ShapeDtypeStruct((n, L), c128) for n, L in bks]), len(bks)


def _synth_cuda(F, *, nside, lmax, spin, minus_m0, fft_mode="unrolled", cap_chunk="auto"):
    """:func:`_synth_impl` by the CUDA ring stage: ``jht_ring_pre_synth`` (fold, phase, Bluestein
    chirps), XLA FFTs (:func:`_cuda_ffts`), ``jht_ring_post_synth`` (pixels)."""
    batch = F.shape[:-4]
    B = math.prod(batch)
    shapes, nbk = _pre_shapes(B, nside)
    attrs = dict(nside=np.int64(nside), lmax=np.int64(lmax), spin=np.int64(spin))
    pre = jax.ffi.ffi_call("jht_ring_pre_synth", shapes)(
        F.reshape((B,) + F.shape[-4:]), minus_m0=np.int64(int(minus_m0)), **attrs)
    belt, conv = _cuda_ffts(pre[0], pre[1:1 + nbk], pre[1 + nbk:], inverse=True)
    out = jax.ffi.ffi_call(
        "jht_ring_post_synth",
        jax.ShapeDtypeStruct((B, _nch(spin), 12 * nside * nside), jnp.float64))(belt, *conv, **attrs)
    return out.reshape(batch + _map_tail(spin, nside))


def _adj_cuda(m, *, nside, lmax, spin, fft_mode="unrolled", cap_chunk="auto"):
    """:func:`_adj_impl` by the CUDA ring stage (pre kernel, XLA FFTs, post kernel)."""
    tail = _map_tail(spin, nside)
    batch = m.shape[: m.ndim - len(tail)]
    B = math.prod(batch)
    nch = _nch(spin)
    shapes, nbk = _pre_shapes(B, nside)
    attrs = dict(nside=np.int64(nside), lmax=np.int64(lmax), spin=np.int64(spin))
    pre = jax.ffi.ffi_call("jht_ring_pre_adjoint", shapes)(
        m.reshape((B, nch, 12 * nside * nside)), **attrs)
    belt, conv = _cuda_ffts(pre[0], pre[1:1 + nbk], pre[1 + nbk:], inverse=False)
    out = jax.ffi.ffi_call(
        "jht_ring_post_adjoint",
        jax.ShapeDtypeStruct((B, nch, 2, lmax + 1, 2 * nside), jnp.complex128))(belt, *conv, **attrs)
    return out.reshape(batch + out.shape[1:])


def _jax_stage(nside, lmax, spin, fft_mode, cap_chunk):
    from .healpix import _ring_stage  # healpix imports this module

    return _ring_stage(nside, lmax, spin, fft_mode, cap_chunk)


def _synth_jax(F, *, nside, lmax, spin, minus_m0, fft_mode="unrolled", cap_chunk="auto"):
    """:func:`_synth_impl` by the JAX ring stage, one batch member at a time."""
    ring = _jax_stage(nside, lmax, spin, fft_mode, cap_chunk)

    def one(Fi):
        out = ring.synth(Fi)
        if minus_m0:  # the m = 0 term of the -m half: conj(G_0) at k = 0
            E = jnp.zeros_like(Fi)
            if spin == 0:
                E = E.at[:, :, 0].set(Fi[:, :, 0])
            else:
                E = E.at[0, :, 0].set(jnp.conj(Fi[1, :, 0]))
            out = out + ring.synth(E)
        return out

    batch = F.shape[:-4]
    out = jax.vmap(one)(F.reshape((-1,) + F.shape[-4:]))
    return out.reshape(batch + out.shape[1:])


def _adj_jax(m, *, nside, lmax, spin, fft_mode="unrolled", cap_chunk="auto"):
    """:func:`_adj_impl` by the JAX ring stage."""
    ring = _jax_stage(nside, lmax, spin, fft_mode, cap_chunk)
    tail = _map_tail(spin, nside)
    batch = m.shape[: m.ndim - len(tail)]
    out = jax.vmap(ring.adj)(m.reshape((-1,) + tail))
    return out.reshape(batch + out.shape[1:])


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #
synth_p = Primitive("jht_native_ring_synth")
adj_p = Primitive("jht_native_ring_adjoint")
def _cuda_ok(kind):
    return lambda *, spin, **_: _native_cuda.covers(kind, spin)


synth_p.def_impl(_native.eager_rule(_synth_impl, _synth_jax, _cuda_ok("ring_synth"), _synth_cuda))
adj_p.def_impl(_native.eager_rule(_adj_impl, _adj_jax, _cuda_ok("ring_adjoint"), _adj_cuda))
synth_p.def_abstract_eval(lambda F, *, nside, lmax, spin, minus_m0, **_: ShapedArray(
    F.shape[:-4] + _map_tail(spin, nside), jnp.float64))
adj_p.def_abstract_eval(lambda m, *, nside, lmax, spin, **_: ShapedArray(
    m.shape[: m.ndim - len(_map_tail(spin, nside))] + (_nch(spin), 2, lmax + 1, 2 * nside),
    jnp.complex128))

# the native kernels on CPU when loaded (the primitives are also bound for a CUDA-only install)
mlir.register_lowering(synth_p, _native.platform_lowering(_synth_impl, _synth_jax, _native.cpu_ok),
                       platform="cpu")
mlir.register_lowering(adj_p, _native.platform_lowering(_adj_impl, _adj_jax, _native.cpu_ok),
                       platform="cpu")
mlir.register_lowering(synth_p, _native.platform_lowering(_synth_cuda, _synth_jax,
                                                          _cuda_ok("ring_synth")),
                       platform="cuda")
mlir.register_lowering(adj_p, _native.platform_lowering(_adj_cuda, _adj_jax,
                                                        _cuda_ok("ring_adjoint")),
                       platform="cuda")
for _platform in ("rocm", "tpu"):
    mlir.register_lowering(synth_p, mlir.lower_fun(_synth_jax, multiple_results=False),
                           platform=_platform)
    mlir.register_lowering(adj_p, mlir.lower_fun(_adj_jax, multiple_results=False),
                           platform=_platform)


def synth_weight(spin: int, lmax: int, minus_m0: bool) -> np.ndarray:
    """``D`` of ``transpose(synth)(c) = D * conj(adj(c))``: ``(nch, 1, M, 1)``."""
    M = lmax + 1
    m0 = np.arange(M) == 0
    if spin == 0:
        w = np.full(M, 2.0) if minus_m0 else np.where(m0, 1.0, 2.0)
        return w[None, None, :, None]
    minus = np.ones(M) if minus_m0 else np.where(m0, 0.0, 1.0)
    return np.stack([np.ones(M), minus])[:, None, :, None]


def _linear_jvp(prim):
    def jvp(primals, tangents, **p):
        out = prim.bind(*primals, **p)
        (t,) = tangents
        if type(t) is ad.Zero:
            return out, ad.Zero.from_primal_value(out)
        return out, prim.bind(t, **p)

    return jvp


def _synth_transpose(ct, F, *, nside, lmax, spin, minus_m0, **mode):
    if type(ct) is ad.Zero:
        return (ad.Zero(F.aval),)
    V = adj_p.bind(ct, nside=nside, lmax=lmax, spin=spin, **mode)
    return (jnp.conj(V) * synth_weight(spin, lmax, minus_m0),)


def _adj_transpose(ct, m, *, nside, lmax, spin, **mode):
    if type(ct) is ad.Zero:
        return (ad.Zero(m.aval),)
    out = synth_p.bind(jnp.conj(ct), nside=nside, lmax=lmax, spin=spin, minus_m0=True, **mode)
    return (0.5 * out if spin == 0 else out,)


def _batch(prim):
    def rule(args, dims, **p):
        (a,), (d,) = args, dims
        return prim.bind(jnp.moveaxis(a, d, 0), **p), 0

    return rule


ad.primitive_jvps[synth_p] = _linear_jvp(synth_p)
ad.primitive_jvps[adj_p] = _linear_jvp(adj_p)
ad.primitive_transposes[synth_p] = _synth_transpose
ad.primitive_transposes[adj_p] = _adj_transpose
batching.primitive_batchers[synth_p] = _batch(synth_p)
batching.primitive_batchers[adj_p] = _batch(adj_p)


# --------------------------------------------------------------------------- #
# dispatch: the native kernels of the platform, JAX elsewhere (chosen by the primitives' lowerings)
# --------------------------------------------------------------------------- #
def ring_synth(ring, F, *, nside: int, lmax: int, spin: int, native: bool,
               fft_mode: str = "unrolled", cap_chunk: int | str = "auto"):
    """``ring.synth(F)`` (``ring`` = :func:`jht.healpix._ring_stage` at ``fft_mode`` /
    ``cap_chunk``); with ``native`` the primitive (``ring`` is then unused and may be None),
    which lowers to the CPU or CUDA kernels where loaded."""
    if not native:
        return ring.synth(F)
    F = jnp.asarray(F).astype(jnp.complex128)  # the kernels take complex128
    return synth_p.bind(F, nside=int(nside), lmax=int(lmax), spin=int(spin), minus_m0=False,
                        fft_mode=fft_mode, cap_chunk=cap_chunk)


def ring_adjoint(ring, m, *, nside: int, lmax: int, spin: int, native: bool,
                 fft_mode: str = "unrolled", cap_chunk: int | str = "auto"):
    """``ring.adj(m)``; with ``native`` the primitive (``ring`` unused, as in
    :func:`ring_synth`). Real maps of any dtype are taken as float64."""
    if not native:
        return ring.adj(m)
    m = jnp.asarray(m)
    if not jnp.iscomplexobj(m):  # the kernels take float64 maps (float32, integer, bool: cast)
        m = m.astype(jnp.float64)
    return adj_p.bind(m, nside=int(nside), lmax=int(lmax), spin=int(spin), fft_mode=fft_mode,
                      cap_chunk=cap_chunk)
