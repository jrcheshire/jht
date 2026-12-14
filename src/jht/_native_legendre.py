"""Native CPU Legendre contraction (``native/src/legendre.cc``) through the XLA FFI.

The half-grid contraction of the on-grid transforms and of the off-grid harmonic stage:
:func:`synth_eo` / :func:`adjoint_eo` (spin 0) and :func:`synth_ns` / :func:`adjoint_ns`
(a +s / -s pair) take the arguments and return the values of their counterparts in
:mod:`jht._recursion` (``synth_contract_eo`` etc.). With ``native=True`` they run the
native kernels on CPU, and on a CUDA GPU where the CUDA kernels (:mod:`jht._native_cuda`)
cover the call (elsewhere the JAX contraction, chosen when the program is lowered); otherwise
the JAX contraction. The native path ignores ``ell_block`` and stored
tables (``lam``).

Two primitives carry the native kernels, ``synth_p`` (coefficients ``(*batch, nch, M,
L1)`` -> ``(*batch, nch, 2, M, T)``) and ``adj_p`` (its exact transpose); both are linear,
with JVP, transpose and batching rules (one map may run the kernels' fused path; a batch is one
kernel call, the recursion shared by all its members). :func:`lambda_table` evaluates the
recursion alone, for tests. The library is loaded and registered by :mod:`jht._native`.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from . import _backend, _native, _native_cuda
from ._recursion import (
    RecursionPlan,
    _seed_vectors_np,
    adjoint_contract_eo,
    adjoint_contract_ns,
    ring_logs,
    synth_contract_eo,
    synth_contract_ns,
)


def _seed_args(spin: int, lmax: int):
    """The seed constants ``(sign, c, pow_cos, pow_sin)`` of one spin as kernel arguments."""
    sign, c, pow_cos, pow_sin = _seed_vectors_np(int(spin), int(lmax))
    return (jnp.asarray(sign), jnp.asarray(c),
            jnp.asarray(pow_cos, jnp.int64), jnp.asarray(pow_sin, jnp.int64))


def lambda_table(x, ms, spin: int, lmax: int, versine=None) -> jax.Array:
    """``{}_s lambda_{l,m}(theta)`` for the orders ``ms`` at ``x = cos(theta)``: ``(len(ms),
    lmax + 1, len(x))``, zero for ``l < max(m, |s|)``.

    The functions of :func:`jht._recursion.spin_weighted_lambda` (``spin = 0``:
    :func:`jht._recursion.normalized_legendre`), indexed by ``l`` from 0. Values below
    ~5e-91 are returned as zero. ``versine``: ``(1 - cos theta, 1 + cos theta)`` from the
    geometry, for the seeds (:func:`jht._recursion.ring_logs`). Needs float64
    (``jax_enable_x64``). Runs on the default device: the CPU or the CUDA kernels.
    """
    if _backend.default_platform() == "gpu":
        _native_cuda.require()
        if any(not 0 <= int(m) <= lmax for m in np.asarray(ms)):
            raise ValueError("orders must be in [0, lmax]")
    else:
        _native._require()
    colat = _Colat(x, versine)
    x = jnp.asarray(colat.x)
    ms = jnp.asarray(ms, jnp.int64)
    if x.ndim != 1 or ms.ndim != 1:
        raise ValueError("x and ms must be 1-d")
    if abs(int(spin)) > 3:
        raise ValueError(f"|spin| must be <= 3, got {spin}")
    if lmax < abs(int(spin)):
        raise ValueError(f"lmax must be >= |spin|, got lmax={lmax}, spin={spin}")
    out = jax.ShapeDtypeStruct((ms.shape[0], lmax + 1, x.shape[0]), jnp.float64)
    return jax.ffi.ffi_call("jht_legendre_lambda", out)(
        x, jnp.asarray(colat.ls), jnp.asarray(colat.lc), ms, *_seed_args(spin, lmax),
        spin=np.int64(spin), lmax=np.int64(lmax))


# --------------------------------------------------------------------------- #
# contraction primitives
# --------------------------------------------------------------------------- #
class _Colat:
    """Hashable wrapper of the static colatitudes (a primitive parameter): ``x = cos(theta)``
    and the seeds' ring logarithms ``ls``, ``lc`` (:func:`jht._recursion.ring_logs`; from
    ``versine`` = ``(1 - cos theta, 1 + cos theta)`` if given, else from ``x``)."""

    def __init__(self, x, versine=None, *, logs=None):
        self.x = self._frozen(x)
        ls, lc = ring_logs(self.x, versine) if logs is None else logs
        self.ls, self.lc = self._frozen(ls), self._frozen(lc)
        self._key = self.x.tobytes() + self.ls.tobytes() + self.lc.tobytes()

    @staticmethod
    def _frozen(a):
        a = np.array(a, dtype=np.float64, order="C")  # a private copy
        a.setflags(write=False)
        return a

    @classmethod
    def of(cls, plan: RecursionPlan) -> _Colat:
        """The colatitudes of a recursion plan."""
        return cls(plan.x, logs=(plan.ls, plan.lc))

    def __hash__(self):
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, _Colat) and self._key == other._key


def _ffi_contract(name: str, data, out_shape, *, spin: int, lmax: int, x: _Colat):
    seeds = _seed_args(spin, lmax) + _seed_args(-spin, lmax)
    return jax.ffi.ffi_call(name, jax.ShapeDtypeStruct(out_shape, jnp.complex128))(
        data, jnp.asarray(x.x), jnp.asarray(x.ls), jnp.asarray(x.lc), *seeds,
        spin=np.int64(spin), lmax=np.int64(lmax))


def _nch(spin: int) -> int:
    return 1 if spin == 0 else 2


def _synth_impl(c, *, spin, lmax, x):
    batch = c.shape[:-3]
    B = math.prod(batch)
    T = x.x.shape[0]
    out = _ffi_contract("jht_legendre_synth", c.reshape((B,) + c.shape[-3:]),
                        (B, _nch(spin), 2, lmax + 1, T), spin=spin, lmax=lmax, x=x)
    return out.reshape(batch + out.shape[1:])


def _adj_impl(V, *, spin, lmax, x):
    batch = V.shape[:-4]
    B = math.prod(batch)
    out = _ffi_contract("jht_legendre_adjoint", V.reshape((B,) + V.shape[-4:]),
                        (B, _nch(spin), lmax + 1, lmax + 1), spin=spin, lmax=lmax, x=x)
    return out.reshape(batch + out.shape[1:])


def _plans(spin: int, lmax: int, x: _Colat) -> tuple[RecursionPlan, RecursionPlan]:
    pos = RecursionPlan(x.x, spin, lmax, x.ls, x.lc)
    return pos, (pos if spin == 0 else RecursionPlan(x.x, -spin, lmax, x.ls, x.lc))


def _synth_jax(c, *, spin, lmax, x):
    """:func:`_synth_impl` by the JAX contraction (one batch member at a time)."""
    pos, neg = _plans(spin, lmax, x)
    xj = jnp.asarray(x.x)

    def one(ci):
        if spin == 0:
            return jnp.stack(synth_contract_eo(pos, xj, ci[0]))[None]
        FpN, FpS, FmN, FmS = synth_contract_ns(pos, neg, xj, ci[0], ci[1])
        return jnp.stack([jnp.stack([FpN, FpS]), jnp.stack([FmN, FmS])])

    batch = c.shape[:-3]
    out = jax.vmap(one)(c.reshape((-1,) + c.shape[-3:]))
    return out.reshape(batch + out.shape[1:])


def _adj_jax(V, *, spin, lmax, x):
    """:func:`_adj_impl` by the JAX contraction."""
    pos, neg = _plans(spin, lmax, x)
    xj = jnp.asarray(x.x)

    def one(Vi):
        if spin == 0:
            return adjoint_contract_eo(pos, xj, Vi[0, 0], Vi[0, 1])[None]
        return jnp.stack(adjoint_contract_ns(pos, neg, xj, Vi[0, 0], Vi[0, 1], Vi[1, 0], Vi[1, 1]))

    batch = V.shape[:-4]
    out = jax.vmap(one)(V.reshape((-1,) + V.shape[-4:]))
    return out.reshape(batch + out.shape[1:])


synth_p = Primitive("jht_native_legendre_synth")
adj_p = Primitive("jht_native_legendre_adjoint")
def _cuda_ok(kind):
    return lambda *, spin, **_: _native_cuda.covers(kind, spin)


synth_p.def_impl(_native.eager_rule(_synth_impl, _synth_jax, _cuda_ok("legendre_synth")))
adj_p.def_impl(_native.eager_rule(_adj_impl, _adj_jax, _cuda_ok("legendre_adjoint")))
synth_p.def_abstract_eval(lambda c, *, spin, lmax, x: ShapedArray(
    c.shape[:-2] + (2, lmax + 1, x.x.shape[0]), jnp.complex128))
adj_p.def_abstract_eval(lambda V, *, spin, lmax, x: ShapedArray(
    V.shape[:-3] + (lmax + 1, lmax + 1), jnp.complex128))

# native kernels where loaded and covering the call (decided at lowering time), else JAX
mlir.register_lowering(synth_p, _native.platform_lowering(_synth_impl, _synth_jax, _native.cpu_ok),
                       platform="cpu")
mlir.register_lowering(adj_p, _native.platform_lowering(_adj_impl, _adj_jax, _native.cpu_ok),
                       platform="cpu")
mlir.register_lowering(synth_p, _native.platform_lowering(_synth_impl, _synth_jax,
                                                          _cuda_ok("legendre_synth")),
                       platform="cuda")
mlir.register_lowering(adj_p, _native.platform_lowering(_adj_impl, _adj_jax,
                                                        _cuda_ok("legendre_adjoint")),
                       platform="cuda")
for _platform in ("rocm", "tpu"):
    mlir.register_lowering(synth_p, mlir.lower_fun(_synth_jax, multiple_results=False),
                           platform=_platform)
    mlir.register_lowering(adj_p, mlir.lower_fun(_adj_jax, multiple_results=False),
                           platform=_platform)


def _linear_jvp(prim):
    def jvp(primals, tangents, **p):
        out = prim.bind(*primals, **p)
        (t,) = tangents
        if type(t) is ad.Zero:
            return out, ad.Zero.from_primal_value(out)
        return out, prim.bind(t, **p)

    return jvp


def _transpose_to(prim, in_aval_of):
    def transpose(ct, operand, **p):
        if type(ct) is ad.Zero:
            return (ad.Zero(in_aval_of(operand)),)
        return (prim.bind(ct, **p),)

    return transpose


def _batch(prim):
    def rule(args, dims, **p):
        (a,), (d,) = args, dims
        return prim.bind(jnp.moveaxis(a, d, 0), **p), 0

    return rule


ad.primitive_jvps[synth_p] = _linear_jvp(synth_p)
ad.primitive_jvps[adj_p] = _linear_jvp(adj_p)
ad.primitive_transposes[synth_p] = _transpose_to(adj_p, lambda o: o.aval)
ad.primitive_transposes[adj_p] = _transpose_to(synth_p, lambda o: o.aval)
batching.primitive_batchers[synth_p] = _batch(synth_p)
batching.primitive_batchers[adj_p] = _batch(adj_p)


# --------------------------------------------------------------------------- #
# dispatch: the half-grid contraction, native or JAX
# --------------------------------------------------------------------------- #
def _complex(a):
    return jnp.asarray(a).astype(jnp.complex128)


def _on_native(native_fn, jax_fn, *args, kind: str, spin: int):
    """``native_fn`` (the primitive) on the platforms whose kernels are loaded and cover
    ``kind`` at ``spin`` (CPU: all; CUDA: :func:`jht._native_cuda.covers`), ``jax_fn``
    elsewhere. Platforms without kernels keep ``jax_fn``, which honours ``ell_block`` and stored
    tables."""
    branches = {}
    if _native.available():
        branches["cpu"] = native_fn
    if _native_cuda.covers(kind, spin):
        branches["cuda"] = native_fn
    if not branches:
        return jax_fn(*args)
    return jax.lax.platform_dependent(*args, **branches, default=jax_fn)


def synth_eo(plan, x, alm_dense, ell_block="auto", lam=None, *, native=False):
    """:func:`jht._recursion.synth_contract_eo`, on the native kernels when ``native``."""
    if not native:
        return synth_contract_eo(plan, x, alm_dense, ell_block, lam)
    kw = dict(spin=0, lmax=plan.lmax, x=_Colat.of(plan))
    out = _on_native(lambda c: synth_p.bind(c[None], **kw)[0],
                     lambda c: jnp.stack(synth_contract_eo(plan, x, c, ell_block, lam)),
                     _complex(alm_dense), kind="legendre_synth", spin=0)
    return out[0], out[1]


def adjoint_eo(plan, x, Vn, Vs, ell_block="auto", lam=None, *, native=False):
    """:func:`jht._recursion.adjoint_contract_eo`, on the native kernels when ``native``."""
    if not native:
        return adjoint_contract_eo(plan, x, Vn, Vs, ell_block, lam)
    kw = dict(spin=0, lmax=plan.lmax, x=_Colat.of(plan))
    return _on_native(lambda a, b: adj_p.bind(jnp.stack([a, b])[None], **kw)[0],
                      lambda a, b: adjoint_contract_eo(plan, x, a, b, ell_block, lam),
                      _complex(Vn), _complex(Vs), kind="legendre_adjoint", spin=0)


def synth_ns(plan_p, plan_m, x, bp, bm, ell_block="auto", lam=None, *, native=False):
    """:func:`jht._recursion.synth_contract_ns`, on the native kernels when ``native``."""
    if not native:
        return synth_contract_ns(plan_p, plan_m, x, bp, bm, ell_block, lam)
    kw = dict(spin=abs(plan_p.spin), lmax=plan_p.lmax, x=_Colat.of(plan_p))
    if plan_p.spin < 0:  # the kernel's first channel is +|s|
        raise ValueError("synth_ns: plan_p must be the +s plan")

    def native_fn(cp, cm):
        F = synth_p.bind(jnp.stack([cp, cm]), **kw)  # (2, 2, M, T)
        return jnp.stack([F[0, 0], F[0, 1], F[1, 0], F[1, 1]])

    def jax_fn(cp, cm):
        return jnp.stack(synth_contract_ns(plan_p, plan_m, x, cp, cm, ell_block, lam))

    out = _on_native(native_fn, jax_fn, _complex(bp), _complex(bm), kind="legendre_synth",
                     spin=kw["spin"])
    return out[0], out[1], out[2], out[3]


def adjoint_ns(plan_p, plan_m, x, Vpn, Sp, Vmn, Sm, ell_block="auto", lam=None, *, native=False):
    """:func:`jht._recursion.adjoint_contract_ns`, on the native kernels when ``native``."""
    if not native:
        return adjoint_contract_ns(plan_p, plan_m, x, Vpn, Sp, Vmn, Sm, ell_block, lam)
    kw = dict(spin=abs(plan_p.spin), lmax=plan_p.lmax, x=_Colat.of(plan_p))
    if plan_p.spin < 0:
        raise ValueError("adjoint_ns: plan_p must be the +s plan")

    def native_fn(a, b, c, d):
        return adj_p.bind(jnp.stack([jnp.stack([a, b]), jnp.stack([c, d])]), **kw)  # (2, M, L1)

    def jax_fn(a, b, c, d):
        return jnp.stack(adjoint_contract_ns(plan_p, plan_m, x, a, b, c, d, ell_block, lam))

    out = _on_native(native_fn, jax_fn, *(_complex(v) for v in (Vpn, Sp, Vmn, Sm)),
                     kind="legendre_adjoint", spin=kw["spin"])
    return out[0], out[1]


def synth_legs(plan_p, plan_m, x, bp, bm, ell_block="auto", *, native=False):
    """The half-grid contraction stacked as ``(nch, 2, M, T)`` (per channel: north values,
    south sums): :func:`synth_eo` of ``bp`` (spin 0, ``nch = 1``; ``plan_m`` and ``bm``
    unused) or :func:`synth_ns` (``nch = 2``). Natively one kernel output, unsplit."""
    spin0 = plan_p.spin == 0

    def jax_fn(cp, cm):
        if spin0:
            return jnp.stack(synth_contract_eo(plan_p, x, cp, ell_block))[None]
        FpN, FpS, FmN, FmS = synth_contract_ns(plan_p, plan_m, x, cp, cm, ell_block)
        return jnp.stack([jnp.stack([FpN, FpS]), jnp.stack([FmN, FmS])])

    if not native:
        return jax_fn(bp, bm)
    if plan_p.spin < 0:
        raise ValueError("synth_legs: plan_p must be the +s plan")
    kw = dict(spin=abs(plan_p.spin), lmax=plan_p.lmax, x=_Colat.of(plan_p))
    return _on_native(lambda cp, cm: synth_p.bind(cp[None] if spin0 else jnp.stack([cp, cm]),
                                                  **kw),
                      jax_fn, _complex(bp), _complex(bm), kind="legendre_synth", spin=kw["spin"])


def adjoint_legs(plan_p, plan_m, x, V, ell_block="auto", *, native=False):
    """Transpose of :func:`synth_legs`: ``V`` ``(nch, 2, M, T)`` -> ``(nch, M, L1)`` dense
    coefficient cotangents (:func:`adjoint_eo` / :func:`adjoint_ns`)."""
    spin0 = plan_p.spin == 0

    def jax_fn(V):
        if spin0:
            return adjoint_contract_eo(plan_p, x, V[0, 0], V[0, 1], ell_block)[None]
        return jnp.stack(adjoint_contract_ns(plan_p, plan_m, x, V[0, 0], V[0, 1], V[1, 0],
                                             V[1, 1], ell_block))

    if not native:
        return jax_fn(V)
    if plan_p.spin < 0:
        raise ValueError("adjoint_legs: plan_p must be the +s plan")
    kw = dict(spin=abs(plan_p.spin), lmax=plan_p.lmax, x=_Colat.of(plan_p))
    return _on_native(lambda V: adj_p.bind(V, **kw), jax_fn, _complex(V),
                      kind="legendre_adjoint", spin=kw["spin"])
