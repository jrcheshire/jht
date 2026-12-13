"""Native CPU grid stage of the off-grid transforms (``native/src/sphere_grid.cc``).

Between the half-grid Legendre output ("legs", ``(nch, 2, lmax + 1, t_half)`` complex: per
channel the north values and south sums at the Clenshaw-Curtis rings) and the windowed
oversampled NUFFT grid ``offgrid_grid_shape(lmax, epsilon)``: the north / south assembly, the
double-Fourier-sphere extension, the theta pass (FFT, deconvolution, zero padding to the
oversampled period, inverse FFT, the window of rows) and the phi pass (deconvolution, inverse
FFT; real for spin 0). :func:`legs_to_grid` computes what
``jht.offgrid._legs_to_grid_jax`` computes; :func:`grid_to_legs` its exact transpose in the
pairing ``Re sum conj(x) y`` (``_grid_to_legs_jax``).

Two primitives carry the kernels, ``synth_p`` (legs ``(*batch, nch, 2, M, T)`` -> grid
``(*batch, nr, nm)``) and ``adj_p``. Both are real-linear (the -spin channel is conjugated,
the spin-0 grid real), and each is the other's transpose in the pairing ``Re sum conj(x) y``,
so in JAX's pairing ``Re sum x y`` ``transpose(synth)(c) = conj(adj(conj(c)))`` and vice
versa. JVP: the primitive on the tangent; batching: one call over the batch. On other
platforms the primitives lower to the JAX implementation. The library is loaded and
registered by :mod:`jht._native`.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray
from jax.extend.core import Primitive
from jax.interpreters import ad, batching, mlir

from . import _native


def _prep(lmax: int, spin: int, epsilon: float):
    from .offgrid import _prepare

    return _prepare(lmax, spin, epsilon)


def _attrs(p) -> dict:
    plan = p.nplan
    return dict(spin=np.int64(p.spin), ns=np.int64(p.ntheta_s), nk=np.int64(plan.nk),
                k0=np.int64(plan.k0), nm=np.int64(plan.nm))


def _legs_shape(p) -> tuple[int, ...]:
    return (1 if p.spin == 0 else 2, 2, p.lmax + 1, p.t_half)


def _grid_aval(p, batch) -> ShapedArray:
    dtype = jnp.float64 if p.spin == 0 else jnp.complex128
    return ShapedArray(batch + (p.nplan.nr, p.nplan.nm), dtype)


# --------------------------------------------------------------------------- #
# implementations
# --------------------------------------------------------------------------- #
def _synth_impl(legs, *, lmax, spin, epsilon):
    _native._require()
    p = _prep(lmax, spin, epsilon)
    batch = legs.shape[:-4]
    B = math.prod(batch)
    aval = _grid_aval(p, (B,))
    name = "jht_sgrid_synth_" + ("f64" if spin == 0 else "c128")
    out = jax.ffi.ffi_call(name, jax.ShapeDtypeStruct(aval.shape, aval.dtype))(
        legs.reshape((B,) + legs.shape[-4:]), jnp.asarray(p.theta_scale),
        jnp.asarray(p.row_scale), **_attrs(p))
    return out.reshape(batch + aval.shape[1:])


def _adj_impl(g, *, lmax, spin, epsilon):
    _native._require()
    p = _prep(lmax, spin, epsilon)
    batch = g.shape[:-2]
    B = math.prod(batch)
    name = "jht_sgrid_adjoint_" + ("f64" if spin == 0 else "c128")
    out = jax.ffi.ffi_call(name, jax.ShapeDtypeStruct((B,) + _legs_shape(p), jnp.complex128))(
        g.reshape((B,) + g.shape[-2:]), jnp.asarray(p.theta_scale), jnp.asarray(p.row_scale),
        **_attrs(p))
    return out.reshape(batch + _legs_shape(p))


def _synth_jax(legs, *, lmax, spin, epsilon):
    from .offgrid import _legs_to_grid_jax

    p = _prep(lmax, spin, epsilon)
    batch = legs.shape[:-4]
    out = jax.vmap(lambda a: _legs_to_grid_jax(p, a))(legs.reshape((-1,) + legs.shape[-4:]))
    return out.reshape(batch + out.shape[1:])


def _adj_jax(g, *, lmax, spin, epsilon):
    from .offgrid import _grid_to_legs_jax

    p = _prep(lmax, spin, epsilon)
    batch = g.shape[:-2]
    out = jax.vmap(lambda a: _grid_to_legs_jax(p, a))(g.reshape((-1,) + g.shape[-2:]))
    return out.reshape(batch + out.shape[1:])


synth_p = Primitive("jht_native_sphere_grid_synth")
adj_p = Primitive("jht_native_sphere_grid_adjoint")
synth_p.def_impl(_native.eager_rule(_synth_impl, _synth_jax))
adj_p.def_impl(_native.eager_rule(_adj_impl, _adj_jax))
synth_p.def_abstract_eval(
    lambda legs, *, lmax, spin, epsilon: _grid_aval(_prep(lmax, spin, epsilon), legs.shape[:-4]))
adj_p.def_abstract_eval(lambda g, *, lmax, spin, epsilon: ShapedArray(
    g.shape[:-2] + _legs_shape(_prep(lmax, spin, epsilon)), jnp.complex128))

mlir.register_lowering(synth_p, mlir.lower_fun(_synth_impl, multiple_results=False),
                       platform="cpu")
mlir.register_lowering(adj_p, mlir.lower_fun(_adj_impl, multiple_results=False), platform="cpu")
for _platform in ("cuda", "rocm", "tpu"):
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


def _transpose_to(other):
    def transpose(ct, operand, **p):
        if type(ct) is ad.Zero:
            return (ad.Zero(operand.aval),)
        out = jnp.conj(other.bind(jnp.conj(ct), **p))
        return (out.astype(operand.aval.dtype),)

    return transpose


def _batch(prim):
    def rule(args, dims, **p):
        (a,), (d,) = args, dims
        return prim.bind(jnp.moveaxis(a, d, 0), **p), 0

    return rule


ad.primitive_jvps[synth_p] = _linear_jvp(synth_p)
ad.primitive_jvps[adj_p] = _linear_jvp(adj_p)
ad.primitive_transposes[synth_p] = _transpose_to(adj_p)
ad.primitive_transposes[adj_p] = _transpose_to(synth_p)
batching.primitive_batchers[synth_p] = _batch(synth_p)
batching.primitive_batchers[adj_p] = _batch(adj_p)


# --------------------------------------------------------------------------- #
# entry points
# --------------------------------------------------------------------------- #
def legs_to_grid(legs, *, lmax: int, spin: int, epsilon: float):
    """Legs ``(*batch, nch, 2, lmax + 1, t_half)`` -> grids ``(*batch, nr, nm)``."""
    legs = jnp.asarray(legs).astype(jnp.complex128)
    p = _prep(lmax, spin, epsilon)
    if legs.shape[-4:] != _legs_shape(p):
        raise ValueError(f"legs must end in {_legs_shape(p)}; got {legs.shape}")
    return synth_p.bind(legs, lmax=lmax, spin=spin, epsilon=float(epsilon))


def grid_to_legs(g, *, lmax: int, spin: int, epsilon: float):
    """Transpose of :func:`legs_to_grid`: grids ``(*batch, nr, nm)`` -> legs."""
    p = _prep(lmax, spin, epsilon)
    g = jnp.asarray(g).astype(jnp.float64 if spin == 0 else jnp.complex128)
    if g.shape[-2:] != (p.nplan.nr, p.nplan.nm):
        raise ValueError(f"grid must end in ({p.nplan.nr}, {p.nplan.nm}); got {g.shape}")
    return adj_p.bind(g, lmax=lmax, spin=spin, epsilon=float(epsilon))
