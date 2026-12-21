# Head-to-head benchmark

jht against the other HEALPix spherical harmonic transform codes, on one GH200 node (GPU and
its Grace CPU). `hth.py` does the measuring; `run_vista.sh` builds the environments and runs
everything on TACC Vista (an idev session or a `gh` batch job).

```
bash run_vista.sh                      # envs, inputs, smoke, gpu, cpu
bash run_vista.sh smoke                # one phase; environments persist in $WORK/hth
```

## What is measured

| kind | operation | sizes |
|---|---|---|
| `synth` | spin-0 synthesis, one map | nside 256–4096, lmax = 2 nside − 1 |
| `grad` | gradient of `<S a, v>` in the a_lm (autodiff, or the library's adjoint) | nside 256–2048 |
| `analysis` | map → a_lm of a map band-limited at lmax = nside, each library at its own settings | nside 256–2048 |
| `offgrid` | spin-0 synthesis at uniform random points, ε = 1e-10; point setup per call or reused (below) | lmax 1000–4000, 10⁶ and 10⁷ points |
| `gauss` | synthesis on a Gauss–Legendre grid (SHTns and ducc0: codes without HEALPix) | lmax as `synth` |

lmax = 2 nside − 1 is s2fft's smallest HEALPix band limit (`L >= 2 nside`), used for every
library; it is above HEALPix's band-limit ceiling, which matters for analysis only, hence
the band-limited input there.

Each case runs in its own process with its library's environment. It records the setup time
(plans, tables, kernels), the first call (compile), the median of steady calls (synchronized),
peak device memory (the library's counter and the process's `nvidia-smi` use), peak host RSS,
and the error against the ground truth made by `hth.py inputs` (ducc0):

- `synth` / `gauss`: max and rms relative error, and the max away from the 16 polar rings at
  each pole;
- `grad`: the directional derivative along a random direction d against `<S d, v>`;
- `analysis`: max and rms error of the a_lm with l <= nside;
- `offgrid`: max and rms relative error against ducc0 at ε = 1e-13.

One JSON line per case (`results.jsonl`); a case that fails is recorded with its `status`
(`oom`, `timeout` after an hour, `error`, `n/a`), and a library's ladder stops at its first
failure.

Off-grid, the point setup (sorting the points by grid cell) is measured both ways for the
codes that can reuse it: every call with new points (`jht`: `synthesis_general`;
`cunusht:setpts`: `set_pts` then `nusht2d2`), and reused for a fixed point set (`jht:prepared`:
`prepare_points` once, then `sky_to_grid` + `grid_to_points`; `cunusht`: `nusht2d2` with the
same `loc` every call, which skips its `setpts`). ducc0 sets the points up in every call.

## Libraries

| id | code | notes |
|---|---|---|
| `jht`, `jht-jax` | jaxht (`JHT_VERSION` in `run_vista.sh`) on the GPU: CUDA kernels / JAX implementation | `jht:vjp` = `synthesis_vjp`; `jht:prepared` = off-grid on prepared points |
| `jht-cpu`, `jht-jax-cpu` | jaxht on the Grace CPU: native kernels / JAX | |
| `ducc0`, `healpy` | CPU references | `grad` for ducc0 is its adjoint synthesis |
| `s2fft`, `s2fft-cuda`, `s2fft-precompute` | s2fft methods `jax`, `jax_cuda`, precompute | `:k` = `iter=k` in analysis |
| `torch-harmonics` | HEALPix `RealSHT` / `InverseRealSHT` (commit `4a1c016`) | `:k` = `iter=k` |
| `cuhpx` | `SHTCUDA` / `iSHTCUDA` (commit `d354672`), float64 inputs | |
| `cunusht` | off-grid `nusht2d2` (commit `7079a5e`) | `cunusht:setpts` = point setup in every call |
| `shtns`, `shtns-cpu` | Gauss-grid synthesis | |

Coefficient conventions are converted in each adapter outside the timed call (healpy
packing; s2fft's 2-D layout; torch-harmonics / cuHPX `[l, m]` arrays, cuHPX with a
`(-1)^m`). The smoke phase checks every adapter against ducc0 at nside 32 and 64 before any
timing.
