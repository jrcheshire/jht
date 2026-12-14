# GPU (CUDA) — environment, kernels, accuracy, harness

Every transform (on-grid, `analysis`, off-grid, masked) runs on a CUDA GPU with no code
change: the static recursion plan is host-side NumPy, and the jitted program runs on JAX's
default device. With the optional native CUDA kernels installed (below), the Legendre
contraction and the on-grid ring stage run as compiled kernels; without them, as jht's
JAX implementation.

## The `gpu` and `gpu13` pixi environments

conda-forge `jaxlib` defaults to a CPU build; the CUDA builds live in two pixi
environments (`pyproject.toml`): `gpu` (CUDA 12.9, driver ≥ 525) and `gpu13` (CUDA 13,
driver ≥ 580). Each has the CUDA `jaxlib`, the compiler for the native CUDA kernels
(`cuda-nvcc`, the static CUDA runtime) and the validation oracles (healpy, ducc0), on
linux-64 and linux-aarch64 (x86 NVIDIA nodes, Grace Hopper / Grace Blackwell), with
Python 3.13 (conda-forge ships the CUDA `jaxlib` for py312 / py313). The environments
declare a CUDA driver and compute capability ≥ 8.0, which conda-forge's cuDNN requires.

The lock solves for all platforms from any machine. To install on a cluster from a node
without a GPU, mock the driver and the compute capability for the solve; the real ones are
detected at run time:

```bash
CONDA_OVERRIDE_CUDA=12.9 CONDA_OVERRIDE_CUDA_ARCH=8.6 pixi install -e gpu   # once
pixi run --frozen -e gpu build-native-cuda      # the native CUDA kernels (optional)
pixi run --frozen -e gpu python scripts/gpu_check.py
pixi run --frozen -e gpu test                   # full suite incl. the GPU gates
```

`gpu13` the same with `CONDA_OVERRIDE_CUDA=13.0` and `-e gpu13`.

## Native CUDA kernels

Compiled kernels (CUDA C++ through the XLA FFI, `native/cuda/`) for the parts of the
transforms that dominate GPU time in the JAX implementation:

- **Legendre contraction** (`native/cuda/legendre.cu`): the half-grid contraction of the
  on-grid transforms (spin 0, ±2) and of the off-grid harmonic stage (spins 0–3), synthesis
  and adjoint. The recursion is that of the native CPU kernels (`docs/design.md`); one
  thread follows one ring through every ℓ with its recursion state and sums in registers,
  so nothing per ℓ goes through device memory but the recurrence coefficients, staged in
  shared memory 32 ℓ at a time. Spin s runs the +s and −s recursions in one thread. A
  batch shares the recursion: synthesis in tiles of up to 4 maps, the adjoint up to 4
  (spin 0) or 2 (spin s), each thread of the adjoint summing 4 rings before the sum across
  a warp (`$JHT_CUDA_ADJOINT = "BT,R"` selects another variant).
- **Ring stage** (`native/cuda/ring.cu`): north / south assembly, the exact azimuth phase
  and the m-fold in one kernel, the per-ring FFTs by XLA, the pixel layout in a second
  kernel. Belt rings (one length) take one batched FFT; the polar-cap rings go through
  Bluestein (chirp-z) convolutions at ~log₂ nside common lengths, so the FFTs are
  O(log nside) batched calls instead of one per ring length. Chirp arguments are reduced
  exactly (n² mod 2N, in integers).

The off-grid grid stage and the stencil read / spread run the JAX implementation on GPU
under every backend setting.

Install with `pip install "jaxht[cuda12]"` or `"jaxht[cuda13]"`, matching your JAX's CUDA
major version; each pins `jaxht-native-cuda12` / `-cuda13` to jaxht's version. The CUDA
runtime is linked statically (only the driver is needed); native code for compute
capability 8.0, 8.6, 9.0 and 10.0, PTX beyond (run on 8.6 and 9.0 GPUs). From a checkout: `pixi run -e gpu
build-native-cuda` writes `native/build/libjht_native_cuda.so`, which jht finds there or at
`$JHT_NATIVE_CUDA_LIB`. jht loads the library when JAX has a CUDA backend, after checking
that the driver supports its CUDA major version and that every visible GPU has the compute
capability the wheel needs (8.0); otherwise it warns once and runs its JAX implementation. `jht.set_backend` applies on GPU as on CPU:
`"auto"` and `"native"` use the CUDA kernels, `"jax"` never.

**Accuracy.** Gated against the JAX implementation on the same GPU and against the CPU
kernels at the native tolerances (`docs/accuracy.md`: contraction ≤1e-12, ring stage
≤1e-12, transposes ≤1e-14, recursion toward the poles within 2× the JAX recursion's error
against 50-digit values), and through every healpy / ducc0 gate of the on-grid and off-grid
transforms on GPU (`tests/test_cuda_legendre.py`, `tests/test_cuda_ring.py`). The
contraction's synthesis is bitwise repeatable and the same for a batch as for each map
alone; through the ring stage's FFTs a batch and a single map agree to rounding (gated at
1e-14). The contraction's adjoint splits the rings of an order m over several thread blocks
when there are few orders, adding their sums with atomics: repeated calls then agree to
rounding (≤1e-13 of the largest output), not bitwise.

**Speed** (float64, ms; the CUDA kernels on a GH200 / jht's JAX implementation on the
same GPU / jht's native CPU kernels on a 32-core AMD Zen 5; lmax = 1.5 nside − 1;
`scripts/bench_cuda.py`):

| one map | nside 256 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|
| `synthesis`, spin 0 | 0.36 / 7.0 / 1.0 | 0.84 / 17.8 / 4.4 | 3.8 / 97 / 30 | 23 / 790 / 157 |
| `synthesis`, spin 2 | 0.42 / 11.2 / 2.7 | 1.2 / 37 / 13.7 | 6.3 / 219 / 68 | 42 / 1958 / 391 |
| `adjoint_synthesis`, spin 0 | 0.38 / 6.4 / 1.1 | 0.99 / 18.8 / 7.6 | 4.8 / 95 / 35 | 31 / 765 / 193 |
| `adjoint_synthesis`, spin 2 | 0.47 / 10.7 / 2.3 | 1.6 / 38 / 16.7 | 8.9 / 216 / 72 | 62 / 1878 / 410 |

| batch of 8 maps | nside 256 | 512 | 1024 | 2048 |
|---|---:|---:|---:|---:|
| `synthesis`, spin 0 | 0.92 / 8.3 / 9.1 | 3.4 / 29 / 37 | 17 / 164 / 172 | 102 / 1944 / 997 |
| `synthesis`, spin 2 | 1.4 / 12.0 / 20 | 6.3 / 55 / 93 | 37 / 384 / 421 | 247 / 6251 / 2589 |
| `adjoint_synthesis`, spin 0 | 0.98 / 6.4 / 10.8 | 4.1 / 23.6 / 43 | 23 / 133 / 199 | 154 / 1522 / 1129 |
| `adjoint_synthesis`, spin 2 | 1.6 / 11.5 / 19.8 | 8.1 / 49 / 95 | 52 / 325 / 550 | 374 / 4873 / 6966 |

Off-grid at 10⁶ random points (CUDA kernels / JAX implementation, same GPU; the grid stage
and stencil are JAX in both): `synthesis_general` at lmax 767 1.4 / 7.8 ms (spin 0) and
2.2 / 12.7 ms (spin 2), at lmax 1535 3.2 / 51 and 5.4 / 103 ms; `adjoint_synthesis_general`
at lmax 767 2.2 / 7.8 and 3.9 / 14.2 ms, at lmax 1535 4.9 / 51 and 9.7 / 106 ms. Peak device
memory at nside 2048, batch 8: 19–27 GB, mostly the ring stage's padded Bluestein buffers.

## float64 must be enabled

Library code never touches global JAX config; float64 is opt-in **per entry point**. On
GPU the failure is silent: without x64 every array is float32 and accuracy drops from
~1e-13 to ~1e-3 or worse. Enable it before any array is created:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

## Accuracy on CUDA

Same contract as CPU (`docs/accuracy.md`). The GPU parity gate asserts GPU == CPU to
~1e-12 in float64 (with the JAX implementation it is the same XLA program; with the native
kernels, see "Native CUDA kernels" above). fp64 throughput depends on the card's fp64:fp32
ratio (throttled on consumer parts); correctness does not.

## Harness

- **`scripts/gpu_check.py`:** reports devices, checks float64 CPU-vs-GPU parity to
  ~1e-12 (skipped without a GPU), and times `synthesis` / `adjoint_synthesis` /
  `map2alm`, including a `vmap` batch, plus peak memory. On a CPU-only machine it runs
  the self-consistency and timing parts. `tests/test_gpu.py` makes the parity check
  part of the suite and skips cleanly without a GPU.
- **`scripts/gpu_diagnostic.py`:** a fuller characterisation from a single job. It
  measures:
  - GPU-vs-CPU speedup, and the fp64/fp32 throttle (fp32 is timed for throughput
    only);
  - on-device float64 parity;
  - the memory ceiling per `(nside, lmax, spin)`;
  - `vmap` throughput vs batch size;
  - off-grid NUFFT cost at production scale, and the pointing-gradient cost.

  How it runs:
  - **Isolation:** each point runs in a fresh subprocess, which gives a clean
    per-point peak (`peak_bytes_in_use` is cumulative) and confines an OOM to that
    point.
  - **Sizing:** heavy points are gated by a predicted footprint against the
    detected memory or `--limit-gb`, so the ladder fills whatever card or MIG
    slice it lands on.
  - **Wall time:** `--max-wall` bounds it, and every finished point is written to
    JSONL as it goes.

  ```bash
  python scripts/gpu_diagnostic.py --dry-run --limit-gb 10        # preview the ladder
  pixi run -e gpu python scripts/gpu_diagnostic.py --max-wall 1800 --out run.jsonl
  ```

  On a preemptible batch partition, set `XLA_PYTHON_CLIENT_PREALLOCATE=false` for
  honest per-point memory and log `nvidia-smi -L` to tie results to the card.

## Measured performance of the JAX implementation

Without the native CUDA kernels. A100 (whole card and 10–25 GB MIG slices) and V100-16GB,
float64 (`scripts/gpu_diagnostic.py`, `scripts/profile_adjoint.py`):

- **Parity:** GPU == CPU to 1e-14–1e-13 across nside 256–2048, spin 0/2.
- **Synthesis:** 14–60× an 8-core CPU; fp64/fp32 ≈ 2.2× on these parts.
- **Adjoint:** 187 ms at nside=512; a full `map2alm` (niter=3) ~1.3 s there.
- **Off-grid:**
  - the forward is recursion-bound, ~0.5–0.9 s at lmax=1000 and independent of the
    number of points;
  - lmax=1000 with 10⁶ points peaks at ~1.1 GB, because XLA fuses the `(Npts, W, W)`
    stencil rather than materializing it;
  - the pointing gradient costs ~1× a forward.
  - the transposed stencil step uses a per-cell scatter-add on GPU (atomic adds); on
    an RTX 3050 it beats the CPU path's window and grouped spreads (58–66 vs 64–101 ns
    per point at lmax 256; `performance.md`).
- **Batched synthesis:** per-realization time falls with batch size, e.g. 286 → 168 ms
  at nside=512 (batch 1 → 4).
- **nside=2048:** synthesis and `map2alm` compile and run on a 20 GB MIG slice and
  match CPU to ~1e-13 (lmax=1000).
  - The first compile is multi-minute (~458 s), 93% of it the per-ring-length FFT
    unroll (≈ nside distinct kernels).
  - `jht.enable_compilation_cache(dir)` pays it once across processes.
  - `jht.set_azimuth_fft_mode("looped")` collapses the cap FFTs to O(1) kernels: ~6–7×
    faster compile for an ~11–15% runtime cost. See `docs/performance.md`.

**Implementation rule:** the kernels pack, unpack and assemble with **gathers**, never
`at[idx].set` scatters. An fp64/complex scatter is ~10⁴× slower than the equivalent
gather on GPU, and a ~nside-way unrolled scatter overflows `ptxas` at nside=2048.
