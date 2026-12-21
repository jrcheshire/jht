# Performance

Timings and memory of the transforms, by transform, implementation and machine. float64
throughout. Every table names the script that produced it; rerun it to measure your own
machine. The settings that change these numbers are in [configuration.md](configuration.md).

**Machines**

| name | what |
|---|---|
| M4 Max | Apple M4 Max laptop, 16 cores (12 performance + 4 efficiency), macOS |
| Zen 5 | AMD Zen 5 workstation, 32 cores, Linux (AVX-512) |
| GH200 | NVIDIA GH200 (Hopper GPU, Grace CPU) |

Unless a table says otherwise it was measured on this branch's code (jax 0.12.1). With 16
threads on the M4 Max, times vary by up to ~20% between processes (the efficiency cores).

## Which implementation to expect

- **CPU with `jaxht[native]`**: the native kernels run the on-grid and off-grid
  transforms and everything built on them (not float32 data or stored-weight prepared
  points; [configuration.md](configuration.md#backends)). On-grid they take 0.8–1.7×
  ducc0's time, off-grid 0.7–2.1×, and the program compiles in under a second at any nside.
- **CPU without it, or `set_backend("jax")`**: the JAX implementation, several times
  slower than the native kernels and with compile times that grow with nside.
- **NVIDIA GPU with `jaxht[cuda12]` / `[cuda13]`**: CUDA kernels for the Legendre
  contraction, the on-grid ring stage and the off-grid stencil (read and spread), the JAX
  implementation for the rest (the off-grid grid stage).
- **GPU without them**: the JAX implementation throughout.

## On-grid transforms

The tables give spins 0 and 2. Spins 1 and 3 cost what spin 2 costs: on the M4 Max at
nside 512 / lmax 767, synthesis 13.6–13.8 ms and adjoint 16.1–16.2 ms for spins 1–3 (native
kernels, all cores), 2.43–2.50 s for both (JAX implementation).

### Native CPU kernels against ducc0

Milliseconds, same HEALPix geometry and thread count, best of 20 (`scripts/bench_legendre.py
--backend native [--threads 1] --reps 20`; M4 Max, measured when the fused Legendre path was
added; the kernels have changed since only on x86-64 and in the seeds):

| nside | lmax | spin | threads | jht synthesis | jht adjoint | ducc0 synthesis | ducc0 adjoint |
|---:|---:|:---:|---:|---:|---:|---:|---:|
| 128 | 192 | 0 | 16 | 0.32 | 0.40 | 0.33 | 0.33 |
| 128 | 192 | 2 | 16 | 0.64 | 0.64 | 0.77 | 0.65 |
| 512 | 768 | 0 | 16 | 5.1 | 5.4 | 4.9 | 4.6 |
| 512 | 768 | 2 | 16 | 14.5 | 15.9 | 11.1 | 9.4 |
| 128 | 192 | 0 | 1 | 1.8 | 1.8 | 1.8 | 1.6 |
| 128 | 192 | 2 | 1 | 3.9 | 3.7 | 5.0 | 4.3 |
| 512 | 768 | 0 | 1 | 61 | 61 | 55 | 48 |
| 512 | 768 | 2 | 1 | 162 | 156 | 116 | 102 |

- At nside 512 the Legendre contraction is most of the time (spin 2, 16 threads: 12.5 of
  14.5–16 ms); the ring stage takes 2–3.5 ms.
- On x86-64, one thread, nside 512, jht's time over ducc0's (Zen 5; synthesis / adjoint):
  built for AVX-512 (`x86-64-v4`, e.g. `pixi run build-native` on such a machine)
  0.81 / 0.87 (spin 0) and 0.85 / 0.87 (spin 2); for AVX2 (`x86-64-v3`, the `jaxht-native`
  wheel) 0.97 / 0.88 and 1.03 / 1.05.
- The fused form of the contraction (one map) against the buffered form, one thread, nside
  512: on the M4 Max 1.25–1.35× faster at spin 0 and ~1.1× at spin 2; a batch of 2–16 maps
  is 1.1–1.6× faster buffered, which shares one recursion. `kFusedByDefault` in
  `native/src/legendre.cc` records, per ISA, where fused is the default.
- ducc0 skips the rings where an order's values are negligible; jht computes them down to
  ~5e-91, which is part of the remaining spin-2 difference.
- **Compile time** does not grow with nside, since the program is a few kernel calls; the
  first call also builds per-ring-length FFT plans and tables. At nside 1024 / lmax 1536 the
  first call takes 0.17–0.44 s and a steady call 0.05–0.13 s; at nside 2048 / lmax 3072, 1.0–1.9 s and 0.35–1.2 s, with process peak 4.7 GB
  (spin 0) / 7.2 GB (spin 2).

### JAX implementation on CPU

`set_backend("jax")`, M4 Max, all cores, `scripts/bench_transforms.py --max 1024`. `first call`
is the first call of `adjoint_synthesis` (trace, compile and run); the other columns are steady-state best-of-N;
`analysis` uses `niter=3` (7 transforms). Peak RSS accumulates over the run (one process
climbing the ladder), so it overstates each row.

| nside | lmax | spin | first call (s) | synthesis (ms) | adjoint (ms) | analysis (ms) | peak RSS (GB) |
|---:|---:|:---:|---:|---:|---:|---:|---:|
| 32 | 48 | 0 | 0.41 | 0.7 | 0.7 | 4.0 | 0.37 |
| 32 | 48 | 2 | 0.71 | 1.1 | 1.1 | 7.1 | 0.45 |
| 128 | 192 | 0 | 0.55 | 21.0 | 21.4 | 147 | 0.69 |
| 128 | 192 | 2 | 0.96 | 40.7 | 40.6 | 283 | 0.91 |
| 256 | 384 | 0 | 1.18 | 159 | 160 | 1126 | 1.42 |
| 256 | 384 | 2 | 2.26 | 314 | 317 | 2225 | 1.91 |
| 512 | 768 | 0 | 3.48 | 1276 | 1266 | 8913 | 3.25 |
| 512 | 768 | 2 | 7.17 | 2505 | 2497 | 17504 | 5.80 |
| 1024 | 1000 | 0 | 10.1 | 4295 | 4276 | 29928 | 8.50 |
| 1024 | 1000 | 2 | 20.6 | 8438 | 8501 | 59437 | 11.04 |

The Legendre recursion is 90–98% of a JAX transform; the FFTs are under 10%.

### GPU

Milliseconds, lmax = 1.5·nside − 1, `scripts/bench_cuda.py`. Each cell: the CUDA kernels on
a GH200 / jht's JAX implementation on the same GPU / the native CPU kernels on the 32-core
Zen 5.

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

- Peak device memory at nside 2048, batch 8: 19–27 GB, mostly the CUDA ring stage's padded
  Bluestein buffers.
- fp64 throughput follows the card's fp64:fp32 ratio; consumer GPUs (RTX series) are much
  slower in fp64 than datacenter parts.

## Off-grid transforms

### Native CPU kernels against ducc0

Milliseconds, ε = 1e-10, uniform random points, 16 threads for both
(`scripts/bench_offgrid_vs_ducc.py --lmax 256 1000 2000 --npts 100000 1000000`; M4 Max):

| lmax | points | spin | jht synthesis / ducc0 | jht adjoint / ducc0 |
|---:|---:|:---:|---:|---:|
| 256 | 10⁵ | 0 | 1.5 / 1.8 | 1.7 / 2.0 |
| 256 | 10⁵ | 2 | 1.8 / 2.8 | 2.4 / 3.0 |
| 256 | 10⁶ | 0 | 6.8 / 5.4 | 8.5 / 7.5 |
| 256 | 10⁶ | 2 | 8.0 / 8.3 | 11.3 / 9.0 |
| 1000 | 10⁵ | 0 | 10.7 / 6.7 | 11.6 / 7.2 |
| 1000 | 10⁵ | 2 | 23.1 / 14.3 | 25.3 / 14.6 |
| 1000 | 10⁶ | 0 | 16.4 / 11.5 | 18.4 / 13.4 |
| 1000 | 10⁶ | 2 | 29.3 / 21.3 | 38.9 / 22.3 |
| 2000 | 10⁵ | 0 | 48.9 / 36.7 | 57.3 / 34.0 |
| 2000 | 10⁵ | 2 | 151.8 / 81.1 | 156.3 / 75.0 |
| 2000 | 10⁶ | 0 | 60.1 / 42.6 | 68.1 / 41.5 |
| 2000 | 10⁶ | 2 | 160.2 / 85.7 | 159.9 / 83.2 |

- The fields agree with ducc0's to 3e-12–2e-11 relative.
- On the Zen 5 (Linux, AVX-512), 10⁵–10⁷ points, lmax 1000–2000: jht takes 0.84–1.33× ducc0's
  time on one thread and 1.06–2.2× on all threads, slowest at 10⁷ points and in the adjoints
  (measured when the native kernels were merged).
- The harmonic stage's Legendre contraction is the largest part at high lmax (see the
  on-grid table: spin 2 is where jht trails ducc0 most).
- On macOS a compiled program that holds the Legendre output and the grid as temporaries
  (`synthesis_general`, or `sky_to_grid` followed by a read) incurs ~87,000 minor page faults
  per call at lmax 2000, spin 2, about 35 ms; on Linux ~4,000–6,000.

### Per-point stencil

Nanoseconds per point for the read (grid → points) and the spread (points → grid), kernel
weights computed in the call, lmax 256, ε = 1e-10 (W = 14), 16 threads
(`scripts/bench_native.py`, on a periodic grid; M4 Max):

| | JAX implementation, 2²⁰ points | native, 2²² points |
|---|---:|---:|
| read, real grid (spin 0) | 33 | 5.5 |
| read, complex grid (spin > 0) | 43 | 6.4 |
| spread, real | 173 | 9.3 |
| spread, complex | 296 | 12.4 |

For scale, ducc0's whole spin-0 `synthesis_general` / `adjoint_synthesis_general` on the
same 2²² points takes 4.5 / 5.2 ns per point on 16 threads. Uniform, band and time-ordered
scan points run at the same speed to within ~30%. The JAX spread forms `(npts, W, W)` blocks
(~3 kB per point); the native kernels do not.

### GPU

Milliseconds, ε = 1e-10, uniform random points, one GH200: the CUDA kernels (Legendre
contraction and stencil; the grid stage is JAX) / the JAX implementation
(`scripts/bench_cuda.py --kinds offgrid offgrid_prepared offgrid_adj offgrid_prepared_adj
--lmax 1000 2000 4000 --npts 1000000 10000000 --spins 0 2`). "Prepared" is the two-stage
interface on points prepared once (`prepare_points`, outside the timed call), whose CUDA
stencil skips the per-call point sort.

| 10⁷ points | lmax 1000 | 2000 | 4000 |
|---|---:|---:|---:|
| `synthesis_general`, spin 0 | 5.76 / 22.5 | 8.94 / 86.6 | 28.6 / 679 |
| `synthesis_general`, spin 2 | 7.21 / 35.6 | 13.4 / 184 | 52.9 / 1476 |
| `grid_to_points(sky_to_grid(·))`, prepared, spin 0 | 5.35 / 23.2 | 8.59 / 87.0 | 28.1 / 676 |
| `grid_to_points(sky_to_grid(·))`, prepared, spin 2 | 6.74 / 36.3 | 12.9 / 184 | 52.3 / 1473 |
| `adjoint_synthesis_general`, spin 0 | 7.69 / 32.7 | 12.2 / 98.9 | 34.8 / 700 |
| `adjoint_synthesis_general`, spin 2 | 14.6 / 58.7 | 24.0 / 213 | 73.4 / 1610 |
| `grid_to_sky(points_to_grid(·))`, prepared, spin 0 | 7.32 / 33.4 | 11.9 / 101 | 35.0 / 708 |
| `grid_to_sky(points_to_grid(·))`, prepared, spin 2 | 14.2 / 59.4 | 23.9 / 214 | 74.7 / 1604 |

| 10⁶ points | lmax 1000 | 2000 | 4000 |
|---|---:|---:|---:|
| `synthesis_general`, spin 0 | 1.42 / 13.8 | 4.67 / 74.9 | 23.9 / 666 |
| `synthesis_general`, spin 2 | 2.20 / 24.1 | 8.46 / 165 | 47.8 / 1468 |
| `adjoint_synthesis_general`, spin 0 | 1.77 / 14.9 | 6.26 / 75.9 | 28.8 / 673 |
| `adjoint_synthesis_general`, spin 2 | 3.52 / 26.2 | 13.0 / 169 | 61.6 / 1559 |

- At 10⁶ points the prepared forms take within 3% of the one-call transforms.
- The stencil alone at 10⁷ points (`--kinds read spread`), ns per point, CUDA / JAX: read
  0.49–0.57 / 0.99–1.29 (real grid), 0.56–0.65 / 1.33–1.66 (complex); spread 0.66–0.75 /
  2.0–2.8 (real), 1.24–1.47 / 3.6–5.4 (complex), lmax 1000–4000.
- At lmax 4000 the Legendre contraction and the grid stage are most of the time (spin 0,
  10⁷ points: ~15 and ~8 of ~28 ms; `scripts/profile_offgrid_stages.py`).

## Compile time

The JAX implementation's compile time grows with nside; the native CPU program is a few
kernel calls at any size (the CUDA ring stage adds ~log₂ nside FFT sizes).

**Unrolled ring FFTs.** The JAX on-grid transforms compile one FFT per distinct polar-cap
ring length, about nside of them. First compile of `synthesis` on an A100 MIG slice
(`scripts/profile_compile_time.py`; jaxht 0.1, before the 0.6.0 contraction rewrite, which
changed the recursion's compile time only):

| nside | distinct ring lengths | compile | of which the ring FFTs | the recursion | steady run |
|---:|---:|---:|---:|---:|---:|
| 256 | 256 | 46 s | 26 s | 0.4 s | 29 ms |
| 512 | 512 | 70 s | 63 s | 0.7 s | 173 ms |
| 1024 | 1024 | 168 s | 154 s | 1.1 s | 442 ms |
| 2048 | 2048 | 458 s | 425 s | 1.6 s | 881 ms |

**Looped ring FFTs** (`set_azimuth_fft_mode("looped")`), against unrolled, CPU (M4 Max,
`scripts/profile_compile_time.py --nsides 128,256`, spin 0):

| nside | lmax | compile, unrolled → looped | steady run, unrolled → looped |
|---:|---:|---:|---:|
| 128 | 192 | 824 → 238 ms | 22.5 → 26.6 ms |
| 256 | 384 | 1691 → 399 ms | 164 → 178 ms |

The unrolled compile grows with nside and the looped one slowly, so the ratio widens with
nside; the looped mode costs 8–18% at run time here. `jht.enable_compilation_cache(dir)`
pays any compile once across processes.

## Memory

**JAX on-grid transforms**, per transform:

- the λ values of one block of the recursion, `K · ⌈(lmax+1)/2⌉ · 2·nside` float64 per
  recursion state (two for spin 2), capped at 512 MiB by the automatic ℓ-block size;
- the recursion state, `O(lmax · nside)`, and the per-m ring coefficients,
  `O(lmax · nrings)` complex;
- the map and the batched belt FFT, `O(npix)`.

There is no `O(lmax² · nside)` table of all λ values (it would be ~16 GB per component at
nside 2048) unless stored tables are requested ([transforms.md](transforms.md#stored-legendre-tables)).
Reverse mode recomputes the recursion rather than storing it. Measured process peaks are in
the JAX table above.

**Native CPU kernels:** the transform's inputs and outputs, the Legendre output, and the
cached FFT plans ([configuration.md](configuration.md#fft-plan-cache)); 4.7 GB (spin 0) and
7.2 GB (spin 2) process peak at nside 2048 / lmax 3072.

**Off-grid transforms:** see [offgrid.md](offgrid.md#memory).
