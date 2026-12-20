// Native CUDA kernels for jht's off-grid stencil: the read (interpolation of the oversampled
// grid at points) and its exact transpose (the spread), registered with XLA through the FFI.
// They compute what native/src/offgrid.cc computes on CPU, with the same arguments: the stencil
// base ceil(x * n / 2pi) - W/2, the ES kernel as the polynomials jht fits to it
// (jht._native._kernel_poly, _edge_poly), derivative weights of one axis (order 1: d/dx,
// order 2: d/dy), a leading batch axis on grids and point values, a periodic or windowed k
// axis, and the same handling of unusable points (the read writes NaN, the spread skips them).
// Results agree with the CPU kernels and the JAX implementation to rounding.
//
// Each call first puts the points in grid-tile order (kTile x kTile tiles of stencil bases),
// a counting sort: per-point tile keys and ranks (atomics), an exclusive scan of the tile
// counts (CUB), a scatter into tile order. Neighbouring threads then touch neighbouring grid
// memory. The read gives one thread to each point: each output is one thread's sum in a fixed
// order, so the read is bitwise repeatable. The spread gives one thread block to each tile, or
// to each slice of at most kSlice of a tile's points: the block adds its points' stencils into
// the tile and its halo in shared memory, then that patch onto the grid, both with atomic adds,
// so its sums are repeatable to rounding only. The scratch memory (sort buffers, scan storage,
// the spread's slice table) is an extra output of the call, sized by
// jht_cuda_stencil_scratch_bytes, so the handlers allocate nothing and can be captured in
// command buffers.
//
// Rounding: the stencil base and the edge taps' distances come from single correctly rounded
// operations (__dmul_rn etc., never contracted into multiply-adds), as in jht, so a point on a
// grid node drops the same edge tap as jht does; polynomial steps are explicit fma.

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <string>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kThreads = 256;
constexpr int64_t kTile = 32;  // tile edge (grid cells) of the point order and the spread
constexpr int64_t kSlice = 1024;  // most points of one spread block
constexpr double kMaxCoord = 4503599627370496.0;  // 2^52: larger grid positions are unusable

ffi::Error cuda_error(cudaError_t e) {
  return ffi::Error::Internal(std::string("CUDA: ") + cudaGetErrorString(e));
}

ffi::Error launch_status() {
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? ffi::Error::Success() : cuda_error(e);
}

unsigned blocks(int64_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

// Polynomial degrees of the kernel per stencil width, as native/src/offgrid.cc: interior taps,
// edge taps (the interior taps' derivative has one more than the value). -1: unsupported.
constexpr int64_t degree_interior(int64_t W) {
  switch (W) {
    case 6: return 15;
    case 8: return 14;
    case 10: case 12: case 14: case 16: return 13;
    default: return -1;
  }
}

constexpr int64_t degree_edge(int64_t W) {
  switch (W) {
    case 6: return 23;
    case 8: return 22;
    case 10: return 20;
    case 12: return 19;
    case 14: return 18;
    case 16: return 17;
    default: return -1;
  }
}

template <int W>
struct Degrees {
  static constexpr int D = static_cast<int>(degree_interior(W));
  static constexpr int De = static_cast<int>(degree_edge(W));
  static constexpr int Dd = D + 1;
};

// The fitted ES kernel (device pointers): interior tap j = 1 .. W-2 at fractional offset u is
// sum_d c[d * (W - 2) + j - 1] u^d, its derivative sum_d cd[...] u^d; the edge taps sum_d e[d]
// s^d in s = 2 sqrt(delta) - 1, their derivative exact (edge_derivative), with beta.
struct Kernel {
  const double* c;
  const double* e;
  const double* cd;
  double beta;
};

struct Axis {
  int64_t n;       // stored grid size on this axis
  double scale;    // period / 2pi, as jht computes it
  int64_t origin;  // unwrapped index of stored row 0 (a windowed axis)
  int periodic;    // stored rows are the period (wrap modulo n); else a window
};

__device__ __forceinline__ int64_t wrap(int64_t i, int64_t n) {
  const int64_t r = i % n;
  return r < 0 ? r + n : r;
}

__device__ __forceinline__ int64_t row_start(const Axis& a, int64_t base) {
  return a.periodic ? wrap(base, a.n) : base - a.origin;
}

__device__ __forceinline__ bool in_grid(const Axis& a, int64_t s, int W) {
  return a.periodic || (s >= 0 && s + W <= a.n);
}

__device__ __forceinline__ bool valid_coord(double c, double scale) {
  return fabs(__dmul_rn(c, scale)) < kMaxCoord;
}

__device__ __forceinline__ double quiet_nan() { return __longlong_as_double(0x7ff8000000000000LL); }

// Stencil base (un-wrapped) at coordinate c, u = 2 (xi - ceil(xi)) + 1 and the edge taps'
// distances from the support ends, rounded as offgrid.cc's base_of (and jht) round them. An
// unusable coordinate takes position 0, so that every conversion stays defined.
template <int W>
__device__ __forceinline__ int64_t base_of(double c, double scale, double* u, double* delta0,
                                           double* delta1) {
  const double xi = valid_coord(c, scale) ? __dmul_rn(c, scale) : 0.0;
  const double up = ceil(xi);
  const int64_t base = static_cast<int64_t>(up) - W / 2;
  *u = __dadd_rn(__dmul_rn(2.0, __dsub_rn(xi, up)), 1.0);
  *delta0 = __dsub_rn(0.5 * W, __dsub_rn(xi, static_cast<double>(base)));
  *delta1 = __dadd_rn(__dsub_rn(xi, static_cast<double>(base + W - 1)), 0.5 * W);
  return base;
}

// d psi / dt of the exact ES kernel at an edge tap, at distance d from the support end
// (offgrid.cc's edge_derivative). 0 at d = 0 (excluded).
template <int W>
__device__ __forceinline__ double edge_derivative(double d, double sign, double beta) {
  if (!(d > 0.0)) return 0.0;
  const double a = 2.0 * d / W;
  const double r = sqrt(a * (2.0 - a));
  return -sign * exp(beta * (r - 1.0)) * beta * (1.0 - a) / r * (2.0 / W);
}

// The W kernel weights of one axis at coordinate c (DER: their derivatives in c); returns the
// stencil base. offgrid.cc's axis_weights.
template <int W, bool DER>
__device__ __forceinline__ int64_t axis_weights(double c, double scale, const Kernel& k,
                                                double* w) {
  constexpr int I = W - 2;
  constexpr int D = DER ? Degrees<W>::Dd : Degrees<W>::D;
  constexpr int De = Degrees<W>::De;
  double u, delta, delta1;
  const int64_t base = base_of<W>(c, scale, &u, &delta, &delta1);
  const double* __restrict__ pc = DER ? k.cd : k.c;
  double acc[I];
#pragma unroll
  for (int j = 0; j < I; ++j) acc[j] = __ldg(pc + D * I + j);
#pragma unroll
  for (int d = D - 1; d >= 0; --d)
#pragma unroll
    for (int j = 0; j < I; ++j) acc[j] = fma(acc[j], u, __ldg(pc + d * I + j));
  if constexpr (DER) {  // dt/dc = scale
#pragma unroll
    for (int j = 0; j < I; ++j) w[j + 1] = scale * acc[j];
    w[0] = scale * edge_derivative<W>(delta, 1.0, k.beta);
    w[W - 1] = scale * edge_derivative<W>(delta1, -1.0, k.beta);
  } else {
    const double s0 = __dsub_rn(__dmul_rn(2.0, sqrt(delta)), 1.0);
    const double s1 = __dsub_rn(__dmul_rn(2.0, sqrt(delta1)), 1.0);
    double e0 = __ldg(k.e + De), e1 = e0;
#pragma unroll
    for (int d = De - 1; d >= 0; --d) {
      const double ed = __ldg(k.e + d);
      e0 = fma(e0, s0, ed);
      e1 = fma(e1, s1, ed);
    }
#pragma unroll
    for (int j = 0; j < I; ++j) w[j + 1] = acc[j];
    w[0] = delta > 0.0 ? e0 : 0.0;
    w[W - 1] = delta1 > 0.0 ? e1 : 0.0;
  }
  return base;
}

// --------------------------------------------------------------------------- //
// point order: counting sort by grid tile
// --------------------------------------------------------------------------- //
struct Scratch {
  int32_t* key;    // (N,) tile of each point
  int32_t* rank;   // (N,) its place among its tile's points
  int32_t* perm;   // (N,) original index of the k-th point in tile order
  double* xs;      // (N,) coordinates in tile order
  double* ys;
  int32_t* count;  // (ntiles + 1,) points per tile (last: 0)
  int32_t* start;  // (ntiles + 1,) first point of each tile in tile order (last: N)
  int32_t* nsub;       // (ntiles + 1,) spread slices per tile (last: 0)
  int32_t* sub_start;  // (ntiles + 1,) first slice of each tile (last: the slice count)
  int32_t* sub_tile;   // (max_slices,) tile of each slice
  void* temp;      // CUB scan storage
  size_t temp_bytes;
};

struct Layout {
  size_t key, rank, perm, xs, ys, count, start, nsub, sub_start, sub_tile, temp, temp_bytes, total;
};

// An upper bound on the spread's slices: ceil(c / kSlice) <= c / kSlice + 1 per tile.
int64_t max_slices(int64_t npts, int64_t ntiles) { return ntiles + npts / kSlice + 1; }

size_t align256(size_t n) { return (n + 255) / 256 * 256; }

int64_t tiles_of(int64_t n) { return (n + kTile - 1) / kTile; }

// Byte offsets of the scratch buffers for npts points on a grid of ntiles tiles.
Layout layout(int64_t npts, int64_t ntiles) {
  Layout L{};
  size_t off = 0;
  auto take = [&](size_t bytes) {
    const size_t at = off;
    off = align256(off + bytes);
    return at;
  };
  const size_t n = static_cast<size_t>(npts), t = static_cast<size_t>(ntiles) + 1;
  L.key = take(n * sizeof(int32_t));
  L.rank = take(n * sizeof(int32_t));
  L.perm = take(n * sizeof(int32_t));
  L.xs = take(n * sizeof(double));
  L.ys = take(n * sizeof(double));
  L.count = take(t * sizeof(int32_t));
  L.start = take(t * sizeof(int32_t));
  L.nsub = take(t * sizeof(int32_t));
  L.sub_start = take(t * sizeof(int32_t));
  L.sub_tile = take(static_cast<size_t>(max_slices(npts, ntiles)) * sizeof(int32_t));
  size_t temp_bytes = 0;
  cub::DeviceScan::ExclusiveSum(nullptr, temp_bytes, static_cast<const int32_t*>(nullptr),
                                static_cast<int32_t*>(nullptr), static_cast<int>(t));
  L.temp_bytes = temp_bytes;
  L.temp = take(temp_bytes);
  L.total = off;
  return L;
}

Scratch carve(uint8_t* base, const Layout& L) {
  return Scratch{reinterpret_cast<int32_t*>(base + L.key),
                 reinterpret_cast<int32_t*>(base + L.rank),
                 reinterpret_cast<int32_t*>(base + L.perm),
                 reinterpret_cast<double*>(base + L.xs),
                 reinterpret_cast<double*>(base + L.ys),
                 reinterpret_cast<int32_t*>(base + L.count),
                 reinterpret_cast<int32_t*>(base + L.start),
                 reinterpret_cast<int32_t*>(base + L.nsub),
                 reinterpret_cast<int32_t*>(base + L.sub_start),
                 reinterpret_cast<int32_t*>(base + L.sub_tile),
                 base + L.temp,
                 L.temp_bytes};
}

// Tile key of each point (from its stencil base, clamped into the stored rows; an unusable
// point gets the tile of position 0) and its rank in that tile.
template <int W>
__global__ void key_kernel(const double* __restrict__ x, const double* __restrict__ y,
                           int64_t npts, Axis ak, Axis am, int64_t ntm, int32_t* key,
                           int32_t* rank, int32_t* count) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= npts) return;
  double u, d0, d1;
  int64_t sk = row_start(ak, base_of<W>(x[i], ak.scale, &u, &d0, &d1));
  sk = sk < 0 ? 0 : (sk >= ak.n ? ak.n - 1 : sk);
  const int64_t sm = wrap(base_of<W>(y[i], am.scale, &u, &d0, &d1), am.n);
  const int32_t t = static_cast<int32_t>((sk / kTile) * ntm + sm / kTile);
  key[i] = t;
  rank[i] = atomicAdd(count + t, 1);
}

__global__ void place_kernel(const double* __restrict__ x, const double* __restrict__ y,
                             int64_t npts, const int32_t* __restrict__ key,
                             const int32_t* __restrict__ rank, const int32_t* __restrict__ start,
                             int32_t* perm, double* xs, double* ys) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= npts) return;
  const int32_t at = start[key[i]] + rank[i];
  perm[at] = static_cast<int32_t>(i);
  xs[at] = x[i];
  ys[at] = y[i];
}

template <int W>
ffi::Error sort_points(cudaStream_t stream, const double* x, const double* y, int64_t npts,
                       const Axis& ak, const Axis& am, const Scratch& s) {
  const int64_t ntm = tiles_of(am.n), ntiles = tiles_of(ak.n) * ntm;
  if (const cudaError_t e = cudaMemsetAsync(s.count, 0, (ntiles + 1) * sizeof(int32_t), stream);
      e != cudaSuccess)
    return cuda_error(e);
  key_kernel<W><<<blocks(npts), kThreads, 0, stream>>>(x, y, npts, ak, am, ntm, s.key, s.rank,
                                                       s.count);
  size_t temp_bytes = s.temp_bytes;
  if (const cudaError_t e = cub::DeviceScan::ExclusiveSum(s.temp, temp_bytes, s.count, s.start,
                                                          static_cast<int>(ntiles + 1), stream);
      e != cudaSuccess)
    return cuda_error(e);
  place_kernel<<<blocks(npts), kThreads, 0, stream>>>(x, y, npts, s.key, s.rank, s.start, s.perm,
                                                      s.xs, s.ys);
  return launch_status();
}

// --------------------------------------------------------------------------- //
// read: out[b, i] = sum_ab wk_a(x_i) wm_b(y_i) grid[b, ...], one thread per (sorted) point
// --------------------------------------------------------------------------- //
template <int C, int W, bool DX, bool DY>
__global__ void read_kernel(const double* __restrict__ grid, const double* __restrict__ xs,
                            const double* __restrict__ ys, const int32_t* __restrict__ perm,
                            int64_t npts, int64_t B, Axis ak, Axis am, Kernel k,
                            double* __restrict__ out) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= npts) return;
  const double x = xs[i], y = ys[i];
  const int64_t dst = perm[i];
  const int64_t nk = ak.n, nm = am.n, plane = C * nk * nm;
  double wk[W], wm[W];
  const int64_t bk = axis_weights<W, DX>(x, ak.scale, k, wk);
  const int64_t bm = axis_weights<W, DY>(y, am.scale, k, wm);
  const int64_t ks = row_start(ak, bk);
  if (!in_grid(ak, ks, W) || !valid_coord(x, ak.scale) || !valid_coord(y, am.scale)) {
    for (int64_t b = 0; b < B; ++b)
#pragma unroll
      for (int c = 0; c < C; ++c) out[b * C * npts + C * dst + c] = quiet_nan();
    return;
  }
  const int64_t m0 = wrap(bm, nm);
  for (int64_t b = 0; b < B; ++b) {
    const double* g0 = grid + b * plane;
    double acc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) acc[c] = 0.0;
#pragma unroll
    for (int a = 0; a < W; ++a) {
      int64_t r = ks + a;
      if (ak.periodic && r >= nk) r -= nk;
      const double* row = g0 + C * r * nm;
      double s[C];
#pragma unroll
      for (int c = 0; c < C; ++c) s[c] = 0.0;
#pragma unroll
      for (int q = 0; q < W; ++q) {
        int64_t col = m0 + q;
        if (col >= nm) col -= nm;
#pragma unroll
        for (int c = 0; c < C; ++c) s[c] = fma(wm[q], __ldg(row + C * col + c), s[c]);
      }
#pragma unroll
      for (int c = 0; c < C; ++c) acc[c] = fma(wk[a], s[c], acc[c]);
    }
#pragma unroll
    for (int c = 0; c < C; ++c) out[b * C * npts + C * dst + c] = acc[c];
  }
}

// --------------------------------------------------------------------------- //
// spread: grid[b] = sum_i vals[b, i] wk(x_i) wm(y_i), one block per tile slice
// --------------------------------------------------------------------------- //
__global__ void slice_count_kernel(const int32_t* __restrict__ count, int64_t ntiles,
                                   int32_t* nsub) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t > ntiles) return;
  nsub[t] = t < ntiles ? static_cast<int32_t>((count[t] + kSlice - 1) / kSlice) : 0;
}

__global__ void slice_fill_kernel(const int32_t* __restrict__ nsub,
                                  const int32_t* __restrict__ sub_start, int64_t ntiles,
                                  int32_t* sub_tile) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= ntiles) return;
  for (int32_t j = 0; j < nsub[t]; ++j) sub_tile[sub_start[t] + j] = static_cast<int32_t>(t);
}

// Block s: slice j of tile t = sub_tile[s], its points [lo, hi) in tile order. The patch in
// shared memory holds stored rows r0 .. r0 + S - 1 and columns c0 .. c0 + S - 1 (S = kTile + W -
// 1: every stencil starting in the tile), un-wrapped; it is added onto the grid wrapping the
// columns (and the rows on a periodic axis) and dropping rows beyond a window. Blocks past the
// slice count (the launch takes an upper bound) return at once.
template <int C, int W, bool DX, bool DY>
__global__ void spread_kernel(const double* __restrict__ vals, const double* __restrict__ xs,
                              const double* __restrict__ ys, const int32_t* __restrict__ perm,
                              const int32_t* __restrict__ start, const int32_t* __restrict__ count,
                              const int32_t* __restrict__ sub_start,
                              const int32_t* __restrict__ sub_tile, int64_t ntiles, int64_t ntm,
                              int64_t npts, int64_t B, Axis ak, Axis am, Kernel k,
                              double* __restrict__ grid) {
  constexpr int S = static_cast<int>(kTile) + W - 1;
  extern __shared__ double patch[];  // (S, S) x C
  const int64_t s = blockIdx.x;
  if (s >= sub_start[ntiles]) return;
  const int64_t t = sub_tile[s];
  const int64_t lo = start[t] + (s - sub_start[t]) * kSlice;
  const int64_t end = static_cast<int64_t>(start[t]) + count[t];
  const int64_t hi = lo + kSlice < end ? lo + kSlice : end;
  const int64_t r0 = (t / ntm) * kTile, c0 = (t % ntm) * kTile;
  const int64_t nk = ak.n, nm = am.n, plane = C * nk * nm;
  for (int64_t b = 0; b < B; ++b) {
    for (int e = threadIdx.x; e < C * S * S; e += blockDim.x) patch[e] = 0.0;
    __syncthreads();
    for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) {
      const double x = xs[i], y = ys[i];
      double wk[W], wm[W];
      const int64_t ks = row_start(ak, axis_weights<W, DX>(x, ak.scale, k, wk));
      if (!in_grid(ak, ks, W) || !valid_coord(x, ak.scale) || !valid_coord(y, am.scale)) continue;
      const int64_t lm = wrap(axis_weights<W, DY>(y, am.scale, k, wm), nm) - c0;
      const int64_t lk = ks - r0;  // both in [0, kTile): the tile the point was sorted into
      const double* v = vals + b * C * npts + C * static_cast<int64_t>(perm[i]);
      double vv[C];
#pragma unroll
      for (int c = 0; c < C; ++c) vv[c] = v[c];
#pragma unroll
      for (int a = 0; a < W; ++a) {
        double* row = patch + C * ((lk + a) * S + lm);
#pragma unroll
        for (int c = 0; c < C; ++c) {
          const double f = wk[a] * vv[c];
#pragma unroll
          for (int q = 0; q < W; ++q) atomicAdd(row + C * q + c, wm[q] * f);
        }
      }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < S * S; e += blockDim.x) {
      int64_t gr = r0 + e / S;
      if (ak.periodic) gr %= nk;
      else if (gr >= nk) continue;
      const int64_t gc = (c0 + e % S) % nm;
      double* dst = grid + b * plane + C * (gr * nm + gc);
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const double val = patch[C * e + c];
        if (val != 0.0) atomicAdd(dst + c, val);
      }
    }
    __syncthreads();
  }
}

// --------------------------------------------------------------------------- //
// FFI handlers
// --------------------------------------------------------------------------- //
struct Call {
  cudaStream_t stream;
  const double* data;  // grids (read) or values (spread), batch-major, re/im interleaved
  const double* x;
  const double* y;
  double* out;
  int64_t B, npts;
  Axis ak, am;
  Kernel k;
  Scratch s;
};

template <int C, int W, bool DX, bool DY>
ffi::Error run_read(const Call& a) {
  if (auto e = sort_points<W>(a.stream, a.x, a.y, a.npts, a.ak, a.am, a.s); e.failure()) return e;
  read_kernel<C, W, DX, DY><<<blocks(a.npts), kThreads, 0, a.stream>>>(
      a.data, a.s.xs, a.s.ys, a.s.perm, a.npts, a.B, a.ak, a.am, a.k, a.out);
  return launch_status();
}

template <int C, int W>
ffi::Error read_order(const Call& a, int64_t order) {
  switch (order) {
    case 0: return run_read<C, W, false, false>(a);
    case 1: return run_read<C, W, true, false>(a);
    case 2: return run_read<C, W, false, true>(a);
    default: return ffi::Error::InvalidArgument("derivative order must be 0, 1 or 2");
  }
}

template <int C>
ffi::Error read_width(const Call& a, int64_t W, int64_t order) {
  switch (W) {
    case 6: return read_order<C, 6>(a, order);
    case 8: return read_order<C, 8>(a, order);
    case 10: return read_order<C, 10>(a, order);
    case 12: return read_order<C, 12>(a, order);
    case 14: return read_order<C, 14>(a, order);
    case 16: return read_order<C, 16>(a, order);
    default: return ffi::Error::InvalidArgument("stencil width must be 6, 8, 10, 12, 14 or 16");
  }
}

template <int C, int W, bool DX, bool DY>
ffi::Error run_spread(const Call& a, int64_t nk) {
  const int64_t ntm = tiles_of(a.am.n), ntiles = tiles_of(nk) * ntm;
  if (const cudaError_t e = cudaMemsetAsync(a.out, 0, a.B * C * nk * a.am.n * sizeof(double),
                                            a.stream);
      e != cudaSuccess)
    return cuda_error(e);
  if (auto e = sort_points<W>(a.stream, a.x, a.y, a.npts, a.ak, a.am, a.s); e.failure()) return e;
  slice_count_kernel<<<blocks(ntiles + 1), kThreads, 0, a.stream>>>(a.s.count, ntiles, a.s.nsub);
  size_t temp_bytes = a.s.temp_bytes;
  if (const cudaError_t e = cub::DeviceScan::ExclusiveSum(a.s.temp, temp_bytes, a.s.nsub,
                                                          a.s.sub_start,
                                                          static_cast<int>(ntiles + 1), a.stream);
      e != cudaSuccess)
    return cuda_error(e);
  slice_fill_kernel<<<blocks(ntiles), kThreads, 0, a.stream>>>(a.s.nsub, a.s.sub_start, ntiles,
                                                               a.s.sub_tile);
  constexpr int S = static_cast<int>(kTile) + W - 1;
  const size_t shared = static_cast<size_t>(C) * S * S * sizeof(double);
  spread_kernel<C, W, DX, DY>
      <<<static_cast<unsigned>(max_slices(a.npts, ntiles)), kThreads, shared, a.stream>>>(
          a.data, a.s.xs, a.s.ys, a.s.perm, a.s.start, a.s.count, a.s.sub_start, a.s.sub_tile,
          ntiles, ntm, a.npts, a.B, a.ak, a.am, a.k, a.out);
  return launch_status();
}

template <int C, int W>
ffi::Error spread_order(const Call& a, int64_t nk, int64_t order) {
  switch (order) {
    case 0: return run_spread<C, W, false, false>(a, nk);
    case 1: return run_spread<C, W, true, false>(a, nk);
    case 2: return run_spread<C, W, false, true>(a, nk);
    default: return ffi::Error::InvalidArgument("derivative order must be 0, 1 or 2");
  }
}

template <int C>
ffi::Error spread_width(const Call& a, int64_t nk, int64_t W, int64_t order) {
  switch (W) {
    case 6: return spread_order<C, 6>(a, nk, order);
    case 8: return spread_order<C, 8>(a, nk, order);
    case 10: return spread_order<C, 10>(a, nk, order);
    case 12: return spread_order<C, 12>(a, nk, order);
    case 14: return spread_order<C, 14>(a, nk, order);
    case 16: return spread_order<C, 16>(a, nk, order);
    default: return ffi::Error::InvalidArgument("stencil width must be 6, 8, 10, 12, 14 or 16");
  }
}

ffi::Error check(int64_t W, int64_t nk, int64_t nm, const ffi::Buffer<ffi::F64, 2>& coef,
                 const ffi::Buffer<ffi::F64, 1>& edge, const ffi::Buffer<ffi::F64, 2>& dcoef) {
  if (nk < W || nm < W) return ffi::Error::InvalidArgument("grid smaller than the stencil");
  const int64_t D = degree_interior(W), De = degree_edge(W);
  if (D < 0) return ffi::Error::InvalidArgument("stencil width must be 6, 8, 10, 12, 14 or 16");
  if (coef.dimensions()[0] != D + 1 || coef.dimensions()[1] != W - 2 ||
      edge.dimensions()[0] != De + 1 || dcoef.dimensions()[0] != D + 2 ||
      dcoef.dimensions()[1] != W - 2)
    return ffi::Error::InvalidArgument("kernel coefficients do not match jht_cuda_kernel_degrees");
  return ffi::Error::Success();
}

// Scratch for npts points on an nk x nm grid; an error if the call's buffer is too small or
// the points too many for the int32 sort.
ffi::Error scratch_of(int64_t npts, int64_t nk, int64_t nm, ffi::ResultBuffer<ffi::U8, 1>& buf,
                      Scratch* s) {
  if (npts > INT32_MAX) return ffi::Error::InvalidArgument("more than 2^31 - 1 points");
  const int64_t ntiles = tiles_of(nk) * tiles_of(nm);
  if (ntiles + 1 > INT32_MAX) return ffi::Error::InvalidArgument("grid too large");
  const Layout L = layout(npts, ntiles);
  if (static_cast<size_t>(buf->dimensions()[0]) < L.total)
    return ffi::Error::InvalidArgument("scratch buffer smaller than jht_cuda_stencil_scratch_bytes");
  *s = carve(buf->typed_data(), L);
  return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error ReadImpl(cudaStream_t stream, ffi::Buffer<T, 3> grid, ffi::Buffer<ffi::F64, 1> x,
                    ffi::Buffer<ffi::F64, 1> y, ffi::Buffer<ffi::F64, 2> coef,
                    ffi::Buffer<ffi::F64, 1> edge, ffi::Buffer<ffi::F64, 2> dcoef,
                    ffi::ResultBuffer<T, 2> out, ffi::ResultBuffer<ffi::U8, 1> scratch, int64_t W,
                    double scale_k, double scale_m, double beta, int64_t order, int64_t k0,
                    int64_t window) {
  const int64_t B = grid.dimensions()[0], nk = grid.dimensions()[1], nm = grid.dimensions()[2];
  if (auto e = check(W, nk, nm, coef, edge, dcoef); e.failure()) return e;
  const int64_t npts = x.dimensions()[0];
  if (y.dimensions()[0] != npts || out->dimensions()[0] != B || out->dimensions()[1] != npts)
    return ffi::Error::InvalidArgument("inconsistent point counts");
  Call a{};
  if (auto e = scratch_of(npts, nk, nm, scratch, &a.s); e.failure()) return e;
  if (npts == 0 || B == 0) return ffi::Error::Success();
  a.stream = stream;
  a.data = reinterpret_cast<const double*>(grid.typed_data());
  a.x = x.typed_data();
  a.y = y.typed_data();
  a.out = reinterpret_cast<double*>(out->typed_data());
  a.B = B;
  a.npts = npts;
  a.ak = Axis{nk, scale_k, window ? k0 : 0, window == 0};
  a.am = Axis{nm, scale_m, 0, 1};
  a.k = Kernel{coef.typed_data(), edge.typed_data(), dcoef.typed_data(), beta};
  constexpr int C = T == ffi::C128 ? 2 : 1;
  return read_width<C>(a, W, order);
}

template <ffi::DataType T>
auto read_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::PlatformStream<cudaStream_t>>()
      .template Arg<ffi::Buffer<T, 3>>()           // grids (B, nk, nm)
      .template Arg<ffi::Buffer<ffi::F64, 1>>()    // x
      .template Arg<ffi::Buffer<ffi::F64, 1>>()    // y
      .template Arg<ffi::Buffer<ffi::F64, 2>>()    // interior taps' coefficients
      .template Arg<ffi::Buffer<ffi::F64, 1>>()    // edge taps' coefficients
      .template Arg<ffi::Buffer<ffi::F64, 2>>()    // interior taps' derivative coefficients
      .template Ret<ffi::Buffer<T, 2>>()           // (B, N)
      .template Ret<ffi::Buffer<ffi::U8, 1>>()     // scratch
      .template Attr<int64_t>("W")
      .template Attr<double>("scale_k")
      .template Attr<double>("scale_m")
      .template Attr<double>("beta")
      .template Attr<int64_t>("order")
      .template Attr<int64_t>("k0")
      .template Attr<int64_t>("window");
}

template <ffi::DataType T>
ffi::Error SpreadImpl(cudaStream_t stream, ffi::Buffer<T, 2> vals, ffi::Buffer<ffi::F64, 1> x,
                      ffi::Buffer<ffi::F64, 1> y, ffi::Buffer<ffi::F64, 2> coef,
                      ffi::Buffer<ffi::F64, 1> edge, ffi::Buffer<ffi::F64, 2> dcoef,
                      ffi::ResultBuffer<T, 3> grid, ffi::ResultBuffer<ffi::U8, 1> scratch,
                      int64_t W, double scale_k, double scale_m, double beta, int64_t order,
                      int64_t k0, int64_t window) {
  const int64_t B = grid->dimensions()[0], nk = grid->dimensions()[1],
                nm = grid->dimensions()[2];
  if (auto e = check(W, nk, nm, coef, edge, dcoef); e.failure()) return e;
  const int64_t npts = x.dimensions()[0];
  if (y.dimensions()[0] != npts || vals.dimensions()[0] != B || vals.dimensions()[1] != npts)
    return ffi::Error::InvalidArgument("inconsistent point counts");
  Call a{};
  if (auto e = scratch_of(npts, nk, nm, scratch, &a.s); e.failure()) return e;
  constexpr int C = T == ffi::C128 ? 2 : 1;
  a.stream = stream;
  a.out = reinterpret_cast<double*>(grid->typed_data());
  if (B == 0) return ffi::Error::Success();
  if (npts == 0) {
    const cudaError_t e = cudaMemsetAsync(a.out, 0, B * C * nk * nm * sizeof(double), stream);
    return e == cudaSuccess ? ffi::Error::Success() : cuda_error(e);
  }
  a.data = reinterpret_cast<const double*>(vals.typed_data());
  a.x = x.typed_data();
  a.y = y.typed_data();
  a.B = B;
  a.npts = npts;
  a.ak = Axis{nk, scale_k, window ? k0 : 0, window == 0};
  a.am = Axis{nm, scale_m, 0, 1};
  a.k = Kernel{coef.typed_data(), edge.typed_data(), dcoef.typed_data(), beta};
  return spread_width<C>(a, nk, W, order);
}

template <ffi::DataType T>
auto spread_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::PlatformStream<cudaStream_t>>()
      .template Arg<ffi::Buffer<T, 2>>()           // values (B, N)
      .template Arg<ffi::Buffer<ffi::F64, 1>>()    // x
      .template Arg<ffi::Buffer<ffi::F64, 1>>()    // y
      .template Arg<ffi::Buffer<ffi::F64, 2>>()    // interior taps' coefficients
      .template Arg<ffi::Buffer<ffi::F64, 1>>()    // edge taps' coefficients
      .template Arg<ffi::Buffer<ffi::F64, 2>>()    // interior taps' derivative coefficients
      .template Ret<ffi::Buffer<T, 3>>()           // grids (B, nk, nm)
      .template Ret<ffi::Buffer<ffi::U8, 1>>()     // scratch
      .template Attr<int64_t>("W")
      .template Attr<double>("scale_k")
      .template Attr<double>("scale_m")
      .template Attr<double>("beta")
      .template Attr<int64_t>("order")
      .template Attr<int64_t>("k0")
      .template Attr<int64_t>("window");
}

}  // namespace

// Polynomial degrees of the kernel at stencil width W (interior taps, edge taps; the interior
// derivative's is one more), the same table as the CPU library's jht_kernel_degrees; 0 on
// success, -1 for an unsupported width.
extern "C" int jht_cuda_kernel_degrees(int64_t W, int64_t* D, int64_t* De) {
  if (degree_interior(W) < 0) return -1;
  *D = degree_interior(W);
  *De = degree_edge(W);
  return 0;
}

// Bytes of scratch a read or spread of npts points on an nrows x nm grid needs (the call's
// extra output; the same for both); -1 if the kernels cannot take that many points or tiles.
extern "C" int64_t jht_cuda_stencil_scratch_bytes(int64_t npts, int64_t nrows, int64_t nm) {
  if (npts < 0 || npts > INT32_MAX || nrows < 1 || nm < 1) return -1;
  const int64_t ntiles = tiles_of(nrows) * tiles_of(nm);
  if (ntiles + 1 > INT32_MAX) return -1;
  return static_cast<int64_t>(layout(npts, ntiles).total);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_read_f64, ReadImpl<ffi::F64>, read_binding<ffi::F64>(),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_read_c128, ReadImpl<ffi::C128>, read_binding<ffi::C128>(),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_spread_f64, SpreadImpl<ffi::F64>, spread_binding<ffi::F64>(),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_spread_c128, SpreadImpl<ffi::C128>,
                              spread_binding<ffi::C128>(), {ffi::Traits::kCmdBufferCompatible});
