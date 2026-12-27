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
// memory. Both kernels give each point a group of 8 or 16 lanes of a warp, one lane per stencil
// column, so that a load or add of the group covers a contiguous stretch of a grid row; each
// lane computes its own column's weight on both axes and takes the row weights from the other
// lanes by shuffles. Both give one thread block to each tile, or to each slice of at most kSlice
// of a tile's points. In the read a tile of enough points first copies its patch of the grid
// (the tile and its halo) into shared memory; each lane sums its column over the stencil rows
// and the group adds the lanes' terms in a fixed shuffle tree, so the read is bitwise
// repeatable. In the spread a tile of enough points is added into such a patch in shared memory,
// then the patch onto the grid; a sparser tile's points are added onto the grid directly (the
// patch would cost more than they do). Both paths add with atomics, so the spread's sums are
// repeatable to rounding only. The tile-sorted, shared-memory spread and read follow the
// subproblem method of cuFINUFFT (Shih et al. 2021, arXiv:2102.08463).
// The scratch memory (sort buffers, scan storage, the slice table) is an extra output of the
// call, sized by jht_cuda_stencil_scratch_bytes, so the handlers allocate nothing and can be
// captured in command buffers.
//
// Rounding: the stencil base and the edge taps' distances come from single correctly rounded
// operations (__dmul_rn etc., never contracted into multiply-adds), as in jht, so a point on a
// grid node drops the same edge tap as jht does; polynomial steps are explicit fma.

#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <utility>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kThreads = 256;
constexpr int64_t kTile = 32;  // tile edge (grid cells) of the point order and the spread
constexpr int64_t kSlice = 1024;  // most points of one read or spread block
constexpr int32_t kPatchMinReal = 128, kPatchMinComplex = 8;  // default patch_min(): see there
constexpr int32_t kReadPatchMin = 64;  // default of $JHT_CUDA_READ_PATCH_MIN
// Blocks per SM the read is compiled for: caps its registers at 64 (none spilled), the fastest of
// 1 - 5 on a GH200 (the read is latency-bound; more resident warps hide it).
constexpr int kReadBlocks = 4;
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

// Kernel weight q (0 .. W-1) of one axis (DER: its derivative in the coordinate), from base_of's
// u and edge distances; offgrid.cc's axis_weights, one tap at a time.
template <int W, bool DER>
__device__ __forceinline__ double tap_weight(int q, double u, double delta0, double delta1,
                                             double scale, const Kernel& k) {
  constexpr int I = W - 2;
  if (q == 0 || q == W - 1) {
    const double d = q == 0 ? delta0 : delta1;
    if constexpr (DER) {
      return scale * edge_derivative<W>(d, q == 0 ? 1.0 : -1.0, k.beta);
    } else {
      constexpr int De = Degrees<W>::De;
      const double s = __dsub_rn(__dmul_rn(2.0, sqrt(d)), 1.0);
      double e = __ldg(k.e + De);
#pragma unroll
      for (int j = De - 1; j >= 0; --j) e = fma(e, s, __ldg(k.e + j));
      return d > 0.0 ? e : 0.0;
    }
  }
  constexpr int D = DER ? Degrees<W>::Dd : Degrees<W>::D;
  const double* __restrict__ pc = (DER ? k.cd : k.c) + (q - 1);
  double acc = __ldg(pc + D * I);
#pragma unroll
  for (int d = D - 1; d >= 0; --d) acc = fma(acc, u, __ldg(pc + d * I));
  if constexpr (DER) return scale * acc;
  return acc;
}

// Lanes per point in the read and the spread: one per stencil column.
template <int W>
__host__ __device__ constexpr int group_of() {
  return W <= 8 ? 8 : 16;
}

// The lanes of the calling thread's group: G consecutive lanes of its warp (G divides 32).
template <int G>
__device__ __forceinline__ unsigned group_mask() {
  return ((1u << G) - 1u) << (threadIdx.x % 32 / G * G);
}

// --------------------------------------------------------------------------- //
// point order: counting sort by grid tile
// --------------------------------------------------------------------------- //
struct Scratch {
  int32_t* key;    // (N,) tile of each point
  int32_t* rank;   // (N,) its place among its tile's points
  int32_t* perm;   // (N,) original index of the k-th point in tile order
  int32_t* count;  // (ntiles + 1,) points per tile (last: 0)
  int32_t* start;  // (ntiles + 1,) first point of each tile in tile order (last: N)
  int32_t* nsub;       // (ntiles + 1,) spread slices per tile (last: 0)
  int32_t* sub_start;  // (ntiles + 1,) first slice of each tile (last: the slice count)
  int32_t* sub_tile;   // (max_slices,) tile of each slice
  void* temp;      // CUB scan storage
  size_t temp_bytes;
};

struct Layout {
  size_t key, rank, perm, count, start, nsub, sub_start, sub_tile, temp, temp_bytes, total;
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

__global__ void place_kernel(int64_t npts, const int32_t* __restrict__ key,
                             const int32_t* __restrict__ rank, const int32_t* __restrict__ start,
                             int32_t* perm) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= npts) return;
  perm[start[key[i]] + rank[i]] = static_cast<int32_t>(i);
}

// A caller's tile order (prepared points): the tiles' first points, clamped into [0, npts] and
// made non-decreasing, and their counts. Any permutation is then safe to use: a point outside
// the tile it is listed under is read or spread directly (see the kernels).
__global__ void given_order_kernel(const int32_t* __restrict__ given, int64_t ntiles,
                                   int64_t npts, int32_t* start, int32_t* count) {
  const int64_t t = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t > ntiles) return;
  auto clamp = [npts](int64_t v) { return v < 0 ? int64_t{0} : (v > npts ? npts : v); };
  const int64_t s0 = clamp(given[t]);
  const int64_t s1 = t < ntiles ? clamp(given[t + 1]) : s0;
  start[t] = static_cast<int32_t>(s0);
  count[t] = static_cast<int32_t>(s1 > s0 ? s1 - s0 : 0);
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
  place_kernel<<<blocks(npts), kThreads, 0, stream>>>(npts, s.key, s.rank, s.start, s.perm);
  return launch_status();
}

// --------------------------------------------------------------------------- //
// read: out[b, i] = sum_ab wk_a(x_i) wm_b(y_i) grid[b, ...], one block per tile slice, a group
// of G lanes per point (points by perm): lane q sums column q over the rows, taking each row
// weight from lane a by a shuffle, and the group sums wm_q times those in a shuffle tree. A tile
// of at least patch_min points first copies its patch of the grid (stored rows r0 .. r0 + S - 1,
// columns c0 .. c0 + S - 1, wrapped as the stencils wrap) into shared memory, and its points
// read from there; a sparser tile's points, and any point not in the tile it is listed under (a
// caller's order), read the grid directly. Both read the same values in the same order, so the
// read is bitwise repeatable.
// --------------------------------------------------------------------------- //
template <int C, int W, bool DX, bool DY>
__global__ void __launch_bounds__(kThreads, kReadBlocks)
    read_kernel(const double* __restrict__ grid, const double* __restrict__ px,
                const double* __restrict__ py, const int32_t* __restrict__ perm,
                const int32_t* __restrict__ start, const int32_t* __restrict__ count,
                const int32_t* __restrict__ sub_start, const int32_t* __restrict__ sub_tile,
                int64_t ntiles, int64_t ntm, int64_t npts, int64_t B, Axis ak, Axis am, Kernel k,
                int32_t patch_min, double* __restrict__ out) {
  constexpr int S = static_cast<int>(kTile) + W - 1;
  constexpr int G = group_of<W>();
  extern __shared__ double patch[];  // (S, S) x C
  const int64_t s = blockIdx.x;
  if (s >= sub_start[ntiles]) return;
  const int64_t t = sub_tile[s];
  const int64_t lo = start[t] + (s - sub_start[t]) * kSlice;
  const int64_t end = static_cast<int64_t>(start[t]) + count[t];
  const int64_t hi = lo + kSlice < end ? lo + kSlice : end;
  const int64_t r0 = (t / ntm) * kTile, c0 = (t % ntm) * kTile;
  const int64_t nk = ak.n, nm = am.n, plane = C * nk * nm;
  const bool shared = count[t] >= patch_min;  // the same for the whole block
  const int q = static_cast<int>(threadIdx.x % G);
  const bool tap = q < W;
  const unsigned mask = group_mask<G>();
  for (int64_t b = 0; b < B; ++b) {
    const double* g0 = grid + b * plane;
    if (shared) {
      for (int e = threadIdx.x; e < S * S; e += blockDim.x) {
        int64_t gr = r0 + e / S;
        const bool row = ak.periodic || gr < nk;  // rows beyond a window: never read
        if (ak.periodic) gr %= nk;
        const int64_t gc = (c0 + e % S) % nm;
#pragma unroll
        for (int c = 0; c < C; ++c)
          patch[C * e + c] = row ? __ldg(g0 + C * (gr * nm + gc) + c) : 0.0;
      }
      __syncthreads();
    }
    for (int64_t i = lo + threadIdx.x / G; i < hi; i += blockDim.x / G) {
      const int64_t dst = perm[i];
      if (dst < 0 || dst >= npts) continue;  // the whole group (a caller's order)
      const double x = px[dst], y = py[dst];
      double uk, dk0, dk1, um, dm0, dm1;
      const int64_t ks = row_start(ak, base_of<W>(x, ak.scale, &uk, &dk0, &dk1));
      const int64_t bm = base_of<W>(y, am.scale, &um, &dm0, &dm1);
      if (!in_grid(ak, ks, W) || !valid_coord(x, ak.scale) || !valid_coord(y, am.scale)) {
        if (q == 0)
#pragma unroll
          for (int c = 0; c < C; ++c) out[b * C * npts + C * dst + c] = quiet_nan();
        continue;  // the whole group
      }
      const double wkq = tap ? tap_weight<W, DX>(q, uk, dk0, dk1, ak.scale, k) : 0.0;
      const double wmq = tap ? tap_weight<W, DY>(q, um, dm0, dm1, am.scale, k) : 0.0;
      const int64_t m0 = wrap(bm, nm);
      double acc[C];
#pragma unroll
      for (int c = 0; c < C; ++c) acc[c] = 0.0;
      const int64_t lk = ks - r0, lm = m0 - c0;  // in [0, kTile): the point is in this tile
      if (shared && lk >= 0 && lk < kTile && lm >= 0 && lm < kTile) {
        const double* p = patch + C * (lk * S + lm + q);
#pragma unroll
        for (int a = 0; a < W; ++a) {
          const double wa = __shfl_sync(mask, wkq, a, G);
          if (tap)
#pragma unroll
            for (int c = 0; c < C; ++c) acc[c] = fma(wa, p[C * a * S + c], acc[c]);
        }
      } else {
        int64_t col = m0 + q;
        if (col >= nm) col -= nm;
        const int aw = ak.periodic && nk - ks < W ? static_cast<int>(nk - ks) : W;
        const double* p = g0 + C * (ks * nm + col);
#pragma unroll
        for (int a = 0; a < W; ++a) {
          const double wa = __shfl_sync(mask, wkq, a, G);
          if (tap)
#pragma unroll
            for (int c = 0; c < C; ++c)
              acc[c] = fma(wa, __ldg(p + C * a * nm - (a >= aw ? plane : 0) + c), acc[c]);
        }
      }
#pragma unroll
      for (int c = 0; c < C; ++c) {
        double v = wmq * acc[c];
#pragma unroll
        for (int o = G / 2; o > 0; o /= 2) v += __shfl_down_sync(mask, v, o, G);
        if (q == 0) out[b * C * npts + C * dst + c] = v;
      }
    }
    if (shared) __syncthreads();  // before the next batch's patch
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

// Block s: slice j of tile t = sub_tile[s], its points [lo, hi) in tile order, a group of G lanes
// per point, lane q adding the point's column q. A tile of at least patch_min points goes through
// the patch in shared memory: it holds stored rows r0 .. r0 + S - 1 and columns c0 .. c0 + S - 1
// (S = kTile + W - 1: every stencil starting in the tile), un-wrapped, and is added onto the grid
// wrapping the columns (and the rows on a periodic axis) and dropping rows beyond a window. A
// sparser tile's points add onto the grid directly. Blocks past the slice count (the launch
// takes an upper bound) return at once.
template <int C, int W, bool DX, bool DY>
__global__ void spread_kernel(const double* __restrict__ vals, const double* __restrict__ px,
                              const double* __restrict__ py, const int32_t* __restrict__ perm,
                              const int32_t* __restrict__ start, const int32_t* __restrict__ count,
                              const int32_t* __restrict__ sub_start,
                              const int32_t* __restrict__ sub_tile, int64_t ntiles, int64_t ntm,
                              int64_t npts, int64_t B, Axis ak, Axis am, Kernel k,
                              int32_t patch_min, double* __restrict__ grid) {
  constexpr int S = static_cast<int>(kTile) + W - 1;
  constexpr int G = group_of<W>();
  extern __shared__ double patch[];  // (S, S) x C
  const int64_t s = blockIdx.x;
  if (s >= sub_start[ntiles]) return;
  const int64_t t = sub_tile[s];
  const int64_t lo = start[t] + (s - sub_start[t]) * kSlice;
  const int64_t end = static_cast<int64_t>(start[t]) + count[t];
  const int64_t hi = lo + kSlice < end ? lo + kSlice : end;
  const int64_t r0 = (t / ntm) * kTile, c0 = (t % ntm) * kTile;
  const int64_t nk = ak.n, nm = am.n, plane = C * nk * nm;
  const bool shared = count[t] >= patch_min;  // the same for the whole block
  const int q = static_cast<int>(threadIdx.x % G);
  const bool tap = q < W;
  const unsigned mask = group_mask<G>();
  for (int64_t b = 0; b < B; ++b) {
    if (shared) {
      for (int e = threadIdx.x; e < C * S * S; e += blockDim.x) patch[e] = 0.0;
      __syncthreads();
    }
    for (int64_t i = lo + threadIdx.x / G; i < hi; i += blockDim.x / G) {
      const int64_t src = perm[i];
      if (src < 0 || src >= npts) continue;  // the whole group (a caller's order)
      const double x = px[src], y = py[src];
      double uk, dk0, dk1, um, dm0, dm1;
      const int64_t ks = row_start(ak, base_of<W>(x, ak.scale, &uk, &dk0, &dk1));
      const int64_t bm = base_of<W>(y, am.scale, &um, &dm0, &dm1);
      if (!in_grid(ak, ks, W) || !valid_coord(x, ak.scale) || !valid_coord(y, am.scale)) continue;
      const double wkq = tap ? tap_weight<W, DX>(q, uk, dk0, dk1, ak.scale, k) : 0.0;
      const double wmq = tap ? tap_weight<W, DY>(q, um, dm0, dm1, am.scale, k) : 0.0;
      double wk[W];
#pragma unroll
      for (int a = 0; a < W; ++a) wk[a] = __shfl_sync(mask, wkq, a, G);
      if (!tap) continue;
      const int64_t m0 = wrap(bm, nm);
      const double* v = vals + b * C * npts + C * src;
      double vv[C];
#pragma unroll
      for (int c = 0; c < C; ++c) vv[c] = v[c];
      const int64_t lk = ks - r0, lm = m0 - c0;  // in [0, kTile): the point is in this tile
      if (shared && lk >= 0 && lk < kTile && lm >= 0 && lm < kTile) {
        double* p = patch + C * (lk * S + lm + q);
#pragma unroll
        for (int a = 0; a < W; ++a)
#pragma unroll
          for (int c = 0; c < C; ++c) atomicAdd(p + C * a * S + c, wmq * (wk[a] * vv[c]));
      } else {
        int64_t col = m0 + q;
        if (col >= nm) col -= nm;
        double* g0 = grid + b * plane + C * col;
#pragma unroll
        for (int a = 0; a < W; ++a) {
          int64_t r = ks + a;
          if (ak.periodic && r >= nk) r -= nk;
#pragma unroll
          for (int c = 0; c < C; ++c) atomicAdd(g0 + C * r * nm + c, wmq * (wk[a] * vv[c]));
        }
      }
    }
    if (!shared) continue;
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
  const int32_t* given_perm;   // a caller's tile order (prepared points), or null: sort
  const int32_t* given_start;
  const double* data;  // grids (read) or values (spread), batch-major, re/im interleaved
  const double* x;
  const double* y;
  double* out;
  int64_t B, npts;
  Axis ak, am;
  Kernel k;
  Scratch s;
};

// The points in tile order: sorted here, or the caller's order (perm and tiles' first points).
template <int W>
ffi::Error order_points(Call& a, int64_t ntiles) {
  if (a.given_perm == nullptr) return sort_points<W>(a.stream, a.x, a.y, a.npts, a.ak, a.am, a.s);
  a.s.perm = const_cast<int32_t*>(a.given_perm);  // read only
  given_order_kernel<<<blocks(ntiles + 1), kThreads, 0, a.stream>>>(a.given_start, ntiles, a.npts,
                                                                   a.s.start, a.s.count);
  return launch_status();
}

// The slice table of the read and the spread: tiles cut into slices of at most kSlice points
// (after sort_points).
ffi::Error slice_points(const Call& a, int64_t ntiles) {
  slice_count_kernel<<<blocks(ntiles + 1), kThreads, 0, a.stream>>>(a.s.count, ntiles, a.s.nsub);
  size_t temp_bytes = a.s.temp_bytes;
  if (const cudaError_t e = cub::DeviceScan::ExclusiveSum(a.s.temp, temp_bytes, a.s.nsub,
                                                          a.s.sub_start,
                                                          static_cast<int>(ntiles + 1), a.stream);
      e != cudaSuccess)
    return cuda_error(e);
  slice_fill_kernel<<<blocks(ntiles), kThreads, 0, a.stream>>>(a.s.nsub, a.s.sub_start, ntiles,
                                                               a.s.sub_tile);
  return launch_status();
}

// A non-negative integer from the environment variable name, else fallback.
int32_t env_count(const char* name, int32_t fallback) {
  if (const char* e = std::getenv(name)) {
    char* end = nullptr;
    const long long v = std::strtoll(e, &end, 10);
    if (end != e && *end == '\0' && v >= 0)
      return v > INT32_MAX ? INT32_MAX : static_cast<int32_t>(v);
  }
  return fallback;
}

// The fewest points of a tile read through shared memory: $JHT_CUDA_READ_PATCH_MIN if set
// (tuning, tests; 0: every tile), else kReadPatchMin, the fastest of 0, 4, 16, 64 and never on
// a GH200. Read when the handler runs; a compiled program keeps the value it first ran with
// (command buffers), as JHT_CUDA_ADJOINT.
template <int C, int W, bool DX, bool DY>
ffi::Error run_read(Call a) {
  const int64_t ntm = tiles_of(a.am.n), ntiles = tiles_of(a.ak.n) * ntm;
  if (auto e = order_points<W>(a, ntiles); e.failure()) return e;
  if (auto e = slice_points(a, ntiles); e.failure()) return e;
  constexpr int S = static_cast<int>(kTile) + W - 1;
  const size_t shared = static_cast<size_t>(C) * S * S * sizeof(double);
  read_kernel<C, W, DX, DY>
      <<<static_cast<unsigned>(max_slices(a.npts, ntiles)), kThreads, shared, a.stream>>>(
          a.data, a.x, a.y, a.s.perm, a.s.start, a.s.count, a.s.sub_start, a.s.sub_tile,
          ntiles, ntm, a.npts, a.B, a.ak, a.am, a.k,
          env_count("JHT_CUDA_READ_PATCH_MIN", kReadPatchMin), a.out);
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

// Fewest points of a tile that the spread adds through the shared-memory patch (sparser tiles
// add onto the grid directly): $JHT_CUDA_SPREAD_PATCH_MIN if set (tuning, tests; 0: every tile),
// else 128 for real data and 8 for complex (C = 2: twice the direct atomics per point), the
// fastest of 0 .. 512 on a GH200 at lmax 1000 - 4000 and 1e6 - 1e7 points. Read when the handler
// runs, as the read's threshold.
int32_t patch_min(int C) {
  return env_count("JHT_CUDA_SPREAD_PATCH_MIN", C == 2 ? kPatchMinComplex : kPatchMinReal);
}

template <int C, int W, bool DX, bool DY>
ffi::Error run_spread(Call a, int64_t nk) {
  const int64_t ntm = tiles_of(a.am.n), ntiles = tiles_of(nk) * ntm;
  if (const cudaError_t e = cudaMemsetAsync(a.out, 0, a.B * C * nk * a.am.n * sizeof(double),
                                            a.stream);
      e != cudaSuccess)
    return cuda_error(e);
  if (auto e = order_points<W>(a, ntiles); e.failure()) return e;
  if (auto e = slice_points(a, ntiles); e.failure()) return e;
  constexpr int S = static_cast<int>(kTile) + W - 1;
  const size_t shared = static_cast<size_t>(C) * S * S * sizeof(double);
  spread_kernel<C, W, DX, DY>
      <<<static_cast<unsigned>(max_slices(a.npts, ntiles)), kThreads, shared, a.stream>>>(
          a.data, a.x, a.y, a.s.perm, a.s.start, a.s.count, a.s.sub_start, a.s.sub_tile,
          ntiles, ntm, a.npts, a.B, a.ak, a.am, a.k, patch_min(C), a.out);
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

// A caller's tile order (the *_sorted handlers): perm (N,) and the tiles' first points
// (ntiles + 1,); null pointers: sort in the call.
struct GivenOrder {
  const int32_t* perm = nullptr;
  const int32_t* start = nullptr;
  int64_t nperm = 0, nstart = 0;
};

ffi::Error take_order(const GivenOrder& o, int64_t npts, int64_t nk, int64_t nm, Call* a) {
  if (o.perm == nullptr) return ffi::Error::Success();
  if (o.nperm != npts || o.nstart != tiles_of(nk) * tiles_of(nm) + 1)
    return ffi::Error::InvalidArgument("tile order does not match the points and the grid");
  a->given_perm = o.perm;
  a->given_start = o.start;
  return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error read_call(cudaStream_t stream, ffi::Buffer<T, 3>& grid, ffi::Buffer<ffi::F64, 1>& x,
                     ffi::Buffer<ffi::F64, 1>& y, ffi::Buffer<ffi::F64, 2>& coef,
                     ffi::Buffer<ffi::F64, 1>& edge, ffi::Buffer<ffi::F64, 2>& dcoef,
                     const GivenOrder& given, ffi::ResultBuffer<T, 2>& out,
                     ffi::ResultBuffer<ffi::U8, 1>& scratch, int64_t W, double scale_k,
                     double scale_m, double beta, int64_t order, int64_t k0, int64_t window) {
  const int64_t B = grid.dimensions()[0], nk = grid.dimensions()[1], nm = grid.dimensions()[2];
  if (auto e = check(W, nk, nm, coef, edge, dcoef); e.failure()) return e;
  const int64_t npts = x.dimensions()[0];
  if (y.dimensions()[0] != npts || out->dimensions()[0] != B || out->dimensions()[1] != npts)
    return ffi::Error::InvalidArgument("inconsistent point counts");
  Call a{};
  if (auto e = scratch_of(npts, nk, nm, scratch, &a.s); e.failure()) return e;
  if (auto e = take_order(given, npts, nk, nm, &a); e.failure()) return e;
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
ffi::Error ReadImpl(cudaStream_t stream, ffi::Buffer<T, 3> grid, ffi::Buffer<ffi::F64, 1> x,
                    ffi::Buffer<ffi::F64, 1> y, ffi::Buffer<ffi::F64, 2> coef,
                    ffi::Buffer<ffi::F64, 1> edge, ffi::Buffer<ffi::F64, 2> dcoef,
                    ffi::ResultBuffer<T, 2> out, ffi::ResultBuffer<ffi::U8, 1> scratch, int64_t W,
                    double scale_k, double scale_m, double beta, int64_t order, int64_t k0,
                    int64_t window) {
  return read_call<T>(stream, grid, x, y, coef, edge, dcoef, GivenOrder{}, out, scratch, W,
                      scale_k, scale_m, beta, order, k0, window);
}

template <ffi::DataType T>
ffi::Error ReadSortedImpl(cudaStream_t stream, ffi::Buffer<T, 3> grid,
                          ffi::Buffer<ffi::F64, 1> x, ffi::Buffer<ffi::F64, 1> y,
                          ffi::Buffer<ffi::F64, 2> coef, ffi::Buffer<ffi::F64, 1> edge,
                          ffi::Buffer<ffi::F64, 2> dcoef, ffi::Buffer<ffi::S32, 1> perm,
                          ffi::Buffer<ffi::S32, 1> start, ffi::ResultBuffer<T, 2> out,
                          ffi::ResultBuffer<ffi::U8, 1> scratch, int64_t W, double scale_k,
                          double scale_m, double beta, int64_t order, int64_t k0,
                          int64_t window) {
  const GivenOrder given{perm.typed_data(), start.typed_data(), perm.dimensions()[0],
                         start.dimensions()[0]};
  return read_call<T>(stream, grid, x, y, coef, edge, dcoef, given, out, scratch, W, scale_k,
                      scale_m, beta, order, k0, window);
}

// The attributes of every stencil handler.
template <typename Binding>
auto stencil_attrs(Binding b) {
  return std::move(b)
      .template Attr<int64_t>("W")
      .template Attr<double>("scale_k")
      .template Attr<double>("scale_m")
      .template Attr<double>("beta")
      .template Attr<int64_t>("order")
      .template Attr<int64_t>("k0")
      .template Attr<int64_t>("window");
}

template <ffi::DataType T, bool SORTED>
auto read_binding() {
  auto b = ffi::Ffi::Bind()
               .Ctx<ffi::PlatformStream<cudaStream_t>>()
               .template Arg<ffi::Buffer<T, 3>>()         // grids (B, nk, nm)
               .template Arg<ffi::Buffer<ffi::F64, 1>>()  // x
               .template Arg<ffi::Buffer<ffi::F64, 1>>()  // y
               .template Arg<ffi::Buffer<ffi::F64, 2>>()  // interior taps' coefficients
               .template Arg<ffi::Buffer<ffi::F64, 1>>()  // edge taps' coefficients
               .template Arg<ffi::Buffer<ffi::F64, 2>>();  // interior taps' derivative coefficients
  if constexpr (SORTED)
    return stencil_attrs(std::move(b)
                             .template Arg<ffi::Buffer<ffi::S32, 1>>()  // perm (N,)
                             .template Arg<ffi::Buffer<ffi::S32, 1>>()  // tiles' first points
                             .template Ret<ffi::Buffer<T, 2>>()  // (B, N)
                             .template Ret<ffi::Buffer<ffi::U8, 1>>());  // scratch
  else
    return stencil_attrs(std::move(b)
                             .template Ret<ffi::Buffer<T, 2>>()  // (B, N)
                             .template Ret<ffi::Buffer<ffi::U8, 1>>());  // scratch
}

template <ffi::DataType T>
ffi::Error spread_call(cudaStream_t stream, ffi::Buffer<T, 2>& vals, ffi::Buffer<ffi::F64, 1>& x,
                       ffi::Buffer<ffi::F64, 1>& y, ffi::Buffer<ffi::F64, 2>& coef,
                       ffi::Buffer<ffi::F64, 1>& edge, ffi::Buffer<ffi::F64, 2>& dcoef,
                       const GivenOrder& given, ffi::ResultBuffer<T, 3>& grid,
                       ffi::ResultBuffer<ffi::U8, 1>& scratch, int64_t W, double scale_k,
                       double scale_m, double beta, int64_t order, int64_t k0, int64_t window) {
  const int64_t B = grid->dimensions()[0], nk = grid->dimensions()[1],
                nm = grid->dimensions()[2];
  if (auto e = check(W, nk, nm, coef, edge, dcoef); e.failure()) return e;
  const int64_t npts = x.dimensions()[0];
  if (y.dimensions()[0] != npts || vals.dimensions()[0] != B || vals.dimensions()[1] != npts)
    return ffi::Error::InvalidArgument("inconsistent point counts");
  Call a{};
  if (auto e = scratch_of(npts, nk, nm, scratch, &a.s); e.failure()) return e;
  if (auto e = take_order(given, npts, nk, nm, &a); e.failure()) return e;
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
ffi::Error SpreadImpl(cudaStream_t stream, ffi::Buffer<T, 2> vals, ffi::Buffer<ffi::F64, 1> x,
                      ffi::Buffer<ffi::F64, 1> y, ffi::Buffer<ffi::F64, 2> coef,
                      ffi::Buffer<ffi::F64, 1> edge, ffi::Buffer<ffi::F64, 2> dcoef,
                      ffi::ResultBuffer<T, 3> grid, ffi::ResultBuffer<ffi::U8, 1> scratch,
                      int64_t W, double scale_k, double scale_m, double beta, int64_t order,
                      int64_t k0, int64_t window) {
  return spread_call<T>(stream, vals, x, y, coef, edge, dcoef, GivenOrder{}, grid, scratch, W,
                        scale_k, scale_m, beta, order, k0, window);
}

template <ffi::DataType T>
ffi::Error SpreadSortedImpl(cudaStream_t stream, ffi::Buffer<T, 2> vals,
                            ffi::Buffer<ffi::F64, 1> x, ffi::Buffer<ffi::F64, 1> y,
                            ffi::Buffer<ffi::F64, 2> coef, ffi::Buffer<ffi::F64, 1> edge,
                            ffi::Buffer<ffi::F64, 2> dcoef, ffi::Buffer<ffi::S32, 1> perm,
                            ffi::Buffer<ffi::S32, 1> start, ffi::ResultBuffer<T, 3> grid,
                            ffi::ResultBuffer<ffi::U8, 1> scratch, int64_t W, double scale_k,
                            double scale_m, double beta, int64_t order, int64_t k0,
                            int64_t window) {
  const GivenOrder given{perm.typed_data(), start.typed_data(), perm.dimensions()[0],
                         start.dimensions()[0]};
  return spread_call<T>(stream, vals, x, y, coef, edge, dcoef, given, grid, scratch, W, scale_k,
                        scale_m, beta, order, k0, window);
}

template <ffi::DataType T, bool SORTED>
auto spread_binding() {
  auto b = ffi::Ffi::Bind()
               .Ctx<ffi::PlatformStream<cudaStream_t>>()
               .template Arg<ffi::Buffer<T, 2>>()         // values (B, N)
               .template Arg<ffi::Buffer<ffi::F64, 1>>()  // x
               .template Arg<ffi::Buffer<ffi::F64, 1>>()  // y
               .template Arg<ffi::Buffer<ffi::F64, 2>>()  // interior taps' coefficients
               .template Arg<ffi::Buffer<ffi::F64, 1>>()  // edge taps' coefficients
               .template Arg<ffi::Buffer<ffi::F64, 2>>();  // interior taps' derivative coefficients
  if constexpr (SORTED)
    return stencil_attrs(std::move(b)
                             .template Arg<ffi::Buffer<ffi::S32, 1>>()  // perm (N,)
                             .template Arg<ffi::Buffer<ffi::S32, 1>>()  // tiles' first points
                             .template Ret<ffi::Buffer<T, 3>>()  // grids (B, nk, nm)
                             .template Ret<ffi::Buffer<ffi::U8, 1>>());  // scratch
  else
    return stencil_attrs(std::move(b)
                             .template Ret<ffi::Buffer<T, 3>>()  // grids (B, nk, nm)
                             .template Ret<ffi::Buffer<ffi::U8, 1>>());  // scratch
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

#define JHT_STENCIL_HANDLER(name, impl, binding)                                  \
  XLA_FFI_DEFINE_HANDLER_SYMBOL(name, impl, binding, {ffi::Traits::kCmdBufferCompatible});
JHT_STENCIL_HANDLER(jht_cuda_read_f64, ReadImpl<ffi::F64>, (read_binding<ffi::F64, false>()))
JHT_STENCIL_HANDLER(jht_cuda_read_c128, ReadImpl<ffi::C128>, (read_binding<ffi::C128, false>()))
JHT_STENCIL_HANDLER(jht_cuda_spread_f64, SpreadImpl<ffi::F64>, (spread_binding<ffi::F64, false>()))
JHT_STENCIL_HANDLER(jht_cuda_spread_c128, SpreadImpl<ffi::C128>,
                    (spread_binding<ffi::C128, false>()))
JHT_STENCIL_HANDLER(jht_cuda_read_sorted_f64, ReadSortedImpl<ffi::F64>,
                    (read_binding<ffi::F64, true>()))
JHT_STENCIL_HANDLER(jht_cuda_read_sorted_c128, ReadSortedImpl<ffi::C128>,
                    (read_binding<ffi::C128, true>()))
JHT_STENCIL_HANDLER(jht_cuda_spread_sorted_f64, SpreadSortedImpl<ffi::F64>,
                    (spread_binding<ffi::F64, true>()))
JHT_STENCIL_HANDLER(jht_cuda_spread_sorted_c128, SpreadSortedImpl<ffi::C128>,
                    (spread_binding<ffi::C128, true>()))
#undef JHT_STENCIL_HANDLER
