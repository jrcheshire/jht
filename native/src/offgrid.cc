// Native CPU kernels for jht's off-grid stencil: the read (interpolation of the
// oversampled grid at points) and its exact transpose (the spread), registered with
// XLA through the FFI. They compute what jht._nufft._interp_points / _spread_points
// compute: the same stencil base, ceil(x * n / 2pi) - W/2, and the ES kernel
// psi(t) = exp(beta (sqrt(1 - (2t/W)^2) - 1)) as polynomials that jht fits to it
// (jht._native._kernel_poly, _edge_poly), summed in a different order; results agree
// with the JAX path to rounding. Each kernel also comes with the derivative weights of
// one axis (order 1: d/dx, order 2: d/dy), for derivatives with respect to the points.
// Grids and point values carry a leading batch axis; the weights are computed once per
// point for the whole batch.
//
// Work runs on XLA's intra-op thread pool. Points are first put in grid-tile order
// (tile_order), for memory locality. The spread is deterministic and independent of the
// thread count: the ordered points are cut into contiguous chunks (their number set by the
// point count), each chunk writes the grid rows it owns directly and the few rows beyond them
// into a private buffer, and the buffers are added onto the grid in chunk order.
//
// Build with -ffp-contract=off: the stencil base must come from one correctly rounded
// product, as in jht. Multiply-adds that may fuse are written as std::fma.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <type_traits>
#include <vector>

#include "pool.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int64_t kReadChunk = 4096;   // points per read task

using jht_native::parallel_for;

inline int64_t wrap(int64_t i, int64_t n) {
  int64_t r = i % n;
  return r < 0 ? r + n : r;
}

struct Axis {
  int64_t n;              // stored grid size on this axis
  double scale;           // period / 2pi, as jht computes it
  int64_t origin = 0;     // unwrapped index of stored row 0 (a windowed axis)
  bool periodic = true;   // stored rows are the period (wrap modulo n); else a window
};

// The stored row of a stencil base: modulo n on a periodic axis, base - origin in a window.
inline int64_t row_start(const Axis& a, int64_t base) {
  return a.periodic ? wrap(base, a.n) : base - a.origin;
}

// Whether a stencil starting at stored row s lies in the grid (always, on a periodic axis).
inline bool in_grid(const Axis& a, int64_t s, int64_t W) {
  return a.periodic || (s >= 0 && s + W <= a.n);
}

// d psi / dt of the exact ES kernel at an edge tap, at distance d from the support end
// (t = sign (W/2 - d)), with 1 - z^2 = a (2 - a), a = 2 d / W, free of the cancellation
// in 1 - z^2 near the edge, where the derivative is singular. 0 at d = 0 (excluded).
template <int W>
inline double edge_derivative(double d, double sign, double beta) {
  if (!(d > 0.0)) return 0.0;
  const double a = 2.0 * d / W;
  const double r = std::sqrt(a * (2.0 - a));
  return -sign * std::exp(beta * (r - 1.0)) * beta * (1.0 - a) / r * (2.0 / W);
}

// Polynomial degrees of the kernel per stencil width: interior taps, edge taps, and the
// interior taps' derivative (one more than the value's: a fitted derivative is accurate
// at the interval ends, the derivative of the value fit is not). Fixed, so evaluation
// unrolls; jht fits at these degrees (jht_kernel_degrees).
constexpr bool kernel_degrees(int64_t W, int64_t* D, int64_t* De) {
  switch (W) {
    case 6: *D = 15, *De = 23; return true;
    case 8: *D = 14, *De = 22; return true;
    case 10: *D = 13, *De = 20; return true;
    case 12: *D = 13, *De = 19; return true;
    case 14: *D = 13, *De = 18; return true;
    case 16: *D = 13, *De = 17; return true;
    default: return false;
  }
}

template <int W>
struct Degrees {
  static constexpr int64_t D = [] { int64_t d = 0, e = 0; kernel_degrees(W, &d, &e); return d; }();
  static constexpr int64_t De = [] { int64_t d = 0, e = 0; kernel_degrees(W, &d, &e); return e; }();
  static constexpr int64_t Dd = D + 1;
};

// The fitted ES kernel. Interior tap j = 1 .. W-2 at fractional offset u in (-1, 1] is
// sum_d c[d * (W - 2) + j - 1] u^d, its derivative d psi/dt sum_d cd[...] u^d. The two
// edge taps, at distance delta in [0, 1] from the support end, are sum_d e[d] s^d in
// s = 2 sqrt(delta) - 1 (a square-root singularity at the edge, smooth in sqrt(delta));
// their derivative is evaluated exactly (edge_derivative), with beta.
struct Kernel {
  const double* c;
  const double* e;
  const double* cd;
  double beta;
};

// Stencil base (un-wrapped) at coordinate c: ceil(c * n / 2pi) - W/2, from the one
// correctly rounded product jht uses; u = 2 (xi - ceil(xi)) + 1 (exact). delta0, delta1:
// the edge taps' distances from the support ends, W/2 - t for t = xi - base and
// t = xi - (base + W - 1) rounded as jht rounds them, so that a tap jht finds on the
// support edge (and excludes) has distance 0 here too.
// A coordinate is usable when its grid position c * scale is finite and below 2^52 in
// magnitude (jht refuses more than 2^30 cells from 0, and NaN / inf, before calling). For
// any other, base_of takes position 0, so that every conversion and index stays defined;
// the read then writes NaN for the point and the spread skips it (valid_coord).
constexpr double kMaxCoord = 4503599627370496.0;  // 2^52

inline bool valid_coord(double c, double scale) { return std::fabs(c * scale) < kMaxCoord; }

template <int W>
inline int64_t base_of(double c, double scale, double* u, double* delta0, double* delta1) {
  const double xi = valid_coord(c, scale) ? c * scale : 0.0;
  const double up = std::ceil(xi);
  const int64_t base = static_cast<int64_t>(up) - W / 2;
  *u = 2.0 * (xi - up) + 1.0;
  *delta0 = 0.5 * W - (xi - static_cast<double>(base));            // exact given t
  *delta1 = (xi - static_cast<double>(base + W - 1)) + 0.5 * W;    // exact given t
  return base;
}

// The W kernel weights of one axis at coordinate c (DER: their derivatives in c);
// returns the stencil base. Interior taps by Horner in u, edge taps by Horner in
// 2 sqrt(delta) - 1. An edge tap at distance 0 (tap 0 of a point on a grid node) sits on
// the support edge, which the kernel excludes: weight and derivative 0, as in jht.
template <int W, bool DER>
inline int64_t axis_weights(double c, double scale, const Kernel& k, double* __restrict w) {
  // DER: interior taps from the fitted derivative, edge taps from the exact one
  // (edge_derivative): a fit's derivative there would be divided by sqrt(delta).
  constexpr int I = W - 2;
  constexpr int64_t D = DER ? Degrees<W>::Dd : Degrees<W>::D, De = Degrees<W>::De;
  double u, delta, delta1;
  const int64_t base = base_of<W>(c, scale, &u, &delta, &delta1);
  const double s0 = 2.0 * std::sqrt(delta) - 1.0, s1 = 2.0 * std::sqrt(delta1) - 1.0;
  // Local accumulators: writes through w could alias the coefficients, which would keep
  // the compiler from holding the lanes in registers and vectorizing.
  const double* __restrict pc = DER ? k.cd : k.c;
  alignas(64) double acc[I];
  for (int j = 0; j < I; ++j) acc[j] = pc[D * I + j];
  for (int64_t d = D - 1; d >= 0; --d)
    for (int j = 0; j < I; ++j) acc[j] = std::fma(acc[j], u, pc[d * I + j]);
  if constexpr (DER) {  // dt/dc = scale
    for (int j = 0; j < I; ++j) w[j + 1] = scale * acc[j];
    w[0] = scale * edge_derivative<W>(delta, 1.0, k.beta);
    w[W - 1] = scale * edge_derivative<W>(delta1, -1.0, k.beta);
  } else {
    const double* __restrict pe = k.e;
    double e0 = pe[De], e1 = pe[De];
    for (int64_t d = De - 1; d >= 0; --d) {
      e0 = std::fma(e0, s0, pe[d]);
      e1 = std::fma(e1, s1, pe[d]);
    }
    for (int j = 0; j < I; ++j) w[j + 1] = acc[j];
    w[0] = delta > 0.0 ? e0 : 0.0;
    w[W - 1] = delta1 > 0.0 ? e1 : 0.0;
  }
  return base;
}

// One point's read of the B grids (plane: elements per grid) from its weights, its first
// stored row k0 (rows wrap modulo nk when kwrap) and its phi base. C = 1 (real grids) or 2
// (complex, interleaved re/im). The W rows of the patch go into C*W independent column
// accumulators (weights wk), summed last (weights wm).
template <int C, int W>
inline void patch_read(const double* grid, int64_t B, int64_t plane, int64_t k0, bool kwrap,
                       int64_t bm, const double* wk, const double* wm, int64_t nk, int64_t nm,
                       double* out, int64_t out_stride) {
  constexpr int CW = C * W;
  const int64_t m0 = wrap(bm, nm);
  const bool contiguous = m0 + W <= nm;
  int64_t rows[W], cols[W];
  for (int a = 0; a < W; ++a) {
    int64_t r = k0 + a;
    rows[a] = kwrap && r >= nk ? r - nk : r;
  }
  if (!contiguous)
    for (int b = 0; b < W; ++b) cols[b] = wrap(bm + b, nm);
  for (int64_t bb = 0; bb < B; ++bb) {
    const double* g0 = grid + bb * plane;
    alignas(64) double col[CW];
    for (int q = 0; q < CW; ++q) col[q] = 0.0;
    for (int a = 0; a < W; ++a) {
      const double* row = g0 + C * rows[a] * nm;
      const double f = wk[a];
      if (contiguous) {
        const double* g = row + C * m0;
        for (int q = 0; q < CW; ++q) col[q] = std::fma(f, g[q], col[q]);
      } else {
        for (int b = 0; b < W; ++b)
          for (int c = 0; c < C; ++c)
            col[C * b + c] = std::fma(f, row[C * cols[b] + c], col[C * b + c]);
      }
    }
    double acc[C] = {};
    for (int b = 0; b < W; ++b)
      for (int c = 0; c < C; ++c) acc[c] = std::fma(wm[b], col[C * b + c], acc[c]);
    for (int c = 0; c < C; ++c) out[bb * out_stride + c] = acc[c];
  }
}

// Points in grid-tile order: perm[k] is the k-th point in order of the kTile x kTile tile
// of its stencil base (stable within a tile), xs and ys its coordinates. Neighbouring
// points then touch neighbouring grid memory. A parallel counting sort; deterministic.
// The points in tile order (perm: original index). Allocated uninitialized and first touched
// in parallel, since tile_order writes them scattered: each chunk into every tile's range.
struct Order {
  std::unique_ptr<int32_t[]> perm;
  std::unique_ptr<double[]> xs, ys;
};

constexpr int64_t kTile = 16;
constexpr int64_t kSortMin = 4096;  // fewer points are processed in their given order

template <int W>
bool tile_order(ffi::ThreadPool& pool, const double* x, const double* y, int64_t npts,
                const Axis& ak, const Axis& am, Order& order) {
  if (npts < kSortMin || npts > INT32_MAX) return false;
  const int64_t ntk = (ak.n + kTile - 1) / kTile, ntm = (am.n + kTile - 1) / kTile;
  const int64_t ntiles = ntk * ntm;
  const int64_t nchunks = std::max<int64_t>(
      1, std::min<int64_t>({64, (npts + 65535) / 65536, (int64_t{1} << 22) / ntiles}));
  const int64_t per = (npts + nchunks - 1) / nchunks;
  std::unique_ptr<uint32_t[]> key(new uint32_t[npts]);  // written below, chunk by chunk
  std::vector<int64_t> count(nchunks * ntiles, 0);
  parallel_for(pool, nchunks, [&](int64_t c) {
    int64_t* cnt = count.data() + c * ntiles;
    for (int64_t i = c * per, hi = std::min(npts, i + per); i < hi; ++i) {
      double u, d0, d1;
      const int64_t bk = std::clamp<int64_t>(
          row_start(ak, base_of<W>(x[i], ak.scale, &u, &d0, &d1)), 0, ak.n - 1);
      const int64_t bm = wrap(base_of<W>(y[i], am.scale, &u, &d0, &d1), am.n);
      key[i] = static_cast<uint32_t>((bk / kTile) * ntm + bm / kTile);
      ++cnt[key[i]];
    }
  });
  int64_t run = 0;  // tile-major, chunk-minor: stable
  for (int64_t t = 0; t < ntiles; ++t)
    for (int64_t c = 0; c < nchunks; ++c) {
      const int64_t n = count[c * ntiles + t];
      count[c * ntiles + t] = run;
      run += n;
    }
  order.perm.reset(new int32_t[npts]);
  order.xs.reset(new double[npts]);
  order.ys.reset(new double[npts]);
  jht_native::first_touch(pool, order.perm.get(), npts * int64_t{sizeof(int32_t)});
  jht_native::first_touch(pool, order.xs.get(), npts * int64_t{sizeof(double)});
  jht_native::first_touch(pool, order.ys.get(), npts * int64_t{sizeof(double)});
  parallel_for(pool, nchunks, [&](int64_t c) {
    int64_t* off = count.data() + c * ntiles;
    for (int64_t i = c * per, hi = std::min(npts, i + per); i < hi; ++i) {
      const int64_t k = off[key[i]]++;
      order.perm[k] = static_cast<int32_t>(i);
      order.xs[k] = x[i];
      order.ys[k] = y[i];
    }
  });
  return true;
}

// out[b, i] = sum_ab wk_a(x_i) wm_b(y_i) grid[b, ...], for B grids of shape (nk, nm). In a
// windowed k axis a point whose stencil leaves the grid reads NaN, as does a point with an
// unusable coordinate (valid_coord).
template <int C, int W, bool DX, bool DY>
void read(ffi::ThreadPool& pool, const double* grid, const double* x, const double* y,
          double* out, int64_t B, int64_t npts, const Axis& ak, const Axis& am,
          const Kernel& k) {
  Order order;
  const bool sorted = tile_order<W>(pool, x, y, npts, ak, am, order);
  const double* xs = sorted ? order.xs.get() : x;
  const double* ys = sorted ? order.ys.get() : y;
  const int64_t plane = C * ak.n * am.n;
  const int64_t ntasks = (npts + kReadChunk - 1) / kReadChunk;
  // sorted, each task writes its points' values scattered over the whole output
  if (sorted) jht_native::first_touch(pool, out, B * C * npts * int64_t{sizeof(double)});
  parallel_for(pool, ntasks, [&](int64_t t) {
    alignas(64) double wk[W], wm[W];
    for (int64_t i = t * kReadChunk, hi = std::min(npts, i + kReadChunk); i < hi; ++i) {
      const int64_t bk = axis_weights<W, DX>(xs[i], ak.scale, k, wk);
      const int64_t bm = axis_weights<W, DY>(ys[i], am.scale, k, wm);
      const int64_t dst = sorted ? order.perm[i] : i;
      const int64_t ks = row_start(ak, bk);
      if (!in_grid(ak, ks, W) || !valid_coord(xs[i], ak.scale) || !valid_coord(ys[i], am.scale)) {
        for (int64_t bb = 0; bb < B; ++bb)
          for (int c = 0; c < C; ++c) out[bb * C * npts + C * dst + c] = std::nan("");
        continue;
      }
      patch_read<C, W>(grid, B, plane, ks, ak.periodic, bm, wk, wm, ak.n, am.n,
                       out + C * dst, C * npts);
    }
  });
}

// The spread's work division. The points (in tile order, so their stencils' first rows are
// non-decreasing by tile row) are cut into nchunks contiguous chunks of equal count; nchunks
// depends on the point count and the grid only, so the summation order does not depend on
// the threads. Cuts fall at the start of a tile row where one is near. Chunk c owns the
// stored rows [own_lo, own_hi): from its first point's tile row up to the next chunk's (chunk 0
// from row 0, the last to the end). It writes its own rows directly and keeps the rows it
// touches beyond them, un-wrapped rows [own_hi, ext_hi), in a private buffer: W - 1 rows
// after a cut between tile rows, up to kTile + W - 1 after a cut inside one (dense points),
// plus a periodic axis's wrap. The buffers are then added onto the grid, per
// row in chunk order. Unsorted points (few) form one chunk.
constexpr int64_t kSpreadPerChunk = 4096;
constexpr int64_t kSpreadMaxChunks = 256;
constexpr int64_t kSpreadMinTileRows = 8;  // rows per chunk (uniform points): buffers ~1/8
constexpr int64_t kSpreadMinChunks = 32;   // on small grids, where the buffers are cheap

struct Chunk {
  int64_t lo = 0, hi = 0;          // points [lo, hi) in processing order
  int64_t own_lo = 0, own_hi = 0;  // owned stored rows
  int64_t ext_hi = 0;              // private rows [own_hi, ext_hi), un-wrapped
  std::vector<double> buf;         // (B, ext_hi - own_hi, nm) x C
};

// Transpose of read: grid[b] = sum_i vals[b, i] wk(x_i) wm(y_i), for B value sets. In a
// windowed k axis a point whose stencil leaves the grid adds nothing.
template <int C, int W, bool DX, bool DY>
void spread(ffi::ThreadPool& pool, const double* vals, const double* x, const double* y,
            double* grid, int64_t B, int64_t npts, const Axis& ak, const Axis& am,
            const Kernel& k) {
  const int64_t nk = ak.n, nm = am.n;
  Order order;
  const bool sorted = tile_order<W>(pool, x, y, npts, ak, am, order);
  if (sorted) x = order.xs.get(), y = order.ys.get();
  const int64_t max_chunks =
      std::max<int64_t>(kSpreadMinChunks, nk / (kSpreadMinTileRows * kTile));
  const int64_t nchunks =
      sorted ? std::clamp<int64_t>(npts / kSpreadPerChunk, 1,
                                   std::min(kSpreadMaxChunks, max_chunks))
             : 1;
  const int64_t per = (npts + nchunks - 1) / nchunks;
  // a point's stored start row (periodic: in [0, nk); window: may lie outside, then skipped)
  auto start_row = [&](int64_t i) {
    double u, d0, d1;
    return row_start(ak, base_of<W>(x[i], ak.scale, &u, &d0, &d1));
  };
  // its tile row, as the sort keyed it (non-decreasing in the sorted order)
  auto tile_row = [&](int64_t i) {
    return std::clamp<int64_t>(start_row(i), 0, nk - 1) / kTile;
  };
  // Chunk cuts at the start of a tile row where one lies within per / 2 of the even cut
  // (the chunk then spills W - 1 rows into the next one's), else at the even cut (dense).
  auto first_of_row = [&](int64_t i, bool after) {  // first index of i's tile row / the next
    const int64_t t = tile_row(i);
    int64_t lo = after ? i : 0, hi = after ? npts : i;  // search [lo, hi]
    while (lo < hi) {
      const int64_t mid = lo + (hi - lo) / 2;
      if (after ? tile_row(mid) > t : tile_row(mid) >= t) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  };
  std::vector<int64_t> cut(nchunks + 1, npts);
  cut[0] = 0;
  for (int64_t c = 1; c < nchunks; ++c) {
    const int64_t even = std::min(npts, c * per);
    int64_t at = even;
    if (even > 0 && even < npts) {
      const int64_t back = first_of_row(even, false), fwd = first_of_row(even, true);
      if (even - back <= per / 2 && even - back <= fwd - even) at = back;
      else if (fwd - even <= per / 2) at = fwd;
    }
    cut[c] = std::clamp(at, cut[c - 1], npts);
  }
  std::vector<Chunk> chunks(nchunks);
  for (int64_t c = 0; c < nchunks; ++c) {
    chunks[c].lo = cut[c];
    chunks[c].hi = cut[c + 1];
  }
  // owned rows: from the first point's tile row (as the sort keyed it) to the next chunk's
  for (int64_t c = 0; c < nchunks; ++c) {
    Chunk& ch = chunks[c];
    ch.own_lo = 0;
    if (c > 0 && ch.lo < ch.hi)
      ch.own_lo = tile_row(ch.lo) * kTile;
    else if (c > 0)
      ch.own_lo = chunks[c - 1].own_lo;
    ch.own_lo = c > 0 ? std::max(ch.own_lo, chunks[c - 1].own_lo) : 0;
  }
  for (int64_t c = 0; c < nchunks; ++c)
    chunks[c].own_hi = c + 1 < nchunks ? chunks[c + 1].own_lo : nk;
  constexpr int CW = C * W;
  parallel_for(pool, nchunks, [&](int64_t c) {
    Chunk& ch = chunks[c];
    for (int64_t bb = 0; bb < B; ++bb)
      std::fill(grid + C * (bb * nk + ch.own_lo) * nm, grid + C * (bb * nk + ch.own_hi) * nm, 0.0);
    int64_t smax = INT64_MIN;
    for (int64_t i = ch.lo; i < ch.hi; ++i) {
      const int64_t s = start_row(i);
      if (in_grid(ak, s, W)) smax = std::max(smax, s);
    }
    ch.ext_hi = smax == INT64_MIN ? ch.own_hi : std::max(ch.own_hi, smax + W);
    const int64_t brows = ch.ext_hi - ch.own_hi;
    ch.buf.assign(static_cast<size_t>(B * brows * C * nm), 0.0);
    alignas(64) double wk[W], wm[W], wv[CW];
    int64_t cols[W];
    for (int64_t i = ch.lo; i < ch.hi; ++i) {
      const int64_t bk = axis_weights<W, DX>(x[i], ak.scale, k, wk);
      const int64_t s = row_start(ak, bk);
      if (!in_grid(ak, s, W) || !valid_coord(x[i], ak.scale) || !valid_coord(y[i], am.scale))
        continue;
      const int64_t bm = axis_weights<W, DY>(y[i], am.scale, k, wm);
      const int64_t src = sorted ? order.perm[i] : i;
      const int64_t m0 = wrap(bm, nm);
      const bool contiguous = m0 + W <= nm;
      if (!contiguous)
        for (int b = 0; b < W; ++b) cols[b] = wrap(bm + b, nm);
      for (int64_t bb = 0; bb < B; ++bb) {
        // The point's column profile wm[b] * v, then one contiguous add per row.
        const double* v = vals + C * (bb * npts + src);
        for (int b = 0; b < W; ++b)
          for (int cc = 0; cc < C; ++cc) wv[C * b + cc] = wm[b] * v[cc];
        for (int a = 0; a < W; ++a) {
          const int64_t u = s + a;  // un-wrapped stored row
          double* row = u < ch.own_hi ? grid + C * (bb * nk + u) * nm
                                      : ch.buf.data() + C * (bb * brows + u - ch.own_hi) * nm;
          const double f = wk[a];
          if (contiguous) {
            double* g = row + C * m0;
            for (int q = 0; q < CW; ++q) g[q] = std::fma(f, wv[q], g[q]);
          } else {
            for (int b = 0; b < W; ++b)
              for (int cc = 0; cc < C; ++cc)
                row[C * cols[b] + cc] = std::fma(f, wv[C * b + cc], row[C * cols[b] + cc]);
          }
        }
      }
    }
  });
  // The private rows onto the grid, row blocks in parallel, chunks in order within each row.
  bool any = false;
  for (const Chunk& ch : chunks) any |= ch.ext_hi > ch.own_hi;
  if (!any) return;
  constexpr int64_t kRows = 8;
  const int64_t nblocks = (nk + kRows - 1) / kRows;
  parallel_for(pool, B * nblocks, [&](int64_t job) {
    const int64_t bb = job / nblocks, blk = job % nblocks;
    const int64_t r0 = blk * kRows, r1 = std::min(nk, r0 + kRows);
    for (const Chunk& ch : chunks) {
      const int64_t brows = ch.ext_hi - ch.own_hi;
      if (brows == 0) continue;
      for (int64_t r = r0; r < r1; ++r) {
        // un-wrapped rows u = r + q nk of this buffer (q > 0 only on a periodic axis)
        for (int64_t u = r; u < ch.ext_hi; u += nk) {
          if (u < ch.own_hi) {
            if (!ak.periodic) break;
            continue;
          }
          const double* src = ch.buf.data() + C * (bb * brows + u - ch.own_hi) * nm;
          double* out = grid + C * (bb * nk + r) * nm;
          for (int64_t j = 0; j < C * nm; ++j) out[j] += src[j];
          if (!ak.periodic) break;
        }
      }
    }
  });
}

// Call f(std::integral_constant<int, W>) for the supported stencil widths.
template <class F>
ffi::Error with_width(int64_t W, F&& f) {
  switch (W) {
    case 6: f(std::integral_constant<int, 6>{}); break;
    case 8: f(std::integral_constant<int, 8>{}); break;
    case 10: f(std::integral_constant<int, 10>{}); break;
    case 12: f(std::integral_constant<int, 12>{}); break;
    case 14: f(std::integral_constant<int, 14>{}); break;
    case 16: f(std::integral_constant<int, 16>{}); break;
    default: return ffi::Error::InvalidArgument("stencil width must be 6, 8, 10, 12, 14 or 16");
  }
  return ffi::Error::Success();
}

// Call f(DX, DY) as integral constants for derivative order 0 (none), 1 (d/dx), 2 (d/dy).
template <class F>
ffi::Error with_order(int64_t order, F&& f) {
  using T = std::true_type;
  using N = std::false_type;
  switch (order) {
    case 0: f(N{}, N{}); break;
    case 1: f(T{}, N{}); break;
    case 2: f(N{}, T{}); break;
    default: return ffi::Error::InvalidArgument("derivative order must be 0, 1 or 2");
  }
  return ffi::Error::Success();
}

ffi::Error check(int64_t W, int64_t nk, int64_t nm, const ffi::Buffer<ffi::F64, 2>& coef,
                 const ffi::Buffer<ffi::F64, 1>& edge, const ffi::Buffer<ffi::F64, 2>& dcoef) {
  if (nk < W || nm < W) return ffi::Error::InvalidArgument("grid smaller than the stencil");
  int64_t D = 0, De = 0;
  if (!kernel_degrees(W, &D, &De))
    return ffi::Error::InvalidArgument("stencil width must be 6, 8, 10, 12, 14 or 16");
  if (coef.dimensions()[0] != D + 1 || coef.dimensions()[1] != W - 2 ||
      edge.dimensions()[0] != De + 1 || dcoef.dimensions()[0] != D + 2 ||
      dcoef.dimensions()[1] != W - 2)
    return ffi::Error::InvalidArgument("kernel coefficients do not match jht_kernel_degrees");
  return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error ReadImpl(ffi::ThreadPool pool, ffi::Buffer<T, 3> grid, ffi::Buffer<ffi::F64, 1> x,
                    ffi::Buffer<ffi::F64, 1> y, ffi::Buffer<ffi::F64, 2> coef,
                    ffi::Buffer<ffi::F64, 1> edge, ffi::Buffer<ffi::F64, 2> dcoef,
                    ffi::ResultBuffer<T, 2> out, int64_t W,
                    double scale_k, double scale_m, double beta, int64_t order, int64_t k0,
                    int64_t window) {
  return jht_native::guarded([&]() -> ffi::Error {
  const int64_t B = grid.dimensions()[0], nk = grid.dimensions()[1], nm = grid.dimensions()[2];
  if (auto e = check(W, nk, nm, coef, edge, dcoef); e.failure()) return e;
  const int64_t npts = x.dimensions()[0];
  if (y.dimensions()[0] != npts || out->dimensions()[0] != B || out->dimensions()[1] != npts)
    return ffi::Error::InvalidArgument("inconsistent point counts");
  const Kernel k{coef.typed_data(), edge.typed_data(), dcoef.typed_data(), beta};
  const Axis ak{nk, scale_k, window ? k0 : 0, window == 0}, am{nm, scale_m};
  constexpr int C = T == ffi::C128 ? 2 : 1;
  const auto* g = reinterpret_cast<const double*>(grid.typed_data());
  auto* o = reinterpret_cast<double*>(out->typed_data());
  ffi::Error err = ffi::Error::Success();
  auto run = with_width(W, [&](auto w) {
    err = with_order(order, [&](auto dx, auto dy) {
      read<C, decltype(w)::value, decltype(dx)::value, decltype(dy)::value>(
          pool, g, x.typed_data(), y.typed_data(), o, B, npts, ak, am, k);
    });
  });
  return run.failure() ? run : err;
  });
}

template <ffi::DataType T>
ffi::Error SpreadImpl(ffi::ThreadPool pool, ffi::Buffer<T, 2> vals, ffi::Buffer<ffi::F64, 1> x,
                      ffi::Buffer<ffi::F64, 1> y, ffi::Buffer<ffi::F64, 2> coef,
                      ffi::Buffer<ffi::F64, 1> edge, ffi::Buffer<ffi::F64, 2> dcoef,
                      ffi::ResultBuffer<T, 3> grid, int64_t W,
                      double scale_k, double scale_m, double beta, int64_t order, int64_t k0,
                      int64_t window) {
  return jht_native::guarded([&]() -> ffi::Error {
  const int64_t B = grid->dimensions()[0], nk = grid->dimensions()[1],
                nm = grid->dimensions()[2];
  if (auto e = check(W, nk, nm, coef, edge, dcoef); e.failure()) return e;
  const int64_t npts = x.dimensions()[0];
  if (y.dimensions()[0] != npts || vals.dimensions()[0] != B || vals.dimensions()[1] != npts)
    return ffi::Error::InvalidArgument("inconsistent point counts");
  const Kernel k{coef.typed_data(), edge.typed_data(), dcoef.typed_data(), beta};
  const Axis ak{nk, scale_k, window ? k0 : 0, window == 0}, am{nm, scale_m};
  constexpr int C = T == ffi::C128 ? 2 : 1;
  const auto* v = reinterpret_cast<const double*>(vals.typed_data());
  auto* g = reinterpret_cast<double*>(grid->typed_data());
  ffi::Error err = ffi::Error::Success();
  auto run = with_width(W, [&](auto w) {
    err = with_order(order, [&](auto dx, auto dy) {
      spread<C, decltype(w)::value, decltype(dx)::value, decltype(dy)::value>(
          pool, v, x.typed_data(), y.typed_data(), g, B, npts, ak, am, k);
    });
  });
  return run.failure() ? run : err;
  });
}

template <ffi::DataType T>
auto read_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .template Arg<ffi::Buffer<T, 3>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 2>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 2>>()
      .template Ret<ffi::Buffer<T, 2>>()
      .template Attr<int64_t>("W")
      .template Attr<double>("scale_k")
      .template Attr<double>("scale_m")
      .template Attr<double>("beta")
      .template Attr<int64_t>("order")
      .template Attr<int64_t>("k0")
      .template Attr<int64_t>("window");
}

template <ffi::DataType T>
auto spread_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .template Arg<ffi::Buffer<T, 2>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 2>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 2>>()
      .template Ret<ffi::Buffer<T, 3>>()
      .template Attr<int64_t>("W")
      .template Attr<double>("scale_k")
      .template Attr<double>("scale_m")
      .template Attr<double>("beta")
      .template Attr<int64_t>("order")
      .template Attr<int64_t>("k0")
      .template Attr<int64_t>("window");
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_read_f64, ReadImpl<ffi::F64>, read_binding<ffi::F64>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_read_c128, ReadImpl<ffi::C128>, read_binding<ffi::C128>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_spread_f64, SpreadImpl<ffi::F64>, spread_binding<ffi::F64>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_spread_c128, SpreadImpl<ffi::C128>,
                              spread_binding<ffi::C128>());

// Polynomial degrees of the kernel at stencil width W (interior taps, edge taps; the
// interior derivative's is one more), for jht to fit at; 0 on success, -1 for an
// unsupported width.
extern "C" int jht_kernel_degrees(int64_t W, int64_t* D, int64_t* De) {
  return kernel_degrees(W, D, De) ? 0 : -1;
}
