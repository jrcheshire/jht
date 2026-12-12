// Native CPU kernels for jht's off-grid stencil: the read (interpolation of the
// oversampled grid at points) and its exact transpose (the spread), registered with
// XLA through the FFI; and the NUFFT's mode <-> oversampled-grid step (end of file). They compute what jht._nufft._interp_points / _spread_points
// compute: the same stencil base, ceil(x * n / 2pi) - W/2, and the ES kernel
// psi(t) = exp(beta (sqrt(1 - (2t/W)^2) - 1)) as polynomials that jht fits to it
// (jht._native._kernel_poly, _edge_poly), summed in a different order; results agree
// with the JAX path to rounding. Each kernel also comes with the derivative weights of
// one axis (order 1: d/dx, order 2: d/dy), for derivatives with respect to the points.
// Grids and point values carry a leading batch axis; the weights are computed once per
// point for the whole batch.
//
// Work runs on XLA's intra-op thread pool. Points are first put in grid-tile order
// (tile_order), for memory locality. The spread is deterministic: the ordered points are
// cut into a fixed number of contiguous chunks, each chunk accumulates into its own band
// of grid rows (narrow, the points being ordered), and the bands are added onto the grid
// in chunk order.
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

constexpr int64_t kSpreadChunks = 16;  // fixed, so the spread's summation order is too
constexpr int64_t kReadChunk = 4096;   // points per read task

using jht_native::parallel_for;

inline int64_t wrap(int64_t i, int64_t n) {
  int64_t r = i % n;
  return r < 0 ? r + n : r;
}

struct Axis {
  int64_t n;     // grid size on this axis
  double scale;  // n / 2pi, as jht computes it
};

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
template <int W>
inline int64_t base_of(double c, double scale, double* u, double* delta0, double* delta1) {
  const double xi = c * scale;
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

// One point's read of the B grids (plane: elements per grid) from its weights and
// bases. C = 1 (real grids) or 2 (complex, interleaved re/im). The W rows of the patch go
// into C*W independent column accumulators (weights wk), summed last (weights wm).
template <int C, int W>
inline void patch_read(const double* grid, int64_t B, int64_t plane, int64_t bk, int64_t bm,
                       const double* wk, const double* wm, int64_t nk, int64_t nm,
                       double* out, int64_t out_stride) {
  constexpr int CW = C * W;
  const int64_t m0 = wrap(bm, nm), k0 = wrap(bk, nk);
  const bool contiguous = m0 + W <= nm;
  int64_t rows[W], cols[W];
  for (int a = 0; a < W; ++a) {
    int64_t r = k0 + a;
    rows[a] = r >= nk ? r - nk : r;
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
struct Order {
  std::vector<int32_t> perm;
  std::vector<double> xs, ys;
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
  std::vector<uint32_t> key(npts);
  std::vector<int64_t> count(nchunks * ntiles, 0);
  parallel_for(pool, nchunks, [&](int64_t c) {
    int64_t* cnt = count.data() + c * ntiles;
    for (int64_t i = c * per, hi = std::min(npts, i + per); i < hi; ++i) {
      double u, d0, d1;
      const int64_t bk = wrap(base_of<W>(x[i], ak.scale, &u, &d0, &d1), ak.n);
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
  order.perm.resize(npts);
  order.xs.resize(npts);
  order.ys.resize(npts);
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

// out[b, i] = sum_ab wk_a(x_i) wm_b(y_i) grid[b, ...], for B grids of shape (nk, nm).
template <int C, int W, bool DX, bool DY>
void read(ffi::ThreadPool& pool, const double* grid, const double* x, const double* y,
          double* out, int64_t B, int64_t npts, const Axis& ak, const Axis& am,
          const Kernel& k) {
  Order order;
  const bool sorted = tile_order<W>(pool, x, y, npts, ak, am, order);
  const double* xs = sorted ? order.xs.data() : x;
  const double* ys = sorted ? order.ys.data() : y;
  const int64_t plane = C * ak.n * am.n;
  const int64_t ntasks = (npts + kReadChunk - 1) / kReadChunk;
  parallel_for(pool, ntasks, [&](int64_t t) {
    alignas(64) double wk[W], wm[W];
    for (int64_t i = t * kReadChunk, hi = std::min(npts, i + kReadChunk); i < hi; ++i) {
      const int64_t bk = axis_weights<W, DX>(xs[i], ak.scale, k, wk);
      const int64_t bm = axis_weights<W, DY>(ys[i], am.scale, k, wm);
      const int64_t dst = sorted ? order.perm[i] : i;
      patch_read<C, W>(grid, B, plane, bk, bm, wk, wm, ak.n, am.n, out + C * dst, C * npts);
    }
  });
}

// One chunk's band of grid rows, for all B grids: un-wrapped rows [lo, lo + len), or the
// whole grid (full) when the chunk's stencils span it.
struct Band {
  int64_t lo = 0, len = 0;
  bool full = false;
  std::vector<double> data;  // (B, len, nm) x C
};

// Transpose of read: grid[b] = sum_i vals[b, i] wk(x_i) wm(y_i), for B value sets.
template <int C, int W, bool DX, bool DY>
void spread(ffi::ThreadPool& pool, const double* vals, const double* x, const double* y,
            double* grid, int64_t B, int64_t npts, const Axis& ak, const Axis& am,
            const Kernel& k) {
  const int64_t nk = ak.n, nm = am.n;
  Order order;
  const bool sorted = tile_order<W>(pool, x, y, npts, ak, am, order);
  if (sorted) x = order.xs.data(), y = order.ys.data();
  const int64_t nchunks = std::max<int64_t>(1, std::min(kSpreadChunks, npts));
  const int64_t per = (npts + nchunks - 1) / nchunks;
  std::vector<Band> bands(nchunks);
  parallel_for(pool, nchunks, [&](int64_t c) {
    const int64_t lo = c * per, hi = std::min(npts, lo + per);
    Band& band = bands[c];
    if (lo >= hi) return;
    int64_t kmin = INT64_MAX, kmax = INT64_MIN;
    for (int64_t i = lo; i < hi; ++i) {
      double u, d0, d1;
      const int64_t bk = base_of<W>(x[i], ak.scale, &u, &d0, &d1);
      kmin = std::min(kmin, bk);
      kmax = std::max(kmax, bk);
    }
    band.full = kmax + W - kmin >= nk;
    band.lo = band.full ? 0 : kmin;
    band.len = band.full ? nk : kmax + W - kmin;
    const int64_t bplane = C * band.len * nm;
    band.data.assign(static_cast<size_t>(B * bplane), 0.0);
    constexpr int CW = C * W;
    alignas(64) double wk[W], wm[W], wv[CW];
    int64_t cols[W];
    for (int64_t i = lo; i < hi; ++i) {
      const int64_t bk = axis_weights<W, DX>(x[i], ak.scale, k, wk);
      const int64_t bm = axis_weights<W, DY>(y[i], am.scale, k, wm);
      const int64_t src = sorted ? order.perm[i] : i;
      const int64_t m0 = wrap(bm, nm);
      const bool contiguous = m0 + W <= nm;
      if (!contiguous)
        for (int b = 0; b < W; ++b) cols[b] = wrap(bm + b, nm);
      const int64_t k0 = band.full ? wrap(bk, nk) : bk - band.lo;
      for (int64_t bb = 0; bb < B; ++bb) {
        // The point's column profile wm[b] * v, then one contiguous add per row.
        const double* v = vals + C * (bb * npts + src);
        for (int b = 0; b < W; ++b)
          for (int cc = 0; cc < C; ++cc) wv[C * b + cc] = wm[b] * v[cc];
        double* b0 = band.data.data() + bb * bplane;
        for (int a = 0; a < W; ++a) {
          int64_t r = k0 + a;
          if (band.full && r >= nk) r -= nk;
          double* row = b0 + C * r * nm;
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
  // Bands onto the grids, row blocks in parallel, chunks in order within each row.
  constexpr int64_t kRows = 8;
  const int64_t nblocks = (nk + kRows - 1) / kRows;
  parallel_for(pool, B * nblocks, [&](int64_t job) {
    const int64_t bb = job / nblocks, blk = job % nblocks;
    const int64_t r0 = blk * kRows, r1 = std::min(nk, r0 + kRows);
    for (int64_t r = r0; r < r1; ++r) {
      double* out = grid + C * (bb * nk + r) * nm;
      std::fill(out, out + C * nm, 0.0);
      for (const Band& band : bands) {
        if (band.len == 0) continue;
        int64_t local;
        if (band.full) {
          local = r;
        } else {
          const int64_t u = band.lo + wrap(r - band.lo, nk);
          if (u >= band.lo + band.len) continue;
          local = u - band.lo;
        }
        const double* src = band.data.data() + C * (bb * band.len + local) * nm;
        for (int64_t j = 0; j < C * nm; ++j) out[j] += src[j];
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
                    double scale_k, double scale_m, double beta, int64_t order) {
  const int64_t B = grid.dimensions()[0], nk = grid.dimensions()[1], nm = grid.dimensions()[2];
  if (auto e = check(W, nk, nm, coef, edge, dcoef); e.failure()) return e;
  const int64_t npts = x.dimensions()[0];
  if (y.dimensions()[0] != npts || out->dimensions()[0] != B || out->dimensions()[1] != npts)
    return ffi::Error::InvalidArgument("inconsistent point counts");
  const Kernel k{coef.typed_data(), edge.typed_data(), dcoef.typed_data(), beta};
  const Axis ak{nk, scale_k}, am{nm, scale_m};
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
}

template <ffi::DataType T>
ffi::Error SpreadImpl(ffi::ThreadPool pool, ffi::Buffer<T, 2> vals, ffi::Buffer<ffi::F64, 1> x,
                      ffi::Buffer<ffi::F64, 1> y, ffi::Buffer<ffi::F64, 2> coef,
                      ffi::Buffer<ffi::F64, 1> edge, ffi::Buffer<ffi::F64, 2> dcoef,
                      ffi::ResultBuffer<T, 3> grid, int64_t W,
                      double scale_k, double scale_m, double beta, int64_t order) {
  const int64_t B = grid->dimensions()[0], nk = grid->dimensions()[1],
                nm = grid->dimensions()[2];
  if (auto e = check(W, nk, nm, coef, edge, dcoef); e.failure()) return e;
  const int64_t npts = x.dimensions()[0];
  if (y.dimensions()[0] != npts || vals.dimensions()[0] != B || vals.dimensions()[1] != npts)
    return ffi::Error::InvalidArgument("inconsistent point counts");
  const Kernel k{coef.typed_data(), edge.typed_data(), dcoef.typed_data(), beta};
  const Axis ak{nk, scale_k}, am{nm, scale_m};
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
      .template Attr<int64_t>("order");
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
      .template Attr<int64_t>("order");
}

// --------------------------------------------------------------------------- //
// The NUFFT's mode <-> oversampled-grid step (jht._nufft._modes_to_grid / _grid_to_modes
// with theta_last, without the FFT).
//
// place: centered modes c (B, Nm, Nk) complex, theta modes last -> grid (B, nk, nm),
//   grid[b, kb[k], mb[m]] = c[b, m, k] wk[k] wm[m] and zero elsewhere: the kernel
//   deconvolution (wk, wm = 1 / corr) and the zero padding. extract: its transpose,
//   out[b, m, k] = grid[b, kb[k], mb[m]] wk[k] wm[m]. Both are pure data movement:
// the work is spread over XLA's pool in kGridTile x kGridTile tiles of (theta mode, phi
// mode), each staged through a local buffer: read in contiguous runs on one side, written
// in contiguous runs on the other (the modes are stored transposed to the grid). Every output element is
// written once, by one task: the placement writes its zeros (rows no theta mode maps to,
// and the columns of the other rows no phi mode maps to) apart from the tiles.
// --------------------------------------------------------------------------- //
constexpr int64_t kGridTile = 32;
constexpr int64_t kZeroRows = 16;

ffi::Error check_grid_tables(int64_t Nk, int64_t Nm, int64_t nk, int64_t nm,
                             const ffi::Buffer<ffi::F64, 1>& wk, const ffi::Buffer<ffi::F64, 1>& wm,
                             const ffi::Buffer<ffi::S64, 1>& kb, const ffi::Buffer<ffi::S64, 1>& mb) {
  if (wk.dimensions()[0] != Nk || kb.dimensions()[0] != Nk || wm.dimensions()[0] != Nm ||
      mb.dimensions()[0] != Nm)
    return ffi::Error::InvalidArgument("grid tables must have Nk / Nm entries");
  for (int64_t k = 0; k < Nk; ++k)
    if (kb.typed_data()[k] < 0 || kb.typed_data()[k] >= nk)
      return ffi::Error::InvalidArgument("theta mode bins must lie in [0, nk)");
  for (int64_t m = 0; m < Nm; ++m)
    if (mb.typed_data()[m] < 0 || mb.typed_data()[m] >= nm)
      return ffi::Error::InvalidArgument("phi mode bins must lie in [0, nm)");
  return ffi::Error::Success();
}

ffi::Error GridPlaceImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::C128, 3> c,
                         ffi::Buffer<ffi::F64, 1> wk, ffi::Buffer<ffi::F64, 1> wm,
                         ffi::Buffer<ffi::S64, 1> kb, ffi::Buffer<ffi::S64, 1> mb,
                         ffi::ResultBuffer<ffi::C128, 3> out) {
  const auto cd = c.dimensions(), od = out->dimensions();
  const int64_t B = cd[0], Nm = cd[1], Nk = cd[2], nk = od[1], nm = od[2];
  if (od[0] != B) return ffi::Error::InvalidArgument("grid batch must match the modes'");
  if (auto e = check_grid_tables(Nk, Nm, nk, nm, wk, wm, kb, mb); e.failure()) return e;
  const double* src = reinterpret_cast<const double*>(c.typed_data());
  double* g = reinterpret_cast<double*>(out->typed_data());
  const double *wkv = wk.typed_data(), *wmv = wm.typed_data();
  const int64_t *kbv = kb.typed_data(), *mbv = mb.typed_data();
  // the zeros: whole rows no theta mode maps to; in the others, the column runs (gaps)
  // no phi mode maps to
  std::vector<char> krow(nk, 0), mcol(nm, 0);
  for (int64_t k = 0; k < Nk; ++k) krow[kbv[k]] = 1;
  for (int64_t m = 0; m < Nm; ++m) mcol[mbv[m]] = 1;
  std::vector<std::pair<int64_t, int64_t>> gaps;  // [c0, c1) column runs without a mode
  for (int64_t c0 = 0; c0 < nm;) {
    if (mcol[c0]) { ++c0; continue; }
    int64_t c1 = c0;
    while (c1 < nm && !mcol[c1]) ++c1;
    gaps.emplace_back(c0, c1);
    c0 = c1;
  }
  const int64_t rows = B * nk, nz = (rows + kZeroRows - 1) / kZeroRows;
  parallel_for(pool, nz, [&](int64_t t) {
    const int64_t r0 = t * kZeroRows, r1 = std::min(rows, r0 + kZeroRows);
    for (int64_t r = r0; r < r1; ++r) {
      double* row = g + 2 * r * nm;
      if (!krow[r % nk]) {
        std::fill(row, row + 2 * nm, 0.0);
        continue;
      }
      for (const auto& [c0, c1] : gaps) std::fill(row + 2 * c0, row + 2 * c1, 0.0);
    }
  });
  const int64_t tk = (Nk + kGridTile - 1) / kGridTile, tm = (Nm + kGridTile - 1) / kGridTile;
  parallel_for(pool, B * tk * tm, [&](int64_t t) {
    const int64_t b = t / (tk * tm), k0 = (t / tm % tk) * kGridTile, m0 = (t % tm) * kGridTile;
    const int64_t k1 = std::min(Nk, k0 + kGridTile), m1 = std::min(Nm, m0 + kGridTile);
    const double* sb = src + 2 * b * Nm * Nk;
    double* gb = g + 2 * b * nk * nm;
    double buf[kGridTile][2 * kGridTile];  // [m - m0][2 (k - k0) + re / im]
    for (int64_t m = m0; m < m1; ++m) {  // modes: rows of phi mode m, contiguous in k
      const double* s = sb + 2 * (m * Nk + k0);
      std::copy(s, s + 2 * (k1 - k0), buf[m - m0]);
    }
    for (int64_t k = k0; k < k1; ++k) {  // one grid row per theta mode, written along phi
      double* row = gb + 2 * kbv[k] * nm;
      const double wkk = wkv[k];
      for (int64_t m = m0; m < m1; ++m) {
        const double* s = buf[m - m0] + 2 * (k - k0);
        double* d = row + 2 * mbv[m];
        d[0] = s[0] * wkk * wmv[m];
        d[1] = s[1] * wkk * wmv[m];
      }
    }
  });
  return ffi::Error::Success();
}

ffi::Error GridExtractImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::C128, 3> grid,
                           ffi::Buffer<ffi::F64, 1> wk, ffi::Buffer<ffi::F64, 1> wm,
                           ffi::Buffer<ffi::S64, 1> kb, ffi::Buffer<ffi::S64, 1> mb,
                           ffi::ResultBuffer<ffi::C128, 3> out) {
  const auto gd = grid.dimensions(), od = out->dimensions();
  const int64_t B = gd[0], nk = gd[1], nm = gd[2], Nm = od[1], Nk = od[2];
  if (od[0] != B) return ffi::Error::InvalidArgument("modes batch must match the grid's");
  if (auto e = check_grid_tables(Nk, Nm, nk, nm, wk, wm, kb, mb); e.failure()) return e;
  const double* g = reinterpret_cast<const double*>(grid.typed_data());
  double* dst = reinterpret_cast<double*>(out->typed_data());
  const double *wkv = wk.typed_data(), *wmv = wm.typed_data();
  const int64_t *kbv = kb.typed_data(), *mbv = mb.typed_data();
  const int64_t tk = (Nk + kGridTile - 1) / kGridTile, tm = (Nm + kGridTile - 1) / kGridTile;
  parallel_for(pool, B * tk * tm, [&](int64_t t) {
    const int64_t b = t / (tk * tm), k0 = (t / tm % tk) * kGridTile, m0 = (t % tm) * kGridTile;
    const int64_t k1 = std::min(Nk, k0 + kGridTile), m1 = std::min(Nm, m0 + kGridTile);
    const double* gb = g + 2 * b * nk * nm;
    double* db = dst + 2 * b * Nm * Nk;
    double buf[kGridTile][2 * kGridTile];  // [k - k0][2 (m - m0) + re / im]
    for (int64_t k = k0; k < k1; ++k) {  // grid row of theta mode k, read along phi
      const double* grow = gb + 2 * kbv[k] * nm;
      for (int64_t m = m0; m < m1; ++m) {
        buf[k - k0][2 * (m - m0)] = grow[2 * mbv[m]];
        buf[k - k0][2 * (m - m0) + 1] = grow[2 * mbv[m] + 1];
      }
    }
    for (int64_t m = m0; m < m1; ++m) {  // one output row per phi mode, written along theta
      double* row = db + 2 * m * Nk;
      const double wmm = wmv[m];
      for (int64_t k = k0; k < k1; ++k) {
        const double* s = buf[k - k0] + 2 * (m - m0);
        row[2 * k] = s[0] * wkv[k] * wmm;
        row[2 * k + 1] = s[1] * wkv[k] * wmm;
      }
    }
  });
  return ffi::Error::Success();
}

auto grid_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .Arg<ffi::Buffer<ffi::C128, 3>>()
      .Arg<ffi::Buffer<ffi::F64, 1>>()
      .Arg<ffi::Buffer<ffi::F64, 1>>()
      .Arg<ffi::Buffer<ffi::S64, 1>>()
      .Arg<ffi::Buffer<ffi::S64, 1>>()
      .Ret<ffi::Buffer<ffi::C128, 3>>();
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_grid_place, GridPlaceImpl, grid_binding());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_grid_extract, GridExtractImpl, grid_binding());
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
