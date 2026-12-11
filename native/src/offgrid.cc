// Native CPU kernels for jht's off-grid stencil: the read (interpolation of the
// oversampled grid at points) and its exact transpose (the spread), registered with
// XLA through the FFI. They compute what jht._nufft._interp_points / _spread_points
// compute: the same stencil base, ceil(x * n / 2pi) - W/2, and the ES kernel
// psi(t) = exp(beta (sqrt(1 - (2t/W)^2) - 1)) as polynomials that jht fits to it
// (jht._native._kernel_poly, _edge_poly), summed in a different order; results agree
// with the JAX path to rounding.
//
// Work runs on XLA's intra-op thread pool. Points are first put in grid-tile order
// (tile_order), for memory locality. The spread is deterministic: the ordered points are
// cut into a fixed number of contiguous chunks, each chunk accumulates into its own band
// of grid rows (narrow, the points being ordered), and the bands are added onto the grid
// in chunk order.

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

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int64_t kSpreadChunks = 16;  // fixed, so the spread's summation order is too
constexpr int64_t kReadChunk = 4096;   // points per read task

// Run body(i) for i in [0, n) on the pool; the caller works too, so this cannot
// deadlock when the caller is itself a pool thread. Tasks that start after all work is
// claimed only touch the shared state, which they keep alive.
// Threads to use: XLA's pool size, capped by $JHT_NATIVE_THREADS if set (read once).
int64_t thread_cap() {
  static const int64_t cap = [] {
    const char* env = std::getenv("JHT_NATIVE_THREADS");
    return env ? std::max<int64_t>(1, std::atoll(env)) : INT64_MAX;
  }();
  return cap;
}

void parallel_for(ffi::ThreadPool& pool, int64_t n, const std::function<void(int64_t)>& body) {
  if (n <= 0) return;
  int64_t workers = std::min({pool.num_threads(), thread_cap(), n}) - 1;
  if (workers <= 0) {
    for (int64_t i = 0; i < n; ++i) body(i);
    return;
  }
  struct State {
    std::atomic<int64_t> next{0}, done{0};
    std::mutex m;
    std::condition_variable cv;
    std::function<void(int64_t)> body;
    int64_t n;
  };
  auto st = std::make_shared<State>();
  st->body = body;
  st->n = n;
  auto work = [st]() {
    int64_t i;
    while ((i = st->next.fetch_add(1)) < st->n) {
      st->body(i);
      if (st->done.fetch_add(1) + 1 == st->n) {
        std::lock_guard<std::mutex> lock(st->m);
        st->cv.notify_all();
      }
    }
  };
  for (int64_t k = 0; k < workers; ++k) pool.Schedule(decltype(work)(work));
  work();
  std::unique_lock<std::mutex> lock(st->m);
  st->cv.wait(lock, [&] { return st->done.load() == n; });
}

inline int64_t wrap(int64_t i, int64_t n) {
  int64_t r = i % n;
  return r < 0 ? r + n : r;
}

struct Axis {
  int64_t n;     // grid size on this axis
  double scale;  // n / 2pi, as jht computes it
};

// Piecewise-polynomial ES kernel, fitted by jht to the exact kernel
// (jht._native._kernel_poly, _edge_poly). Interior tap j = 1 .. W-2 at fractional offset
// u in (-1, 1] is sum_d c[d * (W - 2) + j - 1] u^d. The two edge taps, at distance delta
// in [0, 1] from the support end, are sum_d e[d] s^d in s = 2 sqrt(delta) - 1: a
// square-root singularity at the edge, smooth in sqrt(delta). The degrees are fixed per
// width (kernel_degrees), so the evaluation unrolls; jht fits at these degrees.
struct Poly {
  const double* c;
  const double* e;
};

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
};

// Stencil base (un-wrapped) at coordinate c: ceil(c * n / 2pi) - W/2, from the one
// correctly rounded product jht uses; u = 2 (xi - ceil(xi)) + 1; delta = ceil(xi) - xi
// in [0, 1), tap 0's distance from the support end (exact).
template <int W>
inline int64_t base_of(double c, double scale, double* u, double* delta) {
#pragma clang fp contract(off)
  const double xi = c * scale;
  const double up = std::ceil(xi);
  *delta = up - xi;
  *u = 2.0 * (xi - up) + 1.0;
  return static_cast<int64_t>(up) - W / 2;
}

// Kernel weights w[l][0..W) and stencil bases for L coordinates c[l] (grid scale
// scale[l]); all lanes share one kernel. Interior taps by Horner in u, the L*(W-2) lanes
// together; edge taps by Horner in 2 sqrt(delta) - 1. Tap 0 at delta = 0 (a point on a
// grid node) sits on the support edge, which the kernel excludes: weight 0, as in jht.
template <int W, int L>
inline void stencils(const double* __restrict c, const double* __restrict scale,
                     const Poly& p, int64_t* __restrict base, double (*__restrict w)[W]) {
  constexpr int I = W - 2;
  constexpr int64_t D = Degrees<W>::D, De = Degrees<W>::De;
  double u[L], s[2 * L];
  bool edge0[L];
  for (int l = 0; l < L; ++l) {
    double delta;
    base[l] = base_of<W>(c[l], scale[l], &u[l], &delta);
    edge0[l] = delta == 0.0;
    s[2 * l] = 2.0 * std::sqrt(delta) - 1.0;
    s[2 * l + 1] = 2.0 * std::sqrt(1.0 - delta) - 1.0;
  }
  // Accumulate in local arrays: writes through w could alias the coefficients, which
  // would keep the compiler from holding the lanes in registers and vectorizing.
  const double* __restrict pc = p.c;
  const double* __restrict pe = p.e;
  alignas(64) double acc[L][I];
  for (int l = 0; l < L; ++l)
    for (int j = 0; j < I; ++j) acc[l][j] = pc[D * I + j];
  for (int64_t d = D - 1; d >= 0; --d)
    for (int l = 0; l < L; ++l)
      for (int j = 0; j < I; ++j) acc[l][j] = acc[l][j] * u[l] + pc[d * I + j];
  double e[2 * L];
  for (int q = 0; q < 2 * L; ++q) e[q] = pe[De];
  for (int64_t d = De - 1; d >= 0; --d)
    for (int q = 0; q < 2 * L; ++q) e[q] = e[q] * s[q] + pe[d];
  for (int l = 0; l < L; ++l) {
    for (int j = 0; j < I; ++j) w[l][j + 1] = acc[l][j];
    w[l][0] = edge0[l] ? 0.0 : e[2 * l];
    w[l][W - 1] = e[2 * l + 1];
  }
}

// Weights and bases of points i0 .. i0+P-1 on both axes: lane 2q is point q's x, 2q+1
// its y.
template <int W, int P>
inline void point_stencils(const double* x, const double* y, int64_t i0, const Axis& ak,
                           const Axis& am, const Poly& p, int64_t* base, double (*w)[W]) {
  double c[2 * P], sc[2 * P];
  for (int q = 0; q < P; ++q) {
    c[2 * q] = x[i0 + q], sc[2 * q] = ak.scale;
    c[2 * q + 1] = y[i0 + q], sc[2 * q + 1] = am.scale;
  }
  stencils<W, 2 * P>(c, sc, p, base, w);
}

// One point's read from its weights and bases. C = 1 (real grid) or 2 (complex,
// interleaved re/im). The W rows of the patch go into C*W independent column
// accumulators (weights wk), summed last (weights wm): no dependent chain of adds.
template <int C, int W>
inline void patch_read(const double* grid, int64_t bk, int64_t bm, const double* wk,
                       const double* wm, int64_t nk, int64_t nm, double* out) {
  constexpr int CW = C * W;
  alignas(64) double col[CW];
  for (int q = 0; q < CW; ++q) col[q] = 0.0;
  const int64_t m0 = wrap(bm, nm), k0 = wrap(bk, nk);
  if (m0 + W <= nm) {
    for (int a = 0; a < W; ++a) {
      int64_t r = k0 + a;
      if (r >= nk) r -= nk;
      const double* g = grid + C * (r * nm + m0);
      const double f = wk[a];
      for (int q = 0; q < CW; ++q) col[q] += f * g[q];
    }
  } else {
    int64_t cols[W];
    for (int b = 0; b < W; ++b) cols[b] = wrap(bm + b, nm);
    for (int a = 0; a < W; ++a) {
      int64_t r = k0 + a;
      if (r >= nk) r -= nk;
      const double* row = grid + C * r * nm;
      const double f = wk[a];
      for (int b = 0; b < W; ++b)
        for (int c = 0; c < C; ++c) col[C * b + c] += f * row[C * cols[b] + c];
    }
  }
  double acc[C] = {};
  for (int b = 0; b < W; ++b)
    for (int c = 0; c < C; ++c) acc[c] += wm[b] * col[C * b + c];
  for (int c = 0; c < C; ++c) out[c] = acc[c];
}

constexpr int kBatch = 1;  // points whose weights are evaluated together (more spill registers)

// Points lo .. hi-1 of (x, y); point i's value goes to out[perm[i]] (perm null: out[i]).
template <int C, int W>
void read_points(const double* grid, const double* x, const double* y, const int32_t* perm,
                 double* out, int64_t lo, int64_t hi, const Axis& ak, const Axis& am,
                 const Poly& p) {
  int64_t base[2 * kBatch];
  alignas(64) double w[2 * kBatch][W];
  int64_t i = lo;
  for (; i + kBatch <= hi; i += kBatch) {
    point_stencils<W, kBatch>(x, y, i, ak, am, p, base, w);
    for (int q = 0; q < kBatch; ++q)
      patch_read<C, W>(grid, base[2 * q], base[2 * q + 1], w[2 * q], w[2 * q + 1], ak.n, am.n,
                       out + C * (perm ? perm[i + q] : i + q));
  }
  for (; i < hi; ++i) {
    point_stencils<W, 1>(x, y, i, ak, am, p, base, w);
    patch_read<C, W>(grid, base[0], base[1], w[0], w[1], ak.n, am.n,
                     out + C * (perm ? perm[i] : i));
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
      double u, delta;
      const int64_t bk = wrap(base_of<W>(x[i], ak.scale, &u, &delta), ak.n);
      const int64_t bm = wrap(base_of<W>(y[i], am.scale, &u, &delta), am.n);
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

template <int C, int W>
void read(ffi::ThreadPool& pool, const double* grid, const double* x, const double* y,
          double* out, int64_t npts, const Axis& ak, const Axis& am, const Poly& p) {
  Order order;
  const bool sorted = tile_order<W>(pool, x, y, npts, ak, am, order);
  const double* xs = sorted ? order.xs.data() : x;
  const double* ys = sorted ? order.ys.data() : y;
  const int32_t* perm = sorted ? order.perm.data() : nullptr;
  const int64_t ntasks = (npts + kReadChunk - 1) / kReadChunk;
  parallel_for(pool, ntasks, [&](int64_t t) {
    const int64_t lo = t * kReadChunk, hi = std::min(npts, lo + kReadChunk);
    read_points<C, W>(grid, xs, ys, perm, out, lo, hi, ak, am, p);
  });
}

// One chunk's band of grid rows: un-wrapped rows [lo, lo + len), or the whole grid
// (full) when the chunk's stencils span it.
struct Band {
  int64_t lo = 0, len = 0;
  bool full = false;
  std::vector<double> data;
};

template <int C, int W>
void spread(ffi::ThreadPool& pool, const double* vals, const double* x, const double* y,
            double* grid, int64_t npts, const Axis& ak, const Axis& am, const Poly& p) {
  const int64_t nk = ak.n, nm = am.n;
  Order order;
  const bool sorted = tile_order<W>(pool, x, y, npts, ak, am, order);
  if (sorted) x = order.xs.data(), y = order.ys.data();
  const int32_t* perm = sorted ? order.perm.data() : nullptr;
  const int64_t nchunks = std::max<int64_t>(1, std::min(kSpreadChunks, npts));
  const int64_t per = (npts + nchunks - 1) / nchunks;
  std::vector<Band> bands(nchunks);
  parallel_for(pool, nchunks, [&](int64_t c) {
    const int64_t lo = c * per, hi = std::min(npts, lo + per);
    Band& band = bands[c];
    if (lo >= hi) return;
    int64_t kmin = INT64_MAX, kmax = INT64_MIN;
    for (int64_t i = lo; i < hi; ++i) {
      double u, delta;
      const int64_t bk = base_of<W>(x[i], ak.scale, &u, &delta);
      kmin = std::min(kmin, bk);
      kmax = std::max(kmax, bk);
    }
    band.full = kmax + W - kmin >= nk;
    band.lo = band.full ? 0 : kmin;
    band.len = band.full ? nk : kmax + W - kmin;
    band.data.assign(static_cast<size_t>(C * band.len * nm), 0.0);
    int64_t base[2 * kBatch];
    alignas(64) double w[2 * kBatch][W];
    auto one = [&](int64_t i, int64_t bk, int64_t bm, const double* wk, const double* wm) {
      constexpr int CW = C * W;
      alignas(64) double wv[CW];
      // The point's column profile wm[b] * v, then one contiguous add per row.
      for (int b = 0; b < W; ++b)
        for (int cc = 0; cc < C; ++cc) wv[C * b + cc] = wm[b] * vals[C * (perm ? perm[i] : i) + cc];
      const int64_t m0 = wrap(bm, nm);
      const int64_t k0 = band.full ? wrap(bk, nk) : bk - band.lo;
      if (m0 + W <= nm) {
        for (int a = 0; a < W; ++a) {
          int64_t r = k0 + a;
          if (band.full && r >= nk) r -= nk;
          double* g = band.data.data() + C * (r * nm + m0);
          const double f = wk[a];
          for (int q = 0; q < CW; ++q) g[q] += f * wv[q];
        }
      } else {
        int64_t cols[W];
        for (int b = 0; b < W; ++b) cols[b] = wrap(bm + b, nm);
        for (int a = 0; a < W; ++a) {
          int64_t r = k0 + a;
          if (band.full && r >= nk) r -= nk;
          double* row = band.data.data() + C * r * nm;
          const double f = wk[a];
          for (int b = 0; b < W; ++b)
            for (int cc = 0; cc < C; ++cc) row[C * cols[b] + cc] += f * wv[C * b + cc];
        }
      }
    };
    int64_t i = lo;
    for (; i + kBatch <= hi; i += kBatch) {
      point_stencils<W, kBatch>(x, y, i, ak, am, p, base, w);
      for (int q = 0; q < kBatch; ++q)
        one(i + q, base[2 * q], base[2 * q + 1], w[2 * q], w[2 * q + 1]);
    }
    for (; i < hi; ++i) {
      point_stencils<W, 1>(x, y, i, ak, am, p, base, w);
      one(i, base[0], base[1], w[0], w[1]);
    }
  });
  // Bands onto the grid, row blocks in parallel, chunks in order within each row.
  constexpr int64_t kRows = 8;
  const int64_t nblocks = (nk + kRows - 1) / kRows;
  parallel_for(pool, nblocks, [&](int64_t blk) {
    const int64_t r0 = blk * kRows, r1 = std::min(nk, r0 + kRows);
    for (int64_t r = r0; r < r1; ++r) {
      double* out = grid + C * r * nm;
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
        const double* src = band.data.data() + C * local * nm;
        for (int64_t j = 0; j < C * nm; ++j) out[j] += src[j];
      }
    }
  });
}

// Call f(std::integral_constant<int, W>) for the stencil widths jht uses.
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

ffi::Error check(int64_t W, int64_t nk, int64_t nm, const ffi::Buffer<ffi::F64, 2>& coef,
                 const ffi::Buffer<ffi::F64, 1>& edge) {
  if (nk < W || nm < W) return ffi::Error::InvalidArgument("grid smaller than the stencil");
  int64_t D = 0, De = 0;
  if (!kernel_degrees(W, &D, &De))
    return ffi::Error::InvalidArgument("stencil width must be 6, 8, 10, 12, 14 or 16");
  if (coef.dimensions()[0] != D + 1 || coef.dimensions()[1] != W - 2 ||
      edge.dimensions()[0] != De + 1)
    return ffi::Error::InvalidArgument("kernel coefficients do not match jht_kernel_degrees");
  return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error ReadImpl(ffi::ThreadPool pool, ffi::Buffer<T, 2> grid, ffi::Buffer<ffi::F64, 1> x,
                    ffi::Buffer<ffi::F64, 1> y, ffi::Buffer<ffi::F64, 2> coef,
                    ffi::Buffer<ffi::F64, 1> edge, ffi::ResultBuffer<T, 1> out, int64_t W,
                    double scale_k, double scale_m) {
  const int64_t nk = grid.dimensions()[0], nm = grid.dimensions()[1];
  if (auto e = check(W, nk, nm, coef, edge); e.failure()) return e;
  const Poly p{coef.typed_data(), edge.typed_data()};
  const int64_t npts = x.dimensions()[0];
  const Axis ak{nk, scale_k}, am{nm, scale_m};
  constexpr int C = T == ffi::C128 ? 2 : 1;
  return with_width(W, [&](auto w) {
    read<C, decltype(w)::value>(pool, reinterpret_cast<const double*>(grid.typed_data()),
                                x.typed_data(), y.typed_data(),
                                reinterpret_cast<double*>(out->typed_data()), npts, ak, am, p);
  });
}

template <ffi::DataType T>
ffi::Error SpreadImpl(ffi::ThreadPool pool, ffi::Buffer<T, 1> vals, ffi::Buffer<ffi::F64, 1> x,
                      ffi::Buffer<ffi::F64, 1> y, ffi::Buffer<ffi::F64, 2> coef,
                      ffi::Buffer<ffi::F64, 1> edge, ffi::ResultBuffer<T, 2> grid, int64_t W,
                      double scale_k, double scale_m) {
  const int64_t nk = grid->dimensions()[0], nm = grid->dimensions()[1];
  if (auto e = check(W, nk, nm, coef, edge); e.failure()) return e;
  const Poly p{coef.typed_data(), edge.typed_data()};
  const int64_t npts = x.dimensions()[0];
  const Axis ak{nk, scale_k}, am{nm, scale_m};
  constexpr int C = T == ffi::C128 ? 2 : 1;
  return with_width(W, [&](auto w) {
    spread<C, decltype(w)::value>(pool, reinterpret_cast<const double*>(vals.typed_data()),
                                  x.typed_data(), y.typed_data(),
                                  reinterpret_cast<double*>(grid->typed_data()), npts, ak, am, p);
  });
}

template <ffi::DataType T>
auto read_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .template Arg<ffi::Buffer<T, 2>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 2>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Ret<ffi::Buffer<T, 1>>()
      .template Attr<int64_t>("W")
      .template Attr<double>("scale_k")
      .template Attr<double>("scale_m");
}

template <ffi::DataType T>
auto spread_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .template Arg<ffi::Buffer<T, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 2>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Ret<ffi::Buffer<T, 2>>()
      .template Attr<int64_t>("W")
      .template Attr<double>("scale_k")
      .template Attr<double>("scale_m");
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_read_f64, ReadImpl<ffi::F64>, read_binding<ffi::F64>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_read_c128, ReadImpl<ffi::C128>, read_binding<ffi::C128>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_spread_f64, SpreadImpl<ffi::F64>, spread_binding<ffi::F64>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_spread_c128, SpreadImpl<ffi::C128>,
                              spread_binding<ffi::C128>());

// Polynomial degrees of the kernel at stencil width W (interior taps, edge taps), for
// jht to fit at; 0 on success, -1 for an unsupported width.
extern "C" int jht_kernel_degrees(int64_t W, int64_t* D, int64_t* De) {
  return kernel_degrees(W, D, De) ? 0 : -1;
}
