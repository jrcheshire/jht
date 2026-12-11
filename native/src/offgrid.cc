// Native CPU kernels for jht's off-grid stencil: the read (interpolation of the
// oversampled grid at points) and its exact transpose (the spread), registered with
// XLA through the FFI. They compute what jht._nufft._interp_points / _spread_points
// compute: the same stencil base, ceil(x * n / 2pi) - W/2, and the ES kernel
// psi(t) = exp(beta (sqrt(1 - (2t/W)^2) - 1)) as a per-tap polynomial that jht fits to
// it (jht._native._kernel_poly), summed in a different order; results agree with the
// JAX path to rounding.
//
// Work runs on XLA's intra-op thread pool. The spread is deterministic: points are
// cut into a fixed number of contiguous chunks, each chunk accumulates into its own
// band of grid rows, and the bands are added onto the grid in chunk order.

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
  double beta;
};

// Piecewise-polynomial ES kernel: tap j's weight at fractional offset u in (-1, 1] is
// sum_d c[d * W + j] u^d, (D + 1, W) coefficients fitted by jht to the exact kernel.
struct Poly {
  const double* c;
  int64_t D;
};

// Stencil base (un-wrapped) at coordinate c: ceil(c * n / 2pi) - W/2, from the one
// correctly rounded product jht uses; and u = 2 (xi - ceil(xi)) + 1.
template <int W>
inline int64_t base_of(double c, const Axis& ax, double* u) {
#pragma clang fp contract(off)
  const double xi = c * ax.scale;
  const double up = std::ceil(xi);
  *u = 2.0 * (xi - up) + 1.0;
  return static_cast<int64_t>(up) - W / 2;
}

// The exact ES kernel at offset t, as jht._nufft._es_kernel (support edge excluded).
template <int W>
inline double es_exact(double t, double beta) {
#pragma clang fp contract(off)
  const double z = 2.0 * t / static_cast<double>(W);
  const double z2 = z * z;
  if (!(z2 < 1.0)) return 0.0;
  return std::exp(beta * (std::sqrt(1.0 - z2) - 1.0));
}

// The W kernel weights at coordinate c; returns the base. Interior taps by Horner
// across the taps; the two edge taps, which hold the support edge's square-root
// singularity, exactly.
template <int W>
inline int64_t stencil(double c, const Axis& ax, const Poly& p, double* w) {
  double u;
  const int64_t base = base_of<W>(c, ax, &u);
  const double* top = p.c + p.D * W;
  for (int j = 0; j < W; ++j) w[j] = top[j];
  for (int64_t d = p.D - 1; d >= 0; --d) {
    const double* cd = p.c + d * W;
    for (int j = 0; j < W; ++j) w[j] = w[j] * u + cd[j];
  }
  const double first = c * ax.scale - static_cast<double>(base);  // t of tap 0
  w[0] = es_exact<W>(first, ax.beta);
  w[W - 1] = es_exact<W>(first - static_cast<double>(W - 1), ax.beta);
  return base;
}

// C = 1 (real grid) or 2 (complex, interleaved re/im). Per point, the W rows of the
// patch are added into C*W independent column accumulators (weights wk) and the
// columns summed last (weights wm): no dependent chain of adds, so the loop vectorizes.
template <int C, int W>
void read_points(const double* grid, const double* x, const double* y, double* out,
                 int64_t lo, int64_t hi, const Axis& ak, const Axis& am, const Poly& p) {
  constexpr int CW = C * W;
  alignas(64) double wk[W], wm[W], col[CW];
  int64_t cols[W];
  for (int64_t i = lo; i < hi; ++i) {
    const int64_t bk = stencil<W>(x[i], ak, p, wk);
    const int64_t bm = stencil<W>(y[i], am, p, wm);
    const int64_t m0 = wrap(bm, am.n);
    const bool contiguous = m0 + W <= am.n;
    if (!contiguous)
      for (int b = 0; b < W; ++b) cols[b] = wrap(bm + b, am.n);
    for (int q = 0; q < CW; ++q) col[q] = 0.0;
    const int64_t k0 = wrap(bk, ak.n);
    for (int a = 0; a < W; ++a) {
      int64_t r = k0 + a;
      if (r >= ak.n) r -= ak.n;
      const double* row = grid + C * r * am.n;
      const double f = wk[a];
      if (contiguous) {
        const double* g = row + C * m0;
        for (int q = 0; q < CW; ++q) col[q] += f * g[q];
      } else {
        for (int b = 0; b < W; ++b)
          for (int c = 0; c < C; ++c) col[C * b + c] += f * row[C * cols[b] + c];
      }
    }
    double acc[C] = {};
    for (int b = 0; b < W; ++b)
      for (int c = 0; c < C; ++c) acc[c] += wm[b] * col[C * b + c];
    for (int c = 0; c < C; ++c) out[C * i + c] = acc[c];
  }
}

template <int C, int W>
void read(ffi::ThreadPool& pool, const double* grid, const double* x, const double* y,
          double* out, int64_t npts, const Axis& ak, const Axis& am, const Poly& p) {
  const int64_t ntasks = (npts + kReadChunk - 1) / kReadChunk;
  parallel_for(pool, ntasks, [&](int64_t t) {
    const int64_t lo = t * kReadChunk, hi = std::min(npts, lo + kReadChunk);
    read_points<C, W>(grid, x, y, out, lo, hi, ak, am, p);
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
  const int64_t nchunks = std::max<int64_t>(1, std::min(kSpreadChunks, npts));
  const int64_t per = (npts + nchunks - 1) / nchunks;
  std::vector<Band> bands(nchunks);
  parallel_for(pool, nchunks, [&](int64_t c) {
    const int64_t lo = c * per, hi = std::min(npts, lo + per);
    Band& band = bands[c];
    if (lo >= hi) return;
    int64_t kmin = INT64_MAX, kmax = INT64_MIN;
    for (int64_t i = lo; i < hi; ++i) {
      double u;
      const int64_t bk = base_of<W>(x[i], ak, &u);
      kmin = std::min(kmin, bk);
      kmax = std::max(kmax, bk);
    }
    band.full = kmax + W - kmin >= nk;
    band.lo = band.full ? 0 : kmin;
    band.len = band.full ? nk : kmax + W - kmin;
    band.data.assign(static_cast<size_t>(C * band.len * nm), 0.0);
    constexpr int CW = C * W;
    alignas(64) double wk[W], wm[W], wv[CW];
    int64_t cols[W];
    for (int64_t i = lo; i < hi; ++i) {
      const int64_t bk = stencil<W>(x[i], ak, p, wk);
      const int64_t bm = stencil<W>(y[i], am, p, wm);
      const int64_t m0 = wrap(bm, nm);
      const bool contiguous = m0 + W <= nm;
      if (!contiguous)
        for (int b = 0; b < W; ++b) cols[b] = wrap(bm + b, nm);
      // The point's column profile wm[b] * v, then one contiguous add per row.
      for (int b = 0; b < W; ++b)
        for (int cc = 0; cc < C; ++cc) wv[C * b + cc] = wm[b] * vals[C * i + cc];
      const int64_t k0 = band.full ? wrap(bk, nk) : bk - band.lo;
      for (int a = 0; a < W; ++a) {
        int64_t r = k0 + a;
        if (band.full && r >= nk) r -= nk;
        double* row = band.data.data() + C * r * nm;
        const double f = wk[a];
        if (contiguous) {
          double* g = row + C * m0;
          for (int q = 0; q < CW; ++q) g[q] += f * wv[q];
        } else {
          for (int b = 0; b < W; ++b)
            for (int cc = 0; cc < C; ++cc) row[C * cols[b] + cc] += f * wv[C * b + cc];
        }
      }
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

ffi::Error check(int64_t W, int64_t nk, int64_t nm, const ffi::Buffer<ffi::F64, 2>& coef) {
  if (nk < W || nm < W) return ffi::Error::InvalidArgument("grid smaller than the stencil");
  if (coef.dimensions()[1] != W || coef.dimensions()[0] < 1)
    return ffi::Error::InvalidArgument("kernel coefficients must be (D + 1, W)");
  return ffi::Error::Success();
}

template <ffi::DataType T>
ffi::Error ReadImpl(ffi::ThreadPool pool, ffi::Buffer<T, 2> grid, ffi::Buffer<ffi::F64, 1> x,
                    ffi::Buffer<ffi::F64, 1> y, ffi::Buffer<ffi::F64, 2> coef,
                    ffi::ResultBuffer<T, 1> out, int64_t W,
                    double scale_k, double scale_m, double beta_k, double beta_m) {
  const int64_t nk = grid.dimensions()[0], nm = grid.dimensions()[1];
  if (auto e = check(W, nk, nm, coef); e.failure()) return e;
  const Poly p{coef.typed_data(), coef.dimensions()[0] - 1};
  const int64_t npts = x.dimensions()[0];
  const Axis ak{nk, scale_k, beta_k}, am{nm, scale_m, beta_m};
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
                      ffi::ResultBuffer<T, 2> grid, int64_t W,
                      double scale_k, double scale_m, double beta_k, double beta_m) {
  const int64_t nk = grid->dimensions()[0], nm = grid->dimensions()[1];
  if (auto e = check(W, nk, nm, coef); e.failure()) return e;
  const Poly p{coef.typed_data(), coef.dimensions()[0] - 1};
  const int64_t npts = x.dimensions()[0];
  const Axis ak{nk, scale_k, beta_k}, am{nm, scale_m, beta_m};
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
      .template Ret<ffi::Buffer<T, 1>>()
      .template Attr<int64_t>("W")
      .template Attr<double>("scale_k")
      .template Attr<double>("scale_m")
      .template Attr<double>("beta_k")
      .template Attr<double>("beta_m");
}

template <ffi::DataType T>
auto spread_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .template Arg<ffi::Buffer<T, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 2>>()
      .template Ret<ffi::Buffer<T, 2>>()
      .template Attr<int64_t>("W")
      .template Attr<double>("scale_k")
      .template Attr<double>("scale_m")
      .template Attr<double>("beta_k")
      .template Attr<double>("beta_m");
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_read_f64, ReadImpl<ffi::F64>, read_binding<ffi::F64>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_read_c128, ReadImpl<ffi::C128>, read_binding<ffi::C128>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_spread_f64, SpreadImpl<ffi::F64>, spread_binding<ffi::F64>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_spread_c128, SpreadImpl<ffi::C128>,
                              spread_binding<ffi::C128>());
