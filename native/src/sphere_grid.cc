// Native CPU grid stage of jht's off-grid transforms: the half-grid Legendre output <-> the
// windowed oversampled NUFFT grid (the native counterpart of jht.offgrid._legs_to_grid /
// _grid_to_legs).
//
// Synthesis input L (B, nch, 2, M, T) complex: the half-grid contraction's output at the
// north Clenshaw-Curtis rings t < T (ns rings on [0, pi], the equator last when ns is odd),
// per channel (nch = 1 for spin 0; +s, -s for spin s > 0) the north values and the south sums;
// M = lmax + 1. The grid's m rows r: m = r (spin 0, r <= lmax), or m = r - lmax (spin s, the
// m < 0 rows from the -s channel at |m|, conjugated). Per m row:
//   C(i) = L[c, 0, |m|, i] for i < T, (-1)^|m| L[c, 1, |m|, ns - 1 - i] for T <= i < ns
//   D(i) = C(i) for i < ns, D(ns + j) = sgn C(ns - 2 - j) for j < ns - 2, sgn = (-1)^(|m| + s)
//     (the double-Fourier-sphere extension, period nd = 2 ns - 2)
//   X = FFT_nd(D) ts rs[r] (deconvolution: ts per theta mode in FFT order, rs per row)
//   U(a) = sum_k X(k) e^{2 pi i k a / nk}, |k| < nd / 2 zero-padded to the period nk
//   grid[j, col(m)] = U((k0 + j) mod nk), j < nr (the window of rows)
// then per grid row: the columns no m maps to set to zero, and an unnormalized inverse FFT of
// length nm, in place: complex (spin s; col(m) = m mod nm) or real (spin 0; FFTPACK
// halfcomplex order, m = 0 at 0 (its real part), m >= 1 at 2m - 1 and 2m).
//
// The adjoint is the exact transpose in the pairing Re sum conj(x) y: per grid row a forward
// FFT (real for spin 0, the m >= 1 values doubled), per m row the window added onto the period,
// FFT_nk, the |k| < nd / 2 band times ts rs[r], an unnormalized inverse FFT_nd, the DFS fold,
// and the north / south split (the south values times (-1)^|m|, zero at the equator slot; the
// -s channel's m = 0 entries zero).
//
// Work: the synthesis writes the theta pass's values straight into the grid rows' m slots
// (no intermediate), the adjoint stages the rows' m values in a (B, R, nr) buffer. Tasks are
// blocks of kRowBlock m rows or grid rows on XLA's pool; each output element is written by one
// task, so results do not depend on the thread count. The synthesis's theta pass and the
// adjoint's phi pass write a few entries in every row of the grid / staging buffer per task,
// so both are first touched in contiguous chunks beforehand (jht_native::first_touch). FFTs: pocketfft, one plan per (length,
// kind), cached for the process.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#define POCKETFFT_NO_MULTITHREADING
#include "pocketfft_hdronly.h"
#include "pool.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

using cplx = std::complex<double>;
using jht_native::parallel_for;
using pocketfft::detail::cmplx;
using pocketfft::detail::pocketfft_c;
using pocketfft::detail::pocketfft_r;

constexpr int64_t kRowBlock = 8;

// --------------------------------------------------------------------------- //
// FFT plans, cached for the process (immutable once built, shared by all threads)
// --------------------------------------------------------------------------- //
std::mutex g_plan_mutex;
std::map<int64_t, std::shared_ptr<const pocketfft_c<double>>> g_cplans;
std::map<int64_t, std::shared_ptr<const pocketfft_r<double>>> g_rplans;

// A plan, shared with the cache: the caller holds it for its call, so it outlives a
// clear_grid_plans() meanwhile.
std::shared_ptr<const pocketfft_c<double>> cplan(int64_t n) {
  std::lock_guard<std::mutex> lock(g_plan_mutex);
  auto& p = g_cplans[n];
  if (!p) p = std::make_shared<const pocketfft_c<double>>(n);
  return p;
}

std::shared_ptr<const pocketfft_r<double>> rplan(int64_t n) {
  std::lock_guard<std::mutex> lock(g_plan_mutex);
  auto& p = g_rplans[n];
  if (!p) p = std::make_shared<const pocketfft_r<double>>(n);
  return p;
}

inline void cfft(const pocketfft_c<double>& p, cplx* a, bool forward) {
  p.exec(reinterpret_cast<cmplx<double>*>(a), 1.0, forward);
}

// --------------------------------------------------------------------------- //
// geometry
// --------------------------------------------------------------------------- //
struct Geom {
  int64_t B, nch, M, T, lmax, spin, ns, nd, nk, k0, nr, nm, R;
  // L element (b, c, half, mu, t), complex index
  int64_t l(int64_t b, int64_t c, int64_t half, int64_t mu, int64_t t) const {
    return (((b * nch + c) * 2 + half) * M + mu) * T + t;
  }
  int64_t m_of(int64_t r) const { return spin == 0 ? r : r - lmax; }
  // stored grid column of m (complex grids)
  int64_t col(int64_t m) const { return m >= 0 ? m : nm + m; }
  // the period row of window row j
  int64_t prow(int64_t j) const {
    int64_t a = (k0 + j) % nk;
    return a < 0 ? a + nk : a;
  }
};

ffi::Error make_geom(int64_t B, int64_t nch, int64_t M, int64_t T, int64_t spin, int64_t ns,
                     int64_t nk, int64_t k0, int64_t nr, int64_t nm, int64_t nts, int64_t nrs,
                     Geom* g) {
  const int64_t lmax = M - 1, nd = 2 * ns - 2, R = spin == 0 ? M : 2 * M - 1;
  if (spin < 0 || spin > 3 || nch != (spin == 0 ? 1 : 2))
    return ffi::Error::InvalidArgument("spin must be 0..3 with 1 (spin 0) or 2 channels");
  if (T != (ns + 1) / 2 || ns < 3)
    return ffi::Error::InvalidArgument("T must be the (ns + 1) / 2 north rings");
  if (nk < nd || nk % 2 || nd % 2 || nm < 2 * lmax + 2 || nm % 2 || nr < 1)
    return ffi::Error::InvalidArgument("grid too small for the modes");
  if (nts != nd || nrs != R)
    return ffi::Error::InvalidArgument("deconvolution tables must have nd / R entries");
  *g = Geom{B, nch, M, T, lmax, spin, ns, nd, nk, k0, nr, nm, R};
  return ffi::Error::Success();
}

// The m row r's DFS-extended column D (nd) from the Legendre output of batch b.
void dfs_column(const Geom& g, const cplx* L, int64_t b, int64_t r, cplx* D) {
  const int64_t m = g.m_of(r), mu = m < 0 ? -m : m, c = m < 0 ? 1 : 0;
  const bool cj = m < 0;
  const double pm = (mu & 1) ? -1.0 : 1.0;
  const double sgn = ((mu + g.spin) & 1) ? -1.0 : 1.0;
  const cplx* north = L + g.l(b, c, 0, mu, 0);
  const cplx* south = L + g.l(b, c, 1, mu, 0);
  for (int64_t i = 0; i < g.ns; ++i) {
    cplx v = i < g.T ? north[i] : pm * south[g.ns - 1 - i];
    D[i] = cj ? std::conj(v) : v;
  }
  for (int64_t j = 0; j < g.ns - 2; ++j) D[g.ns + j] = sgn * D[g.ns - 2 - j];
}

// Transpose of dfs_column: the cotangent Dp (nd) of row r onto the output legs V (zero-filled
// slots of this row written by the caller's task only).
void dfs_column_adjoint(const Geom& g, const cplx* Dp, int64_t b, int64_t r, cplx* V) {
  const int64_t m = g.m_of(r), mu = m < 0 ? -m : m, c = m < 0 ? 1 : 0;
  const bool cj = m < 0;
  const double pm = (mu & 1) ? -1.0 : 1.0;
  const double sgn = ((mu + g.spin) & 1) ? -1.0 : 1.0;
  cplx* north = V + g.l(b, c, 0, mu, 0);
  cplx* south = V + g.l(b, c, 1, mu, 0);
  for (int64_t i = 0; i < g.ns; ++i) {
    cplx v = Dp[i];
    if (i >= 1 && i <= g.ns - 2) v += sgn * Dp[g.nd - i];
    if (cj) v = std::conj(v);
    if (i < g.T) north[i] = v;
    else south[g.ns - 1 - i] = pm * v;
  }
  if (g.ns % 2) south[g.T - 1] = 0.0;  // the equator has no south mirror
}

// --------------------------------------------------------------------------- //
// synthesis
// --------------------------------------------------------------------------- //
// Theta pass of rows [r0, r1) of batch b into the grid's m slots. U: (r1 - r0) x nk buffer.
template <bool REAL>
void theta_rows(const Geom& g, const cplx* L, const double* ts, const double* rs, int64_t b,
                int64_t r0, int64_t r1, double* grid, std::vector<cplx>& U,
                std::vector<cplx>& D, const pocketfft_c<double>& pd,
                const pocketfft_c<double>& pk) {
  const int64_t h = g.nd / 2;
  for (int64_t r = r0; r < r1; ++r) {
    dfs_column(g, L, b, r, D.data());
    cfft(pd, D.data(), true);
    cplx* u = U.data() + (r - r0) * g.nk;
    const double s = rs[r];
    for (int64_t k = 0; k < h; ++k) u[k] = D[k] * (ts[k] * s);
    std::fill(u + h, u + g.nk - h, cplx(0.0, 0.0));
    for (int64_t k = h; k < g.nd; ++k) u[g.nk - g.nd + k] = D[k] * (ts[k] * s);
    cfft(pk, u, false);
  }
  constexpr int64_t C = REAL ? 1 : 2;
  const int64_t row_len = C * g.nm;
  double* gb = grid + b * g.nr * row_len;
  for (int64_t j = 0; j < g.nr; ++j) {
    const int64_t a = g.prow(j);
    double* row = gb + j * row_len;
    for (int64_t r = r0; r < r1; ++r) {
      const cplx v = U[(r - r0) * g.nk + a];
      const int64_t m = g.m_of(r);
      if (REAL) {
        if (m == 0) {
          row[0] = v.real();
        } else {
          row[2 * m - 1] = v.real();
          row[2 * m] = v.imag();
        }
      } else {
        const int64_t q = 2 * g.col(m);
        row[q] = v.real();
        row[q + 1] = v.imag();
      }
    }
  }
}

template <bool REAL>
void synth(ffi::ThreadPool& pool, const Geom& g, const cplx* L, const double* ts,
           const double* rs, double* grid) {
  const auto pd_held = cplan(g.nd), pk_held = cplan(g.nk);
  const auto &pd = *pd_held, &pk = *pk_held;
  const int64_t nrb = (g.R + kRowBlock - 1) / kRowBlock;
  parallel_for(pool, g.B * nrb, [&](int64_t task) {
    const int64_t b = task / nrb, r0 = (task % nrb) * kRowBlock;
    const int64_t r1 = std::min(g.R, r0 + kRowBlock);
    std::vector<cplx> U((r1 - r0) * g.nk), D(g.nd);
    theta_rows<REAL>(g, L, ts, rs, b, r0, r1, grid, U, D, pd, pk);
  });
  // phi pass: per grid row, the gap zeroed and the inverse FFT in place
  const auto pr_held = REAL ? rplan(g.nm) : nullptr;
  const auto pc_held = REAL ? nullptr : cplan(g.nm);
  const auto* pr = pr_held.get();
  const auto* pc = pc_held.get();
  const int64_t nb = (g.nr + kRowBlock - 1) / kRowBlock;
  parallel_for(pool, g.B * nb, [&](int64_t task) {
    const int64_t b = task / nb, j0 = (task % nb) * kRowBlock;
    const int64_t j1 = std::min(g.nr, j0 + kRowBlock);
    for (int64_t j = j0; j < j1; ++j) {
      if (REAL) {
        double* row = grid + (b * g.nr + j) * g.nm;
        std::fill(row + 2 * g.lmax + 1, row + g.nm, 0.0);
        pr->exec(row, 1.0, false);
      } else {
        cplx* row = reinterpret_cast<cplx*>(grid) + (b * g.nr + j) * g.nm;
        std::fill(row + g.lmax + 1, row + g.nm - g.lmax, cplx(0.0, 0.0));
        cfft(*pc, row, false);
      }
    }
  });
}

// --------------------------------------------------------------------------- //
// adjoint
// --------------------------------------------------------------------------- //
template <bool REAL>
void adjoint(ffi::ThreadPool& pool, const Geom& g, const double* grid, const double* ts,
             const double* rs, cplx* V) {
  // phi pass: per grid row, the forward FFT; the m values staged as Z (B, R, nr)
  // every entry is written below: allocated uninitialized (value-initializing would zero it on
  // one thread) and first touched in parallel
  const int64_t nz = g.B * g.R * g.nr;
  std::unique_ptr<double[]> zbuf(new double[2 * nz]);
  cplx* const Z = reinterpret_cast<cplx*>(zbuf.get());
  jht_native::first_touch(pool, Z, nz * int64_t{sizeof(cplx)});
  const auto pr_held = REAL ? rplan(g.nm) : nullptr;
  const auto pc_held = REAL ? nullptr : cplan(g.nm);
  const auto* pr = pr_held.get();
  const auto* pc = pc_held.get();
  const auto pk_held = cplan(g.nk), pd_held = cplan(g.nd);
  const auto &pk = *pk_held, &pd = *pd_held;
  const int64_t nb = (g.nr + kRowBlock - 1) / kRowBlock;
  parallel_for(pool, g.B * nb, [&](int64_t task) {
    const int64_t b = task / nb, j0 = (task % nb) * kRowBlock;
    const int64_t j1 = std::min(g.nr, j0 + kRowBlock);
    std::vector<double> buf(2 * g.nm);
    for (int64_t j = j0; j < j1; ++j) {
      cplx* zb = Z + b * g.R * g.nr + j;
      if (REAL) {
        const double* row = grid + (b * g.nr + j) * g.nm;
        std::copy(row, row + g.nm, buf.data());
        pr->exec(buf.data(), 1.0, true);
        zb[0] = cplx(buf[0], 0.0);
        for (int64_t m = 1; m <= g.lmax; ++m)
          zb[m * g.nr] = 2.0 * cplx(buf[2 * m - 1], buf[2 * m]);
      } else {
        const double* row = grid + 2 * (b * g.nr + j) * g.nm;
        std::copy(row, row + 2 * g.nm, buf.data());
        cplx* c = reinterpret_cast<cplx*>(buf.data());
        cfft(*pc, c, true);
        for (int64_t r = 0; r < g.R; ++r) zb[r * g.nr] = c[g.col(g.m_of(r))];
      }
    }
  });
  // theta pass: per m row, the window folded onto the period, FFT_nk, band, inverse FFT_nd
  const int64_t nrb = (g.R + kRowBlock - 1) / kRowBlock;
  const int64_t h = g.nd / 2;
  parallel_for(pool, g.B * nrb, [&](int64_t task) {
    const int64_t b = task / nrb, r0 = (task % nrb) * kRowBlock;
    const int64_t r1 = std::min(g.R, r0 + kRowBlock);
    std::vector<cplx> P(g.nk), D(g.nd);
    for (int64_t r = r0; r < r1; ++r) {
      const cplx* z = Z + (b * g.R + r) * g.nr;
      std::fill(P.begin(), P.end(), cplx(0.0, 0.0));
      for (int64_t j = 0; j < g.nr; ++j) P[g.prow(j)] += z[j];
      cfft(pk, P.data(), true);
      const double s = rs[r];
      for (int64_t k = 0; k < h; ++k) D[k] = P[k] * (ts[k] * s);
      for (int64_t k = h; k < g.nd; ++k) D[k] = P[g.nk - g.nd + k] * (ts[k] * s);
      cfft(pd, D.data(), false);
      dfs_column_adjoint(g, D.data(), b, r, V);
    }
    if (g.spin != 0 && r0 <= g.lmax && g.lmax < r1) {  // the -s channel's m = 0: zero
      std::fill(V + g.l(b, 1, 0, 0, 0), V + g.l(b, 1, 0, 0, 0) + g.T, cplx(0.0, 0.0));
      std::fill(V + g.l(b, 1, 1, 0, 0), V + g.l(b, 1, 1, 0, 0) + g.T, cplx(0.0, 0.0));
    }
  });
}

// --------------------------------------------------------------------------- //
// FFI
// --------------------------------------------------------------------------- //
template <ffi::DataType DT>
ffi::Error SynthImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::C128, 5> legs,
                     ffi::Buffer<ffi::F64, 1> ts, ffi::Buffer<ffi::F64, 1> rs,
                     ffi::ResultBuffer<DT, 3> grid, int64_t spin, int64_t ns, int64_t nk,
                     int64_t k0, int64_t nm) {
  return jht_native::guarded([&]() -> ffi::Error {
  const auto ld = legs.dimensions(), gd = grid->dimensions();
  Geom g;
  if (auto e = make_geom(ld[0], ld[1], ld[3], ld[4], spin, ns, nk, k0, gd[1], nm,
                         ts.dimensions()[0], rs.dimensions()[0], &g);
      e.failure())
    return e;
  if (ld[2] != 2 || gd[0] != g.B || gd[2] != nm)
    return ffi::Error::InvalidArgument("grid / legs shapes do not match");
  if ((DT == ffi::F64) != (spin == 0))
    return ffi::Error::InvalidArgument("the spin-0 grid is real, spin s complex");
  const auto* L = reinterpret_cast<const cplx*>(legs.typed_data());
  auto* out = reinterpret_cast<double*>(grid->typed_data());
  jht_native::first_touch(pool, out, gd[0] * gd[1] * gd[2] * int64_t{DT == ffi::F64 ? 8 : 16});
  synth<DT == ffi::F64>(pool, g, L, ts.typed_data(), rs.typed_data(), out);
  return ffi::Error::Success();
  });
}

template <ffi::DataType DT>
ffi::Error AdjointImpl(ffi::ThreadPool pool, ffi::Buffer<DT, 3> grid,
                       ffi::Buffer<ffi::F64, 1> ts, ffi::Buffer<ffi::F64, 1> rs,
                       ffi::ResultBuffer<ffi::C128, 5> legs, int64_t spin, int64_t ns,
                       int64_t nk, int64_t k0, int64_t nm) {
  return jht_native::guarded([&]() -> ffi::Error {
  const auto ld = legs->dimensions(), gd = grid.dimensions();
  Geom g;
  if (auto e = make_geom(ld[0], ld[1], ld[3], ld[4], spin, ns, nk, k0, gd[1], nm,
                         ts.dimensions()[0], rs.dimensions()[0], &g);
      e.failure())
    return e;
  if (ld[2] != 2 || gd[0] != g.B || gd[2] != nm)
    return ffi::Error::InvalidArgument("grid / legs shapes do not match");
  if ((DT == ffi::F64) != (spin == 0))
    return ffi::Error::InvalidArgument("the spin-0 grid is real, spin s complex");
  const auto* G = reinterpret_cast<const double*>(grid.typed_data());
  auto* V = reinterpret_cast<cplx*>(legs->typed_data());
  adjoint<DT == ffi::F64>(pool, g, G, ts.typed_data(), rs.typed_data(), V);
  return ffi::Error::Success();
  });
}

template <ffi::DataType DT>
auto synth_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .Arg<ffi::Buffer<ffi::C128, 5>>()
      .Arg<ffi::Buffer<ffi::F64, 1>>()
      .Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Ret<ffi::Buffer<DT, 3>>()
      .template Attr<int64_t>("spin")
      .template Attr<int64_t>("ns")
      .template Attr<int64_t>("nk")
      .template Attr<int64_t>("k0")
      .template Attr<int64_t>("nm");
}

template <ffi::DataType DT>
auto adjoint_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .template Arg<ffi::Buffer<DT, 3>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
      .template Ret<ffi::Buffer<ffi::C128, 5>>()
      .template Attr<int64_t>("spin")
      .template Attr<int64_t>("ns")
      .template Attr<int64_t>("nk")
      .template Attr<int64_t>("k0")
      .template Attr<int64_t>("nm");
}

}  // namespace

namespace jht_native {
int64_t clear_grid_plans() {
  std::lock_guard<std::mutex> lock(g_plan_mutex);
  const int64_t n = static_cast<int64_t>(g_cplans.size() + g_rplans.size());
  g_cplans.clear();
  g_rplans.clear();
  return n;
}
}  // namespace jht_native

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_sgrid_synth_f64, SynthImpl<ffi::F64>, synth_binding<ffi::F64>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_sgrid_synth_c128, SynthImpl<ffi::C128>,
                              synth_binding<ffi::C128>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_sgrid_adjoint_f64, AdjointImpl<ffi::F64>,
                              adjoint_binding<ffi::F64>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_sgrid_adjoint_c128, AdjointImpl<ffi::C128>,
                              adjoint_binding<ffi::C128>());
