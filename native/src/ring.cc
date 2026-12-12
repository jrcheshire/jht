// Native CPU ring stage of jht's on-grid HEALPix transforms: half-grid spectra <-> RING map.
//
// The native counterpart of jht.healpix._ring_stage. Input of the synthesis is the half-grid
// contraction's output F (B, nch, 2, M, T), complex: per channel (nch = 1 for spin 0; +2, -2
// for spin 2) the north and south sums of the T = 2 nside north rings (equator last). North
// ring t (1-based ring t + 1) takes F[.., 0, :, t]; its south mirror (1-based ring
// 4 nside - 1 - t, t < T - 1) takes (-1)^m F[.., 1, :, t]. Each ring spectrum G_m = F_m e^{i m phi0}
// is folded into the ring length N (+m at m mod N, and conj(G_m) at -m mod N for m >= 1; for
// spin 2 the -m half is the conjugate of the -2 channel) and inverse-FFT'd, unnormalized:
//   spin 0: map = Re sum_k D_k e^{2 pi i j k / N}  (a real backward FFT of D's half spectrum);
//   spin 2: Q + i U = sum_k D_k e^{2 pi i j k / N}.
// minus_m0 = 1 also adds conj(G_0) at k = 0, which makes the synthesis the exact transpose
// of the adjoint (see jht._native_ring).
//
// The adjoint is the one of jht.adjoint_synthesis: forward FFT per ring, V_m = W_{m mod N}
// e^{-i m phi0} (spin 2, -2 channel: conj(W_{-m mod N}) e^{-i m phi0}), south rings times
// (-1)^m, output (B, nch, 2, M, T) with a zero south slot at the equator.
//
// Every HEALPix ring has phi0 = 0 or pi / N, so with m = q N + r the phase is
// (-1)^q e^{i pi r / N} on shifted rings, from a per-length table: exact in m (no m phi0
// argument rounding). Ring lengths, first pixels and shifts come from integer formulas.
// FFTs: pocketfft (third_party/pocketfft), one plan per ring length, cached for the
// process. Tasks are ring pairs (north + south mirror) on XLA's pool, largest first; each
// output element is written by one task, so results do not depend on the thread count.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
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

constexpr double kPi = 3.141592653589793238462643383279502884;

// --------------------------------------------------------------------------- //
// geometry
// --------------------------------------------------------------------------- //
struct Ring {
  int64_t N;      // pixels
  int64_t start;  // first pixel (RING order)
  bool shift;     // phi0 = pi / N (else 0)
};

// 1-based ring index i in 1 .. 4 nside - 1 (as jht.healpix.RingInfo).
Ring ring_geometry(int64_t nside, int64_t i) {
  const int64_t npix = 12 * nside * nside;
  if (i < nside) return {4 * i, 2 * i * (i - 1), true};
  if (i > 3 * nside) {
    const int64_t ii = 4 * nside - i;
    return {4 * ii, npix - 2 * ii * (ii + 1), true};
  }
  return {4 * nside, 2 * nside * (nside - 1) + (i - nside) * 4 * nside, (i - nside) % 2 == 0};
}

// --------------------------------------------------------------------------- //
// per-length FFT plans and shift twiddles, cached for the process
// --------------------------------------------------------------------------- //
struct LengthPlan {
  std::unique_ptr<pocketfft_r<double>> r;
  std::unique_ptr<pocketfft_c<double>> c;
  std::vector<cplx> tw;  // e^{i pi k / N}, k < N
};

std::mutex g_plans_mutex;
std::map<int64_t, std::unique_ptr<LengthPlan>> g_plans;

// Plans for ring lengths 4 i, i = 1 .. nside, indexed by i (entry 0 unused). Built under the
// lock on first use; the returned plans are immutable and shared by all threads.
std::vector<const LengthPlan*> plans_for(int64_t nside, bool real) {
  std::vector<const LengthPlan*> out(nside + 1, nullptr);
  std::lock_guard<std::mutex> lock(g_plans_mutex);
  for (int64_t i = 1; i <= nside; ++i) {
    const int64_t N = 4 * i;
    auto& p = g_plans[N];
    if (!p) {
      p = std::make_unique<LengthPlan>();
      p->tw.resize(N);
      for (int64_t k = 0; k < N; ++k) {
        const double a = kPi * static_cast<double>(k) / static_cast<double>(N);
        p->tw[k] = cplx(std::cos(a), std::sin(a));
      }
    }
    if (real && !p->r) p->r = std::make_unique<pocketfft_r<double>>(N);
    if (!real && !p->c) p->c = std::make_unique<pocketfft_c<double>>(N);
    out[i] = p.get();
  }
  return out;
}

// e^{i m phi0} for m = q N + r.
inline cplx phase(const LengthPlan& p, const Ring& g, int64_t q, int64_t r) {
  if (!g.shift) return cplx(1.0, 0.0);
  return (q & 1) ? -p.tw[r] : p.tw[r];
}

// --------------------------------------------------------------------------- //
// shapes and task order
// --------------------------------------------------------------------------- //
struct Shape {
  int64_t B, nch, M, T, nside, npix, spin;
  // F / V element (b, c, ns, m, t), complex index
  int64_t f(int64_t b, int64_t c, int64_t ns, int64_t m, int64_t t) const {
    return (((b * nch + c) * 2 + ns) * M + m) * T + t;
  }
  // map element (b, comp, pixel)
  int64_t p(int64_t b, int64_t comp, int64_t pix) const {
    return (b * (spin == 0 ? 1 : 2) + comp) * npix + pix;
  }
};

// North-ring indices t, largest rings first: the belt (t = nside - 1 .. T - 1), then the caps
// from the equator side.
std::vector<int64_t> task_order(int64_t nside) {
  std::vector<int64_t> order;
  order.reserve(2 * nside);
  for (int64_t t = nside - 1; t < 2 * nside; ++t) order.push_back(t);
  for (int64_t t = nside - 2; t >= 0; --t) order.push_back(t);
  return order;
}

// --------------------------------------------------------------------------- //
// synthesis: one ring
// --------------------------------------------------------------------------- //
void synth_ring(const Shape& sh, const cplx* F, double* out, const LengthPlan& P, const Ring& g,
                int64_t t, int64_t ns, bool minus_m0, std::vector<cplx>& D, std::vector<double>& h) {
  const int64_t N = g.N;
  for (int64_t b = 0; b < sh.B; ++b) {
    if (sh.spin == 0) {
      // half spectrum H_k = D_k, k = 0 .. N/2 (D is Hermitian up to Im G_0, which Re drops)
      const int64_t K = N / 2;
      std::fill(D.begin(), D.begin() + K + 1, cplx(0.0, 0.0));
      for (int64_t m = 0; m < sh.M; ++m) {
        cplx v = F[sh.f(b, 0, ns, m, t)];
        if (ns == 1 && (m & 1)) v = -v;
        const int64_t q = m / N, r = m % N;
        const cplx G = v * phase(P, g, q, r);
        if (r <= K) D[r] += G;
        const int64_t rm = (N - r) % N;
        if ((m >= 1 || minus_m0) && rm <= K) D[rm] += std::conj(G);
      }
      // FFTPACK half-complex layout: r0, r1, i1, ..., r_{N/2}
      h[0] = D[0].real();
      for (int64_t k = 1; k < K; ++k) {
        h[2 * k - 1] = D[k].real();
        h[2 * k] = D[k].imag();
      }
      h[N - 1] = D[K].real();
      P.r->exec(h.data(), 1.0, false);
      double* o = out + sh.p(b, 0, g.start);
      for (int64_t j = 0; j < N; ++j) o[j] = h[j];
    } else {
      std::fill(D.begin(), D.begin() + N, cplx(0.0, 0.0));
      for (int64_t m = 0; m < sh.M; ++m) {
        cplx vp = F[sh.f(b, 0, ns, m, t)];
        cplx vm = F[sh.f(b, 1, ns, m, t)];
        if (ns == 1 && (m & 1)) {
          vp = -vp;
          vm = -vm;
        }
        const int64_t q = m / N, r = m % N;
        const cplx ph = phase(P, g, q, r);
        D[r] += vp * ph;
        if (m >= 1 || minus_m0) D[(N - r) % N] += std::conj(vm * ph);
      }
      P.c->exec(reinterpret_cast<cmplx<double>*>(D.data()), 1.0, false);
      double* oq = out + sh.p(b, 0, g.start);
      double* ou = out + sh.p(b, 1, g.start);
      for (int64_t j = 0; j < N; ++j) {
        oq[j] = D[j].real();
        ou[j] = D[j].imag();
      }
    }
  }
}

// --------------------------------------------------------------------------- //
// adjoint: one ring
// --------------------------------------------------------------------------- //
void adjoint_ring(const Shape& sh, const double* map, cplx* V, const LengthPlan& P, const Ring& g,
                  int64_t t, int64_t ns, std::vector<cplx>& D, std::vector<double>& h) {
  const int64_t N = g.N;
  for (int64_t b = 0; b < sh.B; ++b) {
    if (sh.spin == 0) {
      const double* in = map + sh.p(b, 0, g.start);
      std::copy(in, in + N, h.begin());
      P.r->exec(h.data(), 1.0, true);
      const int64_t K = N / 2;
      D[0] = cplx(h[0], 0.0);
      for (int64_t k = 1; k < K; ++k) D[k] = cplx(h[2 * k - 1], h[2 * k]);
      D[K] = cplx(h[N - 1], 0.0);
      for (int64_t m = 0; m < sh.M; ++m) {
        const int64_t q = m / N, r = m % N;
        const cplx W = r <= K ? D[r] : std::conj(D[N - r]);
        cplx v = W * std::conj(phase(P, g, q, r));
        if (ns == 1 && (m & 1)) v = -v;
        V[sh.f(b, 0, ns, m, t)] = v;
      }
    } else {
      const double* iq = map + sh.p(b, 0, g.start);
      const double* iu = map + sh.p(b, 1, g.start);
      for (int64_t j = 0; j < N; ++j) D[j] = cplx(iq[j], iu[j]);
      P.c->exec(reinterpret_cast<cmplx<double>*>(D.data()), 1.0, true);
      for (int64_t m = 0; m < sh.M; ++m) {
        const int64_t q = m / N, r = m % N;
        const cplx cph = std::conj(phase(P, g, q, r));
        cplx vp = D[r] * cph;
        cplx vm = std::conj(D[(N - r) % N]) * cph;
        if (ns == 1 && (m & 1)) {
          vp = -vp;
          vm = -vm;
        }
        V[sh.f(b, 0, ns, m, t)] = vp;
        V[sh.f(b, 1, ns, m, t)] = vm;
      }
    }
  }
}

// --------------------------------------------------------------------------- //
// FFI handlers
// --------------------------------------------------------------------------- //
ffi::Error check_common(int64_t nside, int64_t lmax, int64_t spin) {
  if (nside < 1) return ffi::Error::InvalidArgument("nside must be >= 1");
  if (lmax < 0) return ffi::Error::InvalidArgument("lmax must be >= 0");
  if (spin != 0 && spin != 2) return ffi::Error::InvalidArgument("spin must be 0 or 2");
  return ffi::Error::Success();
}

ffi::Error SynthImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::C128, 5> F,
                     ffi::ResultBuffer<ffi::F64, 3> out, int64_t nside, int64_t lmax, int64_t spin,
                     int64_t minus_m0) {
  if (auto e = check_common(nside, lmax, spin); e.failure()) return e;
  const auto fd = F.dimensions();
  const Shape sh{fd[0], fd[1], lmax + 1, 2 * nside, nside, 12 * nside * nside, spin};
  if (fd[1] != (spin == 0 ? 1 : 2) || fd[2] != 2 || fd[3] != sh.M || fd[4] != sh.T)
    return ffi::Error::InvalidArgument("spectra must be (B, nch, 2, lmax + 1, 2 nside)");
  const auto od = out->dimensions();
  if (od[0] != sh.B || od[1] != (spin == 0 ? 1 : 2) || od[2] != sh.npix)
    return ffi::Error::InvalidArgument("map must be (B, 1 or 2, 12 nside^2)");
  std::vector<const LengthPlan*> plans;
  try {
    plans = plans_for(nside, spin == 0);
  } catch (const std::exception& e) {
    return ffi::Error::Internal(e.what());
  }
  const auto* f = reinterpret_cast<const cplx*>(F.typed_data());
  double* o = out->typed_data();
  const auto order = task_order(nside);
  parallel_for(pool, static_cast<int64_t>(order.size()), [&](int64_t k) {
    const int64_t t = order[k];
    std::vector<cplx> D(4 * nside);
    std::vector<double> h(4 * nside);
    for (int64_t ns = 0; ns < (t < sh.T - 1 ? 2 : 1); ++ns) {
      const Ring g = ring_geometry(nside, ns == 0 ? t + 1 : 4 * nside - 1 - t);
      synth_ring(sh, f, o, *plans[g.N / 4], g, t, ns, minus_m0 != 0, D, h);
    }
  });
  return ffi::Error::Success();
}

ffi::Error AdjointImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::F64, 3> map,
                       ffi::ResultBuffer<ffi::C128, 5> out, int64_t nside, int64_t lmax,
                       int64_t spin) {
  if (auto e = check_common(nside, lmax, spin); e.failure()) return e;
  const auto md = map.dimensions();
  const Shape sh{md[0], spin == 0 ? 1 : 2, lmax + 1, 2 * nside, nside, 12 * nside * nside, spin};
  if (md[1] != (spin == 0 ? 1 : 2) || md[2] != sh.npix)
    return ffi::Error::InvalidArgument("map must be (B, 1 or 2, 12 nside^2)");
  const auto od = out->dimensions();
  if (od[0] != sh.B || od[1] != sh.nch || od[2] != 2 || od[3] != sh.M || od[4] != sh.T)
    return ffi::Error::InvalidArgument("output must be (B, nch, 2, lmax + 1, 2 nside)");
  std::vector<const LengthPlan*> plans;
  try {
    plans = plans_for(nside, spin == 0);
  } catch (const std::exception& e) {
    return ffi::Error::Internal(e.what());
  }
  const double* in = map.typed_data();
  auto* v = reinterpret_cast<cplx*>(out->typed_data());
  const auto order = task_order(nside);
  parallel_for(pool, static_cast<int64_t>(order.size()), [&](int64_t k) {
    const int64_t t = order[k];
    std::vector<cplx> D(4 * nside);
    std::vector<double> h(4 * nside);
    for (int64_t ns = 0; ns < (t < sh.T - 1 ? 2 : 1); ++ns) {
      const Ring g = ring_geometry(nside, ns == 0 ? t + 1 : 4 * nside - 1 - t);
      adjoint_ring(sh, in, v, *plans[g.N / 4], g, t, ns, D, h);
    }
    if (t == sh.T - 1)  // the equator has no south mirror
      for (int64_t b = 0; b < sh.B; ++b)
        for (int64_t c = 0; c < sh.nch; ++c)
          for (int64_t m = 0; m < sh.M; ++m) v[sh.f(b, c, 1, m, t)] = cplx(0.0, 0.0);
  });
  return ffi::Error::Success();
}

// (nrings, 3): N, first pixel, shift, for each 1-based ring 1 .. 4 nside - 1 (test target).
ffi::Error GeometryImpl(ffi::ResultBuffer<ffi::S64, 2> out, int64_t nside) {
  if (nside < 1) return ffi::Error::InvalidArgument("nside must be >= 1");
  const auto od = out->dimensions();
  if (od[0] != 4 * nside - 1 || od[1] != 3)
    return ffi::Error::InvalidArgument("output must be (4 nside - 1, 3)");
  int64_t* o = out->typed_data();
  for (int64_t i = 1; i < 4 * nside; ++i) {
    const Ring g = ring_geometry(nside, i);
    o[3 * (i - 1)] = g.N;
    o[3 * (i - 1) + 1] = g.start;
    o[3 * (i - 1) + 2] = g.shift ? 1 : 0;
  }
  return ffi::Error::Success();
}

auto synth_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .Arg<ffi::Buffer<ffi::C128, 5>>()
      .Ret<ffi::Buffer<ffi::F64, 3>>()
      .Attr<int64_t>("nside")
      .Attr<int64_t>("lmax")
      .Attr<int64_t>("spin")
      .Attr<int64_t>("minus_m0");
}

auto adjoint_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .Arg<ffi::Buffer<ffi::F64, 3>>()
      .Ret<ffi::Buffer<ffi::C128, 5>>()
      .Attr<int64_t>("nside")
      .Attr<int64_t>("lmax")
      .Attr<int64_t>("spin");
}

auto geometry_binding() {
  return ffi::Ffi::Bind().Ret<ffi::Buffer<ffi::S64, 2>>().Attr<int64_t>("nside");
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_ring_synth, SynthImpl, synth_binding());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_ring_adjoint, AdjointImpl, adjoint_binding());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_ring_geometry, GeometryImpl, geometry_binding());
