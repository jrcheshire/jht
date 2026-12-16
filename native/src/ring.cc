// Native CPU ring stage of jht's on-grid HEALPix transforms: half-grid spectra <-> RING map.
//
// The native counterpart of jht.healpix._ring_stage. Input of the synthesis is the half-grid
// contraction's output F (B, nch, 2, M, T), complex: per channel (nch = 1 for spin 0; +s, -s
// for spin s > 0) the north and south sums of the T = 2 nside north rings (equator last). North
// ring t (1-based ring t + 1) takes F[.., 0, :, t]; its south mirror (1-based ring
// 4 nside - 1 - t, t < T - 1) takes (-1)^m F[.., 1, :, t]. Each ring spectrum G_m = F_m e^{i m phi0}
// is folded into the ring length N (+m at m mod N, and conj(G_m) at -m mod N for m >= 1; for
// spin s > 0 the -m half is the conjugate of the -s channel) and inverse-FFT'd, unnormalized:
//   spin 0: map = Re sum_k D_k e^{2 pi i j k / N}  (a real backward FFT of D's half spectrum);
//   spin s > 0: Q + i U = sum_k D_k e^{2 pi i j k / N}.
// minus_m0 = 1 also adds conj(G_0) at k = 0, which makes the synthesis the exact transpose
// of the adjoint (see jht._native_ring).
//
// The adjoint is the one of jht.adjoint_synthesis: forward FFT per ring, V_m = W_{m mod N}
// e^{-i m phi0} (spin s > 0, -s channel: conj(W_{-m mod N}) e^{-i m phi0}), south rings times
// (-1)^m, output (B, nch, 2, M, T) with a zero south slot at the equator.
//
// Every HEALPix ring has phi0 = 0 or pi / N, so with m = q N + r the phase is
// (-1)^q e^{i pi r / N} on shifted rings, from a per-length table: exact in m (no m phi0
// argument rounding). Ring lengths, first pixels and shifts come from integer formulas.
// FFTs: pocketfft (third_party/pocketfft), one plan per ring length, cached for the
// process. Tasks are blocks of kBlock adjacent north rings with their south mirrors, on XLA's
// pool, largest rings first; within a block the m loop runs across the rings, so the spectra
// are read and written in contiguous runs. Each output element is written by one task, so
// results do not depend on the thread count. The adjoint first touches its output in
// contiguous chunks (first_touch), since its tasks each write a short run in every row.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <exception>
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
std::map<int64_t, std::shared_ptr<LengthPlan>> g_plans;

// The plans of one call: ring lengths 4 i, i = 1 .. nside, indexed by i (entry 0 unused). The
// call shares their ownership with the cache, so they outlive a clear_ring_plans() meanwhile.
struct Plans {
  std::vector<std::shared_ptr<LengthPlan>> keep;
  std::vector<const LengthPlan*> at;
};

// Built under the lock on first use; the plans are immutable and shared by all threads.
Plans plans_for(int64_t nside, bool real) {
  Plans plans;
  plans.keep.resize(nside + 1);
  std::vector<const LengthPlan*>& out = plans.at;
  out.assign(nside + 1, nullptr);
  std::lock_guard<std::mutex> lock(g_plans_mutex);
  for (int64_t i = 1; i <= nside; ++i) {
    const int64_t N = 4 * i;
    auto& p = g_plans[N];
    if (!p) {  // published only once complete: an allocation failure leaves no partial entry
      auto fresh = std::make_shared<LengthPlan>();
      fresh->tw.resize(N);
      for (int64_t k = 0; k < N; ++k) {
        const double a = kPi * static_cast<double>(k) / static_cast<double>(N);
        fresh->tw[k] = cplx(std::cos(a), std::sin(a));
      }
      p = std::move(fresh);
    }
    if (real && !p->r) p->r = std::make_unique<pocketfft_r<double>>(N);
    if (!real && !p->c) p->c = std::make_unique<pocketfft_c<double>>(N);
    out[i] = p.get();
    plans.keep[i] = p;
  }
  return plans;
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

// Tasks are blocks of kBlock consecutive north rings t (one 128-byte cache line of complex
// values per (b, c, ns, m) row), so a task reads / writes its spectra contiguously and no two
// tasks share a cache line of them. Largest rings first: blocks in descending t.
constexpr int64_t kBlock = 8;

int64_t n_blocks(int64_t T) { return (T + kBlock - 1) / kBlock; }

// The rings of block k (in descending order of t) for half ns: north ring t + 1, or its south
// mirror 4 nside - 1 - t (no mirror for the equator t = T - 1).
struct BlockRings {
  int64_t t0 = 0, n = 0;
  Ring g[kBlock];
  const LengthPlan* P[kBlock];
};

BlockRings block_rings(const Shape& sh, const std::vector<const LengthPlan*>& plans, int64_t k,
                       int64_t ns) {
  BlockRings br;
  const int64_t nb = n_blocks(sh.T);
  br.t0 = (nb - 1 - k) * kBlock;
  const int64_t t1 = std::min(br.t0 + kBlock, ns == 0 ? sh.T : sh.T - 1);
  br.n = std::max<int64_t>(0, t1 - br.t0);
  for (int64_t i = 0; i < br.n; ++i) {
    const int64_t t = br.t0 + i;
    br.g[i] = ring_geometry(sh.nside, ns == 0 ? t + 1 : 4 * sh.nside - 1 - t);
    br.P[i] = plans[br.g[i].N / 4];
  }
  return br;
}

// Per-task scratch: one spectrum buffer per ring of a block, and the real FFT buffer.
struct Scratch {
  std::vector<cplx> D[kBlock];
  std::vector<double> h;
  explicit Scratch(int64_t nmax) : h(nmax) {
    for (auto& d : D) d.resize(nmax);
  }
};

// --------------------------------------------------------------------------- //
// synthesis: one block of rings
// --------------------------------------------------------------------------- //
void synth_block(const Shape& sh, const cplx* F, double* out, const BlockRings& br, int64_t ns,
                 bool minus_m0, Scratch& s) {
  const int64_t n = br.n;
  for (int64_t b = 0; b < sh.B; ++b) {
    int64_t r[kBlock], q[kBlock];
    for (int64_t i = 0; i < n; ++i) {
      r[i] = q[i] = 0;
      std::fill(s.D[i].begin(), s.D[i].begin() + br.g[i].N, cplx(0.0, 0.0));
    }
    for (int64_t m = 0; m < sh.M; ++m) {
      const bool neg = ns == 1 && (m & 1);
      const bool conj_term = m >= 1 || minus_m0;
      const cplx* rp = F + sh.f(b, 0, ns, m, br.t0);
      const cplx* rm = sh.spin == 0 ? rp : F + sh.f(b, 1, ns, m, br.t0);
      for (int64_t i = 0; i < n; ++i) {
        const int64_t N = br.g[i].N;
        const cplx ph = phase(*br.P[i], br.g[i], q[i], r[i]);
        cplx* D = s.D[i].data();
        if (sh.spin == 0) {
          // half spectrum H_k = D_k, k = 0 .. N/2 (D is Hermitian up to Im G_0, which Re drops)
          const int64_t K = N / 2;
          const cplx G = (neg ? -rp[i] : rp[i]) * ph;
          if (r[i] <= K) D[r[i]] += G;
          const int64_t rn = r[i] == 0 ? 0 : N - r[i];
          if (conj_term && rn <= K) D[rn] += std::conj(G);
        } else {
          D[r[i]] += (neg ? -rp[i] : rp[i]) * ph;
          if (conj_term) D[r[i] == 0 ? 0 : N - r[i]] += std::conj((neg ? -rm[i] : rm[i]) * ph);
        }
        if (++r[i] == N) {
          r[i] = 0;
          ++q[i];
        }
      }
    }
    for (int64_t i = 0; i < n; ++i) {
      const int64_t N = br.g[i].N;
      cplx* D = s.D[i].data();
      if (sh.spin == 0) {
        // FFTPACK half-complex layout: r0, r1, i1, ..., r_{N/2}
        const int64_t K = N / 2;
        double* h = s.h.data();
        h[0] = D[0].real();
        for (int64_t k = 1; k < K; ++k) {
          h[2 * k - 1] = D[k].real();
          h[2 * k] = D[k].imag();
        }
        h[N - 1] = D[K].real();
        br.P[i]->r->exec(h, 1.0, false);
        std::copy(h, h + N, out + sh.p(b, 0, br.g[i].start));
      } else {
        br.P[i]->c->exec(reinterpret_cast<cmplx<double>*>(D), 1.0, false);
        double* oq = out + sh.p(b, 0, br.g[i].start);
        double* ou = out + sh.p(b, 1, br.g[i].start);
        for (int64_t j = 0; j < N; ++j) {
          oq[j] = D[j].real();
          ou[j] = D[j].imag();
        }
      }
    }
  }
}

// --------------------------------------------------------------------------- //
// adjoint: one block of rings
// --------------------------------------------------------------------------- //
void adjoint_block(const Shape& sh, const double* map, cplx* V, const BlockRings& br, int64_t ns,
                   Scratch& s) {
  const int64_t n = br.n;
  for (int64_t b = 0; b < sh.B; ++b) {
    for (int64_t i = 0; i < n; ++i) {  // forward FFT of each ring: D = W_k, k < N
      const int64_t N = br.g[i].N;
      cplx* D = s.D[i].data();
      if (sh.spin == 0) {
        double* h = s.h.data();
        const double* in = map + sh.p(b, 0, br.g[i].start);
        std::copy(in, in + N, h);
        br.P[i]->r->exec(h, 1.0, true);
        const int64_t K = N / 2;
        D[0] = cplx(h[0], 0.0);
        for (int64_t k = 1; k < K; ++k) {
          D[k] = cplx(h[2 * k - 1], h[2 * k]);
          D[N - k] = std::conj(D[k]);
        }
        D[K] = cplx(h[N - 1], 0.0);
      } else {
        const double* iq = map + sh.p(b, 0, br.g[i].start);
        const double* iu = map + sh.p(b, 1, br.g[i].start);
        for (int64_t j = 0; j < N; ++j) D[j] = cplx(iq[j], iu[j]);
        br.P[i]->c->exec(reinterpret_cast<cmplx<double>*>(D), 1.0, true);
      }
    }
    int64_t r[kBlock], q[kBlock];
    for (int64_t i = 0; i < n; ++i) r[i] = q[i] = 0;
    for (int64_t m = 0; m < sh.M; ++m) {
      const bool neg = ns == 1 && (m & 1);
      cplx* vp = V + sh.f(b, 0, ns, m, br.t0);
      cplx* vm = sh.spin == 0 ? nullptr : V + sh.f(b, 1, ns, m, br.t0);
      for (int64_t i = 0; i < n; ++i) {
        const int64_t N = br.g[i].N;
        const cplx* D = s.D[i].data();
        const cplx cph = std::conj(phase(*br.P[i], br.g[i], q[i], r[i]));
        const cplx a = D[r[i]] * cph;
        vp[i] = neg ? -a : a;
        if (vm) {
          const cplx c = std::conj(D[r[i] == 0 ? 0 : N - r[i]]) * cph;
          vm[i] = neg ? -c : c;
        }
        if (++r[i] == N) {
          r[i] = 0;
          ++q[i];
        }
      }
    }
  }
}

// Writes one element per 4 KiB of v[0, n), in contiguous 1 MiB chunks on the pool, so each page
// of a freshly allocated output is mapped once, by one task. Without it every adjoint task
// faults every page of the output at about the same time (each writes a short run in every
// (m) row), and the faults serialize in the kernel: on Grace (64 KiB pages) this took most
// of the adjoint's time from nside 512 and grew with the thread count. The caller overwrites
// every element afterwards.
void first_touch(ffi::ThreadPool& pool, cplx* v, int64_t n) {
  constexpr int64_t kStride = 4096 / static_cast<int64_t>(sizeof(cplx));
  constexpr int64_t kChunk = (int64_t{1} << 20) / static_cast<int64_t>(sizeof(cplx));
  parallel_for(pool, (n + kChunk - 1) / kChunk, [&](int64_t c) {
    const int64_t end = std::min(n, (c + 1) * kChunk);
    for (int64_t i = c * kChunk; i < end; i += kStride) v[i] = cplx(0.0, 0.0);
  });
}

// --------------------------------------------------------------------------- //
// FFI handlers
// --------------------------------------------------------------------------- //
ffi::Error check_common(int64_t nside, int64_t lmax, int64_t spin) {
  if (nside < 1) return ffi::Error::InvalidArgument("nside must be >= 1");
  if (lmax < 0) return ffi::Error::InvalidArgument("lmax must be >= 0");
  if (spin < 0 || spin > 3) return ffi::Error::InvalidArgument("spin must be 0, 1, 2 or 3");
  return ffi::Error::Success();
}

ffi::Error SynthImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::C128, 5> F,
                     ffi::ResultBuffer<ffi::F64, 3> out, int64_t nside, int64_t lmax, int64_t spin,
                     int64_t minus_m0) {
  return jht_native::guarded([&]() -> ffi::Error {
  if (auto e = check_common(nside, lmax, spin); e.failure()) return e;
  const auto fd = F.dimensions();
  const Shape sh{fd[0], fd[1], lmax + 1, 2 * nside, nside, 12 * nside * nside, spin};
  if (fd[1] != (spin == 0 ? 1 : 2) || fd[2] != 2 || fd[3] != sh.M || fd[4] != sh.T)
    return ffi::Error::InvalidArgument("spectra must be (B, nch, 2, lmax + 1, 2 nside)");
  const auto od = out->dimensions();
  if (od[0] != sh.B || od[1] != (spin == 0 ? 1 : 2) || od[2] != sh.npix)
    return ffi::Error::InvalidArgument("map must be (B, 1 or 2, 12 nside^2)");
  Plans held;
  try {
    held = plans_for(nside, spin == 0);
  } catch (const std::exception& e) {
    return ffi::Error::Internal(e.what());
  }
  const std::vector<const LengthPlan*>& plans = held.at;
  const auto* f = reinterpret_cast<const cplx*>(F.typed_data());
  double* o = out->typed_data();
  parallel_for(pool, n_blocks(sh.T), [&](int64_t k) {
    Scratch s(4 * nside);
    for (int64_t ns = 0; ns < 2; ++ns)
      synth_block(sh, f, o, block_rings(sh, plans, k, ns), ns, minus_m0 != 0, s);
  });
  return ffi::Error::Success();
  });
}

ffi::Error AdjointImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::F64, 3> map,
                       ffi::ResultBuffer<ffi::C128, 5> out, int64_t nside, int64_t lmax,
                       int64_t spin) {
  return jht_native::guarded([&]() -> ffi::Error {
  if (auto e = check_common(nside, lmax, spin); e.failure()) return e;
  const auto md = map.dimensions();
  const Shape sh{md[0], spin == 0 ? 1 : 2, lmax + 1, 2 * nside, nside, 12 * nside * nside, spin};
  if (md[1] != (spin == 0 ? 1 : 2) || md[2] != sh.npix)
    return ffi::Error::InvalidArgument("map must be (B, 1 or 2, 12 nside^2)");
  const auto od = out->dimensions();
  if (od[0] != sh.B || od[1] != sh.nch || od[2] != 2 || od[3] != sh.M || od[4] != sh.T)
    return ffi::Error::InvalidArgument("output must be (B, nch, 2, lmax + 1, 2 nside)");
  Plans held;
  try {
    held = plans_for(nside, spin == 0);
  } catch (const std::exception& e) {
    return ffi::Error::Internal(e.what());
  }
  const std::vector<const LengthPlan*>& plans = held.at;
  const double* in = map.typed_data();
  auto* v = reinterpret_cast<cplx*>(out->typed_data());
  first_touch(pool, v, sh.B * sh.nch * 2 * sh.M * sh.T);
  const int64_t nb = n_blocks(sh.T);
  parallel_for(pool, nb, [&](int64_t k) {
    Scratch s(4 * nside);
    for (int64_t ns = 0; ns < 2; ++ns) adjoint_block(sh, in, v, block_rings(sh, plans, k, ns), ns, s);
    if (k == 0)  // the block holding the equator, which has no south mirror
      for (int64_t b = 0; b < sh.B; ++b)
        for (int64_t c = 0; c < sh.nch; ++c)
          for (int64_t m = 0; m < sh.M; ++m) v[sh.f(b, c, 1, m, sh.T - 1)] = cplx(0.0, 0.0);
  });
  return ffi::Error::Success();
  });
}

// (nrings, 3): N, first pixel, shift, for each 1-based ring 1 .. 4 nside - 1 (test target).
ffi::Error GeometryImpl(ffi::ResultBuffer<ffi::S64, 2> out, int64_t nside) {
  return jht_native::guarded([&]() -> ffi::Error {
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
  });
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

namespace jht_native {
int64_t clear_ring_plans() {
  std::lock_guard<std::mutex> lock(g_plans_mutex);
  const int64_t n = static_cast<int64_t>(g_plans.size());
  g_plans.clear();
  return n;
}
}  // namespace jht_native

// Drop every cached FFT plan (jht.clear_plan_cache); returns how many were held.
extern "C" int64_t jht_native_clear_plans() {
  return jht_native::clear_ring_plans() + jht_native::clear_grid_plans();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_ring_synth, SynthImpl, synth_binding());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_ring_adjoint, AdjointImpl, adjoint_binding());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_ring_geometry, GeometryImpl, geometry_binding());
