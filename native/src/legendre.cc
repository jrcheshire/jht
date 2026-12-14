// Native CPU Legendre / Wigner-d recursion for jht's spherical-harmonic transforms.
//
// For order m and spin s (|s| <= 3) it produces, for l = lmin .. lmax with
// lmin = max(m, |s|), the functions jht._recursion uses:
//   s == 0: lambda_{l,m}(theta), the normalized associated Legendre function, from the
//           three-term recursion lambda_l = alpha_l x lambda_{l-1} - gamma_l lambda_{l-2};
//   s != 0: {}_s lambda_{l,m}(theta) = pref_l d^l_{-m,s}(theta), pref_l = (-1)^m sqrt((2l+1)/4pi),
//           from the Wigner-d recursion d_l = (alpha_l x + beta_l) d_{l-1} - gamma_l d_{l-2}.
// x = cos(theta). Coefficients are the formulas of jht._recursion._plan_arrays; the seed
// at l = lmin is sign exp(c + pow_cos lc + pow_sin ls) with the per-order constants of
// jht._recursion._seed_vectors_np and the per-ring logarithms of jht._recursion.ring_logs,
// lc = log(1 + cos theta) / 2 and ls = log(1 - cos theta) / 2, all passed in from Python
// (the ring geometry knows 1 - cos theta near a pole; a float64 cos theta does not).
//
// The recursion runs on mu_l = value_l / f_l, f_lmin = f_lmin+1 = 1, f_l = gamma_l f_{l-2}, which
// turns the step into two fused multiply-adds, mu_l = (alpha'_l x + beta'_l) mu_{l-1} - mu_{l-2}
// (alpha', beta' = alpha, beta times f_{l-1} / f_l), as libsharp does; f_l and pref_l are applied
// outside the recursion (to the coefficients in synthesis, the ring sums in the adjoint). The
// scaling factors are the same for +s and -s. Against 50-digit values this is as accurate as
// jht's JAX recursion (tests/test_native_legendre.py). Folding pref_l into the recurrence
// coefficients instead costs accuracy near the poles (~2x).
//
// Signs: the kernels hold nu_l = eps_k mu_l, k = l - lmin, eps = +, -, -, + for k mod 4, and
// store alpha', beta' negated at odd k, so that every step is one multiply-add chain with no
// negation, nu_l = nu_{l-2} + (alpha'_l x + beta'_l) nu_{l-1} (NEON has no vector a b - c);
// pref carries eps. Negation is exact, so the values are those of the unsigned recursion.
//
// Range: a value is a mantissa times 2^(kExp * scale), scale an integer. The seed's scale
// puts its mantissa in [2^-kExp/2, 2^kExp/2); whenever a mantissa exceeds 2^(kExp/2) the
// pair (lambda_l, lambda_{l-1}) is multiplied by 2^-kExp and the scale incremented. A value
// whose scale is still negative is below 2^-(kExp/2) (~5e-91 at kExp = 600) and counts as
// zero; at scale 0 the mantissa is the value. Values never exceed O(sqrt(l)), so the scale
// never passes 0.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "pool.h"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

using jht_native::parallel_for;

constexpr int kExp = 600;                       // the scale step: 2^kExp
constexpr double kBig = 0x1p+300;               // 2^(kExp/2): rescale above this
constexpr double kSmall = 0x1p-600;             // 2^-kExp
constexpr double kLn2 = 0.693147180559945309417232121458176568;
constexpr double kInv4Pi = 0.0795774715459476678844418816862571882;  // 1 / (4 pi)

// Seed constants of one spin for every order m (from jht._recursion._seed_vectors_np).
struct Seeds {
  const double* sign;       // (M,) sign of d^lmin (s != 0) or of lambda_mm (s == 0)
  const double* log_const;  // (M,) c: the log-magnitude's constant, less lmin log 2
  const int64_t* pow_cos;   // (M,) exponent of sqrt(2) cos(theta/2)
  const int64_t* pow_sin;   // (M,) exponent of sqrt(2) sin(theta/2)
};

// Recurrence coefficients of one (m, s): index l produces nu_l, l = lmin+1 .. lmax (after
// rescale(), gamma_l = 1, alpha and beta signed); pref[l] = eps pref_l f_l turns nu_l into
// lambda_l.
struct Coeffs {
  int64_t lmin = 0;
  std::vector<double> alpha, beta, gamma, pref;

  void build(int64_t m, int64_t s, int64_t lmax) {
    lmin = std::max<int64_t>(m, s < 0 ? -s : s);
    alpha.assign(lmax + 1, 0.0);
    beta.assign(lmax + 1, 0.0);
    gamma.assign(lmax + 1, 0.0);
    pref.assign(lmax + 1, 1.0);
    const double md = static_cast<double>(m);
    if (s == 0) {
      for (int64_t l = m + 1; l <= lmax; ++l) {
        const double e = static_cast<double>(l);
        const double den = (e - md) * (e + md);
        alpha[l] = std::sqrt((2.0 * e - 1.0) * (2.0 * e + 1.0) / den);
        gamma[l] = std::sqrt((2.0 * e + 1.0) * ((e - 1.0) * (e - 1.0) - md * md) /
                             ((2.0 * e - 3.0) * den));
      }
      rescale(lmax);
      return;
    }
    const double mo = -md, mp = static_cast<double>(s);
    for (int64_t l = lmin + 1; l <= lmax; ++l) {
      const double e = static_cast<double>(l - 1);  // the step from e to e + 1 = l
      const double D = e * std::sqrt(((e + 1.0) * (e + 1.0) - mo * mo) *
                                     ((e + 1.0) * (e + 1.0) - mp * mp));
      const double A = (2.0 * e + 1.0) * e * (e + 1.0) / D;
      const double C = -(2.0 * e + 1.0) * mo * mp / D;
      const double B = (e + 1.0) * std::sqrt((e * e - mo * mo) * (e * e - mp * mp)) / D;
      alpha[l] = A;
      beta[l] = C;
      gamma[l] = B;
    }
    const double par = m % 2 ? -1.0 : 1.0;
    for (int64_t l = lmin; l <= lmax; ++l)
      pref[l] = par * std::sqrt((2.0 * static_cast<double>(l) + 1.0) * kInv4Pi);
    rescale(lmax);
  }

  // mu_l = lambda_l / f_l with f_lmin = f_lmin+1 = 1, f_l = gamma_l f_{l-2}: the recursion
  // becomes mu_l = (alpha'_l x + beta'_l) mu_{l-1} - mu_{l-2}; f_l goes into pref. Then the
  // signs of the header: alpha', beta' negated at odd k = l - lmin, pref times eps_k.
  void rescale(int64_t lmax) {
    std::vector<double> f(lmax + 1, 1.0);
    for (int64_t l = lmin + 2; l <= lmax; ++l) f[l] = gamma[l] * f[l - 2];
    for (int64_t l = lmin + 1; l <= lmax; ++l) {
      const double r = f[l - 1] / f[l];
      const double sg = (l - lmin) & 1 ? -1.0 : 1.0;
      alpha[l] *= sg * r;
      beta[l] *= sg * r;
      gamma[l] = 1.0;
    }
    for (int64_t l = lmin; l <= lmax; ++l) {
      const int64_t k = (l - lmin) & 3;
      pref[l] *= (k == 1 || k == 2) ? -f[l] : f[l];
    }
  }

  // The coefficients of (m, -s) from those of (m, s): beta changes sign, nothing else.
  void negate_spin_of(const Coeffs& c) {
    lmin = c.lmin;
    alpha = c.alpha;
    gamma = c.gamma;
    pref = c.pref;
    beta.resize(c.beta.size());
    for (size_t l = 0; l < beta.size(); ++l) beta[l] = -c.beta[l];
  }
};

// Per-ring logarithms of the seeds (from jht._recursion.ring_logs; -inf at a pole).
struct RingLogs {
  const double* ls;  // (T,) log(1 - cos theta) / 2 = log(sqrt(2) sin(theta/2))
  const double* lc;  // (T,) log(1 + cos theta) / 2 = log(sqrt(2) cos(theta/2))
};

// The seed (recursion value at l = lmin: lambda_mm for s == 0, d^lmin for s != 0) of order m
// at ring t as a mantissa and a scale. A zero power skips its term (no 0 * -inf at a pole).
inline void seed(const Seeds& sd, int64_t m, const RingLogs& rl, int64_t t, double* mant,
                 int* scale) {
  double log_abs = sd.log_const[m];
  const double sign = sd.sign[m];
  const int64_t pc = sd.pow_cos[m], ps = sd.pow_sin[m];
  if (pc > 0) log_abs += static_cast<double>(pc) * rl.lc[t];
  if (ps > 0) log_abs += static_cast<double>(ps) * rl.ls[t];
  if (!(log_abs > -HUGE_VAL)) {  // -inf: a pole where this order vanishes
    *mant = 0.0;
    *scale = 0;
    return;
  }
  const double sc = std::floor((log_abs / kLn2 + 0.5 * kExp) / kExp);
  *scale = static_cast<int>(sc);
  *mant = sign * std::exp(log_abs - sc * kExp * kLn2);
}

// lambda of order m, spin s at the T colatitudes x, l = 0 .. lmax: out[l * T + t]
// (zero for l < lmin and where the value is below the range).
void column(const Seeds& sd, const Coeffs& c, int64_t m, int64_t s, int64_t lmax,
            const double* x, const RingLogs& rl, int64_t T, double* out) {
  for (int64_t i = 0; i < (lmax + 1) * T; ++i) out[i] = 0.0;
  const int64_t lmin = c.lmin;
  for (int64_t t = 0; t < T; ++t) {
    double p, q = 0.0;
    int scale;
    seed(sd, m, rl, t, &p, &scale);
    out[lmin * T + t] = scale == 0 ? c.pref[lmin] * p : 0.0;
    for (int64_t l = lmin + 1; l <= lmax; ++l) {
      const double r = q + (c.alpha[l] * x[t] + c.beta[l]) * p;
      q = p;
      p = r;
      if (std::fabs(p) > kBig) {
        p *= kSmall;
        q *= kSmall;
        ++scale;
      }
      out[l * T + t] = scale == 0 ? c.pref[l] * p : 0.0;
    }
  }
}

// Debug / test target: the full columns of the orders ms at the colatitudes x.
ffi::Error LambdaImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::F64, 1> x,
                      ffi::Buffer<ffi::F64, 1> ls, ffi::Buffer<ffi::F64, 1> lc,
                      ffi::Buffer<ffi::S64, 1> ms, ffi::Buffer<ffi::F64, 1> sign,
                      ffi::Buffer<ffi::F64, 1> log_const, ffi::Buffer<ffi::S64, 1> pow_cos,
                      ffi::Buffer<ffi::S64, 1> pow_sin, ffi::ResultBuffer<ffi::F64, 3> out,
                      int64_t spin, int64_t lmax) {
  return jht_native::guarded([&]() -> ffi::Error {
  const int64_t T = x.dimensions()[0], nm = ms.dimensions()[0], M = lmax + 1;
  if (spin < -3 || spin > 3) return ffi::Error::InvalidArgument("|spin| must be <= 3");
  // column() writes its first row at l = max(m, |spin|)
  if (lmax < std::abs(spin)) return ffi::Error::InvalidArgument("lmax must be >= |spin|");
  if (sign.dimensions()[0] != M || log_const.dimensions()[0] != M ||
      pow_cos.dimensions()[0] != M || pow_sin.dimensions()[0] != M)
    return ffi::Error::InvalidArgument("seed vectors must have lmax + 1 entries");
  if (ls.dimensions()[0] != T || lc.dimensions()[0] != T)
    return ffi::Error::InvalidArgument("ring logarithms must have len(x) entries");
  if (out->dimensions()[0] != nm || out->dimensions()[1] != M || out->dimensions()[2] != T)
    return ffi::Error::InvalidArgument("output shape must be (len(ms), lmax + 1, len(x))");
  const int64_t* mv = ms.typed_data();
  for (int64_t i = 0; i < nm; ++i)
    if (mv[i] < 0 || mv[i] > lmax) return ffi::Error::InvalidArgument("orders must be in [0, lmax]");
  const Seeds sd{sign.typed_data(), log_const.typed_data(), pow_cos.typed_data(),
                 pow_sin.typed_data()};
  const double* xv = x.typed_data();
  double* o = out->typed_data();
  const RingLogs rl{ls.typed_data(), lc.typed_data()};
  parallel_for(pool, nm, [&](int64_t i) {
    Coeffs c;
    c.build(mv[i], spin, lmax);
    column(sd, c, mv[i], spin, lmax, xv, rl, T, o + i * M * T);
  });
  return ffi::Error::Success();
  });
}

auto lambda_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .Arg<ffi::Buffer<ffi::F64, 1>>()  // x
      .Arg<ffi::Buffer<ffi::F64, 1>>()  // ls
      .Arg<ffi::Buffer<ffi::F64, 1>>()  // lc
      .Arg<ffi::Buffer<ffi::S64, 1>>()  // ms
      .Arg<ffi::Buffer<ffi::F64, 1>>()
      .Arg<ffi::Buffer<ffi::F64, 1>>()
      .Arg<ffi::Buffer<ffi::S64, 1>>()
      .Arg<ffi::Buffer<ffi::S64, 1>>()
      .Ret<ffi::Buffer<ffi::F64, 3>>()
      .Attr<int64_t>("spin")
      .Attr<int64_t>("lmax");
}

// --------------------------------------------------------------------------- //
// Half-grid contraction (the native counterpart of jht._recursion's synth_contract_eo /
// synth_contract_ns and their adjoints).
//
// x holds the north-half colatitudes (with an equator ring, if any). Spin 0 has one
// channel (nch = 1) and one recursion; spin s != 0 has the +s and -s channels (nch = 2), each
// with its own recursion, run together. With par = (-1)^l, per order m and ring t:
//   s == 0:  out[0][0] = sum_l c pref lambda          (F_total)
//            out[0][1] = sum_l par c pref lambda      (F_signed)
//   s != 0:  out[0][0] = sum_l cp pref lambda+        (Fp north)
//            out[0][1] = sum_l par cp pref lambda-    (Fp south, before (-1)^m)
//            out[1][0] = sum_l cm pref lambda-        (Fm north)
//            out[1][1] = sum_l par cm pref lambda+    (Fm south, before (-1)^m)
// The adjoint is the exact transpose: from V with the layout of out to b[ch][l]. As in jht,
// synthesis multiplies the coefficients by pref_l and the adjoint the ring sums. Each order m is
// one task and owns its rows of the output, so results do not depend on the thread count.
//
// Per order m the rings go in blocks; a block runs silent (no value in range), checked (some
// lanes below range) and ready (all in range) phases. The silent and checked phases write the
// recursion values into a buffer of 32 l, then contract it. In the ready phase, which carries
// most of the work, one map (B = 1) can run fused: the rest of the l range with the recursion
// and the contraction together in registers (the recursion's step latency hides the
// contraction's multiply-adds), M4 nside 512, one thread: 1.25-1.35x faster at spin 0, ~1.1x
// at spin 2. Where it runs by default (per ISA and case): kFusedByDefault below. A batch stays
// buffered there, its members sharing one recursion.
// --------------------------------------------------------------------------- //
struct Shape {
  int64_t B, nch, M, L1, T, spin, lmax;
  bool polar_first;  // |x| non-increasing: rings run from the pole toward the equator
};

// Blocks are visited from the equator toward the pole. With polar_first, a block in which no
// value counts at any l ends the visit: nearer the pole every value is smaller still (below
// range, where |lambda| grows with sin(theta)), so those rings contribute exact zeros.
inline bool sorted_polar_first(const double* x, int64_t T) {
  for (int64_t t = 1; t < T; ++t)
    if (std::fabs(x[t]) > std::fabs(x[t - 1])) return false;
  return true;
}

// Vector widths of the kernels: doubles per vector, 2 on arm64 NEON and 4 with AVX2 for every
// spin; with AVX-512, 8 (JHT_LEG_VWS) for spin s != 0 and for the fused spin-0 synthesis, 4
// (JHT_LEG_VW0) for the rest of spin 0 (on Zen 5, one thread: at 8 the fused spin-0 adjoint is
// 2.2x slower and the buffered forms 1.0-1.17x; the fused synthesis 0.89-0.98x). -DJHT_LEG_VW
// forces one width for all; -DJHT_LEG_VW0=a -DJHT_LEG_VWS=b sets the two (tuning, tests).
#if defined(JHT_LEG_VW)
#define JHT_LEG_VW0 JHT_LEG_VW
#define JHT_LEG_VWS JHT_LEG_VW
#elif defined(JHT_LEG_VW0) && defined(JHT_LEG_VWS)
#elif defined(__AVX512F__)
#define JHT_LEG_VW0 4
#define JHT_LEG_VWS 8
#elif defined(__AVX__)
#define JHT_LEG_VW0 4
#define JHT_LEG_VWS 4
#else
#define JHT_LEG_VW0 2
#define JHT_LEG_VWS 2
#endif

namespace spin0 {
constexpr int kVW = JHT_LEG_VW0;
#include "legendre_kernels.inc"
}  // namespace spin0

#if JHT_LEG_VWS != JHT_LEG_VW0
namespace spins {
constexpr int kVW = JHT_LEG_VWS;
#include "legendre_kernels.inc"
}  // namespace spins
#else
namespace spins = spin0;
#endif

// Whether a ready block's remaining l run fused (recursion and contraction in registers) or
// buffered (recursion into the lambda buffer, then the contraction), legendre_kernels.inc.
// $JHT_NATIVE_LEGENDRE_KERNEL = fused | buffered forces one (tests, benchmarks; read per call).
enum class Kernel { kAuto, kFused, kBuffered };

inline Kernel kernel_choice() {
  const char* e = std::getenv("JHT_NATIVE_LEGENDRE_KERNEL");
  if (e == nullptr) return Kernel::kAuto;
  const std::string v(e);
  if (v == "fused") return Kernel::kFused;
  if (v == "buffered") return Kernel::kBuffered;
  return Kernel::kAuto;
}

// By default fused for one map, where measured faster than buffered (one process, nside 512,
// 1 and 32 threads): every case on arm64 (M4); with AVX-512 (Zen 5) all but the spin-s
// adjoint (1.14-1.64x slower fused); with AVX2 (Zen 5) only the spin-0 adjoint (the fused
// register groups exceed AVX2's 16 vector registers: spin-s synthesis 1.24-1.31x slower). A
// batch shares one recursion in the buffered form, which is faster from two maps on (M4:
// 1.1-1.6x at 2-16 maps). Indexed [adjoint][spin != 0].
#if defined(__AVX512F__)
constexpr bool kFusedByDefault[2][2] = {{true, true}, {true, false}};
#elif defined(__AVX__)
constexpr bool kFusedByDefault[2][2] = {{false, false}, {true, false}};
#else
constexpr bool kFusedByDefault[2][2] = {{true, true}, {true, true}};
#endif

inline bool use_fused(int64_t B, int64_t spin, bool adjoint) {
  const Kernel k = kernel_choice();
  return k == Kernel::kFused || (k == Kernel::kAuto && B == 1 && kFusedByDefault[adjoint][spin != 0]);
}

using SeedArg = ffi::Buffer<ffi::F64, 1>;
using PowArg = ffi::Buffer<ffi::S64, 1>;

ffi::Error check_seeds(int64_t M, const SeedArg& a, const SeedArg& b, const PowArg& c,
                       const PowArg& d) {
  if (a.dimensions()[0] != M || b.dimensions()[0] != M || c.dimensions()[0] != M ||
      d.dimensions()[0] != M)
    return ffi::Error::InvalidArgument("seed vectors must have lmax + 1 entries");
  return ffi::Error::Success();
}

ffi::Error SynthImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::C128, 4> coef,
                     ffi::Buffer<ffi::F64, 1> x, SeedArg ls, SeedArg lc, SeedArg sgn_p,
                     SeedArg log_p, PowArg pc_p, PowArg ps_p, SeedArg sgn_m, SeedArg log_m, PowArg pc_m, PowArg ps_m,
                     ffi::ResultBuffer<ffi::C128, 5> out, int64_t spin, int64_t lmax) {
  return jht_native::guarded([&]() -> ffi::Error {
  const auto cd = coef.dimensions();
  const Shape sh{cd[0], cd[1], cd[2], cd[3], x.dimensions()[0], spin, lmax,
                 sorted_polar_first(x.typed_data(), x.dimensions()[0])};
  if (spin < 0 || spin > 3) return ffi::Error::InvalidArgument("spin must be 0 .. 3");
  if (sh.nch != (spin == 0 ? 1 : 2) || sh.M != lmax + 1 || sh.L1 != lmax + 1)
    return ffi::Error::InvalidArgument("coefficients must be (B, 1 or 2, lmax + 1, lmax + 1)");
  const auto od = out->dimensions();
  if (od[0] != sh.B || od[1] != sh.nch || od[2] != 2 || od[3] != sh.M || od[4] != sh.T)
    return ffi::Error::InvalidArgument("output must be (B, nch, 2, lmax + 1, len(x))");
  if (ls.dimensions()[0] != sh.T || lc.dimensions()[0] != sh.T)
    return ffi::Error::InvalidArgument("ring logarithms must have len(x) entries");
  if (auto e = check_seeds(sh.M, sgn_p, log_p, pc_p, ps_p); e.failure()) return e;
  if (auto e = check_seeds(sh.M, sgn_m, log_m, pc_m, ps_m); e.failure()) return e;
  const Seeds sd[2] = {{sgn_p.typed_data(), log_p.typed_data(), pc_p.typed_data(), ps_p.typed_data()},
                       {sgn_m.typed_data(), log_m.typed_data(), pc_m.typed_data(), ps_m.typed_data()}};
  const auto* c = reinterpret_cast<const double*>(coef.typed_data());
  auto* o = reinterpret_cast<double*>(out->typed_data());
  const double* xv = x.typed_data();
  const RingLogs rl{ls.typed_data(), lc.typed_data()};
  const bool fused = use_fused(sh.B, spin, false);
  // spin 0 at the spin-s width when fused (see the vector widths above); bitwise the same
  // output, as each ring's sums take the same steps in the same order at either width
  auto* synth_m_fn = spin == 0 && !fused ? &spin0::synth_m : &spins::synth_m;
  parallel_for(pool, sh.M, [&](int64_t m) { synth_m_fn(sd, sh, m, xv, rl, c, o, fused); });
  return ffi::Error::Success();
  });
}

ffi::Error AdjointImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::C128, 5> V,
                       ffi::Buffer<ffi::F64, 1> x, SeedArg ls, SeedArg lc, SeedArg sgn_p,
                       SeedArg log_p, PowArg pc_p, PowArg ps_p, SeedArg sgn_m, SeedArg log_m, PowArg pc_m, PowArg ps_m,
                       ffi::ResultBuffer<ffi::C128, 4> out, int64_t spin, int64_t lmax) {
  return jht_native::guarded([&]() -> ffi::Error {
  const auto vd = V.dimensions();
  const Shape sh{vd[0], vd[1], vd[3], lmax + 1, x.dimensions()[0], spin, lmax,
                 sorted_polar_first(x.typed_data(), x.dimensions()[0])};
  if (spin < 0 || spin > 3) return ffi::Error::InvalidArgument("spin must be 0 .. 3");
  if (sh.nch != (spin == 0 ? 1 : 2) || vd[2] != 2 || sh.M != lmax + 1 || vd[4] != sh.T)
    return ffi::Error::InvalidArgument("data must be (B, 1 or 2, 2, lmax + 1, len(x))");
  const auto od = out->dimensions();
  if (od[0] != sh.B || od[1] != sh.nch || od[2] != sh.M || od[3] != sh.L1)
    return ffi::Error::InvalidArgument("output must be (B, nch, lmax + 1, lmax + 1)");
  if (ls.dimensions()[0] != sh.T || lc.dimensions()[0] != sh.T)
    return ffi::Error::InvalidArgument("ring logarithms must have len(x) entries");
  if (auto e = check_seeds(sh.M, sgn_p, log_p, pc_p, ps_p); e.failure()) return e;
  if (auto e = check_seeds(sh.M, sgn_m, log_m, pc_m, ps_m); e.failure()) return e;
  const Seeds sd[2] = {{sgn_p.typed_data(), log_p.typed_data(), pc_p.typed_data(), ps_p.typed_data()},
                       {sgn_m.typed_data(), log_m.typed_data(), pc_m.typed_data(), ps_m.typed_data()}};
  const auto* v = reinterpret_cast<const double*>(V.typed_data());
  auto* o = reinterpret_cast<double*>(out->typed_data());
  const double* xv = x.typed_data();
  const RingLogs rl{ls.typed_data(), lc.typed_data()};
  auto* adjoint_m_fn = spin == 0 ? &spin0::adjoint_m : &spins::adjoint_m;
  const bool fused = use_fused(sh.B, spin, true);
  parallel_for(pool, sh.M, [&](int64_t m) { adjoint_m_fn(sd, sh, m, xv, rl, v, o, fused); });
  return ffi::Error::Success();
  });
}

template <int RankIn, int RankOut>
auto contract_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .template Arg<ffi::Buffer<ffi::C128, RankIn>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()  // x
      .template Arg<SeedArg>()                   // ls
      .template Arg<SeedArg>()                   // lc
      .template Arg<SeedArg>()
      .template Arg<SeedArg>()
      .template Arg<PowArg>()
      .template Arg<PowArg>()
      .template Arg<SeedArg>()
      .template Arg<SeedArg>()
      .template Arg<PowArg>()
      .template Arg<PowArg>()
      .template Ret<ffi::Buffer<ffi::C128, RankOut>>()
      .template Attr<int64_t>("spin")
      .template Attr<int64_t>("lmax");
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_legendre_lambda, LambdaImpl, lambda_binding());
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_legendre_synth, SynthImpl, (contract_binding<4, 5>()));
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_legendre_adjoint, AdjointImpl, (contract_binding<5, 4>()));
