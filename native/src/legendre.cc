// Native CPU Legendre / Wigner-d recursion for jht's spherical-harmonic transforms.
//
// For order m and spin s (|s| <= 3) it produces, for l = lmin .. lmax with
// lmin = max(m, |s|), the functions jht._recursion uses:
//   s == 0: lambda_{l,m}(theta), the normalized associated Legendre function, from the
//           three-term recursion lambda_l = alpha_l x lambda_{l-1} - gamma_l lambda_{l-2};
//   s != 0: {}_s lambda_{l,m}(theta) = pref_l d^l_{-m,s}(theta), pref_l = (-1)^m sqrt((2l+1)/4pi),
//           from the Wigner-d recursion d_l = (alpha_l x + beta_l) d_{l-1} - gamma_l d_{l-2}.
// x = cos(theta). Coefficients are the formulas of jht._recursion._plan_arrays; the seed
// at l = lmin is the one of jht._recursion._seed_vectors_np (constants passed in from
// Python), its log-magnitude evaluated per colatitude.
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
  const double* log_const;  // (M,) theta-independent log-magnitude
  const int64_t* pow_cos;   // (M,) exponent of cos(theta/2) (s != 0)
  const int64_t* pow_sin;   // (M,) exponent of sin(theta/2) (s != 0)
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

// Per-ring logarithms the seeds need, computed once per call: log sin(theta) (spin 0),
// log cos(theta/2) and log sin(theta/2) (spin != 0); -inf at a pole.
struct RingLogs {
  std::vector<double> lsin, lcos_h, lsin_h;

  RingLogs(const double* x, int64_t T) : lsin(T), lcos_h(T), lsin_h(T) {
    for (int64_t t = 0; t < T; ++t) {
      lsin[t] = std::log(std::sqrt(std::fmax(0.0, 1.0 - x[t] * x[t])));
      lcos_h[t] = std::log(std::sqrt(std::fmin(1.0, std::fmax(0.0, (1.0 + x[t]) / 2.0))));
      lsin_h[t] = std::log(std::sqrt(std::fmin(1.0, std::fmax(0.0, (1.0 - x[t]) / 2.0))));
    }
  }
};

// The seed (recursion value at l = lmin: lambda_mm for s == 0, d^lmin for s != 0) of order m
// at ring t as a mantissa and a scale.
inline void seed(const Seeds& sd, int64_t m, int64_t s, const RingLogs& rl, int64_t t,
                 double* mant, int* scale) {
  double log_abs = sd.log_const[m];
  double sign = sd.sign[m];
  if (s == 0) {
    if (m > 0) log_abs += static_cast<double>(m) * rl.lsin[t];
  } else {
    const int64_t pc = sd.pow_cos[m], ps = sd.pow_sin[m];
    if (pc > 0) log_abs += static_cast<double>(pc) * rl.lcos_h[t];
    if (ps > 0) log_abs += static_cast<double>(ps) * rl.lsin_h[t];
  }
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
    seed(sd, m, s, rl, t, &p, &scale);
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
                      ffi::Buffer<ffi::S64, 1> ms, ffi::Buffer<ffi::F64, 1> sign,
                      ffi::Buffer<ffi::F64, 1> log_const, ffi::Buffer<ffi::S64, 1> pow_cos,
                      ffi::Buffer<ffi::S64, 1> pow_sin, ffi::ResultBuffer<ffi::F64, 3> out,
                      int64_t spin, int64_t lmax) {
  const int64_t T = x.dimensions()[0], nm = ms.dimensions()[0], M = lmax + 1;
  if (spin < -3 || spin > 3) return ffi::Error::InvalidArgument("|spin| must be <= 3");
  if (sign.dimensions()[0] != M || log_const.dimensions()[0] != M ||
      pow_cos.dimensions()[0] != M || pow_sin.dimensions()[0] != M)
    return ffi::Error::InvalidArgument("seed vectors must have lmax + 1 entries");
  if (out->dimensions()[0] != nm || out->dimensions()[1] != M || out->dimensions()[2] != T)
    return ffi::Error::InvalidArgument("output shape must be (len(ms), lmax + 1, len(x))");
  const int64_t* mv = ms.typed_data();
  for (int64_t i = 0; i < nm; ++i)
    if (mv[i] < 0 || mv[i] > lmax) return ffi::Error::InvalidArgument("orders must be in [0, lmax]");
  const Seeds sd{sign.typed_data(), log_const.typed_data(), pow_cos.typed_data(),
                 pow_sin.typed_data()};
  const double* xv = x.typed_data();
  double* o = out->typed_data();
  const RingLogs rl(xv, T);
  parallel_for(pool, nm, [&](int64_t i) {
    Coeffs c;
    c.build(mv[i], spin, lmax);
    column(sd, c, mv[i], spin, lmax, xv, rl, T, o + i * M * T);
  });
  return ffi::Error::Success();
}

auto lambda_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .Arg<ffi::Buffer<ffi::F64, 1>>()
      .Arg<ffi::Buffer<ffi::S64, 1>>()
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
// synthesis multiplies the coefficients by pref_l and the adjoint the ring sums. Each order m is one task and owns its rows of the output,
// so results do not depend on the thread count.
// --------------------------------------------------------------------------- //
// Lanes are rings, in explicit vectors (GCC / clang vector extensions): kVW doubles per
// vector (2 on arm64 NEON, 4 with AVX), kNV vectors per block of kBlock rings.
#if defined(__AVX__)
constexpr int kVW = 4;
#else
constexpr int kVW = 2;
#endif
constexpr int kNV = 4;
constexpr int kBlock = kVW * kNV;

// Register groups (ring vectors whose accumulators or ring data a loop holds at once) and
// whether the +-s recursions of a pair step together. The defaults fit the vector registers:
// 32 on arm64 NEON, 16 on AVX2, where wider groups spill to the stack in every hot loop.
// Results do not depend on the synthesis group or the pairing; the adjoint groups set the
// order of its sums over rings. Overridable at build time (-DJHT_LEG_...) for tuning.
#if defined(__AVX__) && !defined(__AVX512F__)
#define JHT_LEG_DEFAULTS_ 2, 2, 1, 0
#else
#define JHT_LEG_DEFAULTS_ 4, 4, 2, 1
#endif
constexpr int kDefaults_[] = {JHT_LEG_DEFAULTS_};
#ifdef JHT_LEG_SYNTH_G
constexpr int kSynthG = JHT_LEG_SYNTH_G;  // synthesis contraction, spin 0 and spin s
#else
constexpr int kSynthG = kDefaults_[0];
#endif
#ifdef JHT_LEG_ADJ_G0
constexpr int kAdjG0 = JHT_LEG_ADJ_G0;  // adjoint contraction, spin 0
#else
constexpr int kAdjG0 = kDefaults_[1];
#endif
#ifdef JHT_LEG_ADJ_GS
constexpr int kAdjGS = JHT_LEG_ADJ_GS;  // adjoint contraction, spin s
#else
constexpr int kAdjGS = kDefaults_[2];
#endif
#ifdef JHT_LEG_PAIR
constexpr bool kPairTogether = JHT_LEG_PAIR;  // +-s recursions in one loop once ready
#else
constexpr bool kPairTogether = kDefaults_[3];
#endif
static_assert(kNV % kSynthG == 0 && kNV % kAdjG0 == 0 && kNV % kAdjGS == 0,
              "kNV must be a multiple of the register group sizes");
typedef double vd __attribute__((vector_size(8 * kVW)));
typedef int64_t vi __attribute__((vector_size(8 * kVW)));

inline vd splat(double a) {  // a broadcast (vd{} + a would be an add: -0 + 0 = +0)
  vd r;
  for (int i = 0; i < kVW; ++i) r[i] = a;
  return r;
}

inline double lane(const vd* v, int i) { return v[i / kVW][i % kVW]; }

// Recursion state of a block of kBlock rings for one (m, spin). p is mu at the current l
// (lambda_l / (pref_l f_l)): synthesis puts pref_l f_l on the coefficients and the adjoint
// applies it after the ring sum.
// cf is 1 for a lane whose scale is 0 (its value counts) and 0 otherwise. Lanes past the
// block's rings carry zeros. Phases: `silent` (no lane counts: recursion only), checked steps
// (some lanes still below range: rescale on overflow, values times cf), then `ready` (every
// lane at scale 0; values never leave the range again, so no checks).
struct Block {
  vd x[kNV], p[kNV], q[kNV], cf[kNV];
  int scale[kBlock];
  bool ready = false, silent = true;

  void flags() {
    ready = true;
    silent = true;
    for (int i = 0; i < kBlock; ++i) {
      cf[i / kVW][i % kVW] = scale[i] == 0 ? 1.0 : 0.0;
      ready = ready && scale[i] == 0;
      silent = silent && scale[i] != 0;
    }
  }

  void start(const Seeds& sd, int64_t m, int64_t s, const double* xs, const RingLogs& rl,
             int64_t t0, int n) {
    for (int i = 0; i < kBlock; ++i) {
      double xi = 0.0, pi = 0.0;
      scale[i] = 0;
      if (i < n) {
        xi = xs[t0 + i];
        seed(sd, m, s, rl, t0 + i, &pi, &scale[i]);
      }
      x[i / kVW][i % kVW] = xi;
      p[i / kVW][i % kVW] = pi;
    }
    for (int k = 0; k < kNV; ++k) q[k] = vd{};
    flags();
  }

  // The values that count at the current l.
  void values(vd* lam) const {
    for (int k = 0; k < kNV; ++k) lam[k] = ready ? p[k] : cf[k] * p[k];
  }
};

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

constexpr int kChunk = 32;  // l values per lambda buffer
typedef vd Lam[kChunk][kNV];

// Fill lam[j] with the values at l0 + j, j < nl, of a ready block (every lane in range): the
// steps run on local copies of the state, which the compiler keeps in registers. Two steps
// per iteration, so p and q trade roles instead of being moved.
inline void fill_ready(const Coeffs& c, int64_t l0, int nl, Block& bk, vd (*lam)[kNV]) {
  vd x[kNV], p[kNV], q[kNV];
  for (int k = 0; k < kNV; ++k) {
    x[k] = bk.x[k];
    p[k] = bk.p[k];
    q[k] = bk.q[k];
  }
  const double* al = c.alpha.data() + l0;
  const double* be = c.beta.data() + l0;
  int j = 0;
  for (; j + 1 < nl; j += 2) {
    const vd a0 = splat(al[j]), b0 = splat(be[j]), a1 = splat(al[j + 1]), b1 = splat(be[j + 1]);
    for (int k = 0; k < kNV; ++k) {
      q[k] += (a0 * x[k] + b0) * p[k];  // the value at l0 + j
      lam[j][k] = q[k];
      p[k] += (a1 * x[k] + b1) * q[k];  // at l0 + j + 1
      lam[j + 1][k] = p[k];
    }
  }
  if (j < nl) {
    const vd a = splat(al[j]), b = splat(be[j]);
    for (int k = 0; k < kNV; ++k) {
      const vd r = q[k] + (a * x[k] + b) * p[k];
      q[k] = p[k];
      p[k] = r;
      lam[j][k] = r;
    }
  }
  for (int k = 0; k < kNV; ++k) {
    bk.p[k] = p[k];
    bk.q[k] = q[k];
  }
}

// fill_ready for the +s and -s blocks of a spin-s pair together: the same steps, with twice
// the independent chains per iteration (each step waits on the one before).
inline void fill_ready2(const Coeffs& cp, int64_t l0, int nl, Block& bp, Block& bm,
                        vd (*lp)[kNV], vd (*lm)[kNV]) {
  vd x[kNV], pp[kNV], qp[kNV], pm[kNV], qm[kNV];
  for (int k = 0; k < kNV; ++k) {
    x[k] = bp.x[k];
    pp[k] = bp.p[k];
    qp[k] = bp.q[k];
    pm[k] = bm.p[k];
    qm[k] = bm.q[k];
  }
  // -s: t_- = a x - b_+ is formed as -t_- = (-a) x + b_+ (exactly, one rounding) and
  // subtracted: with a x + b_+ and a x - b_+ the compiler would share a x and round twice.
  const double* al = cp.alpha.data() + l0;  // the same for -s
  const double* bep = cp.beta.data() + l0;
  int j = 0;
  for (; j + 1 < nl; j += 2) {
    const vd a0 = splat(al[j]), a1 = splat(al[j + 1]);
    const vd n0 = splat(-al[j]), n1 = splat(-al[j + 1]);
    const vd b0 = splat(bep[j]), b1 = splat(bep[j + 1]);
    for (int k = 0; k < kNV; ++k) {
      qp[k] += (a0 * x[k] + b0) * pp[k];
      qm[k] -= (n0 * x[k] + b0) * pm[k];
      lp[j][k] = qp[k];
      lm[j][k] = qm[k];
      pp[k] += (a1 * x[k] + b1) * qp[k];
      pm[k] -= (n1 * x[k] + b1) * qm[k];
      lp[j + 1][k] = pp[k];
      lm[j + 1][k] = pm[k];
    }
  }
  if (j < nl) {
    const vd a = splat(al[j]), na = splat(-al[j]), b = splat(bep[j]);
    for (int k = 0; k < kNV; ++k) {
      const vd rp = qp[k] + (a * x[k] + b) * pp[k];
      const vd rm = qm[k] - (na * x[k] + b) * pm[k];
      qp[k] = pp[k];
      pp[k] = rp;
      qm[k] = pm[k];
      pm[k] = rm;
      lp[j][k] = rp;
      lm[j][k] = rm;
    }
  }
  for (int k = 0; k < kNV; ++k) {
    bp.p[k] = pp[k];
    bp.q[k] = qp[k];
    bm.p[k] = pm[k];
    bm.q[k] = qm[k];
  }
}

// Steps of a block not yet ready, from l0 for up to nl values: like fill_ready, on local
// copies, with the range check; returns at the first overflow (state written back, the step
// done but not rescaled) or after nl steps. Writes lam[j] = cf * value and returns the count
// of values written. *over says whether it stopped at an overflow.
inline int fill_checked(const Coeffs& c, int64_t l0, int nl, Block& bk, vd (*lam)[kNV],
                        bool* over) {
  vd x[kNV], p[kNV], q[kNV], cf[kNV];
  for (int k = 0; k < kNV; ++k) {
    x[k] = bk.x[k];
    p[k] = bk.p[k];
    q[k] = bk.q[k];
    cf[k] = bk.cf[k];
  }
  const vd big = splat(kBig), nbig = splat(-kBig);
  int j = 0;
  *over = false;
  for (; j < nl; ++j) {
    const int64_t l = l0 + j;
    const vd a = splat(c.alpha[l]), b = splat(c.beta[l]);
    vi ov = vi{};
    for (int k = 0; k < kNV; ++k) {
      const vd r = q[k] + (a * x[k] + b) * p[k];
      q[k] = p[k];
      p[k] = r;
      ov |= (r > big) | (r < nbig);
    }
    int64_t any = 0;
    for (int i = 0; i < kVW; ++i) any |= ov[i];
    if (any) {
      *over = true;
      break;
    }
    for (int k = 0; k < kNV; ++k) lam[j][k] = cf[k] * p[k];
  }
  for (int k = 0; k < kNV; ++k) {
    bk.p[k] = p[k];
    bk.q[k] = q[k];
  }
  return j;
}

// Fill lam[j] for l0 + j, j < nl (l0 >= lmin; at lmin the block is started): ready blocks by
// fill_ready, others by fill_checked, rescaling at each overflow. Returns whether any value
// counted.
inline bool fill(const Seeds& sd, const Coeffs& c, int64_t m, int64_t s, const double* x,
                 const RingLogs& rl, int64_t t0, int n, int64_t l0, int nl, Block& bk, Lam& lam) {
  bool counted = false;
  int j = 0;
  if (l0 == c.lmin) {
    bk.start(sd, m, s, x, rl, t0, n);
    bk.values(lam[0]);
    counted = !bk.silent;
    j = 1;
  }
  while (j < nl && !bk.ready) {
    const bool silent = bk.silent;
    bool over;
    const int done = fill_checked(c, l0 + j, nl - j, bk, lam + j, &over);
    counted = counted || (done > 0 && !silent);
    j += done;
    if (!over) break;
    // the step to l0 + j overflowed in some lane: rescale (updates cf, ready, silent)
    for (int i = 0; i < kBlock; ++i)
      if (std::fabs(lane(bk.p, i)) > kBig) {
        bk.p[i / kVW][i % kVW] *= kSmall;
        bk.q[i / kVW][i % kVW] *= kSmall;
        ++bk.scale[i];
      }
    bk.flags();
    bk.values(lam[j]);
    counted = counted || !bk.silent;
    ++j;
  }
  if (j < nl) {
    fill_ready(c, l0 + j, nl - j, bk, lam + j);
    counted = true;
  }
  return counted;
}

// fill for both blocks of a spin-s pair (sd[0], cp: +s; sd[1], cm: -s): together once both
// are ready. Returns whether any value counted.
inline bool fill_pair(const Seeds* sd, const Coeffs& cp, const Coeffs& cm, int64_t m, int64_t s,
                      const double* x, const RingLogs& rl, int64_t t0, int n, int64_t l0, int nl,
                      Block& bp, Block& bm, Lam& lp, Lam& lm) {
  if (kPairTogether && l0 > cp.lmin && bp.ready && bm.ready) {
    fill_ready2(cp, l0, nl, bp, bm, lp, lm);
    return true;
  }
  const bool counted = fill(sd[0], cp, m, s, x, rl, t0, n, l0, nl, bp, lp);
  return fill(sd[1], cm, m, -s, x, rl, t0, n, l0, nl, bm, lm) || counted;
}

// Synthesis of order m: coef (B, nch, M, L1) complex -> out (B, nch, 2, M, T) complex.
// Spin 0 sums even and odd l apart (north = even + odd, south = even - odd).
void synth_m(const Seeds* sd, const Shape& sh, int64_t m, const double* x, const RingLogs& rl,
             const double* coef, double* out) {
  const int64_t s = sh.spin, B = sh.B, nch = sh.nch, M = sh.M, L1 = sh.L1, T = sh.T;
  Coeffs cp, cm;
  cp.build(m, s, sh.lmax);
  if (s != 0) cm.negate_spin_of(cp);
  const int64_t lmin = cp.lmin;
  constexpr int K = kBlock, N = kNV;
  // per b, vectors: spin 0 [even re, even im, odd re, odd im][N]; spin s [FpN, FpS, FmN, FmS][re/im][N]
  const int64_t per_b = (s == 0 ? 4 : 8) * N;
  std::vector<vd> acc(B * per_b);
  // the coefficients of order m times pref, (b, ch, l, re/im), formed once for all ring blocks
  std::vector<double> cs(B * nch * L1 * 2, 0.0);
  for (int64_t bc = 0; bc < B * nch; ++bc) {
    const double* c = coef + 2 * ((bc * M + m) * L1);
    double* d = cs.data() + 2 * bc * L1;
    for (int64_t l = lmin; l <= sh.lmax; ++l) {
      d[2 * l] = c[2 * l] * cp.pref[l];
      d[2 * l + 1] = c[2 * l + 1] * cp.pref[l];
    }
  }
  Lam lp, lm;
  bool rest_silent = false;
  for (int64_t t0 = ((T - 1) / K) * K; t0 >= 0; t0 -= K) {
    const int n = static_cast<int>(std::min<int64_t>(K, T - t0));
    std::fill(acc.begin(), acc.end(), vd{});
    Block bp, bm;
    bool any = false;
    for (int64_t l0 = lmin; l0 <= sh.lmax && !rest_silent; l0 += kChunk) {
      const int nl = static_cast<int>(std::min<int64_t>(kChunk, sh.lmax + 1 - l0));
      const bool counted = s == 0 ? fill(sd[0], cp, m, s, x, rl, t0, n, l0, nl, bp, lp)
                                  : fill_pair(sd, cp, cm, m, s, x, rl, t0, n, l0, nl, bp, bm, lp, lm);
      if (!counted) continue;
      any = true;
      for (int64_t b = 0; b < B; ++b) {
        vd* a = acc.data() + b * per_b;
        if (s == 0) {
          const double* c = cs.data() + 2 * (b * L1 + l0);
          for (int g = 0; g < N; g += kSynthG) {
            constexpr int G = kSynthG;
            vd er[G], ei[G], orr[G], oi[G];
            for (int k = 0; k < G; ++k) {
              er[k] = a[g + k];
              ei[k] = a[N + g + k];
              orr[k] = a[2 * N + g + k];
              oi[k] = a[3 * N + g + k];
            }
            int j = 0;
            if (l0 & 1) {  // start on an odd l: one step so the pairs below run (even, odd)
              const vd cr = splat(c[0]), ci = splat(c[1]);
              for (int k = 0; k < G; ++k) {
                orr[k] += cr * lp[0][g + k];
                oi[k] += ci * lp[0][g + k];
              }
              j = 1;
            }
            for (; j + 1 < nl; j += 2) {
              const vd cr0 = splat(c[2 * j]), ci0 = splat(c[2 * j + 1]);
              const vd cr1 = splat(c[2 * j + 2]), ci1 = splat(c[2 * j + 3]);
              for (int k = 0; k < G; ++k) {
                er[k] += cr0 * lp[j][g + k];
                ei[k] += ci0 * lp[j][g + k];
                orr[k] += cr1 * lp[j + 1][g + k];
                oi[k] += ci1 * lp[j + 1][g + k];
              }
            }
            if (j < nl) {  // a last even l
              const vd cr = splat(c[2 * j]), ci = splat(c[2 * j + 1]);
              for (int k = 0; k < G; ++k) {
                er[k] += cr * lp[j][g + k];
                ei[k] += ci * lp[j][g + k];
              }
            }
            for (int k = 0; k < G; ++k) {
              a[g + k] = er[k];
              a[N + g + k] = ei[k];
              a[2 * N + g + k] = orr[k];
              a[3 * N + g + k] = oi[k];
            }
          }
          continue;
        }
        // pass 1: Fp (north from lam+, south from lam-); pass 2: Fm (north lam-, south lam+).
        // The south takes (-1)^l: steps run in (even, odd) pairs, the odd one subtracting.
        for (int pass = 0; pass < 2; ++pass) {
          const double* cc = cs.data() + 2 * ((b * 2 + pass) * L1 + l0);
          Lam& ln = pass == 0 ? lp : lm;
          Lam& ls = pass == 0 ? lm : lp;
          vd* ab = a + pass * 4 * N;  // [north re, north im, south re, south im][N]
          for (int g = 0; g < N; g += kSynthG) {
            constexpr int G = kSynthG;
            vd nr[G], ni[G], sr[G], si[G];
            for (int k = 0; k < G; ++k) {
              nr[k] = ab[g + k];
              ni[k] = ab[N + g + k];
              sr[k] = ab[2 * N + g + k];
              si[k] = ab[3 * N + g + k];
            }
            int j = 0;
            if (l0 & 1) {  // start on an odd l
              const vd vr = splat(cc[0]), vi = splat(cc[1]);
              for (int k = 0; k < G; ++k) {
                nr[k] += vr * ln[0][g + k];
                ni[k] += vi * ln[0][g + k];
                sr[k] -= vr * ls[0][g + k];
                si[k] -= vi * ls[0][g + k];
              }
              j = 1;
            }
            for (; j + 1 < nl; j += 2) {
              const vd vr0 = splat(cc[2 * j]), vi0 = splat(cc[2 * j + 1]);
              const vd vr1 = splat(cc[2 * j + 2]), vi1 = splat(cc[2 * j + 3]);
              for (int k = 0; k < G; ++k) {
                nr[k] += vr0 * ln[j][g + k];
                ni[k] += vi0 * ln[j][g + k];
                sr[k] += vr0 * ls[j][g + k];
                si[k] += vi0 * ls[j][g + k];
                nr[k] += vr1 * ln[j + 1][g + k];
                ni[k] += vi1 * ln[j + 1][g + k];
                sr[k] -= vr1 * ls[j + 1][g + k];
                si[k] -= vi1 * ls[j + 1][g + k];
              }
            }
            if (j < nl) {  // a last even l
              const vd vr = splat(cc[2 * j]), vi = splat(cc[2 * j + 1]);
              for (int k = 0; k < G; ++k) {
                nr[k] += vr * ln[j][g + k];
                ni[k] += vi * ln[j][g + k];
                sr[k] += vr * ls[j][g + k];
                si[k] += vi * ls[j][g + k];
              }
            }
            for (int k = 0; k < G; ++k) {
              ab[g + k] = nr[k];
              ab[N + g + k] = ni[k];
              ab[2 * N + g + k] = sr[k];
              ab[3 * N + g + k] = si[k];
            }
          }
        }
      }
    }
    if (!any && sh.polar_first && lmin <= sh.lmax) rest_silent = true;
    for (int64_t b = 0; b < B; ++b) {
      const vd* a = acc.data() + b * per_b;
      for (int64_t ch = 0; ch < nch; ++ch)
        for (int ns = 0; ns < 2; ++ns) {
          double* o = out + 2 * ((((b * nch + ch) * 2 + ns) * M + m) * T + t0);
          for (int i = 0; i < n; ++i) {
            if (s == 0) {  // north = even + odd, south = even - odd
              const double sg = ns ? -1.0 : 1.0;
              o[2 * i] = lane(a, i) + sg * lane(a + 2 * N, i);
              o[2 * i + 1] = lane(a + N, i) + sg * lane(a + 3 * N, i);
            } else {
              const vd* r = a + (ch * 2 + ns) * 2 * N;
              o[2 * i] = lane(r, i);
              o[2 * i + 1] = lane(r + N, i);
            }
          }
        }
    }
  }
}

// One l of the spin-0 adjoint for the ring vectors k0 .. k0 + G - 1 of a block: the ring data
// (re, im) of the l's parity in w[k][2], accumulated into a[0..1] (re, im) without reduction.
template <int G>
inline void adj_step0(vd* a, const vd* lam, const vd (*w)[2]) {
  vd ar = a[0], ai = a[1];
  for (int k = 0; k < G; ++k) {
    ar += lam[k] * w[k][0];
    ai += lam[k] * w[k][1];
  }
  a[0] = ar;
  a[1] = ai;
}

// One l of the spin-s adjoint for G ring vectors: a0 += lam+ Vpn + par lam- Sp,
// a1 += lam- Vmn + par lam+ Sm (re, im), par = (-1)^l = -1 when Odd. w[k] holds
// [Vpn re, Vpn im, Sp re, Sp im, Vmn re, Vmn im, Sm re, Sm im].
template <int G, bool Odd>
inline void adj_step_s(vd* a0, vd* a1, const vd* lp, const vd* lm, const vd (*w)[8]) {
  vd pr = a0[0], pi = a0[1], mr = a1[0], mi = a1[1];
  for (int k = 0; k < G; ++k) {
    pr += lp[k] * w[k][0];
    pi += lp[k] * w[k][1];
    mr += lm[k] * w[k][4];
    mi += lm[k] * w[k][5];
    if (Odd) {
      pr -= lm[k] * w[k][2];
      pi -= lm[k] * w[k][3];
      mr -= lp[k] * w[k][6];
      mi -= lp[k] * w[k][7];
    } else {
      pr += lm[k] * w[k][2];
      pi += lm[k] * w[k][3];
      mr += lp[k] * w[k][6];
      mi += lp[k] * w[k][7];
    }
  }
  a0[0] = pr;
  a0[1] = pi;
  a1[0] = mr;
  a1[1] = mi;
}

// Adjoint of order m: V (B, nch, 2, M, T) complex -> out (B, nch, M, L1) complex. Spin 0
// contracts even l with V_north + V_south and odd l with V_north - V_south. Per l the sums
// over rings stay vectors across all ring blocks (one horizontal sum per (m, l) at the end);
// within a block the ring data of a few vectors at a time is held in registers.
void adjoint_m(const Seeds* sd, const Shape& sh, int64_t m, const double* x, const RingLogs& rl,
               const double* V, double* out) {
  const int64_t s = sh.spin, B = sh.B, nch = sh.nch, M = sh.M, L1 = sh.L1, T = sh.T;
  Coeffs cp, cm;
  cp.build(m, s, sh.lmax);
  if (s != 0) cm.negate_spin_of(cp);
  const int64_t lmin = cp.lmin;
  constexpr int K = kBlock, N = kNV;
  constexpr int G0 = kAdjG0, GS = kAdjGS;  // ring vectors per register group
  std::vector<vd> acc(B * nch * L1 * 2, vd{});  // (b, ch, l, re/im), before pref
  // ring data per b: spin 0 [k][N+S re, N+S im, N-S re, N-S im];
  // spin s [k][Vpn re, Vpn im, Sp re, Sp im, Vmn re, Vmn im, Sm re, Sm im]
  const int per_k = s == 0 ? 4 : 8;
  std::vector<vd> v(B * N * per_k);
  Lam lp, lm;
  for (int64_t t0 = ((T - 1) / K) * K; t0 >= 0; t0 -= K) {
    const int n = static_cast<int>(std::min<int64_t>(K, T - t0));
    std::fill(v.begin(), v.end(), vd{});
    for (int64_t b = 0; b < B; ++b) {
      vd* d = v.data() + b * N * per_k;
      for (int64_t ch = 0; ch < nch; ++ch)
        for (int ns = 0; ns < 2; ++ns) {
          const double* src = V + 2 * ((((b * nch + ch) * 2 + ns) * M + m) * T + t0);
          for (int i = 0; i < n; ++i) {
            vd* r = d + (i / kVW) * per_k;
            const int jj = i % kVW;
            if (s == 0) {
              const double sg = ns ? -1.0 : 1.0;
              r[0][jj] += src[2 * i];
              r[1][jj] += src[2 * i + 1];
              r[2][jj] += sg * src[2 * i];
              r[3][jj] += sg * src[2 * i + 1];
            } else {  // ch 0: Vpn, Sp; ch 1: Vmn, Sm
              r[4 * ch + 2 * ns][jj] = src[2 * i];
              r[4 * ch + 2 * ns + 1][jj] = src[2 * i + 1];
            }
          }
        }
    }
    Block bp, bm;
    bool any = false;
    for (int64_t l0 = lmin; l0 <= sh.lmax; l0 += kChunk) {
      const int nl = static_cast<int>(std::min<int64_t>(kChunk, sh.lmax + 1 - l0));
      const bool counted = s == 0 ? fill(sd[0], cp, m, s, x, rl, t0, n, l0, nl, bp, lp)
                                  : fill_pair(sd, cp, cm, m, s, x, rl, t0, n, l0, nl, bp, bm, lp, lm);
      if (!counted) continue;
      any = true;
      for (int64_t b = 0; b < B; ++b) {
        const vd* wb = v.data() + b * N * per_k;
        if (s == 0) {
          vd* a = acc.data() + 2 * (b * L1 + l0);
          for (int g = 0; g < N; g += G0) {
            vd we[G0][2], wo[G0][2];  // even l: N+S; odd l: N-S
            for (int k = 0; k < G0; ++k) {
              const vd* r = wb + (g + k) * 4;
              we[k][0] = r[0];
              we[k][1] = r[1];
              wo[k][0] = r[2];
              wo[k][1] = r[3];
            }
            int j = 0;
            if (l0 & 1) {
              adj_step0<G0>(a, lp[0] + g, wo);
              j = 1;
            }
            for (; j + 1 < nl; j += 2) {
              adj_step0<G0>(a + 2 * j, lp[j] + g, we);
              adj_step0<G0>(a + 2 * j + 2, lp[j + 1] + g, wo);
            }
            if (j < nl) adj_step0<G0>(a + 2 * j, lp[j] + g, we);
          }
          continue;
        }
        vd* a0 = acc.data() + 2 * ((b * 2 + 0) * L1 + l0);
        vd* a1 = acc.data() + 2 * ((b * 2 + 1) * L1 + l0);
        for (int g = 0; g < N; g += GS) {
          vd w[GS][8];
          for (int k = 0; k < GS; ++k)
            for (int c = 0; c < 8; ++c) w[k][c] = wb[(g + k) * 8 + c];
          int j = 0;
          if (l0 & 1) {
            adj_step_s<GS, true>(a0, a1, lp[0] + g, lm[0] + g, w);
            j = 1;
          }
          for (; j + 1 < nl; j += 2) {
            adj_step_s<GS, false>(a0 + 2 * j, a1 + 2 * j, lp[j] + g, lm[j] + g, w);
            adj_step_s<GS, true>(a0 + 2 * j + 2, a1 + 2 * j + 2, lp[j + 1] + g, lm[j + 1] + g, w);
          }
          if (j < nl) adj_step_s<GS, false>(a0 + 2 * j, a1 + 2 * j, lp[j] + g, lm[j] + g, w);
        }
      }
    }
    if (!any && sh.polar_first) break;  // the rings nearer the pole contribute zeros
  }
  for (int64_t b = 0; b < B; ++b)
    for (int64_t ch = 0; ch < nch; ++ch) {
      double* o = out + 2 * ((b * nch + ch) * M + m) * L1;
      const vd* src = acc.data() + 2 * (b * nch + ch) * L1;
      for (int64_t l = 0; l < L1; ++l) {
        const double pref = l < lmin ? 0.0 : cp.pref[l];
        double re = src[2 * l][0], im = src[2 * l + 1][0];
        for (int i = 1; i < kVW; ++i) {
          re += src[2 * l][i];
          im += src[2 * l + 1][i];
        }
        o[2 * l] = pref * re;
        o[2 * l + 1] = pref * im;
      }
    }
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
                     ffi::Buffer<ffi::F64, 1> x, SeedArg sgn_p, SeedArg log_p, PowArg pc_p,
                     PowArg ps_p, SeedArg sgn_m, SeedArg log_m, PowArg pc_m, PowArg ps_m,
                     ffi::ResultBuffer<ffi::C128, 5> out, int64_t spin, int64_t lmax) {
  const auto cd = coef.dimensions();
  const Shape sh{cd[0], cd[1], cd[2], cd[3], x.dimensions()[0], spin, lmax,
                 sorted_polar_first(x.typed_data(), x.dimensions()[0])};
  if (spin < 0 || spin > 3) return ffi::Error::InvalidArgument("spin must be 0 .. 3");
  if (sh.nch != (spin == 0 ? 1 : 2) || sh.M != lmax + 1 || sh.L1 != lmax + 1)
    return ffi::Error::InvalidArgument("coefficients must be (B, 1 or 2, lmax + 1, lmax + 1)");
  const auto od = out->dimensions();
  if (od[0] != sh.B || od[1] != sh.nch || od[2] != 2 || od[3] != sh.M || od[4] != sh.T)
    return ffi::Error::InvalidArgument("output must be (B, nch, 2, lmax + 1, len(x))");
  if (auto e = check_seeds(sh.M, sgn_p, log_p, pc_p, ps_p); e.failure()) return e;
  if (auto e = check_seeds(sh.M, sgn_m, log_m, pc_m, ps_m); e.failure()) return e;
  const Seeds sd[2] = {{sgn_p.typed_data(), log_p.typed_data(), pc_p.typed_data(), ps_p.typed_data()},
                       {sgn_m.typed_data(), log_m.typed_data(), pc_m.typed_data(), ps_m.typed_data()}};
  const auto* c = reinterpret_cast<const double*>(coef.typed_data());
  auto* o = reinterpret_cast<double*>(out->typed_data());
  const double* xv = x.typed_data();
  const RingLogs rl(xv, sh.T);
  parallel_for(pool, sh.M, [&](int64_t m) { synth_m(sd, sh, m, xv, rl, c, o); });
  return ffi::Error::Success();
}

ffi::Error AdjointImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::C128, 5> V,
                       ffi::Buffer<ffi::F64, 1> x, SeedArg sgn_p, SeedArg log_p, PowArg pc_p,
                       PowArg ps_p, SeedArg sgn_m, SeedArg log_m, PowArg pc_m, PowArg ps_m,
                       ffi::ResultBuffer<ffi::C128, 4> out, int64_t spin, int64_t lmax) {
  const auto vd = V.dimensions();
  const Shape sh{vd[0], vd[1], vd[3], lmax + 1, x.dimensions()[0], spin, lmax,
                 sorted_polar_first(x.typed_data(), x.dimensions()[0])};
  if (spin < 0 || spin > 3) return ffi::Error::InvalidArgument("spin must be 0 .. 3");
  if (sh.nch != (spin == 0 ? 1 : 2) || vd[2] != 2 || sh.M != lmax + 1 || vd[4] != sh.T)
    return ffi::Error::InvalidArgument("data must be (B, 1 or 2, 2, lmax + 1, len(x))");
  const auto od = out->dimensions();
  if (od[0] != sh.B || od[1] != sh.nch || od[2] != sh.M || od[3] != sh.L1)
    return ffi::Error::InvalidArgument("output must be (B, nch, lmax + 1, lmax + 1)");
  if (auto e = check_seeds(sh.M, sgn_p, log_p, pc_p, ps_p); e.failure()) return e;
  if (auto e = check_seeds(sh.M, sgn_m, log_m, pc_m, ps_m); e.failure()) return e;
  const Seeds sd[2] = {{sgn_p.typed_data(), log_p.typed_data(), pc_p.typed_data(), ps_p.typed_data()},
                       {sgn_m.typed_data(), log_m.typed_data(), pc_m.typed_data(), ps_m.typed_data()}};
  const auto* v = reinterpret_cast<const double*>(V.typed_data());
  auto* o = reinterpret_cast<double*>(out->typed_data());
  const double* xv = x.typed_data();
  const RingLogs rl(xv, sh.T);
  parallel_for(pool, sh.M, [&](int64_t m) { adjoint_m(sd, sh, m, xv, rl, v, o); });
  return ffi::Error::Success();
}

template <int RankIn, int RankOut>
auto contract_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::ThreadPool>()
      .template Arg<ffi::Buffer<ffi::C128, RankIn>>()
      .template Arg<ffi::Buffer<ffi::F64, 1>>()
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
