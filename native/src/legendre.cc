// Native CPU Legendre / Wigner-d recursion for jht's spherical-harmonic transforms.
//
// For order m and spin s (|s| <= 3) it produces, for l = lmin .. lmax with
// lmin = max(m, |s|), the functions jht._recursion uses:
//   s == 0: lambda_{l,m}(theta), the normalized associated Legendre function, by the
//           three-term recursion lambda_l = a_l x lambda_{l-1} - b_l lambda_{l-2};
//   s != 0: {}_s lambda_{l,m}(theta) = pref_l d^l_{-m,s}(theta), pref_l = (-1)^m sqrt((2l+1)/4pi),
//           by the Wigner-d recursion d_l = (alpha_l x + beta_l) d_{l-1} - gamma_l d_{l-2},
//           pref_l applied to each value. (Folding pref_l into the recurrence coefficients
//           costs accuracy near the poles, ~2x on average and up to ~25x per column against
//           50-digit values at theta = 1e-3, l <= 4000.)
// x = cos(theta). Coefficients are the formulas of jht._recursion._plan_arrays; the seed
// at l = lmin is the one of jht._recursion._seed_vectors_np (constants passed in from
// Python), its log-magnitude evaluated per colatitude.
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

// Recurrence coefficients of one (m, s): index l produces the value at l, l = lmin+1 .. lmax;
// pref[l] turns the recursion's value into lambda (1 for s == 0).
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
  }
};

// The seed (recursion value at l = lmin: lambda_mm for s == 0, d^lmin for s != 0) of order m
// at x = cos(theta) as a mantissa and a scale.
inline void seed(const Seeds& sd, int64_t m, int64_t s, double x, double* mant, int* scale) {
  double log_abs = sd.log_const[m];
  double sign = sd.sign[m];
  if (s == 0) {
    if (m > 0) log_abs += static_cast<double>(m) * std::log(std::sqrt(std::fmax(0.0, 1.0 - x * x)));
  } else {
    const int64_t pc = sd.pow_cos[m], ps = sd.pow_sin[m];
    if (pc > 0)
      log_abs += static_cast<double>(pc) * std::log(std::sqrt(std::fmin(1.0, std::fmax(0.0, (1.0 + x) / 2.0))));
    if (ps > 0)
      log_abs += static_cast<double>(ps) * std::log(std::sqrt(std::fmin(1.0, std::fmax(0.0, (1.0 - x) / 2.0))));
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
            const double* x, int64_t T, double* out) {
  for (int64_t i = 0; i < (lmax + 1) * T; ++i) out[i] = 0.0;
  const int64_t lmin = c.lmin;
  for (int64_t t = 0; t < T; ++t) {
    double p, q = 0.0;
    int scale;
    seed(sd, m, s, x[t], &p, &scale);
    out[lmin * T + t] = scale == 0 ? c.pref[lmin] * p : 0.0;
    for (int64_t l = lmin + 1; l <= lmax; ++l) {
      const double r = (c.alpha[l] * x[t] + c.beta[l]) * p - c.gamma[l] * q;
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
  parallel_for(pool, nm, [&](int64_t i) {
    Coeffs c;
    c.build(mv[i], spin, lmax);
    column(sd, c, mv[i], spin, lmax, xv, T, o + i * M * T);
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

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_legendre_lambda, LambdaImpl, lambda_binding());
