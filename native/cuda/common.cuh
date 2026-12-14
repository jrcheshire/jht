// Device code shared by jht's CUDA kernels: the Legendre / Wigner-d recursion of
// native/src/legendre.cc (see there for the derivation), evaluated per thread (one ring per
// thread), with the recurrence coefficients built 32 l at a time by one warp.
//
// For order m and spin s (|s| <= 3), l = lmin .. lmax, lmin = max(m, |s|), x = cos(theta):
//   s == 0: lambda_l = alpha_l x lambda_{l-1} - gamma_l lambda_{l-2};
//   s != 0: d_l = (alpha_l x + beta_l) d_{l-1} - gamma_l d_{l-2}, lambda = pref_l d.
// The kernels step nu_l = eps_k mu_l (mu_l = value_l / f_l, f_lmin = f_lmin+1 = 1,
// f_l = gamma_l f_{l-2}; eps = +, -, -, + for k = l - lmin mod 4) with two fused multiply-adds,
// nu_l = nu_{l-2} + (alpha'_l x + beta'_l) nu_{l-1}, alpha' and beta' rescaled and signed;
// pref'_l = eps_k pref_l f_l turns nu_l into lambda_l. f is a running product along each parity
// chain of l, computed here by a warp scan with a carry between chunks (legendre.cc: a
// sequential loop), so values agree with the CPU kernels to rounding, not bitwise.
//
// Range: a value is a mantissa times 2^(kExp * scale); a pair (p, q) whose mantissa passes
// 2^(kExp/2) is multiplied by 2^-kExp and the scale incremented. Values at a negative scale are
// below ~5e-91 and count as zero; values never exceed O(sqrt(l)), so the scale never passes 0.

#pragma once

#include <cstdint>

namespace jht_cuda {

constexpr int kExp = 600;
constexpr double kBig = 0x1p+300;    // 2^(kExp/2): rescale above this
constexpr double kSmall = 0x1p-600;  // 2^-kExp
constexpr double kLn2 = 0.693147180559945309417232121458176568;
constexpr double kInv4Pi = 0.0795774715459476678844418816862571882;  // 1 / (4 pi)
constexpr int kLC = 32;                 // l per coefficient chunk: one warp, one l per lane
constexpr unsigned kFull = 0xffffffffu;  // all lanes of a warp

// Seed constants of one spin for every order m (from jht._recursion._seed_vectors_np) and the
// rings' logarithms (jht._recursion.ring_logs), device pointers.
struct Seeds {
  const double* sign;       // (M,) sign of d^lmin (s != 0) or of lambda_mm (s == 0)
  const double* log_const;  // (M,) c: the log-magnitude's constant, less lmin log 2
  const int64_t* pow_cos;   // (M,) exponent of sqrt(2) cos(theta/2)
  const int64_t* pow_sin;   // (M,) exponent of sqrt(2) sin(theta/2)
  const double* ls;         // (T,) log(1 - cos theta) / 2 = log(sqrt(2) sin(theta/2))
  const double* lc;         // (T,) log(1 + cos theta) / 2 = log(sqrt(2) cos(theta/2))
};

// The seed (value at l = lmin) of order m at ring t, sign exp(c + pow_cos lc + pow_sin ls), as
// a mantissa and a scale: legendre.cc's seed(). A zero power skips its term (no 0 * -inf at a
// pole). The multiply-adds are explicit, so every kernel instantiation rounds alike.
__device__ inline void seed(const Seeds& sd, int m, int t, double* mant, int* scale) {
  double log_abs = sd.log_const[m];
  const double sign = sd.sign[m];
  const int64_t pc = sd.pow_cos[m], ps = sd.pow_sin[m];
  if (pc > 0) log_abs = fma(static_cast<double>(pc), sd.lc[t], log_abs);
  if (ps > 0) log_abs = fma(static_cast<double>(ps), sd.ls[t], log_abs);
  if (!(log_abs > -INFINITY)) {  // -inf: a pole where this order vanishes
    *mant = 0.0;
    *scale = 0;
    return;
  }
  const double sc = floor((log_abs / kLn2 + 0.5 * kExp) / kExp);
  *scale = static_cast<int>(sc);
  *mant = sign * exp(log_abs - sc * kExp * kLn2);
}

// Coefficients of one l: alpha', beta' (zero for l <= lmin or l > lmax) and pref'.
struct Coef {
  double alpha, beta, pref;
};

// The coefficients of l = l0 + lane for order m, spin s (legendre.cc Coeffs::build and
// rescale). Called by all 32 lanes of a warp, chunk after chunk from l0 = lmin in steps of kLC,
// with `carry` = {f_{l0-2}, f_{l0-1}} ({1, 1} before the first chunk), which it advances.
__device__ inline Coef chunk_coef(int m, int s, int lmax, int lmin, int l0, int lane,
                                  double carry[2]) {
  const int l = l0 + lane;
  const double md = static_cast<double>(m);
  double alpha = 0.0, beta = 0.0, gamma = 1.0, pref = 1.0;
  if (l >= lmin + 1 && l <= lmax) {
    if (s == 0) {
      const double e = static_cast<double>(l);
      const double den = (e - md) * (e + md);
      alpha = sqrt((2.0 * e - 1.0) * (2.0 * e + 1.0) / den);
      gamma = sqrt((2.0 * e + 1.0) * ((e - 1.0) * (e - 1.0) - md * md) / ((2.0 * e - 3.0) * den));
    } else {
      const double e = static_cast<double>(l - 1);  // the step from e to e + 1 = l
      const double mo = -md, mp = static_cast<double>(s);
      const double D =
          e * sqrt(((e + 1.0) * (e + 1.0) - mo * mo) * ((e + 1.0) * (e + 1.0) - mp * mp));
      alpha = (2.0 * e + 1.0) * e * (e + 1.0) / D;
      beta = -(2.0 * e + 1.0) * mo * mp / D;
      gamma = (e + 1.0) * sqrt((e * e - mo * mo) * (e * e - mp * mp)) / D;
    }
  }
  if (s != 0 && l >= lmin && l <= lmax)
    pref = (m % 2 ? -1.0 : 1.0) * sqrt((2.0 * static_cast<double>(l) + 1.0) * kInv4Pi);
  // f_l = gamma_l f_{l-2} (l >= lmin + 2): inclusive product over the lanes of this lane's parity
  double g = (l >= lmin + 2 && l <= lmax) ? gamma : 1.0;
#pragma unroll
  for (int off = 2; off < kLC; off <<= 1) {
    const double o = __shfl_up_sync(kFull, g, off);
    if (lane >= off) g *= o;
  }
  const double f = g * carry[lane & 1];
  double fprev = __shfl_up_sync(kFull, f, 1);
  if (lane == 0) fprev = carry[1];
  carry[0] = __shfl_sync(kFull, f, kLC - 2);
  carry[1] = __shfl_sync(kFull, f, kLC - 1);
  Coef c;
  if (l >= lmin + 1 && l <= lmax) {
    const double r = (((l - lmin) & 1) ? -1.0 : 1.0) * (fprev / f);
    c.alpha = alpha * r;
    c.beta = beta * r;
  } else {
    c.alpha = 0.0;
    c.beta = 0.0;
  }
  const int k = (l - lmin) & 3;
  c.pref = (k == 1 || k == 2) ? -(pref * f) : pref * f;
  return c;
}

}  // namespace jht_cuda
