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
constexpr int kBlock = 8;  // rings per block: one recursion state per ring

// Recursion state of up to kBlock rings for one (m, spin). lam is the recursion's value without
// pref_l (lambda for s == 0, d^l for s != 0): synthesis puts pref_l on the coefficients and
// the adjoint applies it after the ring sum, as jht._recursion does.
struct Lanes {
  double p[kBlock], q[kBlock], lam[kBlock];
  int scale[kBlock];

  void start(const Seeds& sd, const Coeffs& c, int64_t m, int64_t s, const double* x, int n) {
    for (int i = 0; i < kBlock; ++i) {
      q[i] = 0.0;
      if (i < n) {
        seed(sd, m, s, x[i], &p[i], &scale[i]);
      } else {
        p[i] = 0.0;
        scale[i] = 0;
      }
      lam[i] = scale[i] == 0 ? p[i] : 0.0;
    }
  }

  void step(const Coeffs& c, int64_t l, const double* x, int n) {
    const double a = c.alpha[l], b = c.beta[l], g = c.gamma[l];
    for (int i = 0; i < n; ++i) {
      const double r = (a * x[i] + b) * p[i] - g * q[i];
      q[i] = p[i];
      p[i] = r;
      if (std::fabs(r) > kBig) {
        p[i] *= kSmall;
        q[i] *= kSmall;
        ++scale[i];
      }
      lam[i] = scale[i] == 0 ? p[i] : 0.0;
    }
  }
};

struct Shape {
  int64_t B, nch, M, L1, T, spin, lmax;
};

// Synthesis of order m: coef (B, nch, M, L1) complex -> out (B, nch, 2, M, T) complex.
void synth_m(const Seeds* sd, const Shape& sh, int64_t m, const double* x, const double* coef,
             double* out) {
  const int64_t s = sh.spin, B = sh.B, nch = sh.nch, M = sh.M, L1 = sh.L1, T = sh.T;
  Coeffs cp, cm;
  cp.build(m, s, sh.lmax);
  if (s != 0) cm.build(m, -s, sh.lmax);
  const int64_t lmin = cp.lmin;
  std::vector<double> acc(B * nch * 2 * 2 * kBlock);  // (b, ch, north/south, re/im, lane)
  for (int64_t t0 = 0; t0 < T; t0 += kBlock) {
    const int n = static_cast<int>(std::min<int64_t>(kBlock, T - t0));
    const double* xb = x + t0;
    std::fill(acc.begin(), acc.end(), 0.0);
    Lanes lp, lm;
    for (int64_t l = lmin; l <= sh.lmax; ++l) {
      if (l == lmin) {
        lp.start(sd[0], cp, m, s, xb, n);
        if (s != 0) lm.start(sd[1], cm, m, -s, xb, n);
      } else {
        lp.step(cp, l, xb, n);
        if (s != 0) lm.step(cm, l, xb, n);
      }
      const double par = (l & 1) ? -1.0 : 1.0, pref = cp.pref[l];
      for (int64_t b = 0; b < B; ++b) {
        if (s == 0) {
          const double* c = coef + 2 * ((b * M + m) * L1 + l);
          const double cr = c[0], ci = c[1], sr = par * cr, si = par * ci;  // pref = 1
          double* a = acc.data() + b * 4 * kBlock;  // [ns][re/im][lane]
          for (int i = 0; i < n; ++i) {
            a[i] += cr * lp.lam[i];
            a[kBlock + i] += ci * lp.lam[i];
            a[2 * kBlock + i] += sr * lp.lam[i];
            a[3 * kBlock + i] += si * lp.lam[i];
          }
        } else {
          const double* c0 = coef + 2 * (((b * 2 + 0) * M + m) * L1 + l);
          const double* c1 = coef + 2 * (((b * 2 + 1) * M + m) * L1 + l);
          const double pr = c0[0] * pref, pi = c0[1] * pref, mr = c1[0] * pref, mi = c1[1] * pref;
          double* a = acc.data() + b * 8 * kBlock;  // [ch][ns][re/im][lane]
          for (int i = 0; i < n; ++i) {
            const double up = lp.lam[i], um = lm.lam[i];
            a[0 * kBlock + i] += pr * up;  // Fp north
            a[1 * kBlock + i] += pi * up;
            a[2 * kBlock + i] += par * pr * um;  // Fp south
            a[3 * kBlock + i] += par * pi * um;
            a[4 * kBlock + i] += mr * um;  // Fm north
            a[5 * kBlock + i] += mi * um;
            a[6 * kBlock + i] += par * mr * up;  // Fm south
            a[7 * kBlock + i] += par * mi * up;
          }
        }
      }
    }
    for (int64_t b = 0; b < B; ++b)
      for (int64_t ch = 0; ch < nch; ++ch)
        for (int ns = 0; ns < 2; ++ns) {
          const double* a = acc.data() + ((b * nch + ch) * 2 + ns) * 2 * kBlock;
          double* o = out + 2 * ((((b * nch + ch) * 2 + ns) * M + m) * T + t0);
          for (int i = 0; i < n; ++i) {
            o[2 * i] = a[i];
            o[2 * i + 1] = a[kBlock + i];
          }
        }
  }
}

// Adjoint of order m: V (B, nch, 2, M, T) complex -> out (B, nch, M, L1) complex.
void adjoint_m(const Seeds* sd, const Shape& sh, int64_t m, const double* x, const double* V,
               double* out) {
  const int64_t s = sh.spin, B = sh.B, nch = sh.nch, M = sh.M, L1 = sh.L1, T = sh.T;
  Coeffs cp, cm;
  cp.build(m, s, sh.lmax);
  if (s != 0) cm.build(m, -s, sh.lmax);
  const int64_t lmin = cp.lmin;
  std::vector<double> sum(B * nch * L1 * 2, 0.0);  // (b, ch, l, re/im), before pref
  std::vector<double> v(B * nch * 2 * 2 * kBlock);  // (b, ch, ns, re/im, lane)
  for (int64_t t0 = 0; t0 < T; t0 += kBlock) {
    const int n = static_cast<int>(std::min<int64_t>(kBlock, T - t0));
    const double* xb = x + t0;
    std::fill(v.begin(), v.end(), 0.0);
    for (int64_t b = 0; b < B; ++b)
      for (int64_t ch = 0; ch < nch; ++ch)
        for (int ns = 0; ns < 2; ++ns) {
          const double* src = V + 2 * ((((b * nch + ch) * 2 + ns) * M + m) * T + t0);
          double* d = v.data() + ((b * nch + ch) * 2 + ns) * 2 * kBlock;
          for (int i = 0; i < n; ++i) {
            d[i] = src[2 * i];
            d[kBlock + i] = src[2 * i + 1];
          }
        }
    Lanes lp, lm;
    for (int64_t l = lmin; l <= sh.lmax; ++l) {
      if (l == lmin) {
        lp.start(sd[0], cp, m, s, xb, n);
        if (s != 0) lm.start(sd[1], cm, m, -s, xb, n);
      } else {
        lp.step(cp, l, xb, n);
        if (s != 0) lm.step(cm, l, xb, n);
      }
      const double par = (l & 1) ? -1.0 : 1.0;
      for (int64_t b = 0; b < B; ++b) {
        if (s == 0) {
          const double* w = v.data() + b * 4 * kBlock;  // [ns][re/im][lane]
          double re = 0.0, im = 0.0;
          for (int i = 0; i < n; ++i) {
            const double u = lp.lam[i];
            re += u * (w[i] + par * w[2 * kBlock + i]);
            im += u * (w[kBlock + i] + par * w[3 * kBlock + i]);
          }
          double* o = sum.data() + 2 * (b * L1 + l);
          o[0] += re;
          o[1] += im;
        } else {
          const double* w = v.data() + b * 8 * kBlock;  // [ch][ns][re/im][lane]
          double pr = 0.0, pi = 0.0, mr = 0.0, mi = 0.0;
          for (int i = 0; i < n; ++i) {
            const double up = lp.lam[i], um = lm.lam[i];
            pr += up * w[i] + par * um * w[2 * kBlock + i];             // lam+ Vpn + par lam- Sp
            pi += up * w[kBlock + i] + par * um * w[3 * kBlock + i];
            mr += um * w[4 * kBlock + i] + par * up * w[6 * kBlock + i];  // lam- Vmn + par lam+ Sm
            mi += um * w[5 * kBlock + i] + par * up * w[7 * kBlock + i];
          }
          double* o0 = sum.data() + 2 * ((b * 2 + 0) * L1 + l);
          double* o1 = sum.data() + 2 * ((b * 2 + 1) * L1 + l);
          o0[0] += pr;
          o0[1] += pi;
          o1[0] += mr;
          o1[1] += mi;
        }
      }
    }
  }
  for (int64_t b = 0; b < B; ++b)
    for (int64_t ch = 0; ch < nch; ++ch) {
      double* o = out + 2 * ((b * nch + ch) * M + m) * L1;
      const double* src = sum.data() + 2 * (b * nch + ch) * L1;
      for (int64_t l = 0; l < L1; ++l) {
        const double pref = l < lmin ? 0.0 : cp.pref[l];
        o[2 * l] = pref * src[2 * l];
        o[2 * l + 1] = pref * src[2 * l + 1];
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
  const Shape sh{cd[0], cd[1], cd[2], cd[3], x.dimensions()[0], spin, lmax};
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
  parallel_for(pool, sh.M, [&](int64_t m) { synth_m(sd, sh, m, xv, c, o); });
  return ffi::Error::Success();
}

ffi::Error AdjointImpl(ffi::ThreadPool pool, ffi::Buffer<ffi::C128, 5> V,
                       ffi::Buffer<ffi::F64, 1> x, SeedArg sgn_p, SeedArg log_p, PowArg pc_p,
                       PowArg ps_p, SeedArg sgn_m, SeedArg log_m, PowArg pc_m, PowArg ps_m,
                       ffi::ResultBuffer<ffi::C128, 4> out, int64_t spin, int64_t lmax) {
  const auto vd = V.dimensions();
  const Shape sh{vd[0], vd[1], vd[3], lmax + 1, x.dimensions()[0], spin, lmax};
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
  parallel_for(pool, sh.M, [&](int64_t m) { adjoint_m(sd, sh, m, xv, v, o); });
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
