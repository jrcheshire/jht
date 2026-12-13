// Width-dependent half-grid contraction kernels of legendre.cc (see there): included once
// per vector width, inside a namespace that defines `constexpr int kVW` (doubles per vector).
// No include guard, on purpose.

// Lanes are rings, in explicit vectors (GCC / clang vector extensions): kVW doubles per
// vector (set by the including namespace), kNV vectors per block of kBlock rings
// (overridable at build time, -DJHT_LEG_NV, for tuning).
#ifdef JHT_LEG_NV
constexpr int kNV = JHT_LEG_NV;
#else
constexpr int kNV = 4;
#endif
constexpr int kBlock = kVW * kNV;

// Register groups (ring vectors whose accumulators or ring data a loop holds at once) and
// whether the +-s recursions of a pair step together. The defaults fit the vector registers:
// 32 on arm64 NEON, 16 on AVX2, where wider groups spill to the stack in every hot loop.
// Results do not depend on the synthesis group or the pairing; the adjoint groups set the
// order of its sums over rings. A default larger than the block is cut to kNV.
// Overridable at build time (-DJHT_LEG_...) for tuning.
#if defined(__AVX__) && !defined(__AVX512F__)
#define JHT_LEG_DEFAULTS_ 2, 4, 2, 0
#else
#define JHT_LEG_DEFAULTS_ 4, 4, 2, 1
#endif
constexpr int kDefaults_[] = {JHT_LEG_DEFAULTS_};
#ifdef JHT_LEG_SYNTH_G
constexpr int kSynthG = JHT_LEG_SYNTH_G;  // synthesis contraction, spin 0 and spin s
#else
constexpr int kSynthG = std::min(kDefaults_[0], kNV);
#endif
#ifdef JHT_LEG_ADJ_G0
constexpr int kAdjG0 = JHT_LEG_ADJ_G0;  // adjoint contraction, spin 0
#else
constexpr int kAdjG0 = std::min(kDefaults_[1], kNV);
#endif
#ifdef JHT_LEG_ADJ_GS
constexpr int kAdjGS = JHT_LEG_ADJ_GS;  // adjoint contraction, spin s
#else
constexpr int kAdjGS = std::min(kDefaults_[2], kNV);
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
// With `filled`, it stops once the block is ready (for the fused kernels to take over) and
// sets *filled to the count of values written.
inline bool fill(const Seeds& sd, const Coeffs& c, int64_t m, int64_t s, const double* x,
                 const RingLogs& rl, int64_t t0, int n, int64_t l0, int nl, Block& bk, Lam& lam,
                 int* filled = nullptr) {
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
  if (filled != nullptr) {
    *filled = j;
    return counted || (j < nl && bk.ready);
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
                      Block& bp, Block& bm, Lam& lp, Lam& lm, int* filled = nullptr) {
  if (filled != nullptr) {  // stop once both are ready, at the same l
    int jp, jm;
    bool counted = fill(sd[0], cp, m, s, x, rl, t0, n, l0, nl, bp, lp, &jp);
    counted = fill(sd[1], cm, m, -s, x, rl, t0, n, l0, nl, bm, lm, &jm) || counted;
    if (jp < jm) fill_ready(cp, l0 + jp, jm - jp, bp, lp + jp);
    if (jm < jp) fill_ready(cm, l0 + jm, jp - jm, bm, lm + jm);
    *filled = std::max(jp, jm);
    return counted;
  }
  if (kPairTogether && l0 > cp.lmin && bp.ready && bm.ready) {
    fill_ready2(cp, l0, nl, bp, bm, lp, lm);
    return true;
  }
  const bool counted = fill(sd[0], cp, m, s, x, rl, t0, n, l0, nl, bp, lp);
  return fill(sd[1], cm, m, -s, x, rl, t0, n, l0, nl, bm, lm) || counted;
}

// Fused synthesis of spin 0 for G ring vectors (g .. g + G - 1) of a ready block, from l to
// lmax: the recursion steps of fill_ready with each value contracted at once, state and sums
// in registers. a holds the block's sums [even re, even im, odd re, odd im][N]; c the
// coefficients times pref (l, re/im). The block's state is not changed.
template <int G>
inline void fused_synth0(const Coeffs& cf, int64_t l, int64_t lmax, const Block& bk, int g,
                         const double* c, vd* a) {
  constexpr int N = kNV;
  vd x[G], p[G], q[G], r0[G], i0[G], r1[G], i1[G];
  const int o0 = l & 1 ? 2 : 0, o1 = 2 - o0;  // slot 0: the parity of l; slot 1: the other
  for (int k = 0; k < G; ++k) {
    x[k] = bk.x[g + k];
    p[k] = bk.p[g + k];
    q[k] = bk.q[g + k];
    r0[k] = a[o0 * N + g + k];
    i0[k] = a[(o0 + 1) * N + g + k];
    r1[k] = a[o1 * N + g + k];
    i1[k] = a[(o1 + 1) * N + g + k];
  }
  const double* al = cf.alpha.data();
  const double* be = cf.beta.data();
  for (; l + 1 <= lmax; l += 2) {
    const vd a0 = splat(al[l]), b0 = splat(be[l]), a1 = splat(al[l + 1]), b1 = splat(be[l + 1]);
    const vd cr0 = splat(c[2 * l]), ci0 = splat(c[2 * l + 1]);
    const vd cr1 = splat(c[2 * l + 2]), ci1 = splat(c[2 * l + 3]);
    for (int k = 0; k < G; ++k) {
      q[k] += (a0 * x[k] + b0) * p[k];  // the value at l
      r0[k] += cr0 * q[k];
      i0[k] += ci0 * q[k];
      p[k] += (a1 * x[k] + b1) * q[k];  // at l + 1
      r1[k] += cr1 * p[k];
      i1[k] += ci1 * p[k];
    }
  }
  if (l <= lmax) {
    const vd a0 = splat(al[l]), b0 = splat(be[l]);
    const vd cr0 = splat(c[2 * l]), ci0 = splat(c[2 * l + 1]);
    for (int k = 0; k < G; ++k) {
      const vd r = q[k] + (a0 * x[k] + b0) * p[k];
      r0[k] += cr0 * r;
      i0[k] += ci0 * r;
    }
  }
  for (int k = 0; k < G; ++k) {
    a[o0 * N + g + k] = r0[k];
    a[(o0 + 1) * N + g + k] = i0[k];
    a[o1 * N + g + k] = r1[k];
    a[(o1 + 1) * N + g + k] = i1[k];
  }
}

// Fused synthesis of one recursion of a spin-s pair (cf: its coefficients, bk: its block) for G
// ring vectors, from l to lmax, as fused_synth0: north sums (an: [re, im][N]) take cn (l,
// re/im), south sums (as) take cps, the coefficients times (-1)^l.
template <int G>
inline void fused_synth_s(const Coeffs& cf, int64_t l, int64_t lmax, const Block& bk, int g,
                          const double* cn, const double* cps, vd* an, vd* as) {
  constexpr int N = kNV;
  vd x[G], p[G], q[G], nr[G], ni[G], sr[G], si[G];
  for (int k = 0; k < G; ++k) {
    x[k] = bk.x[g + k];
    p[k] = bk.p[g + k];
    q[k] = bk.q[g + k];
    nr[k] = an[g + k];
    ni[k] = an[N + g + k];
    sr[k] = as[g + k];
    si[k] = as[N + g + k];
  }
  const double* al = cf.alpha.data();
  const double* be = cf.beta.data();
  for (; l + 1 <= lmax; l += 2) {
    const vd a0 = splat(al[l]), b0 = splat(be[l]), a1 = splat(al[l + 1]), b1 = splat(be[l + 1]);
    const vd nr0 = splat(cn[2 * l]), ni0 = splat(cn[2 * l + 1]);
    const vd sr0 = splat(cps[2 * l]), si0 = splat(cps[2 * l + 1]);
    const vd nr1 = splat(cn[2 * l + 2]), ni1 = splat(cn[2 * l + 3]);
    const vd sr1 = splat(cps[2 * l + 2]), si1 = splat(cps[2 * l + 3]);
    for (int k = 0; k < G; ++k) {
      q[k] += (a0 * x[k] + b0) * p[k];  // the value at l
      nr[k] += nr0 * q[k];
      ni[k] += ni0 * q[k];
      sr[k] += sr0 * q[k];
      si[k] += si0 * q[k];
      p[k] += (a1 * x[k] + b1) * q[k];  // at l + 1
      nr[k] += nr1 * p[k];
      ni[k] += ni1 * p[k];
      sr[k] += sr1 * p[k];
      si[k] += si1 * p[k];
    }
  }
  if (l <= lmax) {
    const vd a0 = splat(al[l]), b0 = splat(be[l]);
    const vd nr0 = splat(cn[2 * l]), ni0 = splat(cn[2 * l + 1]);
    const vd sr0 = splat(cps[2 * l]), si0 = splat(cps[2 * l + 1]);
    for (int k = 0; k < G; ++k) {
      const vd r = q[k] + (a0 * x[k] + b0) * p[k];
      nr[k] += nr0 * r;
      ni[k] += ni0 * r;
      sr[k] += sr0 * r;
      si[k] += si0 * r;
    }
  }
  for (int k = 0; k < G; ++k) {
    an[g + k] = nr[k];
    an[N + g + k] = ni[k];
    as[g + k] = sr[k];
    as[N + g + k] = si[k];
  }
}

// Ring vectors per register group of the fused kernels (spin 0, spin s), overridable at build
// time for tuning; a value larger than the block is cut to kNV.
#ifdef JHT_LEG_FG0
constexpr int kFusedG0 = JHT_LEG_FG0;
#else
constexpr int kFusedG0 = std::min(4, kNV);
#endif
#ifdef JHT_LEG_FGS
constexpr int kFusedGS = JHT_LEG_FGS;
#else
constexpr int kFusedGS = std::min(4, kNV);
#endif
static_assert(kNV % kFusedG0 == 0 && kNV % kFusedGS == 0,
              "kNV must be a multiple of the fused group sizes");

// Synthesis of order m: coef (B, nch, M, L1) complex -> out (B, nch, 2, M, T) complex.
// Spin 0 sums even and odd l apart (north = even + odd, south = even - odd). With fused, a
// block's l from where it is ready run fused (fused_synth0 / fused_synth_s): the same sums in
// the same order, so the output is bitwise that of the buffered path.
void synth_m(const Seeds* sd, const Shape& sh, int64_t m, const double* x, const RingLogs& rl,
             const double* coef, double* out, bool fused) {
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
  // spin s, fused: the same times (-1)^l, for the south sums
  std::vector<double> csp(fused && s != 0 ? cs.size() : 0);
  for (size_t i = 0; i < csp.size(); ++i) csp[i] = (i / 2) % L1 & 1 ? -cs[i] : cs[i];
  Lam lp, lm;
  bool rest_silent = false;
  for (int64_t t0 = ((T - 1) / K) * K; t0 >= 0; t0 -= K) {
    const int n = static_cast<int>(std::min<int64_t>(K, T - t0));
    std::fill(acc.begin(), acc.end(), vd{});
    Block bp, bm;
    bool any = false;
    // fused: the ready block's values from lf to lmax, contracted in registers
    auto run_fused = [&](int64_t lf) {
      for (int64_t b = 0; b < B; ++b) {
        vd* a = acc.data() + b * per_b;
        if (s == 0) {
          for (int g = 0; g < N; g += kFusedG0)
            fused_synth0<kFusedG0>(cp, lf, sh.lmax, bp, g, cs.data() + 2 * b * L1, a);
          continue;
        }
        // acc per b: [Fp north, Fp south, Fm north, Fm south][re/im][N]
        const double* cpb = cs.data() + 2 * (b * 2 + 0) * L1;
        const double* cmb = cs.data() + 2 * (b * 2 + 1) * L1;
        const double* cpp = csp.data() + 2 * (b * 2 + 0) * L1;
        const double* cmp = csp.data() + 2 * (b * 2 + 1) * L1;
        for (int g = 0; g < N; g += kFusedGS) {
          fused_synth_s<kFusedGS>(cp, lf, sh.lmax, bp, g, cpb, cmp, a, a + 6 * N);  // +s
          fused_synth_s<kFusedGS>(cm, lf, sh.lmax, bm, g, cmb, cpp, a + 4 * N, a + 2 * N);  // -s
        }
      }
    };
    for (int64_t l0 = lmin; l0 <= sh.lmax && !rest_silent; l0 += kChunk) {
      int nl = static_cast<int>(std::min<int64_t>(kChunk, sh.lmax + 1 - l0));
      if (fused && l0 > lmin && bp.ready && (s == 0 || bm.ready)) {
        run_fused(l0);
        any = true;
        break;
      }
      // fused: fill stops once the block is ready, at l0 + filled (>= 1)
      int filled = nl;
      int* fp = fused ? &filled : nullptr;
      const bool counted = s == 0 ? fill(sd[0], cp, m, s, x, rl, t0, n, l0, nl, bp, lp, fp)
                                  : fill_pair(sd, cp, cm, m, s, x, rl, t0, n, l0, nl, bp, bm, lp, lm, fp);
      const int64_t lf = filled < nl ? l0 + filled : -1;
      nl = filled;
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
      if (lf >= 0) {
        run_fused(lf);
        break;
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

// Fused adjoint of spin 0 for G ring vectors of a ready block, from l to lmax: the recursion
// steps of fill_ready with each value contracted at once (as adj_step0), state and ring data
// in registers. w: the block's ring data [k][N+S re, N+S im, N-S re, N-S im]; a: the sums (l,
// re/im). The block's state is not changed.
template <int G>
inline void fused_adj0(const Coeffs& cf, int64_t l, int64_t lmax, const Block& bk, int g,
                       const vd* w, vd* a) {
  vd x[G], p[G], q[G], w0r[G], w0i[G], w1r[G], w1i[G];
  const int o0 = l & 1 ? 2 : 0, o1 = 2 - o0;  // slot 0: the parity of l; slot 1: the other
  for (int k = 0; k < G; ++k) {
    x[k] = bk.x[g + k];
    p[k] = bk.p[g + k];
    q[k] = bk.q[g + k];
    w0r[k] = w[(g + k) * 4 + o0];
    w0i[k] = w[(g + k) * 4 + o0 + 1];
    w1r[k] = w[(g + k) * 4 + o1];
    w1i[k] = w[(g + k) * 4 + o1 + 1];
  }
  const double* al = cf.alpha.data();
  const double* be = cf.beta.data();
  for (; l + 1 <= lmax; l += 2) {
    const vd a0 = splat(al[l]), b0 = splat(be[l]), a1 = splat(al[l + 1]), b1 = splat(be[l + 1]);
    vd r0 = a[2 * l], i0 = a[2 * l + 1], r1 = a[2 * l + 2], i1 = a[2 * l + 3];
    for (int k = 0; k < G; ++k) {
      q[k] += (a0 * x[k] + b0) * p[k];  // the value at l
      r0 += q[k] * w0r[k];
      i0 += q[k] * w0i[k];
    }
    for (int k = 0; k < G; ++k) {
      p[k] += (a1 * x[k] + b1) * q[k];  // at l + 1
      r1 += p[k] * w1r[k];
      i1 += p[k] * w1i[k];
    }
    a[2 * l] = r0;
    a[2 * l + 1] = i0;
    a[2 * l + 2] = r1;
    a[2 * l + 3] = i1;
  }
  if (l <= lmax) {
    const vd a0 = splat(al[l]), b0 = splat(be[l]);
    vd r0 = a[2 * l], i0 = a[2 * l + 1];
    for (int k = 0; k < G; ++k) {
      const vd r = q[k] + (a0 * x[k] + b0) * p[k];
      r0 += r * w0r[k];
      i0 += r * w0i[k];
    }
    a[2 * l] = r0;
    a[2 * l + 1] = i0;
  }
}

// Fused adjoint of one recursion of a spin-s pair for G ring vectors, from l to lmax: per l the
// sums of value times the north data (w: [k][8], at offset on, re / im) into an, and (-1)^l
// value times the south data (offset os) into as. Odd0: l is odd.
template <int G, bool Odd0>
inline void fused_adj_s(const Coeffs& cf, int64_t l, int64_t lmax, const Block& bk, int g,
                        const vd* w, int on, int os, vd* an, vd* as) {
  vd x[G], p[G], q[G], wnr[G], wni[G], wsr[G], wsi[G];
  for (int k = 0; k < G; ++k) {
    x[k] = bk.x[g + k];
    p[k] = bk.p[g + k];
    q[k] = bk.q[g + k];
    wnr[k] = w[(g + k) * 8 + on];
    wni[k] = w[(g + k) * 8 + on + 1];
    wsr[k] = w[(g + k) * 8 + os];
    wsi[k] = w[(g + k) * 8 + os + 1];
  }
  const double* al = cf.alpha.data();
  const double* be = cf.beta.data();
  for (; l + 1 <= lmax; l += 2) {
    const vd a0 = splat(al[l]), b0 = splat(be[l]), a1 = splat(al[l + 1]), b1 = splat(be[l + 1]);
    vd nr = an[2 * l], ni = an[2 * l + 1], sr = as[2 * l], si = as[2 * l + 1];
    for (int k = 0; k < G; ++k) {
      q[k] += (a0 * x[k] + b0) * p[k];  // the value at l
      nr += q[k] * wnr[k];
      ni += q[k] * wni[k];
      if (Odd0) {
        sr -= q[k] * wsr[k];
        si -= q[k] * wsi[k];
      } else {
        sr += q[k] * wsr[k];
        si += q[k] * wsi[k];
      }
    }
    an[2 * l] = nr;
    an[2 * l + 1] = ni;
    as[2 * l] = sr;
    as[2 * l + 1] = si;
    nr = an[2 * l + 2], ni = an[2 * l + 3], sr = as[2 * l + 2], si = as[2 * l + 3];
    for (int k = 0; k < G; ++k) {
      p[k] += (a1 * x[k] + b1) * q[k];  // at l + 1
      nr += p[k] * wnr[k];
      ni += p[k] * wni[k];
      if (Odd0) {
        sr += p[k] * wsr[k];
        si += p[k] * wsi[k];
      } else {
        sr -= p[k] * wsr[k];
        si -= p[k] * wsi[k];
      }
    }
    an[2 * l + 2] = nr;
    an[2 * l + 3] = ni;
    as[2 * l + 2] = sr;
    as[2 * l + 3] = si;
  }
  if (l <= lmax) {
    const vd a0 = splat(al[l]), b0 = splat(be[l]);
    vd nr = an[2 * l], ni = an[2 * l + 1], sr = as[2 * l], si = as[2 * l + 1];
    for (int k = 0; k < G; ++k) {
      const vd r = q[k] + (a0 * x[k] + b0) * p[k];
      nr += r * wnr[k];
      ni += r * wni[k];
      if (Odd0) {
        sr -= r * wsr[k];
        si -= r * wsi[k];
      } else {
        sr += r * wsr[k];
        si += r * wsi[k];
      }
    }
    an[2 * l] = nr;
    an[2 * l + 1] = ni;
    as[2 * l] = sr;
    as[2 * l + 1] = si;
  }
}

template <int G>
inline void fused_adj_s_any(const Coeffs& cf, int64_t l, int64_t lmax, const Block& bk, int g,
                            const vd* w, int on, int os, vd* an, vd* as) {
  if (l & 1)
    fused_adj_s<G, true>(cf, l, lmax, bk, g, w, on, os, an, as);
  else
    fused_adj_s<G, false>(cf, l, lmax, bk, g, w, on, os, an, as);
}

// Adjoint of order m: V (B, nch, 2, M, T) complex -> out (B, nch, M, L1) complex. With fused,
// a block's l from where it is ready run fused (fused_adj0 / fused_adj_s; spin s sums the +s
// and the -s terms in separate passes, so it agrees with the buffered path to rounding). Spin 0
// contracts even l with V_north + V_south and odd l with V_north - V_south. Per l the sums
// over rings stay vectors across all ring blocks (one horizontal sum per (m, l) at the end);
// within a block the ring data of a few vectors at a time is held in registers.
void adjoint_m(const Seeds* sd, const Shape& sh, int64_t m, const double* x, const RingLogs& rl,
               const double* V, double* out, bool fused) {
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
    // fused: the ready block's values from lf to lmax, contracted in registers
    auto run_fused = [&](int64_t lf) {
      for (int64_t b = 0; b < B; ++b) {
        const vd* wb = v.data() + b * N * per_k;
        if (s == 0) {
          for (int g = 0; g < N; g += kFusedG0)
            fused_adj0<kFusedG0>(cp, lf, sh.lmax, bp, g, wb, acc.data() + 2 * b * L1);
          continue;
        }
        vd* a0 = acc.data() + 2 * (b * 2 + 0) * L1;
        vd* a1 = acc.data() + 2 * (b * 2 + 1) * L1;
        for (int g = 0; g < N; g += kFusedGS) {
          fused_adj_s_any<kFusedGS>(cp, lf, sh.lmax, bp, g, wb, 0, 6, a0, a1);  // +s: Vpn, Sm
          fused_adj_s_any<kFusedGS>(cm, lf, sh.lmax, bm, g, wb, 4, 2, a1, a0);  // -s: Vmn, Sp
        }
      }
    };
    for (int64_t l0 = lmin; l0 <= sh.lmax; l0 += kChunk) {
      int nl = static_cast<int>(std::min<int64_t>(kChunk, sh.lmax + 1 - l0));
      if (fused && l0 > lmin && bp.ready && (s == 0 || bm.ready)) {
        run_fused(l0);
        any = true;
        break;
      }
      // fused: fill stops once the block is ready, at l0 + filled (>= 1)
      int filled = nl;
      int* fp = fused ? &filled : nullptr;
      const bool counted = s == 0 ? fill(sd[0], cp, m, s, x, rl, t0, n, l0, nl, bp, lp, fp)
                                  : fill_pair(sd, cp, cm, m, s, x, rl, t0, n, l0, nl, bp, bm, lp, lm, fp);
      const int64_t lf = filled < nl ? l0 + filled : -1;
      nl = filled;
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
      if (lf >= 0) {
        run_fused(lf);
        break;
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
