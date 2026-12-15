// Native CUDA ring stage of jht's on-grid transforms (the GPU counterpart of
// native/src/ring.cc): half-grid spectra <-> RING map, as two kernels around XLA FFTs.
//
// Synthesis. Each ring of length N takes the folded spectrum
//   D_k = sum_{m = k mod N} G_m + sum_{m = -k mod N, m >= 1 (or minus_m0)} conj(G'_m),
// G_m = s_m F_m e^{i m phi0} (F north, or s_m = (-1)^m times the south sum; G' from the -s
// channel for spin s > 0, G for spin 0), and its values are z_j = sum_k D_k e^{2 pi i jk/N}
// (spin 0: map = Re z; spin s > 0: Q + iU = z). The phase is exact in m: phi0 is 0 or pi/N, and
// m = qN + r gives (-1)^q e^{i pi r/N}.
//   * belt rings (N = 4 nside): one array (B, 2 nside + 1, 4 nside) of D, inverse-FFT'd by XLA;
//   * polar-cap rings (N = 4i, i < nside, north and south): Bluestein, z_j = c_j (a * h)_j with
//     c_n = e^{i pi n^2/N}, a_k = D_k c_k, h_n = conj(c_n), a circular convolution at a length
//     L >= 2N - 1. Rings go into buckets j = 0, 1, ...: i in (2^(j-1), 2^j] (j = 0: i = 1),
//     L = 8 * 2^j, so XLA runs ~log2(nside) batched FFT pairs instead of nside lengths.
// jht_cuda_ring_pre_synth writes D (belt), a and h (buckets); XLA computes
// ifft(D) and ifft(fft(a) fft(h)); jht_cuda_ring_post_synth applies N (belt) or c_j (caps) and
// writes each pixel.
//
// Adjoint (as jht.adjoint_synthesis): W_k = sum_j x_j e^{-2 pi i jk/N} per ring (x = map, or
// Q + iU), V_m = s_m W_{m mod N} e^{-i m phi0} (spin s > 0, -s channel: conj(W_{-m mod N})
// e^{-i m phi0}), zero south slot at the equator. Caps by Bluestein with the conjugate chirps:
// W_k = conj(c_k) (a * h)_k, a_j = x_j conj(c_j), h_n = c_n. jht_cuda_ring_pre_adjoint writes x
// (belt), a and h; XLA computes fft(x) and ifft(fft(a) fft(h)); jht_cuda_ring_post_adjoint
// unfolds into V.
//
// Chirp arguments are reduced exactly (n^2 mod 2N, in integers) before sincospi. Every output
// element is written by one thread from a fixed-order sum: deterministic.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <string>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

constexpr int kMaxBuckets = 24;
constexpr int kThreads = 256;

ffi::Error launch_status() {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return ffi::Error::Internal(std::string("CUDA: ") + cudaGetErrorString(e));
  return ffi::Error::Success();
}

// Geometry of the ring stage's arrays for one nside, passed to the kernels by value.
struct Plan {
  int64_t nside, npix, ncap, n4, nbelt;  // ncap: pixels of one polar cap; nbelt = 2 nside + 1
  int nbk;                               // cap buckets
  int64_t lo[kMaxBuckets];               // first ring i of bucket j
  int64_t nr[kMaxBuckets];               // rings of bucket j (north and south of each i)
  int64_t L[kMaxBuckets];                // Bluestein length of bucket j
  int64_t seg[kMaxBuckets + 2];          // element offsets per map: belt [0, seg[1]), bucket j
                                         // [seg[1 + j], seg[2 + j])
};

Plan make_plan(int64_t nside) {
  Plan p{};
  p.nside = nside;
  p.npix = 12 * nside * nside;
  p.ncap = 2 * nside * (nside - 1);
  p.n4 = 4 * nside;
  p.nbelt = 2 * nside + 1;
  p.seg[0] = 0;
  p.seg[1] = p.nbelt * p.n4;
  int j = 0;
  for (; j < kMaxBuckets; ++j) {
    const int64_t lo = j == 0 ? 1 : (int64_t{1} << (j - 1)) + 1;
    const int64_t hi = std::min(int64_t{1} << j, nside - 1);
    if (lo > hi) break;
    p.lo[j] = lo;
    p.nr[j] = 2 * (hi - lo + 1);
    p.L[j] = int64_t{8} << j;
    p.seg[2 + j] = p.seg[1 + j] + p.nr[j] * p.L[j];
  }
  p.nbk = j;
  return p;
}

struct Ptrs {
  double2* p[kMaxBuckets];
};
struct CPtrs {
  const double2* p[kMaxBuckets];
};

__device__ inline double2 cmul(double2 a, double2 b) {
  return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ inline double2 conjd(double2 a) { return make_double2(a.x, -a.y); }
__device__ inline double2 scale(double s, double2 a) { return make_double2(s * a.x, s * a.y); }

__device__ inline double2 cis_pi(int64_t num, int64_t den) {  // e^{i pi num / den}
  double s, c;
  sincospi(static_cast<double>(num) / static_cast<double>(den), &s, &c);
  return make_double2(c, s);
}

// c_n = e^{i pi n^2 / N}, the argument reduced mod 2N in integers.
__device__ inline double2 chirp(int64_t n, int64_t N) { return cis_pi((n * n) % (2 * N), N); }

// Bucket of cap ring i: i in (2^(j-1), 2^j] (j = 0 for i = 1).
__device__ inline int bucket_of(int64_t i) {
  return i == 1 ? 0 : 64 - __clzll(static_cast<unsigned long long>(i - 1));
}

// The bucket element e (per-map offset, e >= seg[1]): bucket j and offset within it.
__device__ inline int find_bucket(const Plan& pl, int64_t e) {
  int j = 0;
  while (j + 1 < pl.nbk && e >= pl.seg[2 + j]) ++j;
  return j;
}

// floor(sqrt(x)), exact: the double estimate corrected in integers.
__device__ inline int64_t isqrt64(int64_t x) {
  int64_t s = static_cast<int64_t>(sqrt(static_cast<double>(x)));
  while (s * s > x) --s;
  while ((s + 1) * (s + 1) <= x) ++s;
  return s;
}

// RING-order pixel p -> 1-based ring i and position j in the ring.
__device__ inline void pix_ring(const Plan& pl, int64_t p, int64_t* i, int64_t* j) {
  if (p < pl.ncap) {
    *i = (1 + isqrt64(1 + 2 * p)) >> 1;
    *j = p - 2 * *i * (*i - 1);
  } else if (p < pl.npix - pl.ncap) {
    const int64_t q = p - pl.ncap;
    *i = q / pl.n4 + pl.nside;
    *j = q % pl.n4;
  } else {
    const int64_t q = pl.npix - 1 - p;
    const int64_t ii = (1 + isqrt64(1 + 2 * q)) >> 1;
    *i = 4 * pl.nside - ii;
    *j = p - (pl.npix - 2 * ii * (ii + 1));
  }
}

// First pixel of 1-based ring i.
__device__ inline int64_t ring_start(const Plan& pl, int64_t i) {
  if (i < pl.nside) return 2 * i * (i - 1);
  if (i > 3 * pl.nside) {
    const int64_t ii = 4 * pl.nside - i;
    return pl.npix - 2 * ii * (ii + 1);
  }
  return pl.ncap + (i - pl.nside) * pl.n4;
}

// The folded spectrum D_k (file header) of the ring of hemisphere ns, north-half index t and
// length N; shift: phi0 = pi/N.
__device__ double2 fold(const double2* __restrict__ F, int64_t b, int nch, int spin, int ns,
                        int64_t M, int64_t T, int64_t t, int64_t N, bool shift, int64_t k,
                        bool minus_m0) {
  const double2* f0 = F + (((b * nch) * 2 + ns) * M) * T + t;
  const double2* fc = spin == 0 ? f0 : F + (((b * nch + 1) * 2 + ns) * M) * T + t;
  double2 D = make_double2(0.0, 0.0);
  const double2 tw = shift ? cis_pi(k, N) : make_double2(1.0, 0.0);
  int64_t q = 0;
  for (int64_t m = k; m < M; m += N, ++q) {
    const double s = ((ns == 1 && (m & 1)) ? -1.0 : 1.0) * ((shift && (q & 1)) ? -1.0 : 1.0);
    const double2 g = cmul(f0[m * T], tw);
    D.x += s * g.x;
    D.y += s * g.y;
  }
  const int64_t r = k == 0 ? 0 : N - k;
  const double2 tw2 = shift ? cis_pi(r, N) : make_double2(1.0, 0.0);
  q = 0;
  for (int64_t m = r; m < M; m += N, ++q) {
    if (m == 0 && !minus_m0) continue;
    const double s = ((ns == 1 && (m & 1)) ? -1.0 : 1.0) * ((shift && (q & 1)) ? -1.0 : 1.0);
    const double2 g = cmul(fc[m * T], tw2);
    D.x += s * g.x;
    D.y -= s * g.y;  // conj
  }
  return D;
}

// Ring of a belt row rb: 1-based ring i, hemisphere ns, north-half index t, shift.
__device__ inline void belt_ring(const Plan& pl, int64_t rb, int64_t* i, int* ns, int64_t* t,
                                 bool* shift) {
  *i = pl.nside + rb;
  *ns = *i <= 2 * pl.nside ? 0 : 1;
  *t = *ns == 0 ? *i - 1 : 4 * pl.nside - 1 - *i;
  *shift = (rb % 2) == 0;
}

// The Bluestein filter h of bucket row (length N) at position n: conj(c) (synthesis) or c.
__device__ inline double2 filter(int64_t n, int64_t N, int64_t L, bool conjugate) {
  double2 h = make_double2(0.0, 0.0);
  if (n < N)
    h = chirp(n, N);
  else if (n > L - N)
    h = chirp(L - n, N);
  else
    return h;
  return conjugate ? conjd(h) : h;
}

// --------------------------------------------------------------------------- //
// synthesis
// --------------------------------------------------------------------------- //
__global__ void pre_synth_kernel(const double2* __restrict__ F, Plan pl, int nch, int spin,
                                 int64_t M, bool minus_m0, int64_t B, double2* __restrict__ belt,
                                 Ptrs bk, Ptrs filt) {
  const int64_t E = pl.seg[pl.nbk + 1];
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B * E) return;
  const int64_t b = idx / E, e = idx % E, T = 2 * pl.nside;
  if (e < pl.seg[1]) {
    const int64_t rb = e / pl.n4, k = e % pl.n4;
    int64_t i, t;
    int ns;
    bool shift;
    belt_ring(pl, rb, &i, &ns, &t, &shift);
    belt[(b * pl.nbelt + rb) * pl.n4 + k] =
        fold(F, b, nch, spin, ns, M, T, t, pl.n4, shift, k, minus_m0);
    return;
  }
  const int j = find_bucket(pl, e);
  const int64_t el = e - pl.seg[1 + j], L = pl.L[j];
  const int64_t r = el / L, k = el % L;
  const int ns = static_cast<int>(r & 1);
  const int64_t iloc = pl.lo[j] + (r >> 1), N = 4 * iloc, t = iloc - 1;
  double2 a = make_double2(0.0, 0.0);
  if (k < N) a = cmul(fold(F, b, nch, spin, ns, M, T, t, N, true, k, minus_m0), chirp(k, N));
  bk.p[j][(b * pl.nr[j] + r) * L + k] = a;
  if (b == 0) filt.p[j][r * L + k] = filter(k, N, L, true);
}

__global__ void post_synth_kernel(Plan pl, int spin, int64_t B, const double2* __restrict__ belt,
                                  CPtrs y, double* __restrict__ out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B * pl.npix) return;
  const int64_t b = idx / pl.npix, p = idx % pl.npix;
  int64_t i, j;
  pix_ring(pl, p, &i, &j);
  double2 z;
  if (i >= pl.nside && i <= 3 * pl.nside) {
    z = scale(static_cast<double>(pl.n4), belt[(b * pl.nbelt + (i - pl.nside)) * pl.n4 + j]);
  } else {
    const int ns = i < pl.nside ? 0 : 1;
    const int64_t iloc = ns == 0 ? i : 4 * pl.nside - i, N = 4 * iloc;
    const int jb = bucket_of(iloc);
    const int64_t r = 2 * (iloc - pl.lo[jb]) + ns;
    z = cmul(chirp(j, N), y.p[jb][(b * pl.nr[jb] + r) * pl.L[jb] + j]);
  }
  if (spin == 0) {
    out[b * pl.npix + p] = z.x;
  } else {
    out[(b * 2) * pl.npix + p] = z.x;
    out[(b * 2 + 1) * pl.npix + p] = z.y;
  }
}

// --------------------------------------------------------------------------- //
// adjoint
// --------------------------------------------------------------------------- //
__device__ inline double2 load_pixel(const double* __restrict__ map, int spin, int64_t b,
                                     int64_t npix, int64_t p) {
  if (spin == 0) return make_double2(map[b * npix + p], 0.0);
  return make_double2(map[(b * 2) * npix + p], map[(b * 2 + 1) * npix + p]);
}

__global__ void pre_adj_kernel(const double* __restrict__ map, Plan pl, int spin, int64_t B,
                               double2* __restrict__ belt, Ptrs bk, Ptrs filt) {
  const int64_t E = pl.seg[pl.nbk + 1];
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= B * E) return;
  const int64_t b = idx / E, e = idx % E;
  if (e < pl.seg[1]) {
    const int64_t rb = e / pl.n4, jj = e % pl.n4;
    const int64_t p = ring_start(pl, pl.nside + rb) + jj;
    belt[(b * pl.nbelt + rb) * pl.n4 + jj] = load_pixel(map, spin, b, pl.npix, p);
    return;
  }
  const int j = find_bucket(pl, e);
  const int64_t el = e - pl.seg[1 + j], L = pl.L[j];
  const int64_t r = el / L, jj = el % L;
  const int ns = static_cast<int>(r & 1);
  const int64_t iloc = pl.lo[j] + (r >> 1), N = 4 * iloc;
  double2 a = make_double2(0.0, 0.0);
  if (jj < N) {
    const int64_t i = ns == 0 ? iloc : 4 * pl.nside - iloc;
    a = cmul(load_pixel(map, spin, b, pl.npix, ring_start(pl, i) + jj), conjd(chirp(jj, N)));
  }
  bk.p[j][(b * pl.nr[j] + r) * L + jj] = a;
  if (b == 0) filt.p[j][r * L + jj] = filter(jj, N, L, false);
}

__global__ void post_adj_kernel(Plan pl, int nch, int64_t M, int64_t B,
                                const double2* __restrict__ belt, CPtrs y,
                                double2* __restrict__ V) {
  const int64_t T = 2 * pl.nside;
  const int64_t total = B * nch * 2 * M * T;
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int64_t t = idx % T;
  int64_t rest = idx / T;
  const int64_t m = rest % M;
  rest /= M;
  const int ns = static_cast<int>(rest % 2);
  rest /= 2;
  const int c = static_cast<int>(rest % nch);
  const int64_t b = rest / nch;
  if (ns == 1 && t == T - 1) {  // the equator has no south mirror
    V[idx] = make_double2(0.0, 0.0);
    return;
  }
  const int64_t i = ns == 0 ? t + 1 : 4 * pl.nside - 1 - t;
  const bool in_belt = i >= pl.nside && i <= 3 * pl.nside;
  int64_t N, row = 0, L = 0;
  int jb = 0;
  bool shift;
  if (in_belt) {
    N = pl.n4;
    shift = ((i - pl.nside) % 2) == 0;
  } else {
    const int64_t iloc = t + 1;  // cap rings: t = i - 1 (north) and its south mirror
    N = 4 * iloc;
    shift = true;
    jb = bucket_of(iloc);
    row = 2 * (iloc - pl.lo[jb]) + ns;
    L = pl.L[jb];
  }
  const int64_t q = m / N, r = m % N;
  const int64_t kk = c == 0 ? r : (r == 0 ? 0 : N - r);
  double2 W;
  if (in_belt)
    W = belt[(b * pl.nbelt + (i - pl.nside)) * pl.n4 + kk];
  else
    W = cmul(conjd(chirp(kk, N)), y.p[jb][(b * pl.nr[jb] + row) * L + kk]);
  if (c == 1) W = conjd(W);
  double2 v = shift ? cmul(W, conjd(cis_pi(r, N))) : W;
  const double s = ((shift && (q & 1)) ? -1.0 : 1.0) * ((ns == 1 && (m & 1)) ? -1.0 : 1.0);
  V[idx] = scale(s, v);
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

unsigned blocks(int64_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

// rets: belt (B, nbelt, 4 nside), a_j (B, nr_j, L_j) for each bucket, h_j (nr_j, L_j)
template <typename Launch>
ffi::Error pre_common(const Plan& pl, int64_t B, ffi::RemainingRets rets, Launch launch) {
  if (rets.size() != 1 + 2 * static_cast<size_t>(pl.nbk))
    return ffi::Error::InvalidArgument("wrong number of ring-stage outputs for this nside");
  auto belt = rets.get<ffi::Buffer<ffi::C128, 3>>(0);
  if (!belt.has_value()) return belt.error();
  auto bd = (*belt)->dimensions();
  if (bd[0] != B || bd[1] != pl.nbelt || bd[2] != pl.n4)
    return ffi::Error::InvalidArgument("belt output must be (B, 2 nside + 1, 4 nside)");
  Ptrs bk{}, filt{};
  for (int j = 0; j < pl.nbk; ++j) {
    auto a = rets.get<ffi::Buffer<ffi::C128, 3>>(1 + j);
    auto h = rets.get<ffi::Buffer<ffi::C128, 2>>(1 + pl.nbk + j);
    if (!a.has_value()) return a.error();
    if (!h.has_value()) return h.error();
    auto ad = (*a)->dimensions();
    auto hd = (*h)->dimensions();
    if (ad[0] != B || ad[1] != pl.nr[j] || ad[2] != pl.L[j] || hd[0] != pl.nr[j] ||
        hd[1] != pl.L[j])
      return ffi::Error::InvalidArgument("ring-stage bucket output has the wrong shape");
    bk.p[j] = reinterpret_cast<double2*>((*a)->typed_data());
    filt.p[j] = reinterpret_cast<double2*>((*h)->typed_data());
  }
  return launch(reinterpret_cast<double2*>((*belt)->typed_data()), bk, filt);
}

// args: belt (B, nbelt, 4 nside), y_j (B, nr_j, L_j) for each bucket
ffi::Error post_inputs(const Plan& pl, int64_t B, ffi::RemainingArgs args, const double2** belt,
                       CPtrs* y) {
  if (args.size() != 1 + static_cast<size_t>(pl.nbk))
    return ffi::Error::InvalidArgument("wrong number of ring-stage inputs for this nside");
  auto bt = args.get<ffi::Buffer<ffi::C128, 3>>(0);
  if (!bt.has_value()) return bt.error();
  auto bd = bt->dimensions();
  if (bd[0] != B || bd[1] != pl.nbelt || bd[2] != pl.n4)
    return ffi::Error::InvalidArgument("belt input must be (B, 2 nside + 1, 4 nside)");
  *belt = reinterpret_cast<const double2*>(bt->typed_data());
  for (int j = 0; j < pl.nbk; ++j) {
    auto a = args.get<ffi::Buffer<ffi::C128, 3>>(1 + j);
    if (!a.has_value()) return a.error();
    auto ad = a->dimensions();
    if (ad[0] != B || ad[1] != pl.nr[j] || ad[2] != pl.L[j])
      return ffi::Error::InvalidArgument("ring-stage bucket input has the wrong shape");
    y->p[j] = reinterpret_cast<const double2*>(a->typed_data());
  }
  return ffi::Error::Success();
}

ffi::Error PreSynthImpl(cudaStream_t stream, ffi::Buffer<ffi::C128, 5> F, ffi::RemainingRets rets,
                        int64_t nside, int64_t lmax, int64_t spin, int64_t minus_m0) {
  if (auto e = check_common(nside, lmax, spin); e.failure()) return e;
  const auto fd = F.dimensions();
  const int nch = spin == 0 ? 1 : 2;
  if (fd[1] != nch || fd[2] != 2 || fd[3] != lmax + 1 || fd[4] != 2 * nside)
    return ffi::Error::InvalidArgument("spectra must be (B, nch, 2, lmax + 1, 2 nside)");
  const Plan pl = make_plan(nside);
  if (pl.nbk == kMaxBuckets) return ffi::Error::InvalidArgument("nside too large");
  const int64_t B = fd[0];
  return pre_common(pl, B, rets, [&](double2* belt, Ptrs bk, Ptrs filt) {
    const int64_t n = B * pl.seg[pl.nbk + 1];
    if (n > 0)
      pre_synth_kernel<<<blocks(n), kThreads, 0, stream>>>(
          reinterpret_cast<const double2*>(F.typed_data()), pl, nch, static_cast<int>(spin),
          lmax + 1, minus_m0 != 0, B, belt, bk, filt);
    return launch_status();
  });
}

ffi::Error PostSynthImpl(cudaStream_t stream, ffi::RemainingArgs args,
                         ffi::ResultBuffer<ffi::F64, 3> out, int64_t nside, int64_t lmax,
                         int64_t spin) {
  if (auto e = check_common(nside, lmax, spin); e.failure()) return e;
  const Plan pl = make_plan(nside);
  const auto od = out->dimensions();
  const int64_t B = od[0];
  if (od[1] != (spin == 0 ? 1 : 2) || od[2] != pl.npix)
    return ffi::Error::InvalidArgument("map must be (B, 1 or 2, 12 nside^2)");
  const double2* belt = nullptr;
  CPtrs y{};
  if (auto e = post_inputs(pl, B, args, &belt, &y); e.failure()) return e;
  const int64_t n = B * pl.npix;
  if (n > 0)
    post_synth_kernel<<<blocks(n), kThreads, 0, stream>>>(pl, static_cast<int>(spin), B, belt, y,
                                                          out->typed_data());
  return launch_status();
}

ffi::Error PreAdjImpl(cudaStream_t stream, ffi::Buffer<ffi::F64, 3> map, ffi::RemainingRets rets,
                      int64_t nside, int64_t lmax, int64_t spin) {
  if (auto e = check_common(nside, lmax, spin); e.failure()) return e;
  const Plan pl = make_plan(nside);
  if (pl.nbk == kMaxBuckets) return ffi::Error::InvalidArgument("nside too large");
  const auto md = map.dimensions();
  if (md[1] != (spin == 0 ? 1 : 2) || md[2] != pl.npix)
    return ffi::Error::InvalidArgument("map must be (B, 1 or 2, 12 nside^2)");
  const int64_t B = md[0];
  return pre_common(pl, B, rets, [&](double2* belt, Ptrs bk, Ptrs filt) {
    const int64_t n = B * pl.seg[pl.nbk + 1];
    if (n > 0)
      pre_adj_kernel<<<blocks(n), kThreads, 0, stream>>>(map.typed_data(), pl,
                                                         static_cast<int>(spin), B, belt, bk, filt);
    return launch_status();
  });
}

ffi::Error PostAdjImpl(cudaStream_t stream, ffi::RemainingArgs args,
                       ffi::ResultBuffer<ffi::C128, 5> V, int64_t nside, int64_t lmax,
                       int64_t spin) {
  if (auto e = check_common(nside, lmax, spin); e.failure()) return e;
  const Plan pl = make_plan(nside);
  const int nch = spin == 0 ? 1 : 2;
  const auto vd = V->dimensions();
  const int64_t B = vd[0];
  if (vd[1] != nch || vd[2] != 2 || vd[3] != lmax + 1 || vd[4] != 2 * nside)
    return ffi::Error::InvalidArgument("output must be (B, nch, 2, lmax + 1, 2 nside)");
  const double2* belt = nullptr;
  CPtrs y{};
  if (auto e = post_inputs(pl, B, args, &belt, &y); e.failure()) return e;
  const int64_t n = B * nch * 2 * (lmax + 1) * 2 * nside;
  if (n > 0)
    post_adj_kernel<<<blocks(n), kThreads, 0, stream>>>(
        pl, nch, lmax + 1, B, belt, y, reinterpret_cast<double2*>(V->typed_data()));
  return launch_status();
}

auto pre_synth_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::PlatformStream<cudaStream_t>>()
      .Arg<ffi::Buffer<ffi::C128, 5>>()
      .RemainingRets()
      .Attr<int64_t>("nside")
      .Attr<int64_t>("lmax")
      .Attr<int64_t>("spin")
      .Attr<int64_t>("minus_m0");
}

auto post_synth_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::PlatformStream<cudaStream_t>>()
      .RemainingArgs()
      .Ret<ffi::Buffer<ffi::F64, 3>>()
      .Attr<int64_t>("nside")
      .Attr<int64_t>("lmax")
      .Attr<int64_t>("spin");
}

auto pre_adj_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::PlatformStream<cudaStream_t>>()
      .Arg<ffi::Buffer<ffi::F64, 3>>()
      .RemainingRets()
      .Attr<int64_t>("nside")
      .Attr<int64_t>("lmax")
      .Attr<int64_t>("spin");
}

auto post_adj_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::PlatformStream<cudaStream_t>>()
      .RemainingArgs()
      .Ret<ffi::Buffer<ffi::C128, 5>>()
      .Attr<int64_t>("nside")
      .Attr<int64_t>("lmax")
      .Attr<int64_t>("spin");
}

}  // namespace

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_ring_pre_synth, PreSynthImpl, pre_synth_binding(),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_ring_post_synth, PostSynthImpl, post_synth_binding(),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_ring_pre_adjoint, PreAdjImpl, pre_adj_binding(),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_ring_post_adjoint, PostAdjImpl, post_adj_binding(),
                              {ffi::Traits::kCmdBufferCompatible});
