// Native CUDA Legendre contraction for jht, spin 0 .. 3, through the XLA FFI: the GPU
// counterpart of native/src/legendre.cc, with the same operands and half-grid layouts (see
// there). The handlers are registered under the CPU targets' names for platform CUDA:
//   jht_cuda_legendre_lambda  -> "jht_legendre_lambda" (the recursion alone, for tests)
//   jht_cuda_legendre_synth   -> "jht_legendre_synth"
//   jht_cuda_legendre_adjoint -> "jht_legendre_adjoint" (its exact transpose)
// The recursion is common.cuh's; one thread follows one ring through every l, its state and
// sums in registers, so nothing per l goes through memory but the coefficients, which a block
// stages in shared memory 32 l at a time. Spin s runs the +s and -s recursions in one thread.
//
// Synthesis: a block is (128 rings, one m, a tile of BT = 1, 2 or 4 batch members sharing the
// recursion); each output element is one thread's sum in a fixed order, the same for any batch:
// deterministic, a batch member bitwise equal to that map alone. Adjoint: see adjoint_kernel.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "common.cuh"
#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;

namespace {

using jht_cuda::chunk_coef;
using jht_cuda::Coef;
using jht_cuda::kBig;
using jht_cuda::kFull;
using jht_cuda::kLC;
using jht_cuda::kSmall;
using jht_cuda::Seeds;

constexpr int kRings = 128;  // rings (threads) per block

ffi::Error launch_status() {
  const cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) return ffi::Error::Internal(std::string("CUDA: ") + cudaGetErrorString(e));
  return ffi::Error::Success();
}

// --------------------------------------------------------------------------- //
// recursion alone: out[i, l, t] = lambda_l of order ms[i] at x_t (zero below lmin / range)
// --------------------------------------------------------------------------- //
__global__ void __launch_bounds__(kRings)
    lambda_kernel(const double* __restrict__ x, const int64_t* __restrict__ ms, Seeds sd, int T,
                  int lmax, int s, double* __restrict__ out) {
  __shared__ double s_alpha[kLC], s_beta[kLC], s_pref[kLC];
  const int i = blockIdx.y;
  const int m = static_cast<int>(ms[i]);
  const int lmin = max(m, s < 0 ? -s : s);
  const int t = blockIdx.x * kRings + threadIdx.x;
  const bool live = t < T;
  const double xt = live ? x[t] : 0.0;
  const int lane = threadIdx.x & 31;
  const int M = lmax + 1;
  double p = 0.0, q = 0.0;
  int scale = 0;
  if (live) jht_cuda::seed(sd, m, t, &p, &scale);
  double carry[2] = {1.0, 1.0};
  double* o = out + static_cast<size_t>(i) * M * T + t;
  for (int l0 = lmin; l0 <= lmax; l0 += kLC) {
    __syncthreads();
    if (threadIdx.x < 32) {
      const Coef c = chunk_coef(m, s, lmax, lmin, l0, lane, carry);
      s_alpha[lane] = c.alpha;
      s_beta[lane] = c.beta;
      s_pref[lane] = c.pref;
    }
    __syncthreads();
    const int n = min(kLC, lmax - l0 + 1);
    for (int j = 0; j < n; ++j) {
      if (l0 + j > lmin) {
        const double r = q + (s_alpha[j] * xt + s_beta[j]) * p;
        q = p;
        p = r;
        if (fabs(p) > kBig) {
          p *= kSmall;
          q *= kSmall;
          ++scale;
        }
      }
      if (live) o[static_cast<size_t>(l0 + j) * T] = scale == 0 ? s_pref[j] * p : 0.0;
    }
  }
}

// --------------------------------------------------------------------------- //
// synthesis: spin 0 (NCH = 1) and spin s != 0 (NCH = 2: the +s and -s recursions in one thread)
// --------------------------------------------------------------------------- //
__device__ inline void fma2(double2& a, double2 c, double v) {
  a.x = fma(c.x, v, a.x);
  a.y = fma(c.y, v, a.y);
}

// Per step, from the coefficients staged for (b, channel, k) (k = 1: times (-1)^l):
//   spin 0: acc[b][0][j & 1] += c lambda, the sums over even and odd j (l0 has the parity of
//           lmin), combined at the end into F_total and F_signed (one multiply-add per l);
//   spin s: acc[b][ch][k] takes lambda_{ch ^ k}: FpN += cp lambda+, FpS += (-1)^l cp lambda-,
//           FmN += cm lambda-, FmS += (-1)^l cm lambda+.
template <int NCH, int BT, bool kChecked>
__device__ inline void synth_steps(const double* s_alpha, const double* s_beta,
                                   const double2 (&s_c)[BT][NCH][2][kLC], double xt, int j0, int n,
                                   double (&p)[NCH], double (&q)[NCH], int (&sc)[NCH],
                                   double2 (&acc)[BT][NCH][2]) {
#pragma unroll
  for (int j = 0; j < kLC; ++j) {
    if (j < j0 || j >= n) continue;  // uniform over the block (j0 = 1: the seed, counted)
    double lam[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      const double t = fma(s_alpha[j], xt, c == 0 ? s_beta[j] : -s_beta[j]);
      const double r = fma(t, p[c], q[c]);
      q[c] = p[c];
      p[c] = r;
      if (kChecked) {
        if (fabs(p[c]) > kBig) {
          p[c] *= kSmall;
          q[c] *= kSmall;
          ++sc[c];
        }
        lam[c] = sc[c] == 0 ? p[c] : 0.0;
      } else {
        lam[c] = p[c];
      }
    }
#pragma unroll
    for (int bb = 0; bb < BT; ++bb) {
      if (NCH == 1) {
        fma2(acc[bb][0][j & 1], s_c[bb][0][0][j], lam[0]);
        continue;
      }
#pragma unroll
      for (int ch = 0; ch < NCH; ++ch)
#pragma unroll
        for (int k = 0; k < 2; ++k) fma2(acc[bb][ch][k], s_c[bb][ch][k][j], lam[ch ^ k]);
    }
  }
}

template <int NCH, int BT>
__global__ void __launch_bounds__(kRings)
    synth_kernel(const double2* __restrict__ coef, const double* __restrict__ x, Seeds sp, Seeds sm,
                 int T, int lmax, int s, int B, double2* __restrict__ out) {
  __shared__ double s_alpha[kLC], s_beta[kLC];
  __shared__ double2 s_c[BT][NCH][2][kLC];
  const int m = blockIdx.y, b0 = blockIdx.z * BT;
  const int M = lmax + 1, L1 = lmax + 1;
  const int lmin = max(m, s);
  const int t = blockIdx.x * kRings + threadIdx.x;
  const bool live = t < T;
  const double xt = live ? x[t] : 0.0;
  const int lane = threadIdx.x & 31;
  double p[NCH], q[NCH];
  int sc[NCH];
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    p[c] = q[c] = 0.0;
    sc[c] = 0;
  }
  if (live) {
    jht_cuda::seed(sp, m, t, &p[0], &sc[0]);
    if (NCH == 2) jht_cuda::seed(sm, m, t, &p[NCH - 1], &sc[NCH - 1]);
  }
  double2 acc[BT][NCH][2];
#pragma unroll
  for (int bb = 0; bb < BT; ++bb)
#pragma unroll
    for (int ch = 0; ch < NCH; ++ch) acc[bb][ch][0] = acc[bb][ch][1] = make_double2(0.0, 0.0);
  double carry[2] = {1.0, 1.0};
  for (int l0 = lmin; l0 <= lmax; l0 += kLC) {
    __syncthreads();
    if (threadIdx.x < 32) {
      const Coef cf = chunk_coef(m, s, lmax, lmin, l0, lane, carry);
      const int l = l0 + lane;
      const double par = (l & 1) ? -1.0 : 1.0;
      s_alpha[lane] = cf.alpha;
      s_beta[lane] = cf.beta;
#pragma unroll
      for (int bb = 0; bb < BT; ++bb)
#pragma unroll
        for (int ch = 0; ch < NCH; ++ch) {
          const int b = b0 + bb;
          const double2 c = (b < B && l <= lmax)
                                ? coef[((static_cast<size_t>(b) * NCH + ch) * M + m) * L1 + l]
                                : make_double2(0.0, 0.0);
          const double2 cp = make_double2(c.x * cf.pref, c.y * cf.pref);
          s_c[bb][ch][0][lane] = cp;
          s_c[bb][ch][1][lane] = make_double2(par * cp.x, par * cp.y);
        }
    }
    __syncthreads();
    const int n = min(kLC, lmax - l0 + 1);
    const int j0 = l0 == lmin ? 1 : 0;
    if (j0 == 1) {  // l = lmin: the seeds themselves (j = 0: even)
#pragma unroll
      for (int bb = 0; bb < BT; ++bb) {
        if (NCH == 1) {
          if (sc[0] == 0) fma2(acc[bb][0][0], s_c[bb][0][0][0], p[0]);
          continue;
        }
#pragma unroll
        for (int ch = 0; ch < NCH; ++ch)
#pragma unroll
          for (int k = 0; k < 2; ++k)
            if (sc[ch ^ k] == 0) fma2(acc[bb][ch][k], s_c[bb][ch][k][0], p[ch ^ k]);
      }
    }
    bool ready = true;
#pragma unroll
    for (int c = 0; c < NCH; ++c) ready = ready && sc[c] == 0;
    if (__all_sync(kFull, ready))
      synth_steps<NCH, BT, false>(s_alpha, s_beta, s_c, xt, j0, n, p, q, sc, acc);
    else
      synth_steps<NCH, BT, true>(s_alpha, s_beta, s_c, xt, j0, n, p, q, sc, acc);
  }
  if (!live) return;
#pragma unroll
  for (int bb = 0; bb < BT; ++bb) {
    const int b = b0 + bb;
    if (b >= B) break;
    if (NCH == 1) {  // even / odd l -> F_total, F_signed
      const double2 e = (lmin & 1) ? acc[bb][0][1] : acc[bb][0][0];
      const double2 o = (lmin & 1) ? acc[bb][0][0] : acc[bb][0][1];
      double2* ob = out + ((static_cast<size_t>(b) * 2) * M + m) * T + t;
      ob[0] = make_double2(e.x + o.x, e.y + o.y);
      ob[static_cast<size_t>(M) * T] = make_double2(e.x - o.x, e.y - o.y);
      continue;
    }
#pragma unroll
    for (int ch = 0; ch < NCH; ++ch)
#pragma unroll
      for (int k = 0; k < 2; ++k)
        out[(((static_cast<size_t>(b) * NCH + ch) * 2 + k) * M + m) * T + t] = acc[bb][ch][k];
  }
}

// --------------------------------------------------------------------------- //
// adjoint: the exact transpose of the synthesis
// --------------------------------------------------------------------------- //
// out[b, ch, m, l] = pref_l sum_t w_ch,l(t), with
//   spin 0: w = lambda (VN + (-1)^l VS);
//   spin s: w_0 = lambda+ VpN + (-1)^l lambda- VpS,  w_1 = lambda- VmN + (-1)^l lambda+ VmS.
// A block is (one m, ring group g of G, a tile of BT batch members sharing the recursion); it
// walks its ring chunks (chunks g, g + G, ...) of R * 128 rings, each thread R rings (stride 128)
// through every l, summing its rings' terms in registers. The sum over the lanes of a warp is a
// butterfly over K l at a time (each holding lane ends with the sum of one l), the warps' sums
// meet in shared memory, and the block adds the chunk's result to row m of the output: plainly
// when G = 1 (the block owns the row: deterministic), with atomics when G > 1 (the order of the G
// groups' additions then varies between calls, at the level of rounding).
constexpr int kWarps = kRings / 32;

// Sum of v over the 32 lanes, K values at once: recursive halving over lane bits 4, 3, ...
// (log2 K of them), then a plain reduction over the remaining bits. Value i ends in the lanes
// whose halving bits spell i (bit 4 most significant) and whose remaining bits are zero.
template <int K, int NV>
__device__ inline void butterfly(double (&v)[K][NV], int lane) {
  constexpr int kLog = K == 8 ? 3 : (K == 4 ? 2 : (K == 2 ? 1 : 0));
#pragma unroll
  for (int st = 0; st < kLog; ++st) {
    const int off = 16 >> st, half = K >> (st + 1);
    const bool upper = (lane & off) != 0;
#pragma unroll
    for (int i = 0; i < K / 2; ++i) {
      if (i >= half) break;
#pragma unroll
      for (int c = 0; c < NV; ++c) {
        const double send = upper ? v[i][c] : v[i + half][c];
        const double recv = __shfl_xor_sync(kFull, send, off);
        v[i][c] = (upper ? v[i + half][c] : v[i][c]) + recv;
      }
    }
  }
#pragma unroll
  for (int off = 16 >> kLog; off >= 1; off >>= 1)
#pragma unroll
    for (int c = 0; c < NV; ++c) v[0][c] += __shfl_xor_sync(kFull, v[0][c], off);
}

template <int K>
__device__ inline int butterfly_index(int lane) {  // the value a holding lane ends with
  if (K == 8) return ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
  if (K == 4) return ((lane >> 4) & 1) * 2 + ((lane >> 3) & 1);
  if (K == 2) return (lane >> 4) & 1;
  return 0;
}

template <int K>
__device__ inline bool butterfly_holder(int lane) {
  return (lane & ((16 / K) * 2 - 1)) == 0;
}

template <int NCH, int BT, int R>
__global__ void __launch_bounds__(kRings)
    adjoint_kernel(const double2* __restrict__ V, const double* __restrict__ x, Seeds sp, Seeds sm,
                   int T, int lmax, int s, int G, int B, double2* __restrict__ out) {
  constexpr int NV = 2 * NCH * BT;     // doubles per l: (member, channel, re / im)
  constexpr int K = NV <= 4 ? 8 : 4;   // l per butterfly
  constexpr int CW = kRings * R;       // rings per chunk
  __shared__ double s_alpha[kLC], s_beta[kLC], s_pref[kLC];
  __shared__ double s_part[kWarps][kLC][NV];
  const int m = blockIdx.x, g = blockIdx.y, b0 = blockIdx.z * BT;
  const int M = lmax + 1, L1 = lmax + 1;
  const int lmin = max(m, s);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const size_t ns = static_cast<size_t>(M) * T;  // V: next ns; channel stride 2 ns
  for (int rc = g; rc * CW < T; rc += G) {
    double xt[R], p[R][NCH], q[R][NCH];
    int sc[R][NCH];
    // ring data per (ring, member): spin 0 [N + S, N - S]; spin s [VpN, VpS, VmN, VmS]
    double2 d[R][BT][2 * NCH];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const int t = rc * CW + r * kRings + threadIdx.x;
      const bool live = t < T;
      xt[r] = live ? x[t] : 0.0;
#pragma unroll
      for (int c = 0; c < NCH; ++c) {
        p[r][c] = q[r][c] = 0.0;
        sc[r][c] = 0;
      }
#pragma unroll
      for (int bb = 0; bb < BT; ++bb)
#pragma unroll
        for (int i = 0; i < 2 * NCH; ++i) d[r][bb][i] = make_double2(0.0, 0.0);
      if (!live) continue;
      jht_cuda::seed(sp, m, t, &p[r][0], &sc[r][0]);
      if (NCH == 2) jht_cuda::seed(sm, m, t, &p[r][NCH - 1], &sc[r][NCH - 1]);
#pragma unroll
      for (int bb = 0; bb < BT; ++bb) {
        if (b0 + bb >= B) break;
        const double2* v = V + (static_cast<size_t>(b0 + bb) * NCH * 2 * M + m) * T + t;
        if (NCH == 1) {
          const double2 vn = v[0], vs = v[ns];
          d[r][bb][0] = make_double2(vn.x + vs.x, vn.y + vs.y);
          d[r][bb][1] = make_double2(vn.x - vs.x, vn.y - vs.y);
        } else {
          d[r][bb][0] = v[0];
          d[r][bb][1] = v[ns];
          d[r][bb][NCH] = v[2 * ns];
          d[r][bb][2 * NCH - 1] = v[3 * ns];
        }
      }
    }
    double carry[2] = {1.0, 1.0};
    for (int l0 = lmin; l0 <= lmax; l0 += kLC) {
      __syncthreads();
      if (threadIdx.x < 32) {
        const Coef cf = chunk_coef(m, s, lmax, lmin, l0, lane, carry);
        s_alpha[lane] = cf.alpha;
        s_beta[lane] = cf.beta;
        s_pref[lane] = cf.pref;
      }
      __syncthreads();
      const int n = min(kLC, lmax - l0 + 1);
      for (int jk = 0; jk < n; jk += K) {  // uniform over the block
        double w[K][NV];
        bool any = false;
#pragma unroll
        for (int k = 0; k < K; ++k) {
#pragma unroll
          for (int c = 0; c < NV; ++c) w[k][c] = 0.0;
          const int j = jk + k;
          if (j >= n) continue;
          const bool odd = ((l0 + j) & 1) != 0;
#pragma unroll
          for (int r = 0; r < R; ++r) {
            double lam[NCH];
#pragma unroll
            for (int c = 0; c < NCH; ++c) {
              if (j > 0 || l0 > lmin) {  // l = lmin: the seed itself
                const double tt = fma(s_alpha[j], xt[r], c == 0 ? s_beta[j] : -s_beta[j]);
                const double rr = fma(tt, p[r][c], q[r][c]);
                q[r][c] = p[r][c];
                p[r][c] = rr;
                if (fabs(p[r][c]) > kBig) {
                  p[r][c] *= kSmall;
                  q[r][c] *= kSmall;
                  ++sc[r][c];
                }
              }
              lam[c] = sc[r][c] == 0 ? p[r][c] : 0.0;
            }
#pragma unroll
            for (int bb = 0; bb < BT; ++bb) {
              double* wb = w[k] + 2 * NCH * bb;
              if (NCH == 1) {
                const double2 dd = odd ? d[r][bb][1] : d[r][bb][0];
                wb[0] = fma(lam[0], dd.x, wb[0]);
                wb[1] = fma(lam[0], dd.y, wb[1]);
              } else {
                const double lp = lam[0], lm = lam[NCH - 1];
                const double ap = odd ? -lm : lm, am = odd ? -lp : lp;  // (-1)^l lambda-+
                wb[0] = fma(lp, d[r][bb][0].x, fma(ap, d[r][bb][1].x, wb[0]));
                wb[1] = fma(lp, d[r][bb][0].y, fma(ap, d[r][bb][1].y, wb[1]));
                wb[2] = fma(lm, d[r][bb][NCH].x, fma(am, d[r][bb][2 * NCH - 1].x, wb[2]));
                wb[3] = fma(lm, d[r][bb][NCH].y, fma(am, d[r][bb][2 * NCH - 1].y, wb[3]));
              }
            }
          }
#pragma unroll
          for (int c = 0; c < NV; ++c) any = any || w[k][c] != 0.0;
        }
        const int kk = butterfly_index<K>(lane);
        if (__any_sync(kFull, any)) {
          butterfly<K, NV>(w, lane);
          if (butterfly_holder<K>(lane))
#pragma unroll
            for (int c = 0; c < NV; ++c) s_part[warp][jk + kk][c] = w[0][c];
        } else if (butterfly_holder<K>(lane)) {
#pragma unroll
          for (int c = 0; c < NV; ++c) s_part[warp][jk + kk][c] = 0.0;
        }
      }
      __syncthreads();
      for (int idx = threadIdx.x; idx < n * NV; idx += kRings) {
        const int jj = idx / NV, c = idx % NV;
        const int bb = c / (2 * NCH), ch = (c / 2) % NCH;
        if (b0 + bb >= B) continue;
        double sum = 0.0;
#pragma unroll
        for (int wi = 0; wi < kWarps; ++wi) sum += s_part[wi][jj][c];
        sum *= s_pref[jj];
        double* o = reinterpret_cast<double*>(
                        out + ((static_cast<size_t>(b0 + bb) * NCH + ch) * M + m) * L1 + l0 + jj) +
                    (c & 1);
        if (G == 1)
          *o += sum;
        else
          atomicAdd(o, sum);
      }
    }
  }
}

// --------------------------------------------------------------------------- //
// FFI handlers
// --------------------------------------------------------------------------- //
using SeedArg = ffi::Buffer<ffi::F64, 1>;
using PowArg = ffi::Buffer<ffi::S64, 1>;

ffi::Error check_seeds(int64_t M, const SeedArg& a, const SeedArg& b, const PowArg& c,
                       const PowArg& d) {
  if (a.dimensions()[0] != M || b.dimensions()[0] != M || c.dimensions()[0] != M ||
      d.dimensions()[0] != M)
    return ffi::Error::InvalidArgument("seed vectors must have lmax + 1 entries");
  return ffi::Error::Success();
}

ffi::Error check_logs(int64_t T, const SeedArg& ls, const SeedArg& lc) {
  if (ls.dimensions()[0] != T || lc.dimensions()[0] != T)
    return ffi::Error::InvalidArgument("ring logarithms must have len(x) entries");
  return ffi::Error::Success();
}

dim3 grid(int64_t T, int64_t ny, int64_t nz) {
  return dim3(static_cast<unsigned>((T + kRings - 1) / kRings), static_cast<unsigned>(ny),
              static_cast<unsigned>(nz));
}

// ms must lie in [0, lmax] (checked by the Python caller: the data is on the device).
ffi::Error LambdaImpl(cudaStream_t stream, ffi::Buffer<ffi::F64, 1> x, SeedArg ls, SeedArg lc,
                      ffi::Buffer<ffi::S64, 1> ms, SeedArg sign, SeedArg log_const,
                      PowArg pow_cos, PowArg pow_sin,
                      ffi::ResultBuffer<ffi::F64, 3> out, int64_t spin, int64_t lmax) {
  const int64_t T = x.dimensions()[0], nm = ms.dimensions()[0], M = lmax + 1;
  if (spin < -3 || spin > 3) return ffi::Error::InvalidArgument("|spin| must be <= 3");
  if (auto e = check_seeds(M, sign, log_const, pow_cos, pow_sin); e.failure()) return e;
  if (auto e = check_logs(T, ls, lc); e.failure()) return e;
  if (out->dimensions()[0] != nm || out->dimensions()[1] != M || out->dimensions()[2] != T)
    return ffi::Error::InvalidArgument("output shape must be (len(ms), lmax + 1, len(x))");
  if (nm > 0 && T > 0) {
    cudaMemsetAsync(out->typed_data(), 0, sizeof(double) * nm * M * T, stream);
    const Seeds sd{sign.typed_data(), log_const.typed_data(), pow_cos.typed_data(),
                   pow_sin.typed_data(), ls.typed_data(), lc.typed_data()};
    lambda_kernel<<<grid(T, nm, 1), kRings, 0, stream>>>(
        x.typed_data(), ms.typed_data(), sd, static_cast<int>(T), static_cast<int>(lmax),
        static_cast<int>(spin), out->typed_data());
  }
  return launch_status();
}

template <int NCH, int BT>
void launch_synth(cudaStream_t stream, const double2* coef, const double* x, Seeds sp, Seeds sm,
                  int64_t T, int64_t M, int64_t B, int s, double2* out) {
  synth_kernel<NCH, BT><<<grid(T, M, (B + BT - 1) / BT), kRings, 0, stream>>>(
      coef, x, sp, sm, static_cast<int>(T), static_cast<int>(M - 1), s, static_cast<int>(B), out);
}

template <int NCH>
void launch_synth_bt(cudaStream_t stream, const double2* coef, const double* x, Seeds sp, Seeds sm,
                     int64_t T, int64_t M, int64_t B, int s, double2* out) {
  if (B == 1)
    launch_synth<NCH, 1>(stream, coef, x, sp, sm, T, M, B, s, out);
  else if (B == 2)
    launch_synth<NCH, 2>(stream, coef, x, sp, sm, T, M, B, s, out);
  else
    launch_synth<NCH, 4>(stream, coef, x, sp, sm, T, M, B, s, out);
}

ffi::Error SynthImpl(cudaStream_t stream, ffi::Buffer<ffi::C128, 4> coef,
                     ffi::Buffer<ffi::F64, 1> x, SeedArg ls, SeedArg lc, SeedArg sgn_p,
                     SeedArg log_p, PowArg pc_p, PowArg ps_p, SeedArg sgn_m, SeedArg log_m, PowArg pc_m, PowArg ps_m,
                     ffi::ResultBuffer<ffi::C128, 5> out, int64_t spin, int64_t lmax) {
  const auto cd = coef.dimensions();
  const int64_t B = cd[0], nch = cd[1], M = cd[2], L1 = cd[3], T = x.dimensions()[0];
  if (spin < 0 || spin > 3) return ffi::Error::InvalidArgument("spin must be 0 .. 3");
  if (nch != (spin == 0 ? 1 : 2) || M != lmax + 1 || L1 != lmax + 1)
    return ffi::Error::InvalidArgument("coefficients must be (B, 1 or 2, lmax + 1, lmax + 1)");
  const auto od = out->dimensions();
  if (od[0] != B || od[1] != nch || od[2] != 2 || od[3] != M || od[4] != T)
    return ffi::Error::InvalidArgument("output must be (B, nch, 2, lmax + 1, len(x))");
  if (auto e = check_seeds(M, sgn_p, log_p, pc_p, ps_p); e.failure()) return e;
  if (auto e = check_seeds(M, sgn_m, log_m, pc_m, ps_m); e.failure()) return e;
  if (auto e = check_logs(T, ls, lc); e.failure()) return e;
  if (B == 0 || T == 0) return ffi::Error::Success();
  if (M > 65535 || (B + 3) / 4 > 65535) return ffi::Error::InvalidArgument("lmax or batch too large");
  const Seeds sp{sgn_p.typed_data(), log_p.typed_data(), pc_p.typed_data(), ps_p.typed_data(),
                 ls.typed_data(), lc.typed_data()};
  const Seeds sm{sgn_m.typed_data(), log_m.typed_data(), pc_m.typed_data(), ps_m.typed_data(),
                 ls.typed_data(), lc.typed_data()};
  const auto* c = reinterpret_cast<const double2*>(coef.typed_data());
  auto* o = reinterpret_cast<double2*>(out->typed_data());
  if (spin == 0)
    launch_synth_bt<1>(stream, c, x.typed_data(), sp, sm, T, M, B, 0, o);
  else
    launch_synth_bt<2>(stream, c, x.typed_data(), sp, sm, T, M, B, static_cast<int>(spin), o);
  return launch_status();
}

// Ring groups per (m, batch tile) for the adjoint: enough blocks for ~8 per multiprocessor, at
// most one group per ring chunk.
int64_t ring_groups(int64_t M, int64_t tiles, int64_t T, int64_t chunk) {
  int dev = 0, nsm = 1;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  const int64_t chunks = (T + chunk - 1) / chunk;
  const int64_t want = (8 * static_cast<int64_t>(nsm) + M * tiles - 1) / (M * tiles);
  return std::max<int64_t>(1, std::min(want, chunks));
}

struct AdjArgs {
  const double2* V;
  const double* x;
  Seeds sp, sm;
  int64_t T, lmax, B;
  int s;
  double2* out;
};

template <int NCH, int BT, int R>
void launch_adjoint(cudaStream_t stream, const AdjArgs& a) {
  const int64_t M = a.lmax + 1, tiles = (a.B + BT - 1) / BT;
  const int64_t G = ring_groups(M, tiles, a.T, int64_t{kRings} * R);
  const dim3 gr(static_cast<unsigned>(M), static_cast<unsigned>(G), static_cast<unsigned>(tiles));
  adjoint_kernel<NCH, BT, R><<<gr, kRings, 0, stream>>>(
      a.V, a.x, a.sp, a.sm, static_cast<int>(a.T), static_cast<int>(a.lmax), a.s,
      static_cast<int>(G), static_cast<int>(a.B), a.out);
}

// The adjoint variant (batch tile BT, rings per thread R): $JHT_CUDA_ADJOINT = "BT,R" if set
// (tuning, tests), else R = 4 and the widest tile the batch fills, the fastest where measured
// (scripts/tune_cuda_adjoint.py; more rings per thread amortize the cross-lane sums). The
// variable is read when the handler runs, but the handlers are command-buffer compatible (XLA
// may record a compiled program's launches and replay them), so a compiled program keeps the
// variant it first ran with: set the variable before a jitted function's first call. Compiled
// variants: spin 0 BT in {1, 2, 4} x R in {1, 2, 4}; spin s BT in {1, 2} x R in {1, 2, 4} (wider
// ones spill registers).
void adjoint_variant(int spin, int64_t B, int* bt, int* r) {
  const int64_t widest = spin == 0 ? 4 : 2;
  *bt = static_cast<int>(B >= widest ? widest : (B >= 2 ? 2 : 1));
  *r = 4;
  if (const char* e = std::getenv("JHT_CUDA_ADJOINT")) {
    int a = 0, c = 0;
    if (std::sscanf(e, "%d,%d", &a, &c) == 2) {
      *bt = a;
      *r = c;
    }
  }
}

template <int NCH>
ffi::Error dispatch_adjoint(cudaStream_t stream, const AdjArgs& a, int bt, int r) {
#define JHT_ADJ_CASE(BT_, R_)                     \
  if (bt == BT_ && r == R_) {                     \
    launch_adjoint<NCH, BT_, R_>(stream, a);      \
    return launch_status();                       \
  }
  JHT_ADJ_CASE(1, 1)
  JHT_ADJ_CASE(1, 2)
  JHT_ADJ_CASE(1, 4)
  JHT_ADJ_CASE(2, 1)
  JHT_ADJ_CASE(2, 2)
  JHT_ADJ_CASE(2, 4)
  if (NCH == 1) {
    JHT_ADJ_CASE(4, 1)
    JHT_ADJ_CASE(4, 2)
    JHT_ADJ_CASE(4, 4)
  }
#undef JHT_ADJ_CASE
  return ffi::Error::InvalidArgument("unsupported JHT_CUDA_ADJOINT variant");
}

ffi::Error AdjointImpl(cudaStream_t stream, ffi::Buffer<ffi::C128, 5> V,
                       ffi::Buffer<ffi::F64, 1> x, SeedArg ls, SeedArg lc, SeedArg sgn_p,
                       SeedArg log_p, PowArg pc_p, PowArg ps_p, SeedArg sgn_m, SeedArg log_m, PowArg pc_m, PowArg ps_m,
                       ffi::ResultBuffer<ffi::C128, 4> out, int64_t spin, int64_t lmax) {
  const auto vd = V.dimensions();
  const int64_t B = vd[0], nch = vd[1], M = vd[3], T = x.dimensions()[0];
  if (spin < 0 || spin > 3) return ffi::Error::InvalidArgument("spin must be 0 .. 3");
  if (nch != (spin == 0 ? 1 : 2) || vd[2] != 2 || M != lmax + 1 || vd[4] != T)
    return ffi::Error::InvalidArgument("data must be (B, 1 or 2, 2, lmax + 1, len(x))");
  const auto od = out->dimensions();
  if (od[0] != B || od[1] != nch || od[2] != M || od[3] != lmax + 1)
    return ffi::Error::InvalidArgument("output must be (B, nch, lmax + 1, lmax + 1)");
  if (auto e = check_seeds(M, sgn_p, log_p, pc_p, ps_p); e.failure()) return e;
  if (auto e = check_seeds(M, sgn_m, log_m, pc_m, ps_m); e.failure()) return e;
  if (auto e = check_logs(T, ls, lc); e.failure()) return e;
  if (B == 0) return ffi::Error::Success();
  cudaMemsetAsync(out->typed_data(), 0, sizeof(double2) * B * nch * M * M, stream);
  if (T == 0) return launch_status();
  if (B > 65535) return ffi::Error::InvalidArgument("batch larger than 65535");
  const AdjArgs a{reinterpret_cast<const double2*>(V.typed_data()),
                  x.typed_data(),
                  {sgn_p.typed_data(), log_p.typed_data(), pc_p.typed_data(), ps_p.typed_data(),
                   ls.typed_data(), lc.typed_data()},
                  {sgn_m.typed_data(), log_m.typed_data(), pc_m.typed_data(), ps_m.typed_data(),
                   ls.typed_data(), lc.typed_data()},
                  T,
                  lmax,
                  B,
                  static_cast<int>(spin),
                  reinterpret_cast<double2*>(out->typed_data())};
  int bt, r;
  adjoint_variant(static_cast<int>(spin), B, &bt, &r);
  return spin == 0 ? dispatch_adjoint<1>(stream, a, bt, r) : dispatch_adjoint<2>(stream, a, bt, r);
}

auto lambda_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::PlatformStream<cudaStream_t>>()
      .Arg<ffi::Buffer<ffi::F64, 1>>()  // x
      .Arg<SeedArg>()                   // ls
      .Arg<SeedArg>()                   // lc
      .Arg<ffi::Buffer<ffi::S64, 1>>()  // ms
      .Arg<SeedArg>()                   // sign
      .Arg<SeedArg>()                   // log_const
      .Arg<PowArg>()                    // pow_cos
      .Arg<PowArg>()                    // pow_sin
      .Ret<ffi::Buffer<ffi::F64, 3>>()
      .Attr<int64_t>("spin")
      .Attr<int64_t>("lmax");
}

template <int RankIn, int RankOut>
auto contract_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::PlatformStream<cudaStream_t>>()
      .template Arg<ffi::Buffer<ffi::C128, RankIn>>()  // coefficients (synth) or data (adjoint)
      .template Arg<ffi::Buffer<ffi::F64, 1>>()  // x
      .template Arg<SeedArg>()                   // ls
      .template Arg<SeedArg>()                   // lc
      .template Arg<SeedArg>()                   // sign, log_const, pow_cos, pow_sin: spin +s
      .template Arg<SeedArg>()
      .template Arg<PowArg>()
      .template Arg<PowArg>()
      .template Arg<SeedArg>()                   // the same for spin -s (unused for spin 0)
      .template Arg<SeedArg>()
      .template Arg<PowArg>()
      .template Arg<PowArg>()
      .template Ret<ffi::Buffer<ffi::C128, RankOut>>()
      .template Attr<int64_t>("spin")
      .template Attr<int64_t>("lmax");
}

}  // namespace

// 1 if the driver can run this library: its CUDA major version is at least the one the
// (statically linked) runtime was built for. jht checks it before registering the handlers.
extern "C" int jht_cuda_driver_supported() {
  int driver = 0;
  if (cudaDriverGetVersion(&driver) != cudaSuccess) return 0;
  return driver / 1000 >= CUDART_VERSION / 1000 ? 1 : 0;
}

extern "C" int jht_cuda_runtime_version() { return CUDART_VERSION; }

// The compute capability (10 major + minor) the library's GPU images need of a device; 0 when
// the build does not say (a development build for the machine's own GPU). The wheels set it
// (native/cuda/CMakeLists.txt).
#ifndef JHT_CUDA_MIN_CAPABILITY
#define JHT_CUDA_MIN_CAPABILITY 0
#endif
extern "C" int jht_cuda_required_capability() { return JHT_CUDA_MIN_CAPABILITY; }

// The lowest compute capability (10 major + minor) among the visible devices; -1 if they
// cannot be queried. jht compares it with jht_cuda_required_capability before registering the
// handlers: a kernel launched on a device without an image fails at the launch.
extern "C" int jht_cuda_lowest_device_capability() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n <= 0) return -1;
  int lowest = -1;
  for (int d = 0; d < n; ++d) {
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess)
      return -1;
    const int cap = 10 * major + minor;
    if (lowest < 0 || cap < lowest) lowest = cap;
  }
  return lowest;
}

// The kernels' interface version (FFI arguments and their meaning): jht loads a library only
// if it matches jht._native_cuda._ABI. Bump both when a handler's signature or semantics change.
extern "C" int jht_cuda_abi() { return 5; }

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_legendre_lambda, LambdaImpl, lambda_binding(),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_legendre_synth, SynthImpl, (contract_binding<4, 5>()),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_legendre_adjoint, AdjointImpl, (contract_binding<5, 4>()),
                              {ffi::Traits::kCmdBufferCompatible});
