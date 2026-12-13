// Native CUDA Legendre contraction for jht (the GPU counterpart of native/src/legendre.cc),
// through the XLA FFI. Same targets, operands and layouts as the CPU library:
//   jht_cuda_legendre_lambda  -> registered as "jht_legendre_lambda" (recursion alone, tests)
//   jht_cuda_legendre_synth   -> registered as "jht_legendre_synth"
//   jht_cuda_legendre_adjoint -> registered as "jht_legendre_adjoint" (its exact transpose)
// spin 0 .. 3; the layouts of legendre.cc's half-grid contraction (see there). The recursion is
// common.cuh's; one thread follows one ring through every l, its state and sums in registers,
// so nothing per l goes through memory but the coefficients, which a block stages in shared
// memory 32 l at a time. Spin s runs the +s and -s recursions in the same thread.
//
// Synthesis: a block is (128 rings, one m, a tile of BT = 1, 2 or 4 batch members sharing the
// recursion); each output element is one thread's sum in a fixed order, the same for any batch:
// deterministic, a batch member bitwise equal to that map alone. Adjoint: see adjoint_kernel.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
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
  if (live) jht_cuda::seed(sd, m, s, xt, &p, &scale);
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

// Per step, from the coefficients staged for (b, channel, k) (k = 1: times (-1)^l), the
// accumulators acc[b][ch][k] take value lambda_{ch ^ k} (spin 0: lambda_0):
//   spin 0: F_total += c lambda, F_signed += (-1)^l c lambda;
//   spin s: FpN += cp lambda+, FpS += (-1)^l cp lambda-, FmN += cm lambda-, FmS += (-1)^l cm lambda+.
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
    for (int bb = 0; bb < BT; ++bb)
#pragma unroll
      for (int ch = 0; ch < NCH; ++ch)
#pragma unroll
        for (int k = 0; k < 2; ++k) fma2(acc[bb][ch][k], s_c[bb][ch][k][j], lam[NCH == 1 ? 0 : (ch ^ k)]);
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
    jht_cuda::seed(sp, m, s, xt, &p[0], &sc[0]);
    if (NCH == 2) jht_cuda::seed(sm, m, -s, xt, &p[NCH - 1], &sc[NCH - 1]);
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
    if (j0 == 1) {  // l = lmin: the seeds themselves
#pragma unroll
      for (int bb = 0; bb < BT; ++bb)
#pragma unroll
        for (int ch = 0; ch < NCH; ++ch)
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int c = NCH == 1 ? 0 : (ch ^ k);
            if (sc[c] == 0) fma2(acc[bb][ch][k], s_c[bb][ch][k][0], p[c]);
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
// A block is (one m, ring group g of G, one batch member); it walks its ring chunks (chunks g,
// g + G, ...), each thread one ring through every l. The sum over the rings of a warp is a
// butterfly over 8 l at a time (each lane ends with the sum of one l), the warps' sums meet in
// shared memory, and the block adds the chunk's result to row m of the output: plainly when G = 1
// (the block owns the row: deterministic), with atomics when G > 1 (the order of the G groups'
// additions then varies between calls, at the level of rounding).
constexpr int kWarps = kRings / 32;
constexpr int kSub = 8;  // l per butterfly

template <int NV>
__device__ inline void butterfly8(double (&v)[kSub][NV], int lane) {
#pragma unroll
  for (int off = 16, half = 4; off >= 4; off >>= 1, half >>= 1) {
    const bool upper = (lane & off) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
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
  for (int off = 2; off >= 1; off >>= 1)
#pragma unroll
    for (int c = 0; c < NV; ++c) v[0][c] += __shfl_xor_sync(kFull, v[0][c], off);
}

template <int NCH>
__global__ void __launch_bounds__(kRings)
    adjoint_kernel(const double2* __restrict__ V, const double* __restrict__ x, Seeds sp, Seeds sm,
                   int T, int lmax, int s, int G, double2* __restrict__ out) {
  constexpr int NV = 2 * NCH;  // doubles per l: re, im per channel
  __shared__ double s_alpha[kLC], s_beta[kLC], s_pref[kLC];
  __shared__ double s_part[kWarps][kLC][NV];
  const int m = blockIdx.x, g = blockIdx.y, b = blockIdx.z;
  const int M = lmax + 1, L1 = lmax + 1;
  const int lmin = max(m, s);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  double* orow = reinterpret_cast<double*>(out + (static_cast<size_t>(b) * NCH * M + m) * L1);
  for (int rc = g; rc * kRings < T; rc += G) {
    const int t = rc * kRings + threadIdx.x;
    const bool live = t < T;
    const double xt = live ? x[t] : 0.0;
    double p[NCH], q[NCH];
    int sc[NCH];
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
      p[c] = q[c] = 0.0;
      sc[c] = 0;
    }
    // ring data: spin 0 [N + S, N - S]; spin s [VpN, VpS, VmN, VmS]
    double2 d[2 * NCH];
#pragma unroll
    for (int i = 0; i < 2 * NCH; ++i) d[i] = make_double2(0.0, 0.0);
    if (live) {
      jht_cuda::seed(sp, m, s, xt, &p[0], &sc[0]);
      if (NCH == 2) jht_cuda::seed(sm, m, -s, xt, &p[NCH - 1], &sc[NCH - 1]);
      const double2* v = V + (static_cast<size_t>(b) * NCH * 2 * M + m) * T + t;
      const size_t ns = static_cast<size_t>(M) * T;  // next ns; channel stride 2 ns
      if (NCH == 1) {
        const double2 vn = v[0], vs = v[ns];
        d[0] = make_double2(vn.x + vs.x, vn.y + vs.y);
        d[1] = make_double2(vn.x - vs.x, vn.y - vs.y);
      } else {
        d[0] = v[0];
        d[1] = v[ns];
        d[NCH] = v[2 * ns];
        d[2 * NCH - 1] = v[3 * ns];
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
      for (int j8 = 0; j8 < n; j8 += kSub) {  // uniform over the block
        double w[kSub][NV];
        bool any = false;
#pragma unroll
        for (int k = 0; k < kSub; ++k) {
          const int j = j8 + k;
#pragma unroll
          for (int c = 0; c < NV; ++c) w[k][c] = 0.0;
          if (j >= n) continue;
          double lam[NCH];
#pragma unroll
          for (int c = 0; c < NCH; ++c) {
            if (j > 0 || l0 > lmin) {  // l = lmin: the seed itself
              const double tt = fma(s_alpha[j], xt, c == 0 ? s_beta[j] : -s_beta[j]);
              const double r = fma(tt, p[c], q[c]);
              q[c] = p[c];
              p[c] = r;
              if (fabs(p[c]) > kBig) {
                p[c] *= kSmall;
                q[c] *= kSmall;
                ++sc[c];
              }
            }
            lam[c] = sc[c] == 0 ? p[c] : 0.0;
          }
          const bool odd = ((l0 + j) & 1) != 0;
          if (NCH == 1) {
            const double2 dd = odd ? d[1] : d[0];
            w[k][0] = lam[0] * dd.x;
            w[k][1] = lam[0] * dd.y;
          } else {
            const double lp = lam[0], lm = lam[NCH - 1];
            const double ap = odd ? -lm : lm, am = odd ? -lp : lp;  // (-1)^l lambda-+
            w[k][0] = fma(lp, d[0].x, ap * d[1].x);
            w[k][1] = fma(lp, d[0].y, ap * d[1].y);
            w[k][NV - 2] = fma(lm, d[NCH].x, am * d[2 * NCH - 1].x);
            w[k][NV - 1] = fma(lm, d[NCH].y, am * d[2 * NCH - 1].y);
          }
#pragma unroll
          for (int c = 0; c < NV; ++c) any = any || w[k][c] != 0.0;
        }
        const int kk = ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1);
        if (__any_sync(kFull, any)) {
          butterfly8<NV>(w, lane);
          if ((lane & 3) == 0)
#pragma unroll
            for (int c = 0; c < NV; ++c) s_part[warp][j8 + kk][c] = w[0][c];
        } else if ((lane & 3) == 0) {
#pragma unroll
          for (int c = 0; c < NV; ++c) s_part[warp][j8 + kk][c] = 0.0;
        }
      }
      __syncthreads();
      for (int idx = threadIdx.x; idx < n * NV; idx += kRings) {
        const int jj = idx / NV, c = idx % NV;
        double sum = 0.0;
#pragma unroll
        for (int wi = 0; wi < kWarps; ++wi) sum += s_part[wi][jj][c];
        sum *= s_pref[jj];
        // (b, ch, m, l): channel c / 2 is M * L1 complex further, re / im = c % 2
        double* o = orow + 2 * (static_cast<size_t>(c / 2) * M * L1 + l0 + jj) + (c & 1);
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

dim3 grid(int64_t T, int64_t ny, int64_t nz) {
  return dim3(static_cast<unsigned>((T + kRings - 1) / kRings), static_cast<unsigned>(ny),
              static_cast<unsigned>(nz));
}

// ms must lie in [0, lmax] (checked by the Python caller: the data is on the device).
ffi::Error LambdaImpl(cudaStream_t stream, ffi::Buffer<ffi::F64, 1> x, ffi::Buffer<ffi::S64, 1> ms,
                      SeedArg sign, SeedArg log_const, PowArg pow_cos, PowArg pow_sin,
                      ffi::ResultBuffer<ffi::F64, 3> out, int64_t spin, int64_t lmax) {
  const int64_t T = x.dimensions()[0], nm = ms.dimensions()[0], M = lmax + 1;
  if (spin < -3 || spin > 3) return ffi::Error::InvalidArgument("|spin| must be <= 3");
  if (auto e = check_seeds(M, sign, log_const, pow_cos, pow_sin); e.failure()) return e;
  if (out->dimensions()[0] != nm || out->dimensions()[1] != M || out->dimensions()[2] != T)
    return ffi::Error::InvalidArgument("output shape must be (len(ms), lmax + 1, len(x))");
  cudaMemsetAsync(out->typed_data(), 0, sizeof(double) * nm * M * T, stream);
  if (nm > 0 && T > 0) {
    const Seeds sd{sign.typed_data(), log_const.typed_data(), pow_cos.typed_data(),
                   pow_sin.typed_data()};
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
                     ffi::Buffer<ffi::F64, 1> x, SeedArg sgn_p, SeedArg log_p, PowArg pc_p,
                     PowArg ps_p, SeedArg sgn_m, SeedArg log_m, PowArg pc_m, PowArg ps_m,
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
  if (B == 0 || T == 0) return ffi::Error::Success();
  if (M > 65535 || (B + 3) / 4 > 65535) return ffi::Error::InvalidArgument("lmax or batch too large");
  const Seeds sp{sgn_p.typed_data(), log_p.typed_data(), pc_p.typed_data(), ps_p.typed_data()};
  const Seeds sm{sgn_m.typed_data(), log_m.typed_data(), pc_m.typed_data(), ps_m.typed_data()};
  const auto* c = reinterpret_cast<const double2*>(coef.typed_data());
  auto* o = reinterpret_cast<double2*>(out->typed_data());
  if (spin == 0)
    launch_synth_bt<1>(stream, c, x.typed_data(), sp, sm, T, M, B, 0, o);
  else
    launch_synth_bt<2>(stream, c, x.typed_data(), sp, sm, T, M, B, static_cast<int>(spin), o);
  return launch_status();
}

// Ring groups per (m, b) for the adjoint: enough blocks for ~8 per multiprocessor, at most one
// group per ring chunk.
int64_t ring_groups(int64_t M, int64_t B, int64_t T) {
  int dev = 0, nsm = 1;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  const int64_t chunks = (T + kRings - 1) / kRings;
  const int64_t want = (8 * static_cast<int64_t>(nsm) + M * B - 1) / (M * B);
  return std::max<int64_t>(1, std::min(want, chunks));
}

ffi::Error AdjointImpl(cudaStream_t stream, ffi::Buffer<ffi::C128, 5> V,
                       ffi::Buffer<ffi::F64, 1> x, SeedArg sgn_p, SeedArg log_p, PowArg pc_p,
                       PowArg ps_p, SeedArg sgn_m, SeedArg log_m, PowArg pc_m, PowArg ps_m,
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
  cudaMemsetAsync(out->typed_data(), 0, sizeof(double2) * B * nch * M * M, stream);
  if (B == 0 || T == 0) return launch_status();
  if (B > 65535) return ffi::Error::InvalidArgument("batch larger than 65535");
  const int64_t G = ring_groups(M, B, T);
  const Seeds sp{sgn_p.typed_data(), log_p.typed_data(), pc_p.typed_data(), ps_p.typed_data()};
  const Seeds sm{sgn_m.typed_data(), log_m.typed_data(), pc_m.typed_data(), ps_m.typed_data()};
  const dim3 gr(static_cast<unsigned>(M), static_cast<unsigned>(G), static_cast<unsigned>(B));
  const auto* v = reinterpret_cast<const double2*>(V.typed_data());
  auto* o = reinterpret_cast<double2*>(out->typed_data());
  if (spin == 0)
    adjoint_kernel<1><<<gr, kRings, 0, stream>>>(v, x.typed_data(), sp, sm, static_cast<int>(T),
                                                 static_cast<int>(lmax), 0, static_cast<int>(G), o);
  else
    adjoint_kernel<2><<<gr, kRings, 0, stream>>>(v, x.typed_data(), sp, sm, static_cast<int>(T),
                                                 static_cast<int>(lmax), static_cast<int>(spin),
                                                 static_cast<int>(G), o);
  return launch_status();
}

auto lambda_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::PlatformStream<cudaStream_t>>()
      .Arg<ffi::Buffer<ffi::F64, 1>>()
      .Arg<ffi::Buffer<ffi::S64, 1>>()
      .Arg<SeedArg>()
      .Arg<SeedArg>()
      .Arg<PowArg>()
      .Arg<PowArg>()
      .Ret<ffi::Buffer<ffi::F64, 3>>()
      .Attr<int64_t>("spin")
      .Attr<int64_t>("lmax");
}

template <int RankIn, int RankOut>
auto contract_binding() {
  return ffi::Ffi::Bind()
      .Ctx<ffi::PlatformStream<cudaStream_t>>()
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

XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_legendre_lambda, LambdaImpl, lambda_binding(),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_legendre_synth, SynthImpl, (contract_binding<4, 5>()),
                              {ffi::Traits::kCmdBufferCompatible});
XLA_FFI_DEFINE_HANDLER_SYMBOL(jht_cuda_legendre_adjoint, AdjointImpl, (contract_binding<5, 4>()),
                              {ffi::Traits::kCmdBufferCompatible});
