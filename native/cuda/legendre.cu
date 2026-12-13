// Native CUDA Legendre contraction for jht (the GPU counterpart of native/src/legendre.cc),
// through the XLA FFI. Same targets, operands and layouts as the CPU library:
//   jht_cuda_legendre_lambda  -> registered as "jht_legendre_lambda" (recursion alone, tests)
//   jht_cuda_legendre_synth   -> registered as "jht_legendre_synth" (spin 0)
// The recursion is common.cuh's; one thread follows one ring through every l, its state and
// sums in registers, so nothing per l goes through memory but the coefficients, which a block
// stages in shared memory 32 l at a time.
//
// Synthesis (spin 0): coefficients (B, 1, M, L1) -> (B, 1, 2, M, T), per order m and ring t
//   out[.., 0, m, t] = sum_l c_l pref_l lambda_l(x_t)           (F_total)
//   out[.., 1, m, t] = sum_l (-1)^l c_l pref_l lambda_l(x_t)    (F_signed)
// A block is (128 rings, one m, one batch member); its threads sum even and odd l apart.
// Each output element is one thread's sum in a fixed order: deterministic.

#include <cuda_runtime.h>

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
// spin-0 synthesis
// --------------------------------------------------------------------------- //
__device__ inline void fma2(double2& a, double2 c, double v) {
  a.x = fma(c.x, v, a.x);
  a.y = fma(c.y, v, a.y);
}

// One chunk of steps j = j0 .. n-1 (l = l0 + j). kChecked: some lane of the warp may still be
// below range (rescale on overflow, count a value only at scale 0); else every lane is in range
// for good. a[0] / a[1] sum the even / odd j (l0 has the parity of lmin in every chunk).
template <bool kChecked>
__device__ inline void synth0_chunk(const double* s_alpha, const double2* s_cl, double xt, int j0,
                                    int n, double& p, double& q, int& scale, double2 a[2]) {
#pragma unroll
  for (int j = 0; j < kLC; ++j) {
    if (j < j0 || j >= n) continue;  // uniform over the block (j0 = 1: the seed, counted)
    const double r = q + (s_alpha[j] * xt) * p;
    q = p;
    p = r;
    if (kChecked) {
      if (fabs(p) > kBig) {
        p *= kSmall;
        q *= kSmall;
        ++scale;
      }
      if (scale == 0) fma2(a[j & 1], s_cl[j], p);
    } else {
      fma2(a[j & 1], s_cl[j], p);
    }
  }
}

__global__ void __launch_bounds__(kRings)
    synth0_kernel(const double2* __restrict__ coef, const double* __restrict__ x, Seeds sd, int T,
                  int lmax, double2* __restrict__ out) {
  __shared__ double s_alpha[kLC];
  __shared__ double2 s_cl[kLC];
  const int m = blockIdx.y, b = blockIdx.z;
  const int M = lmax + 1, L1 = lmax + 1;
  const int lmin = m;
  const int t = blockIdx.x * kRings + threadIdx.x;
  const bool live = t < T;
  const double xt = live ? x[t] : 0.0;
  const int lane = threadIdx.x & 31;
  double p = 0.0, q = 0.0;
  int scale = 0;
  if (live) jht_cuda::seed(sd, m, 0, xt, &p, &scale);
  double2 a[2] = {make_double2(0.0, 0.0), make_double2(0.0, 0.0)};
  double carry[2] = {1.0, 1.0};
  const double2* cm = coef + (static_cast<size_t>(b) * M + m) * L1;
  for (int l0 = lmin; l0 <= lmax; l0 += kLC) {
    __syncthreads();
    if (threadIdx.x < 32) {
      const Coef c = chunk_coef(m, 0, lmax, lmin, l0, lane, carry);
      const int l = l0 + lane;
      const double2 cl = l <= lmax ? cm[l] : make_double2(0.0, 0.0);
      s_alpha[lane] = c.alpha;
      s_cl[lane] = make_double2(cl.x * c.pref, cl.y * c.pref);
    }
    __syncthreads();
    const int n = min(kLC, lmax - l0 + 1);
    const int j0 = l0 == lmin ? 1 : 0;
    if (j0 == 1 && scale == 0) fma2(a[0], s_cl[0], p);  // l = lmin: the seed itself
    if (__all_sync(kFull, scale == 0))
      synth0_chunk<false>(s_alpha, s_cl, xt, j0, n, p, q, scale, a);
    else
      synth0_chunk<true>(s_alpha, s_cl, xt, j0, n, p, q, scale, a);
  }
  if (!live) return;
  const double2 e = (lmin & 1) ? a[1] : a[0];  // even l
  const double2 d = (lmin & 1) ? a[0] : a[1];  // odd l
  double2* o = out + (static_cast<size_t>(b) * 2 * M + m) * T + t;
  o[0] = make_double2(e.x + d.x, e.y + d.y);
  o[static_cast<size_t>(M) * T] = make_double2(e.x - d.x, e.y - d.y);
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

ffi::Error SynthImpl(cudaStream_t stream, ffi::Buffer<ffi::C128, 4> coef,
                     ffi::Buffer<ffi::F64, 1> x, SeedArg sgn_p, SeedArg log_p, PowArg pc_p,
                     PowArg ps_p, SeedArg sgn_m, SeedArg log_m, PowArg pc_m, PowArg ps_m,
                     ffi::ResultBuffer<ffi::C128, 5> out, int64_t spin, int64_t lmax) {
  const auto cd = coef.dimensions();
  const int64_t B = cd[0], nch = cd[1], M = cd[2], L1 = cd[3], T = x.dimensions()[0];
  if (spin != 0) return ffi::Error::InvalidArgument("the CUDA synthesis covers spin 0 only");
  if (nch != 1 || M != lmax + 1 || L1 != lmax + 1)
    return ffi::Error::InvalidArgument("coefficients must be (B, 1, lmax + 1, lmax + 1)");
  const auto od = out->dimensions();
  if (od[0] != B || od[1] != nch || od[2] != 2 || od[3] != M || od[4] != T)
    return ffi::Error::InvalidArgument("output must be (B, nch, 2, lmax + 1, len(x))");
  if (auto e = check_seeds(M, sgn_p, log_p, pc_p, ps_p); e.failure()) return e;
  if (auto e = check_seeds(M, sgn_m, log_m, pc_m, ps_m); e.failure()) return e;
  if (B == 0 || T == 0) return ffi::Error::Success();
  if (B > 65535) return ffi::Error::InvalidArgument("batch larger than 65535");
  const Seeds sd{sgn_p.typed_data(), log_p.typed_data(), pc_p.typed_data(), ps_p.typed_data()};
  synth0_kernel<<<grid(T, M, B), kRings, 0, stream>>>(
      reinterpret_cast<const double2*>(coef.typed_data()), x.typed_data(), sd,
      static_cast<int>(T), static_cast<int>(lmax), reinterpret_cast<double2*>(out->typed_data()));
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
