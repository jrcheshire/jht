// Whether this CPU runs the kernels' build: on x86-64 they are compiled for x86-64-v3
// (AVX2, FMA, BMI2, F16C). This file is compiled for the baseline, so jht can ask before
// calling anything else in the library.

extern "C" int jht_native_cpu_supported() {
#if defined(__x86_64__)
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
         __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("f16c");
#else
  return 1;
#endif
}

// The kernels' interface version (FFI arguments and their meaning): jht loads a library only
// if it matches jht._native._ABI. Bump both when a handler's signature or semantics change.
extern "C" int jht_native_abi() { return 3; }
