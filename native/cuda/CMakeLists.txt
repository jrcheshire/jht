# The jaxht-native-cuda12 / -cuda13 wheels: libjht_native_cuda.so into the jht_native_cuda
# package. The CUDA major version is that of the nvcc found (CUDACXX); the runtime is linked
# statically, so the library needs only a driver of that major version or newer.
cmake_minimum_required(VERSION 3.24)
project(jht_native_cuda LANGUAGES CXX CUDA)

find_package(Python COMPONENTS Interpreter REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import jax; print(jax.ffi.include_dir())"
  OUTPUT_VARIABLE XLA_FFI_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)

add_library(jht_native_cuda SHARED legendre.cu ring.cu)
set_target_properties(jht_native_cuda PROPERTIES
  PREFIX "lib" SUFFIX ".so"
  CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  CUDA_RUNTIME_LIBRARY Static
  # SASS for Ampere (8.0: A100; also what other 8.x GPUs without their own image run),
  # the RTX 30xx (8.6), Hopper (9.0) and Blackwell (10.0); PTX for later GPUs
  CUDA_ARCHITECTURES "80-real;86-real;90-real;100-real;100-virtual")
# the lowest compute capability these images run on (10 major + minor): jht checks the
# devices against it before using the library (jht_cuda_required_capability)
target_compile_definitions(jht_native_cuda PRIVATE JHT_CUDA_MIN_CAPABILITY=80)
target_include_directories(jht_native_cuda PRIVATE "${XLA_FFI_INCLUDE}" "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_options(jht_native_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
# the C++ runtime statically too: the library loads into any Python process, whose libstdc++
# may be older than the compiler's; and only jht's entry points exported (exports.map), so the
# static runtimes' symbols do not meet that process's
target_link_options(jht_native_cuda PRIVATE -static-libstdc++ -static-libgcc
                    "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")

install(TARGETS jht_native_cuda LIBRARY DESTINATION jht_native_cuda)
