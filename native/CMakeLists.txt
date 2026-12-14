# The jaxht-native wheel: libjht_native.so into the jht_native package.
cmake_minimum_required(VERSION 3.18)
project(jht_native LANGUAGES CXX)

find_package(Python COMPONENTS Interpreter REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import jax; print(jax.ffi.include_dir())"
  OUTPUT_VARIABLE XLA_FFI_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
find_package(Threads REQUIRED)

add_library(jht_native SHARED src/offgrid.cc src/legendre.cc src/ring.cc src/sphere_grid.cc
            src/cpu_check.cc)
set_target_properties(jht_native PROPERTIES PREFIX "lib" SUFFIX ".so"
                      CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(jht_native PRIVATE "${XLA_FFI_INCLUDE}" third_party/pocketfft)
# -ffp-contract=off: the stencil base (offgrid.cc) must round as in jht (fusable multiply-adds
# are std::fma); legendre.cc, ring.cc and sphere_grid.cc contract freely. On x86-64 the kernels
# target x86-64-v3 (hardware FMA; std::fma is a library call without it); cpu_check.cc stays at
# the baseline so jht can test the CPU before loading them.
target_compile_options(jht_native PRIVATE -O3 -ffp-contract=off)
set(JHT_KERNEL_ARCH "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set(JHT_KERNEL_ARCH "-march=x86-64-v3")
endif()
set_source_files_properties(src/offgrid.cc PROPERTIES COMPILE_OPTIONS "${JHT_KERNEL_ARCH}")
set_source_files_properties(src/legendre.cc src/ring.cc src/sphere_grid.cc PROPERTIES
                            COMPILE_OPTIONS "${JHT_KERNEL_ARCH};-ffp-contract=fast")
target_link_libraries(jht_native PRIVATE Threads::Threads)

install(TARGETS jht_native LIBRARY DESTINATION jht_native)
