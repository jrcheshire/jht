# The jaxht-native wheel: libjht_native.so into the jht_native package.
cmake_minimum_required(VERSION 3.18)
project(jht_native LANGUAGES CXX)

find_package(Python COMPONENTS Interpreter REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import jax; print(jax.ffi.include_dir())"
  OUTPUT_VARIABLE XLA_FFI_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
find_package(Threads REQUIRED)

add_library(jht_native SHARED src/offgrid.cc src/cpu_check.cc)
set_target_properties(jht_native PROPERTIES PREFIX "lib" SUFFIX ".so"
                      CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
target_include_directories(jht_native PRIVATE "${XLA_FFI_INCLUDE}")
# -ffp-contract=off: the stencil base must round as in jht (fusable multiply-adds are
# std::fma). x86-64: the kernels for x86-64-v3 (hardware FMA; std::fma is a library call
# without it); cpu_check.cc stays at the baseline so jht can test the CPU first.
target_compile_options(jht_native PRIVATE -O3 -ffp-contract=off)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set_source_files_properties(src/offgrid.cc PROPERTIES COMPILE_OPTIONS "-march=x86-64-v3")
endif()
target_link_libraries(jht_native PRIVATE Threads::Threads)

install(TARGETS jht_native LIBRARY DESTINATION jht_native)
