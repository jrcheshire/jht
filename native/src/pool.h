// Shared by jht's native kernels: work on XLA's intra-op thread pool.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

#include "xla/ffi/api/ffi.h"

namespace jht_native {

// Threads to use: XLA's pool size, capped by $JHT_NATIVE_THREADS if it is a positive integer
// (read once; anything else, e.g. an empty value, sets no cap).
inline int64_t thread_cap() {
  static const int64_t cap = [] {
    const char* env = std::getenv("JHT_NATIVE_THREADS");
    if (!env) return INT64_MAX;
    char* end = nullptr;
    const long long n = std::strtoll(env, &end, 10);
    while (*end == ' ' || *end == '\t') ++end;
    return end != env && *end == '\0' && n > 0 ? static_cast<int64_t>(n) : INT64_MAX;
  }();
  return cap;
}

// Run body(i) for i in [0, n) on the pool (Pool: num_threads(), Schedule(f)); the caller works
// too, so this cannot deadlock when the caller is itself a pool thread. Tasks that start after
// all work is claimed only touch the shared state, which they keep alive. If a body throws,
// the remaining indices are skipped, every running body is waited for (they hold references
// into the caller's frame), and the first exception is rethrown in the caller.
template <class Pool>
inline void parallel_for(Pool& pool, int64_t n, const std::function<void(int64_t)>& body) {
  if (n <= 0) return;
  int64_t workers = std::min<int64_t>({pool.num_threads(), thread_cap(), n}) - 1;
  if (workers <= 0) {
    for (int64_t i = 0; i < n; ++i) body(i);
    return;
  }
  struct State {
    std::atomic<int64_t> next{0}, done{0};
    std::atomic<bool> failed{false};
    std::mutex m;
    std::condition_variable cv;
    std::exception_ptr error;
    std::function<void(int64_t)> body;
    int64_t n;
  };
  auto st = std::make_shared<State>();
  st->body = body;
  st->n = n;
  auto work = [st]() {
    int64_t i;
    while ((i = st->next.fetch_add(1)) < st->n) {
      if (!st->failed.load()) {
        try {
          st->body(i);
        } catch (...) {
          std::lock_guard<std::mutex> lock(st->m);
          if (!st->error) st->error = std::current_exception();
          st->failed.store(true);
        }
      }
      if (st->done.fetch_add(1) + 1 == st->n) {
        std::lock_guard<std::mutex> lock(st->m);
        st->cv.notify_all();
      }
    }
  };
  for (int64_t k = 0; k < workers; ++k) pool.Schedule(decltype(work)(work));
  work();
  std::unique_lock<std::mutex> lock(st->m);
  st->cv.wait(lock, [&] { return st->done.load() == n; });
  if (st->error) std::rethrow_exception(st->error);
}

// Writes one byte per 4 KiB of [p, p + bytes), in contiguous 1 MiB chunks on the pool, so each
// page of fresh memory is mapped once, by one task. A kernel whose tasks each write a short run
// in every row of a large output (or staging buffer) calls it first: otherwise every task
// faults every page at about the same time and the faults serialize in the kernel (on Grace,
// 64 KiB pages, this dominated such stages and grew with the thread count). The caller
// overwrites the memory afterwards; the bytes written here are not meant to be read.
template <class Pool>
inline void first_touch(Pool& pool, void* p, int64_t bytes) {
  constexpr int64_t kStride = 4096, kChunk = int64_t{1} << 20;
  auto* c = static_cast<volatile char*>(p);
  parallel_for(pool, (bytes + kChunk - 1) / kChunk, [&](int64_t k) {
    const int64_t end = std::min(bytes, (k + 1) * kChunk);
    for (int64_t i = k * kChunk; i < end; i += kStride) c[i] = 0;
  });
}

// A handler's body with its exceptions (an allocation failure, in practice) returned as an
// error: nothing may unwind into XLA.
template <class F>
inline xla::ffi::Error guarded(F&& f) {
  try {
    return f();
  } catch (const std::exception& e) {
    return xla::ffi::Error::Internal(std::string("jht native kernel: ") + e.what());
  } catch (...) {
    return xla::ffi::Error::Internal("jht native kernel: unknown exception");
  }
}

// The FFT plan caches of the ring stage (ring.cc) and of the off-grid grid stage
// (sphere_grid.cc), emptied: each returns the number of plans dropped. A call that is running
// keeps the plans it holds; the next one rebuilds what it needs.
int64_t clear_ring_plans();
int64_t clear_grid_plans();

}  // namespace jht_native
