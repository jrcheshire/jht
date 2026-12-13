// Shared by jht's native kernels: work on XLA's intra-op thread pool.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>

#include "xla/ffi/api/ffi.h"

namespace jht_native {

// Threads to use: XLA's pool size, capped by $JHT_NATIVE_THREADS if set (read once).
inline int64_t thread_cap() {
  static const int64_t cap = [] {
    const char* env = std::getenv("JHT_NATIVE_THREADS");
    return env ? std::max<int64_t>(1, std::atoll(env)) : INT64_MAX;
  }();
  return cap;
}

// Run body(i) for i in [0, n) on the pool; the caller works too, so this cannot
// deadlock when the caller is itself a pool thread. Tasks that start after all work is
// claimed only touch the shared state, which they keep alive.
inline void parallel_for(xla::ffi::ThreadPool& pool, int64_t n,
                         const std::function<void(int64_t)>& body) {
  if (n <= 0) return;
  int64_t workers = std::min({pool.num_threads(), thread_cap(), n}) - 1;
  if (workers <= 0) {
    for (int64_t i = 0; i < n; ++i) body(i);
    return;
  }
  struct State {
    std::atomic<int64_t> next{0}, done{0};
    std::mutex m;
    std::condition_variable cv;
    std::function<void(int64_t)> body;
    int64_t n;
  };
  auto st = std::make_shared<State>();
  st->body = body;
  st->n = n;
  auto work = [st]() {
    int64_t i;
    while ((i = st->next.fetch_add(1)) < st->n) {
      st->body(i);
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
}

}  // namespace jht_native
