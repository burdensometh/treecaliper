#pragma once

// Minimal process-wide thread pool used by the parallel tree evaluator.
//
// The pool is intentionally small and dependency-free (C++20 + pthread via
// std::thread). Jobs are submitted as packaged tasks so that exceptions thrown
// by a tree evaluator are captured in the returned future and rethrown on the
// calling thread after every job has drained.
//
// All scheduling is an implementation detail of Predictor::predict: results are
// always collected into model-order slots and reduced in a fixed order, so the
// number of workers and the order in which jobs finish cannot affect any output.

#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace treecaliper::detail {

inline std::size_t hardware_workers() noexcept {
  const unsigned available = std::thread::hardware_concurrency();
  return available == 0u ? std::size_t{1} : static_cast<std::size_t>(available);
}

// Resolve the default worker count from the environment. TreeCaliper-specific
// variables take precedence; OMP_NUM_THREADS is honored as a conventional
// fallback. The first positive integer value is used.
inline std::size_t resolve_environment_workers() {
  static const char* const names[] = {
      "TREECALIPER_WORKERS", "TREECALIPER_THREADS",
      "TREECALIPER_PARALLEL_THREADS", "OMP_NUM_THREADS"};
  for (const char* name : names) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0') continue;
    char* end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    while (end != nullptr && (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n'))
      ++end;
    if (end != nullptr && *end == '\0' && value > 0)
      return static_cast<std::size_t>(value);
  }
  return hardware_workers();
}

// The environment and hardware topology are process-constant, so resolve once.
// Calling getenv/hardware_concurrency per prediction would add microseconds of
// syscall/locking overhead to every single-row inference.
inline std::size_t environment_workers() {
  static const std::size_t cached = resolve_environment_workers();
  return cached;
}

// Clamp a requested worker count to [1, task_count] (task_count may be zero
// only when the caller already knows there is no work).
inline std::size_t clamp_workers(std::size_t requested, std::size_t task_count) noexcept {
  if (requested == 0) requested = environment_workers();
  if (task_count != 0 && requested > task_count) requested = task_count;
  if (requested == 0) requested = 1;
  return requested;
}

class ThreadPool {
 public:
  explicit ThreadPool(std::size_t workers) {
    if (workers == 0) workers = environment_workers();
    if (workers == 0) workers = 1;
    workers_ = workers;
    threads_.reserve(workers_);
    for (std::size_t i = 0; i < workers_; ++i)
      threads_.emplace_back([this] { worker_loop(); });
  }

  ~ThreadPool() { shutdown(); }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  template <class Job>
  auto submit(Job&& job) -> std::future<std::invoke_result_t<std::decay_t<Job>>> {
    using Result = std::invoke_result_t<std::decay_t<Job>>;
    auto task = std::make_shared<std::packaged_task<Result()>>(std::forward<Job>(job));
    std::future<Result> future = task->get_future();
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopped_) throw std::runtime_error("thread pool is shutting down");
      jobs_.push([task] { (*task)(); });
    }
    condition_.notify_one();
    return future;
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopped_) return;
      stopped_ = true;
    }
    condition_.notify_all();
    for (std::thread& thread : threads_) {
      if (thread.joinable()) thread.join();
    }
    threads_.clear();
  }

  std::size_t size() const noexcept { return workers_; }

 private:
  void worker_loop() {
    for (;;) {
      std::function<void()> job;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        condition_.wait(lock, [this] { return stopped_ || !jobs_.empty(); });
        if (stopped_ && jobs_.empty()) return;
        job = std::move(jobs_.front());
        jobs_.pop();
      }
      job();
    }
  }

  std::size_t workers_;
  std::vector<std::thread> threads_;
  std::mutex mutex_;
  std::condition_variable condition_;
  std::queue<std::function<void()>> jobs_;
  bool stopped_ = false;
};

// One process-wide pool. Parallel predict calls submit chunk jobs and drain
// every future before returning, so no job outlives its call frame and the
// pool is safe to share across Predictor instances and concurrent calls.
inline ThreadPool& process_pool() {
  static ThreadPool pool(environment_workers());
  return pool;
}

}  // namespace treecaliper::detail
