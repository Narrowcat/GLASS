#pragma once
#include <algorithm>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
#include <cerrno>
#include <cstdlib>
#include <limits>

inline std::size_t wbpp_registration_requested_threads(const char* text) {
  if (!text) return 1; // Experimental parallel default awaits GPU evidence.
  if (!text[0]) throw std::invalid_argument("GLASS_WBPP_REG_THREADS must be a nonnegative integer");
  for (const char* p = text; *p; ++p) if (*p < '0' || *p > '9')
    throw std::invalid_argument("GLASS_WBPP_REG_THREADS must be a nonnegative integer");
  char* end = nullptr; errno = 0;
  const auto parsed = std::strtoull(text, &end, 10);
  if (errno || *end || parsed > std::numeric_limits<std::size_t>::max())
    throw std::invalid_argument("GLASS_WBPP_REG_THREADS must be a nonnegative integer");
  return std::size_t(parsed);
}

// One bounded pool per outer solve. Frame i always runs on worker i % K, so
// successive phases retain PTDS identity. The coordinator alone calls run().
class WbppRegistrationFrameExecutor {
public:
  WbppRegistrationFrameExecutor(std::size_t frames, std::size_t threads)
      : frames_(frames), errors_(frames) {
    if (!threads || threads > frames || threads > 188)
      throw std::invalid_argument("invalid registration executor size");
    workers_.reserve(threads);
    try {
      for (std::size_t worker = 0; worker < threads; ++worker)
        workers_.emplace_back([this, worker, threads] { loop(worker, threads); });
    } catch (...) { stop(); throw; }
  }
  ~WbppRegistrationFrameExecutor() { stop(); }
  WbppRegistrationFrameExecutor(const WbppRegistrationFrameExecutor&) = delete;
  WbppRegistrationFrameExecutor& operator=(const WbppRegistrationFrameExecutor&) = delete;
  void run(std::function<void(std::size_t)> task) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      task_ = std::move(task);
      std::fill(errors_.begin(), errors_.end(), std::exception_ptr{});
      remaining_ = workers_.size();
      ++generation_;
    }
    ready_.notify_all();
    {
      std::unique_lock<std::mutex> lock(mutex_);
      done_.wait(lock, [this] { return remaining_ == 0; });
      task_ = {};
    }
    // Every owned task has completed before the first frame's failure escapes.
    for (const auto& error : errors_) if (error) std::rethrow_exception(error);
  }
private:
  void loop(std::size_t worker, std::size_t threads) noexcept {
    std::size_t seen = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [this, seen] { return stopping_ || generation_ != seen; });
        if (stopping_) return;
        seen = generation_;
      }
      for (std::size_t frame = worker; frame < frames_; frame += threads) {
        try { task_(frame); }
        catch (...) { errors_[frame] = std::current_exception(); }
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        if (--remaining_ == 0) done_.notify_one();
      }
    }
  }
  void stop() noexcept {
    { std::lock_guard<std::mutex> lock(mutex_); stopping_ = true; }
    ready_.notify_all();
    for (auto& worker : workers_) if (worker.joinable()) worker.join();
  }
  const std::size_t frames_;
  std::vector<std::thread> workers_;
  std::vector<std::exception_ptr> errors_;
  std::function<void(std::size_t)> task_;
  std::mutex mutex_;
  std::condition_variable ready_, done_;
  std::size_t generation_ = 0, remaining_ = 0;
  bool stopping_ = false;
};
