#pragma once
#include "wbpp_device_tensor.hpp"
#include <limits>
#include <stdexcept>
#include <memory>
#include <mutex>

// One operator's admitted scratch, including explicit Thrust temporary buffers.
// Storage belongs to the input tensor's job accounting domain. This class does
// not change numerical kernels, stream selection or array element types.
class WbppMeasurementWorkspace {
public:
  explicit WbppMeasurementWorkspace(const WbppDeviceTensor& anchor,
      std::size_t limit_bytes, bool reuse_default_stream_scratch = false);
  ~WbppMeasurementWorkspace();
  WbppMeasurementWorkspace(const WbppMeasurementWorkspace&) = delete;
  WbppMeasurementWorkspace& operator=(const WbppMeasurementWorkspace&) = delete;
  void* allocate(std::size_t bytes);
  void deallocate(void* pointer);
  void release_unused();
  // An uncompleted worker stream must poison admission and retain its charges.
  // This is exception-only; normal cross-thread users fence before handoff.
  void record_stream_failure() noexcept;
  int device_id() const noexcept { return anchor_.device_id(); }
  std::size_t limit_bytes() const { return limit_bytes_; }
  std::size_t peak_bytes() const { std::lock_guard<std::mutex> lock(mutex_); return peak_bytes_; }
  std::size_t allocations() const { std::lock_guard<std::mutex> lock(mutex_); return allocations_; }
  std::size_t live_bytes() const { std::lock_guard<std::mutex> lock(mutex_); return live_bytes_; }
  std::size_t retained_bytes() const { std::lock_guard<std::mutex> lock(mutex_); return retained_bytes_; }
  std::size_t allocation_requests() const { std::lock_guard<std::mutex> lock(mutex_); return allocation_requests_; }
  std::size_t reuse_hits() const { std::lock_guard<std::mutex> lock(mutex_); return reuse_hits_; }
  std::size_t evictions() const { std::lock_guard<std::mutex> lock(mutex_); return evictions_; }
  void record_transfer_bytes(std::size_t h2d, std::size_t d2h, std::size_t d2d) const {
    std::lock_guard<std::mutex> lock(mutex_);
    anchor_.record_transfer_bytes(h2d,d2h,d2d);
    h2d_bytes_+=h2d;d2h_bytes_+=d2h;d2d_bytes_+=d2d;
  }
  std::size_t h2d_bytes() const { std::lock_guard<std::mutex> lock(mutex_); return h2d_bytes_; }
  std::size_t d2h_bytes() const { std::lock_guard<std::mutex> lock(mutex_); return d2h_bytes_; }
  std::size_t d2d_bytes() const { std::lock_guard<std::mutex> lock(mutex_); return d2d_bytes_; }
  void record_unclassified_default_bytes(std::size_t bytes) { std::lock_guard<std::mutex> lock(mutex_); default_bytes_ += bytes; }
  std::size_t unclassified_default_bytes() const { std::lock_guard<std::mutex> lock(mutex_); return default_bytes_; }
private:
  mutable std::mutex mutex_;
  const WbppDeviceTensor& anchor_;
  std::size_t limit_bytes_ = 0, live_bytes_ = 0, peak_bytes_ = 0, allocations_ = 0;
  std::size_t retained_bytes_ = 0, allocation_requests_ = 0, reuse_hits_ = 0, evictions_ = 0;
  bool reuse_default_stream_scratch_ = false;
  mutable std::size_t h2d_bytes_ = 0, d2h_bytes_ = 0, d2d_bytes_ = 0;
  std::size_t default_bytes_ = 0;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

inline thread_local WbppMeasurementWorkspace* wbpp_measurement_current_workspace = nullptr;
struct WbppMeasurementWorkspaceScope {
  WbppMeasurementWorkspace* previous;
  explicit WbppMeasurementWorkspaceScope(WbppMeasurementWorkspace* value)
      : previous(wbpp_measurement_current_workspace) { wbpp_measurement_current_workspace = value; }
  ~WbppMeasurementWorkspaceScope() { wbpp_measurement_current_workspace = previous; }
};
inline void wbpp_measurement_record_transfer(std::size_t h2d,std::size_t d2h,std::size_t d2d) {
  if(wbpp_measurement_current_workspace)wbpp_measurement_current_workspace->record_transfer_bytes(h2d,d2h,d2d);
}
