#pragma once

#include <cstddef>
#include <memory>
#include <string>

struct WbppFinalInputCacheInfo {
  bool enabled = false, closed = false, sealed = false;
  int device_id = -1, frames = 0, width = 0, height = 0, uploaded_frames = 0;
  std::size_t requested_bytes = 0, device_bytes = 0, pinned_bytes = 0;
  std::size_t free_bytes = 0, total_bytes = 0, budget_bytes = 0;
  std::size_t workspace_reserve_bytes = 0, statistics_reserve_bytes = 0, safety_reserve_bytes = 0;
  std::string fallback_reason;
};

// A single integration's immutable frame-major input population. No global
// cache or shared-job ownership. Host sources may be released immediately after
// enqueue_frame returns: asynchronous transfers reference only owned pinned
// buffers. Consumers establish event dependencies on the default CUDA stream.
class WbppFinalInputCache {
public:
  WbppFinalInputCache(int frames, int width, int height,
      std::size_t workspace_reserve_bytes, std::size_t statistics_reserve_bytes,
      std::size_t budget_bytes, std::size_t safety_reserve_bytes, std::size_t pinned_slot_bytes);
  ~WbppFinalInputCache();
  WbppFinalInputCache(const WbppFinalInputCache&) = delete;
  WbppFinalInputCache& operator=(const WbppFinalInputCache&) = delete;

  void enqueue_frame(int frame, const float* source, int width, int height);
  void seal();
  void reference_statistics(int frame, double* result);
  void copy_tile(float* destination, int frames, int width, int reference_height,
                 int origin_y, int tile_height);
  WbppFinalInputCacheInfo info() const;
  void close() noexcept;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

namespace pybind11 { class module_; }
void glass_wbpp_register_final_input_cache(pybind11::module_& module);
