#include "wbpp_measurement_workspace.hpp"
#include <unordered_map>
#include <thread>

// Host-only ownership and recycling: keep STL allocation bookkeeping out of
// CUDA translation units and never expose scratch as a published job frame.
struct WbppMeasurementWorkspace::Impl {
  struct Block { std::shared_ptr<WbppDeviceTensor> tensor; bool active; std::thread::id stream_thread; };
  std::unordered_map<void*, Block> owned;
  bool failed = false;
};

WbppMeasurementWorkspace::WbppMeasurementWorkspace(const WbppDeviceTensor& anchor,
    std::size_t limit_bytes, bool reuse_default_stream_scratch)
    : anchor_(anchor), limit_bytes_(limit_bytes),
      reuse_default_stream_scratch_(reuse_default_stream_scratch), impl_(new Impl) {}

WbppMeasurementWorkspace::~WbppMeasurementWorkspace() = default;

void* WbppMeasurementWorkspace::allocate(std::size_t bytes) {
  if (!bytes) return nullptr;
  std::lock_guard<std::mutex> lock(mutex_);
  if (impl_->failed) throw std::runtime_error("measurement_workspace_stream_failed: scratch remains charged");
  if (bytes > std::size_t(std::numeric_limits<std::int64_t>::max()) ||
      bytes > std::numeric_limits<std::size_t>::max() - live_bytes_)
    throw std::overflow_error("measurement workspace size overflow");
  if (limit_bytes_ && bytes > limit_bytes_ - live_bytes_)
    throw std::runtime_error("measurement_workspace_budget_exceeded: admit more scratch before retrying");
  if (reuse_default_stream_scratch_) {
    // nullptr names a different default stream in each PTDS host thread.
    // Reuse stays on the retiring thread; foreign eviction waits its captured
    // completion event. Cross-thread active-buffer users must fence handoffs.
    for (auto& entry : impl_->owned) {
      auto& block = entry.second;
      if (!block.active && block.stream_thread == std::this_thread::get_id() &&
          block.tensor->spec().nbytes == bytes) {
        block.tensor->begin_workspace_scratch(nullptr);
        block.active = true;
        live_bytes_ += bytes;
        ++allocation_requests_; ++reuse_hits_;
        return entry.first;
      }
    }
    // Retained free blocks count against the cap as well as active ones.
    // Release only unused scratch when it would prevent a valid admission.
    for (auto it = impl_->owned.begin(); limit_bytes_ &&
         bytes > limit_bytes_ - retained_bytes_ && it != impl_->owned.end();) {
      if (it->second.active) { ++it; continue; }
      const auto released_bytes = it->second.tensor->spec().nbytes;
      if (!it->second.tensor->release_workspace_scratch()) {
        impl_->failed = true;
        throw std::runtime_error("measurement_workspace_stream_failed: scratch retirement could not complete");
      }
      retained_bytes_ -= released_bytes;
      it = impl_->owned.erase(it); ++evictions_;
    }
  }
  if (bytes > std::numeric_limits<std::size_t>::max() - retained_bytes_)
    throw std::overflow_error("measurement retained workspace size overflow");
  auto tensor = anchor_.allocate_like(
      glass_wbpp_tensor_spec(WbppDeviceDType::U8, {std::int64_t(bytes)}), nullptr);
  void* pointer = tensor->mutable_data(nullptr);
  impl_->owned.emplace(pointer, Impl::Block{std::move(tensor), true, std::this_thread::get_id()});
  live_bytes_ += bytes;
  retained_bytes_ += bytes;
  if (retained_bytes_ > peak_bytes_) peak_bytes_ = retained_bytes_;
  ++allocations_; ++allocation_requests_;
  return pointer;
}
void WbppMeasurementWorkspace::deallocate(void* pointer) {
  if (!pointer) return;
  std::lock_guard<std::mutex> lock(mutex_);
  auto found = impl_->owned.find(pointer);
  if (found == impl_->owned.end() || !found->second.active)
    throw std::runtime_error("measurement workspace allocation owner mismatch");
  const auto bytes = found->second.tensor->spec().nbytes;
  try {
    found->second.tensor->record_workspace_retirement(nullptr);
  } catch (...) {
    // Allocator destructors cannot throw on a CUDA failure. Keep ownership and
    // both charges; any subsequent allocation reports the poisoned workspace.
    impl_->failed = true;
    return;
  }
  if (reuse_default_stream_scratch_) {
    live_bytes_ -= bytes;
    found->second.active = false;
    found->second.stream_thread = std::this_thread::get_id();
    return;
  }
  // Tensor retirement waits only on this scratch's default-stream work and
  // uses cudaFreeAsync when supported; it never adds a normal device barrier.
  if (!found->second.tensor->release_workspace_scratch()) { impl_->failed = true; return; }
  live_bytes_ -= bytes;
  impl_->owned.erase(found);
  retained_bytes_ -= bytes;
}
void WbppMeasurementWorkspace::release_unused() {
  std::lock_guard<std::mutex> lock(mutex_);
  for (auto it = impl_->owned.begin(); it != impl_->owned.end();) {
    if (it->second.active) { ++it; continue; }
    const auto bytes = it->second.tensor->spec().nbytes;
    if (!it->second.tensor->release_workspace_scratch()) {
      impl_->failed = true;
      throw std::runtime_error("measurement_workspace_stream_failed: scratch retirement could not complete");
    }
    retained_bytes_ -= bytes;
    it = impl_->owned.erase(it);
  }
  if (impl_->failed)
    throw std::runtime_error("measurement_workspace_stream_failed: scratch remains charged");
}
void WbppMeasurementWorkspace::record_stream_failure() noexcept {
  std::lock_guard<std::mutex> lock(mutex_);
  impl_->failed = true;
  for (auto& entry : impl_->owned) entry.second.tensor->invalidate_workspace_scratch();
}
