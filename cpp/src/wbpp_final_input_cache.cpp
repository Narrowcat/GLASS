#include "wbpp_final_input_cache.hpp"
#include "wbpp_final_integration.hpp"
#include "wbpp_cuda_device_guard.hpp"

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace {
constexpr std::size_t GiB = std::size_t(1024) * 1024 * 1024;
void check(cudaError_t error, const char* operation) {
  if (error != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
std::size_t multiply(std::size_t a, std::size_t b) {
  if (a && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::overflow_error("input cache capacity overflow");
  return a * b;
}
std::size_t subtract_budget(std::size_t value, std::size_t reserve) {
  return value > reserve ? value - reserve : 0;
}
}

struct WbppFinalInputCache::Impl {
  mutable std::mutex mutex;
  WbppFinalInputCacheInfo status;
  float* device = nullptr;
  cudaStream_t copies = nullptr;
  cudaEvent_t ready = nullptr, consumed = nullptr;
  bool consumed_recorded = false;
  struct Slot { void* host = nullptr; cudaEvent_t done = nullptr; bool busy = false; };
  std::array<Slot, 2> slots;
  std::size_t slot_bytes = 0, next_slot = 0, frame_bytes = 0;
  std::vector<bool> uploaded;

  void release() noexcept {
    // No Python/GIL ownership is involved. Do not free staging while a copy
    // stream uses it, or device storage before the last D2D read has finished.
    WbppCudaDeviceGuardNoThrow device_guard(status.device_id);
    if (!device_guard.ready()) return;
    if (copies) cudaStreamSynchronize(copies);
    if (consumed && consumed_recorded) cudaEventSynchronize(consumed);
    for (auto& slot : slots) {
      if (slot.done) cudaEventDestroy(slot.done);
      if (slot.host) cudaFreeHost(slot.host);
      slot = {};
    }
    if (ready) cudaEventDestroy(ready);
    if (consumed) cudaEventDestroy(consumed);
    if (copies) cudaStreamDestroy(copies);
    if (device) cudaFree(device);
    ready = consumed = nullptr; copies = nullptr; device = nullptr;
    status.enabled = false; status.device_bytes = status.pinned_bytes = 0;
  }
  void invalidate() noexcept { release(); status.closed = true; }
  bool allocate(cudaError_t result, const char* operation) {
    if (result == cudaErrorMemoryAllocation) {
      cudaGetLastError();
      status.fallback_reason = std::string(operation) + "_out_of_memory";
      release();
      return false;
    }
    check(result, operation);
    return true;
  }
  void require_ready() const {
    if (status.closed || !status.enabled) throw std::runtime_error("integration input cache is disabled or closed");
    if (!status.sealed) throw std::runtime_error("integration input cache has not been sealed");
  }
  ~Impl() { release(); }
};

WbppFinalInputCache::WbppFinalInputCache(int frames, int width, int height,
    std::size_t workspace_reserve, std::size_t statistics_reserve,
    std::size_t budget, std::size_t safety_reserve, std::size_t pinned_slot_bytes)
    : impl_(std::make_unique<Impl>()) {
  if (frames < 3 || frames > 4096 || width < 1 || height < 1 || pinned_slot_bytes < sizeof(float))
    throw std::invalid_argument("invalid integration input cache geometry or staging capacity");
  auto& p = *impl_;
  check(cudaGetDevice(&p.status.device_id), "input cache owner device");
  p.status.frames = frames; p.status.width = width; p.status.height = height;
  const auto pixels = multiply(static_cast<std::size_t>(width), height);
  p.frame_bytes = multiply(pixels, sizeof(float));
  p.status.requested_bytes = multiply(p.frame_bytes, frames);
  check(cudaMemGetInfo(&p.status.free_bytes, &p.status.total_bytes), "input cache memory query");
  p.status.workspace_reserve_bytes = workspace_reserve;
  // Sorting/deviations and their temporary allocations are separate from the
  // cached source. Keep a conservative floor even for direct API callers.
  p.status.statistics_reserve_bytes = std::max(statistics_reserve, multiply(pixels, 32));
  p.status.safety_reserve_bytes = std::max({safety_reserve, 8 * GiB, p.status.total_bytes / 10});
  auto available = subtract_budget(p.status.free_bytes, p.status.workspace_reserve_bytes);
  available = subtract_budget(available, p.status.statistics_reserve_bytes);
  available = subtract_budget(available, p.status.safety_reserve_bytes);
  p.status.budget_bytes = std::min(budget, available);
  if (p.status.requested_bytes > p.status.budget_bytes) {
    p.status.fallback_reason = budget == 0 ? "disabled_by_budget" : "insufficient_device_budget";
    return;
  }
  if (!p.allocate(cudaMalloc(reinterpret_cast<void**>(&p.device), p.status.requested_bytes), "device_cache_allocation")) return;
  p.status.device_bytes = p.status.requested_bytes;
  check(cudaStreamCreateWithFlags(&p.copies, cudaStreamNonBlocking), "input cache copy stream");
  check(cudaEventCreateWithFlags(&p.ready, cudaEventDisableTiming), "input cache ready event");
  check(cudaEventCreateWithFlags(&p.consumed, cudaEventDisableTiming), "input cache consumed event");
  p.slot_bytes = std::min(p.frame_bytes, pinned_slot_bytes / sizeof(float) * sizeof(float));
  for (auto& slot : p.slots) {
    if (!p.allocate(cudaHostAlloc(&slot.host, p.slot_bytes, cudaHostAllocDefault), "pinned_staging_allocation")) return;
    p.status.pinned_bytes += p.slot_bytes;
    check(cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming), "input cache staging event");
  }
  p.uploaded.assign(frames, false);
  p.status.enabled = true;
}

WbppFinalInputCache::~WbppFinalInputCache() = default;

void WbppFinalInputCache::enqueue_frame(int frame, const float* source, int width, int height) {
  auto& p = *impl_;
  std::lock_guard<std::mutex> guard(p.mutex);
  try {
    WbppCudaDeviceGuard device_guard(p.status.device_id);
    if (!p.status.enabled || p.status.closed || p.status.sealed)
      throw std::runtime_error("integration input cache cannot accept another frame");
    if (frame < 0 || frame >= p.status.frames || p.uploaded[frame] ||
        width != p.status.width || height != p.status.height || !source)
      throw std::invalid_argument("input cache frame identity or geometry mismatch");
    const auto* bytes = reinterpret_cast<const unsigned char*>(source);
    auto* destination = reinterpret_cast<unsigned char*>(p.device) + static_cast<std::size_t>(frame) * p.frame_bytes;
    for (std::size_t offset = 0; offset < p.frame_bytes;) {
      auto& slot = p.slots[p.next_slot];
      p.next_slot = (p.next_slot + 1) % p.slots.size();
      if (slot.busy) check(cudaEventSynchronize(slot.done), "wait for input staging slot");
      const auto count = std::min(p.slot_bytes, p.frame_bytes - offset);
      std::memcpy(slot.host, bytes + offset, count);
      check(cudaMemcpyAsync(destination + offset, slot.host, count, cudaMemcpyHostToDevice, p.copies), "upload cached frame stripe");
      check(cudaEventRecord(slot.done, p.copies), "record input staging completion");
      slot.busy = true;
      offset += count;
    }
    p.uploaded[frame] = true; ++p.status.uploaded_frames;
  } catch (...) { p.invalidate(); throw; }
}

void WbppFinalInputCache::seal() {
  auto& p = *impl_;
  std::lock_guard<std::mutex> guard(p.mutex);
  try {
    WbppCudaDeviceGuard device_guard(p.status.device_id);
    if (!p.status.enabled || p.status.closed || p.status.uploaded_frames != p.status.frames)
      throw std::runtime_error("integration input cache is incomplete");
    if (!p.status.sealed) check(cudaEventRecord(p.ready, p.copies), "seal integration input cache");
    p.status.sealed = true;
  } catch (...) { p.invalidate(); throw; }
}

void WbppFinalInputCache::reference_statistics(int frame, double* result) {
  auto& p = *impl_;
  std::lock_guard<std::mutex> guard(p.mutex);
  try {
    WbppCudaDeviceGuard device_guard(p.status.device_id);
    p.require_ready();
    if (frame < 0 || frame >= p.status.frames) throw std::invalid_argument("input cache statistics frame out of range");
    check(cudaStreamWaitEvent(nullptr, p.ready, 0), "wait for cached statistics source");
    glass_wbpp_final_reference_statistics_device(
        p.device + static_cast<std::size_t>(frame) * (p.frame_bytes / sizeof(float)),
        p.status.width, p.status.height, result, true);
    // The statistics function synchronously downloads its six scalars, so
    // retaining the mutex through its return also protects the source lifetime.
  } catch (...) { p.invalidate(); throw; }
}

void WbppFinalInputCache::copy_tile(float* destination, int frames, int width, int reference_height,
                                 int origin_y, int tile_height) {
  auto& p = *impl_;
  std::lock_guard<std::mutex> guard(p.mutex);
  try {
    WbppCudaDeviceGuard device_guard(p.status.device_id);
    p.require_ready();
    if (frames != p.status.frames || width != p.status.width || reference_height != p.status.height ||
        origin_y < 0 || tile_height < 1 || tile_height > reference_height || origin_y > reference_height - tile_height)
      throw std::invalid_argument("cached integration tile geometry mismatch");
    check(cudaStreamWaitEvent(nullptr, p.ready, 0), "wait for cached integration inputs");
    const std::size_t bytes = static_cast<std::size_t>(tile_height) * width * sizeof(float);
    const auto* source = p.device + static_cast<std::size_t>(origin_y) * width;
    check(cudaMemcpy2DAsync(destination, bytes, source, p.frame_bytes, bytes, frames,
                            cudaMemcpyDeviceToDevice, nullptr), "gather cached integration tile");
    check(cudaEventRecord(p.consumed, nullptr), "record cached input consumption");
    p.consumed_recorded = true;
  } catch (...) { p.invalidate(); throw; }
}

WbppFinalInputCacheInfo WbppFinalInputCache::info() const {
  std::lock_guard<std::mutex> guard(impl_->mutex);
  return impl_->status;
}
void WbppFinalInputCache::close() noexcept {
  std::lock_guard<std::mutex> guard(impl_->mutex);
  impl_->invalidate();
}

namespace py = pybind11;
void glass_wbpp_register_final_input_cache(py::module_& module) {
  using F32 = py::array_t<float, py::array::c_style | py::array::forcecast>;
  module.attr("cuda_final_integration_input_cache") = true;
  py::class_<WbppFinalInputCache, std::shared_ptr<WbppFinalInputCache>>(module, "FinalIntegrationInputCache")
      .def("enqueue_frame", [](WbppFinalInputCache& cache, int frame, F32 image) {
        if (image.ndim() != 2) {
          { py::gil_scoped_release release; cache.close(); }
          throw py::value_error("cached input must be a two-dimensional image");
        }
        if (image.shape(0) > std::numeric_limits<int>::max() || image.shape(1) > std::numeric_limits<int>::max()) {
          { py::gil_scoped_release release; cache.close(); }
          throw py::value_error("cached image dimensions exceed Int32");
        }
        const float* pixels = image.data();
        const int height = static_cast<int>(image.shape(0)), width = static_cast<int>(image.shape(1));
        py::gil_scoped_release release;
        cache.enqueue_frame(frame, pixels, width, height);
      }, py::arg("frame"), py::arg("image"))
      .def("seal", &WbppFinalInputCache::seal, py::call_guard<py::gil_scoped_release>())
      .def("reference_statistics", [](WbppFinalInputCache& cache, int frame) {
        py::array_t<double> result(6);
        double* values = result.mutable_data();
        { py::gil_scoped_release release; cache.reference_statistics(frame, values); }
        return result;
      }, py::arg("frame"))
      .def("close", &WbppFinalInputCache::close, py::call_guard<py::gil_scoped_release>())
      .def("info", [](const WbppFinalInputCache& cache) {
        WbppFinalInputCacheInfo info;
        { py::gil_scoped_release release; info = cache.info(); }
        py::dict result;
        result["device_id"] = info.device_id;
        result["enabled"] = info.enabled; result["closed"] = info.closed; result["sealed"] = info.sealed;
        result["frames"] = info.frames; result["width"] = info.width; result["height"] = info.height;
        result["uploaded_frames"] = info.uploaded_frames; result["requested_bytes"] = info.requested_bytes;
        result["device_bytes"] = info.device_bytes; result["pinned_bytes"] = info.pinned_bytes;
        result["free_bytes_at_creation"] = info.free_bytes; result["total_bytes"] = info.total_bytes;
        result["budget_bytes"] = info.budget_bytes; result["workspace_reserve_bytes"] = info.workspace_reserve_bytes;
        result["statistics_reserve_bytes"] = info.statistics_reserve_bytes; result["safety_reserve_bytes"] = info.safety_reserve_bytes;
        result["fallback_reason"] = info.fallback_reason;
        result["transfer"] = "two_owned_pinned_slots_nonblocking_stream_events";
        return result;
      });
  module.def("create_final_integration_input_cache",
      [](int frames, int width, int height, std::size_t workspace, std::size_t statistics,
         py::object budget, std::size_t safety, std::size_t pinned) {
        const auto limit = budget.is_none() ? std::numeric_limits<std::size_t>::max() : budget.cast<std::size_t>();
        std::shared_ptr<WbppFinalInputCache> cache;
        { py::gil_scoped_release release;
          cache = std::make_shared<WbppFinalInputCache>(frames, width, height, workspace, statistics, limit, safety, pinned); }
        return cache;
      }, py::arg("frames"), py::arg("width"), py::arg("height"), py::arg("workspace_reserve_bytes"),
      py::arg("statistics_reserve_bytes"), py::arg("budget_bytes") = py::none(),
      py::arg("safety_reserve_bytes") = 8 * GiB, py::arg("pinned_slot_bytes") = 16 * 1024 * 1024);
}
