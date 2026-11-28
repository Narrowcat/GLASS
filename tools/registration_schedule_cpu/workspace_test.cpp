// CPU model of the tensor's private fence/free operations, linked to the real
// workspace implementation. This checks host ownership/accounting, not CUDA.
#include "wbpp_measurement_workspace.hpp"
#include "wbpp_registration_frame_executor.hpp"
#include <atomic>
#include <iostream>
#include <thread>

namespace {
std::atomic<int> foreign_reuse{0}, releases{0};
std::atomic<bool> fail_release{false};
}
struct WbppDeviceTensorStorage {
  WbppTensorSpec spec;
  std::vector<unsigned char> bytes;
  std::thread::id retirement_thread;
  bool recorded = false, invalid = false;
};
WbppTensorSpec glass_wbpp_tensor_spec(WbppDeviceDType dtype, const std::vector<std::int64_t>& shape) {
  return {dtype, shape, std::size_t(shape[0]), std::size_t(shape[0])};
}
WbppDeviceTensor::WbppDeviceTensor(std::shared_ptr<WbppDeviceTensorStorage> storage) : storage_(std::move(storage)) {}
std::shared_ptr<WbppDeviceTensor> WbppDeviceTensor::allocate(const WbppTensorSpec& spec, int,
    cudaStream_t, std::shared_ptr<WbppDeviceTensorCounters>) {
  auto storage = std::make_shared<WbppDeviceTensorStorage>();
  storage->spec = spec; storage->bytes.resize(spec.nbytes);
  return std::shared_ptr<WbppDeviceTensor>(new WbppDeviceTensor(storage));
}
std::shared_ptr<WbppDeviceTensor> WbppDeviceTensor::allocate_like(const WbppTensorSpec& spec, cudaStream_t stream) const {
  return allocate(spec, 0, stream);
}
const WbppTensorSpec& WbppDeviceTensor::spec() const noexcept { return storage_->spec; }
int WbppDeviceTensor::device_id() const noexcept { return 0; }
void* WbppDeviceTensor::mutable_data(cudaStream_t) { return storage_->bytes.data(); }
void WbppDeviceTensor::record_transfer_bytes(std::size_t, std::size_t, std::size_t) const noexcept {}
void WbppDeviceTensor::begin_workspace_scratch(cudaStream_t) {
  if (storage_->recorded && storage_->retirement_thread != std::this_thread::get_id()) ++foreign_reuse;
  storage_->recorded = false;
}
void WbppDeviceTensor::record_workspace_retirement(cudaStream_t) {
  storage_->retirement_thread = std::this_thread::get_id(); storage_->recorded = true;
}
bool WbppDeviceTensor::release_workspace_scratch() noexcept {
  if (fail_release || storage_->invalid || !storage_->recorded) return false;
  ++releases; storage_->bytes.clear(); return true;
}
void WbppDeviceTensor::invalidate_workspace_scratch() noexcept { storage_->invalid = true; }
void require(bool value, const char* why) { if (!value) throw std::runtime_error(why); }
int main() {
  auto anchor = WbppDeviceTensor::allocate(glass_wbpp_tensor_spec(WbppDeviceDType::U8, {1}), 0, nullptr);
  {
    WbppMeasurementWorkspace workspace(*anchor, 2048, true);
    WbppRegistrationFrameExecutor executor(18, 8);
    for (int phase = 0; phase < 100; ++phase) executor.run([&](std::size_t) {
      void* first = workspace.allocate(128); workspace.deallocate(first);
      void* second = workspace.allocate(128);
      require(first == second, "same-thread exact-size cache did not reuse");
      workspace.record_transfer_bytes(1, 2, 3);
      workspace.record_unclassified_default_bytes(4);
      workspace.deallocate(second);
    });
    require(workspace.live_bytes() == 0 && workspace.retained_bytes() <= 2048 && workspace.peak_bytes() <= 2048,
        "concurrent workspace exceeded cap or retained live charge");
    require(workspace.h2d_bytes() == 1800 && workspace.d2h_bytes() == 3600 && workspace.d2d_bytes() == 5400 &&
        workspace.unclassified_default_bytes() == 7200, "concurrent transfer counters lost increments");
    require(workspace.allocation_requests() == 3600, "concurrent allocation counters lost increments");
    workspace.release_unused(); require(workspace.retained_bytes() == 0, "scratch failed to close");
  }
  {
    WbppMeasurementWorkspace workspace(*anchor, 16, true);
    std::thread worker([&] { void* p = workspace.allocate(16); workspace.deallocate(p); }); worker.join();
    const auto before = releases.load();
    void* p = workspace.allocate(16); // foreign PTDS cache must be evicted, not reused
    require(workspace.reuse_hits() == 0 && releases == before + 1 && workspace.evictions() == 1,
        "foreign default-stream block was reused or uncharged before release");
    bool capped = false;
    try { workspace.allocate(1); } catch (const std::runtime_error&) { capped = true; }
    require(capped && workspace.live_bytes() == 16 && workspace.retained_bytes() == 16, "live cap was bypassed");
    workspace.deallocate(p); workspace.release_unused();
  }
  {
    WbppMeasurementWorkspace workspace(*anchor, 16, true);
    void* p = workspace.allocate(16); workspace.deallocate(p); fail_release = true;
    bool failed = false;
    try { workspace.release_unused(); } catch (const std::runtime_error&) { failed = true; }
    require(failed && workspace.retained_bytes() == 16, "failed retirement uncharged retained bytes");
    bool poisoned = false;
    try { workspace.allocate(1); } catch (const std::runtime_error& e) {
      poisoned = std::string(e.what()).find("measurement_workspace_stream_failed:") == 0;
    }
    require(poisoned, "failed retirement allowed new admission"); fail_release = false;
  }
  {
    WbppMeasurementWorkspace workspace(*anchor, 16, false);
    void* p = workspace.allocate(16); workspace.record_stream_failure(); workspace.deallocate(p);
    require(workspace.live_bytes() == 16 && workspace.retained_bytes() == 16,
        "uncompleted stream was freed or uncharged");
    bool reported = false;
    try { workspace.release_unused(); } catch (const std::runtime_error&) { reported = true; }
    require(reported, "poisoned active scratch was hidden during final cleanup");
  }
  require(foreign_reuse == 0, "foreign PTDS pool reuse detected");
  std::cout << "workspace CPU model: 1800 frame tasks; counters, cap, PTDS partition, confirmed release and poison passed\n";
}
