#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

enum class WbppDeviceDType { F32, U16, U8, F64, U32, U64 };

// Contiguous C-order storage. Validation performs no CUDA calls or arithmetic
// on samples, and rejects empty dimensions and size_t overflow.
struct WbppTensorSpec {
  WbppDeviceDType dtype = WbppDeviceDType::F32;
  std::vector<std::int64_t> shape;
  std::size_t elements = 0, nbytes = 0;
};
WbppTensorSpec glass_wbpp_tensor_spec(WbppDeviceDType dtype,
                                     const std::vector<std::int64_t>& shape);
const char* glass_wbpp_tensor_dtype_name(WbppDeviceDType dtype);

struct WbppDeviceTensorCounters;
struct WbppDeviceTensorStorage;
struct WbppDeviceTensorInfo {
  bool published = false, producer_ready = false, consumers_complete = false;
  std::size_t active_read_leases = 0, pending_consumer_events = 0;
  std::size_t pending_release_bytes = 0;
};

// A consumer borrows immutable storage, never ownership of its allocation.
// Creation waits on producer readiness in the supplied stream. Destruction
// records THIS consumer's completion; every consumer event remains attached
// to storage until completed. The stream must outlive its lease.
class WbppDeviceReadLease {
public:
  WbppDeviceReadLease() noexcept;
  ~WbppDeviceReadLease();
  WbppDeviceReadLease(WbppDeviceReadLease&&) noexcept;
  WbppDeviceReadLease& operator=(WbppDeviceReadLease&&) noexcept;
  WbppDeviceReadLease(const WbppDeviceReadLease&) = delete;
  WbppDeviceReadLease& operator=(const WbppDeviceReadLease&) = delete;
  const void* data() const noexcept;
  const WbppTensorSpec& spec() const;
  int device_id() const;
private:
  friend class WbppDeviceTensor;
  WbppDeviceReadLease(std::shared_ptr<WbppDeviceTensorStorage>, cudaStream_t);
  void finish() noexcept;
  std::shared_ptr<WbppDeviceTensorStorage> storage_;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t completion_ = nullptr;
};

class WbppDeviceTensor {
public:
  static std::shared_ptr<WbppDeviceTensor> allocate(
      const WbppTensorSpec& spec, int device_id, cudaStream_t producer_stream,
      std::shared_ptr<WbppDeviceTensorCounters> counters = {});
  // Allocate related outputs in the same job accounting domain and device.
  std::shared_ptr<WbppDeviceTensor> allocate_like(
      const WbppTensorSpec& spec, cudaStream_t producer_stream) const;
  const WbppTensorSpec& spec() const noexcept;
  int device_id() const noexcept;
  // Only the creating producer stream can access mutable unpublished output.
  // A published tensor has no close/mutation API and can outlive its context.
  void* mutable_data(cudaStream_t producer_stream);
  void publish(cudaStream_t producer_stream);
  WbppDeviceReadLease read(cudaStream_t consumer_stream) const;
  // Retirement barrier: wait for the producer, all active leases to finish,
  // and their GPU completion events. Do not call while this thread holds a
  // read lease of the same tensor. This does not free a still-owned tensor.
  void synchronize() const;
  bool ready() const;
  bool published() const;
  bool asynchronous_allocation() const noexcept;
  WbppDeviceTensorInfo info() const;
  // Explicit operator copies (small catalogs/scalars, D2D process copies) join
  // the same job telemetry domain. Call only after a copy is enqueued; do not
  // double-count transfers performed by JobTransferContext/copy_rows.
  void record_transfer_bytes(std::size_t h2d, std::size_t d2h,
                             std::size_t d2d) const noexcept;
  bool shares_accounting_domain(const WbppDeviceTensor& other) const noexcept;
private:
  friend class WbppMeasurementWorkspace;
  friend class WbppJobTransferContext;
  friend void glass_wbpp_tensor_copy_rows(const WbppDeviceTensor&, void*, int, int, cudaStream_t);
  explicit WbppDeviceTensor(std::shared_ptr<WbppDeviceTensorStorage>);
  // Private unpublished scratch only. Capture the stream which actually used
  // a block before a different host thread can evict it under PTDS.
  void begin_workspace_scratch(cudaStream_t);
  void record_workspace_retirement(cudaStream_t);
  bool release_workspace_scratch() noexcept;
  void invalidate_workspace_scratch() noexcept;
  std::shared_ptr<WbppDeviceTensorStorage> storage_;
};

// Caller owns destination and establishes its allocation readiness. This
// gathers a mono plane stripe without downloading samples or retaining a raw
// pointer beyond the source lease. Destination must belong to the same GPU.
void glass_wbpp_tensor_copy_rows(const WbppDeviceTensor& source,
    void* destination, int first_row, int rows, cudaStream_t stream);

struct WbppJobTransferInfo {
  int device_id = -1, runtime_version = 0, driver_version = 0;
  bool closed = false, memory_pools_supported = false;
  bool asynchronous_allocation = false;
  std::size_t pinned_slot_bytes = 0, pinned_bytes = 0;
  std::size_t h2d_bytes = 0, d2h_bytes = 0, d2d_bytes = 0;
  std::size_t allocations = 0, frees = 0, live_tensors = 0;
  std::size_t live_device_bytes = 0, peak_device_bytes = 0;
  std::size_t events_created = 0, live_events = 0, peak_events = 0;
  std::size_t leaked_device_bytes = 0;
  std::size_t asynchronous_allocations = 0, legacy_allocations = 0;
  std::size_t peak_pinned_bytes = 0;
};
struct WbppJobGpuArenaInfo {
  std::size_t budget_bytes=0,reserved_bytes=0,active_bytes=0,peak_active_bytes=0;
  std::size_t driver_allocations=0,driver_frees=0;
  std::size_t available_bytes=0,largest_free_bytes=0;
  bool poisoned=false;
};

// Exactly two transfer streams and four reusable owned pinned slots per job.
// upload returns once CPU staging has finished; its final H2D may be in flight.
// download waits only on its source/D2H operations. Both are intended to run
// on bounded host executors, and neither retains borrowed host memory.
class WbppJobTransferContext {
public:
  explicit WbppJobTransferContext(int device_id = 0,
      std::size_t pinned_slot_bytes = 16 * 1024 * 1024);
  ~WbppJobTransferContext();
  WbppJobTransferContext(const WbppJobTransferContext&) = delete;
  WbppJobTransferContext& operator=(const WbppJobTransferContext&) = delete;
  std::shared_ptr<WbppDeviceTensor> upload(const void*, const WbppTensorSpec&);
  void download(const WbppDeviceTensor&, void* destination);
  // Streaming hydration/writeback supports bounded RAM even when a complete
  // plane cannot be retained. Upload chunks are pure bytes and tensor mutation
  // becomes permanently unavailable once publish_upload records readiness.
  std::shared_ptr<WbppDeviceTensor> allocate_upload(const WbppTensorSpec&);
  void upload_bytes(WbppDeviceTensor&, std::size_t offset, const void*, std::size_t bytes);
  void publish_upload(WbppDeviceTensor&);
  void download_bytes(const WbppDeviceTensor&, std::size_t offset, void*, std::size_t bytes);
  std::shared_ptr<WbppDeviceTensor> clone(const WbppDeviceTensor&);
  std::shared_ptr<WbppDeviceTensor> allocate(
      const WbppTensorSpec&, cudaStream_t producer_stream);
  WbppJobTransferInfo info() const;
  // Optional fixed storage, configured before the first tensor allocation.
  // Existing constructor and transfer-info ABI remain unchanged.
  void reserve_gpu_arena(std::size_t bytes);
  WbppJobGpuArenaInfo gpu_arena_info() const;
  bool owns(const WbppDeviceTensor& tensor) const noexcept;
  void close();
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

namespace pybind11 { class module_; }
void glass_wbpp_register_device_tensor(pybind11::module_& module);
