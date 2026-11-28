#include "wbpp_device_tensor.hpp"
#include "wbpp_cuda_device_guard.hpp"
#include "wbpp_device_arena_layout.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>

namespace {
void check(cudaError_t error, const char* operation) {
  if (error == cudaErrorMemoryAllocation) throw std::bad_alloc();
  if (error != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}
std::size_t multiply(std::size_t a, std::size_t b) {
  if (a && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::overflow_error("device tensor size overflow");
  return a * b;
}
std::size_t itemsize(WbppDeviceDType dtype) {
  switch (dtype) {
    case WbppDeviceDType::F32: return sizeof(float);
    case WbppDeviceDType::U16: return sizeof(std::uint16_t);
    case WbppDeviceDType::U8: return sizeof(std::uint8_t);
    case WbppDeviceDType::F64: return sizeof(double);
    case WbppDeviceDType::U32: return sizeof(std::uint32_t);
    case WbppDeviceDType::U64: return sizeof(std::uint64_t);
  }
  throw std::invalid_argument("unsupported device tensor dtype");
}
void peak(std::atomic<std::size_t>& maximum, std::size_t value) noexcept {
  auto previous = maximum.load();
  while (previous < value && !maximum.compare_exchange_weak(previous, value)) {}
}
bool memory_pools_supported(int device) {
#if CUDART_VERSION >= 11020
  int supported = 0;
  const auto status = cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, device);
  if (status == cudaErrorInvalidValue || status == cudaErrorNotSupported) {
    cudaGetLastError();
    return false;
  }
  check(status, "query device memory pool support");
  return supported != 0;
#else
  (void)device;
  return false;
#endif
}
void validate_stream(cudaStream_t stream) {
  if (stream) {
    unsigned flags = 0;
    check(cudaStreamGetFlags(stream, &flags), "validate owning CUDA stream");
  }
}
void validate_byte_range(const WbppTensorSpec& spec, std::size_t offset, std::size_t bytes) {
  if (!bytes || offset > spec.nbytes || bytes > spec.nbytes - offset)
    throw std::invalid_argument("device tensor byte range lies outside its allocation");
}
}

// Phase one retains the existing consumer-completion waits. Returning a slab
// slice needs no CUDA free/retirement stream; the backing allocation is freed
// once at job shutdown. Nonblocking scratch retirement is a separate change.
class WbppFixedDeviceArena {
  int device_;
  void* base_=nullptr;
  cudaMemPool_t pool_=nullptr;
  cudaStream_t retirement_=nullptr;
  WbppDeviceArenaLayout layout_;
  mutable std::mutex mutex_;
  std::atomic<bool> poisoned_{false};
  std::size_t allocations_=0,frees_=0;
public:
  WbppFixedDeviceArena(int device,std::size_t bytes):device_(device),layout_(bytes){
    if(bytes%(2*1024*1024))throw std::invalid_argument("GPU arena must use whole 2 MiB units");
    WbppCudaDeviceGuard guard(device_);
    if(!memory_pools_supported(device_))throw std::runtime_error("fixed GPU arena requires CUDA memory pools");
    try{
      cudaMemPoolProps props{};props.allocType=cudaMemAllocationTypePinned;
      props.handleTypes=cudaMemHandleTypeNone;props.location.type=cudaMemLocationTypeDevice;props.location.id=device_;
      check(cudaMemPoolCreate(&pool_,&props),"create private job GPU pool");
      std::uint64_t threshold=bytes;
      check(cudaMemPoolSetAttribute(pool_,cudaMemPoolAttrReleaseThreshold,&threshold),"retain fixed GPU pool capacity");
      check(cudaStreamCreateWithFlags(&retirement_,cudaStreamNonBlocking),"create job arena lifetime stream");
      check(cudaMallocFromPoolAsync(&base_,bytes,pool_,retirement_),"reserve fixed physical GPU arena");
      ++allocations_;
      check(cudaMemsetAsync(base_,0,bytes,retirement_),"commit fixed GPU arena pages");
      check(cudaStreamSynchronize(retirement_),"complete job GPU reservation");
      std::uint64_t reserved=0;
      check(cudaMemPoolGetAttribute(pool_,cudaMemPoolAttrReservedMemCurrent,&reserved),"audit fixed pool physical capacity");
      if(reserved>bytes)throw std::runtime_error("fixed_gpu_pool_reservation_exceeds_budget: requested="+
          std::to_string(bytes)+" reserved="+std::to_string(reserved));
    }catch(...){
      // No consumer has received a slice yet. Synchronize before cleanup; if
      // the stream failed, leak conservatively until CUDA context shutdown.
      if(retirement_&&cudaStreamSynchronize(retirement_)!=cudaSuccess)poisoned_=true;
      try{close();}catch(...){}
      throw;
    }
  }
  ~WbppFixedDeviceArena(){try{close();}catch(...) {}}
  void* acquire(std::size_t bytes){
    std::lock_guard<std::mutex> lock(mutex_);
    if(!base_||poisoned_)throw std::runtime_error("fixed GPU arena is closed or poisoned");
    return static_cast<unsigned char*>(base_)+layout_.acquire(bytes);
  }
  void release(void* pointer){
    std::lock_guard<std::mutex> lock(mutex_);
    if(!base_||poisoned_)throw std::runtime_error("fixed GPU arena cannot confirm retirement");
    const auto address=reinterpret_cast<std::uintptr_t>(pointer),base=reinterpret_cast<std::uintptr_t>(base_);
    if(address<base||address-base>=layout_.capacity())throw std::logic_error("GPU arena pointer owner mismatch");
    layout_.release(address-base);
  }
  void poison()noexcept{poisoned_=true;}
  WbppJobGpuArenaInfo info()const{
    std::lock_guard<std::mutex> lock(mutex_);WbppJobGpuArenaInfo result;
    result.budget_bytes=layout_.capacity();result.active_bytes=layout_.used();result.peak_active_bytes=layout_.peak();
    result.driver_allocations=allocations_;result.driver_frees=frees_;result.poisoned=poisoned_;
    if(pool_){WbppCudaDeviceGuard guard(device_);std::uint64_t bytes=0;
      result.available_bytes=layout_.capacity()-layout_.used();result.largest_free_bytes=layout_.largest_free();
      check(cudaMemPoolGetAttribute(pool_,cudaMemPoolAttrReservedMemCurrent,&bytes),"query job arena reserved bytes");result.reserved_bytes=bytes;}
    return result;
  }
  void close(){
    std::lock_guard<std::mutex> lock(mutex_);
    if(!pool_)return;
    if(poisoned_||layout_.used())throw std::runtime_error("GPU arena remains charged by live or unsafe slices");
    WbppCudaDeviceGuard guard(device_);
    try{
      if(base_){check(cudaFreeAsync(base_,retirement_),"free fixed GPU arena backing");
        check(cudaStreamSynchronize(retirement_),"confirm fixed GPU arena retirement");base_=nullptr;++frees_;}
      check(cudaMemPoolTrimTo(pool_,0),"return job GPU pool physical pages");
      check(cudaMemPoolDestroy(pool_),"destroy private job GPU pool");pool_=nullptr;
      if(retirement_){check(cudaStreamDestroy(retirement_),"destroy job arena lifetime stream");retirement_=nullptr;}
    }catch(...){poisoned_=true;throw;}
  }
};

struct WbppDeviceTensorCounters {
  std::shared_ptr<WbppFixedDeviceArena> arena;
  std::atomic<std::size_t> h2d_bytes{0}, d2h_bytes{0}, d2d_bytes{0};
  std::atomic<std::size_t> allocations{0}, frees{0}, live_tensors{0};
  std::atomic<std::size_t> live_device_bytes{0}, peak_device_bytes{0}, leaked_device_bytes{0};
  std::atomic<std::size_t> pinned_bytes{0}, events_created{0}, live_events{0}, peak_events{0};
  std::atomic<std::size_t> asynchronous_allocations{0}, legacy_allocations{0}, peak_pinned_bytes{0};
  void added_event() noexcept {
    ++events_created;
    peak(peak_events, live_events.fetch_add(1) + 1);
  }
};

namespace {
cudaEvent_t create_event(const std::shared_ptr<WbppDeviceTensorCounters>& counters) {
  cudaEvent_t result = nullptr;
  check(cudaEventCreateWithFlags(&result, cudaEventDisableTiming), "create device tensor event");
  counters->added_event();
  return result;
}
void destroy_event(cudaEvent_t event, const std::shared_ptr<WbppDeviceTensorCounters>& counters) noexcept {
  if (event && cudaEventDestroy(event) == cudaSuccess) --counters->live_events;
}
}

struct WbppDeviceTensorStorage {
  WbppTensorSpec spec;
  int device = -1;
  void* pointer = nullptr;
  bool async_allocation = false, published = false, ready_recorded = false;
  bool workspace_retirement_recorded = false, retired = false;
  std::shared_ptr<WbppFixedDeviceArena> arena;
  cudaStream_t producer = nullptr;
  cudaEvent_t ready = nullptr;
  mutable std::mutex mutex;
  mutable std::condition_variable consumers_finished;
  std::size_t active_read_leases = 0;
  std::vector<cudaEvent_t> consumers;
  std::atomic<bool> consumer_safety_failed{false};
  std::shared_ptr<WbppDeviceTensorCounters> counters;

  void prune_consumers() {
    auto keep = consumers.begin();
    for (auto event : consumers) {
      const auto status = cudaEventQuery(event);
      if (status == cudaSuccess) destroy_event(event, counters);
      else {
        // Preserve every unfinished event, including an errored consumer. A
        // later exception/destructor must never lose its lifetime obligation.
        if (status != cudaErrorNotReady) consumer_safety_failed = true;
        *keep++ = event;
      }
    }
    consumers.erase(keep, consumers.end());
    if (consumer_safety_failed)
      throw std::runtime_error("a CUDA tensor consumer failed; storage cannot be reused");
  }

  bool retire() noexcept {
    if (retired) return pointer == nullptr;
    retired = true;
    if (!counters) return pointer == nullptr;
    WbppCudaDeviceGuardNoThrow guard(device);
    bool safe = guard.ready() && !consumer_safety_failed.load();
    if (guard.ready()) {
      if (!published && pointer && !workspace_retirement_recorded) {
        // An aborted producer may have queued writes after allocation. Record
        // its final point before destruction; device sync is exception-only
        // fallback if the producer's stream has already become unavailable.
        if (ready && cudaEventRecord(ready, producer) == cudaSuccess) ready_recorded = true;
        else if (cudaDeviceSynchronize() != cudaSuccess) safe = false;
      }
      if (ready_recorded && cudaEventSynchronize(ready) != cudaSuccess) safe = false;
      for (auto event : consumers)
        if (cudaEventSynchronize(event) != cudaSuccess) safe = false;
      for (auto event : consumers) destroy_event(event, counters);
      destroy_event(ready, counters);
      consumers.clear(); ready = nullptr;
    }
    if (!pointer) return true;
    bool freed = false;
    if (safe) {
      if(arena){try{arena->release(pointer);freed=true;}catch(...){arena->poison();}}
      else {
#if CUDART_VERSION >= 11020
      if (async_allocation) {
        // The job's transfer streams may already be closed. Retirement gets
        // its own short-lived nonblocking stream, never the compute/default
        // stream. Host waits here affect only the last owner of this tensor.
        cudaStream_t retirement = nullptr;
        if (cudaStreamCreateWithFlags(&retirement, cudaStreamNonBlocking) == cudaSuccess) {
          if (cudaFreeAsync(pointer, retirement) == cudaSuccess)
            freed = cudaStreamSynchronize(retirement) == cudaSuccess;
          else {
            cudaGetLastError();
            freed = cudaFree(pointer) == cudaSuccess;
          }
          cudaStreamDestroy(retirement);
        } else {
          cudaGetLastError();
          freed = cudaFree(pointer) == cudaSuccess;
        }
      } else
#endif
        freed = cudaFree(pointer) == cudaSuccess;
      }
    }
    --counters->live_tensors;
    if (freed) {
      ++counters->frees;
      counters->live_device_bytes.fetch_sub(spec.nbytes);
      pointer = nullptr;
    } else {
      // A lost context/event cannot prove GPU work stopped. Leak conservatively
      // instead of releasing memory which a pending consumer could still use.
      counters->leaked_device_bytes.fetch_add(spec.nbytes);
      if(arena)arena->poison();
    }
    return freed;
  }
  ~WbppDeviceTensorStorage() noexcept { retire(); }
};

const char* glass_wbpp_tensor_dtype_name(WbppDeviceDType dtype) {
  switch (dtype) {
    case WbppDeviceDType::F32: return "float32";
    case WbppDeviceDType::U16: return "uint16";
    case WbppDeviceDType::U8: return "uint8";
    case WbppDeviceDType::F64: return "float64";
    case WbppDeviceDType::U32: return "uint32";
    case WbppDeviceDType::U64: return "uint64";
  }
  throw std::invalid_argument("unsupported device tensor dtype");
}

WbppTensorSpec glass_wbpp_tensor_spec(WbppDeviceDType dtype,
                                     const std::vector<std::int64_t>& shape) {
  if (shape.empty()) throw std::invalid_argument("device tensor must have at least one dimension");
  std::size_t elements = 1;
  for (auto size : shape) {
    if (size < 1) throw std::invalid_argument("device tensor dimensions must be positive");
    if (static_cast<std::uint64_t>(size) > std::numeric_limits<std::size_t>::max())
      throw std::overflow_error("device tensor dimension exceeds size_t");
    elements = multiply(elements, static_cast<std::size_t>(size));
  }
  return {dtype, shape, elements, multiply(elements, itemsize(dtype))};
}

WbppDeviceReadLease::WbppDeviceReadLease() noexcept = default;
WbppDeviceReadLease::WbppDeviceReadLease(
    std::shared_ptr<WbppDeviceTensorStorage> storage, cudaStream_t stream)
    : storage_(std::move(storage)), stream_(stream) {
  WbppCudaDeviceGuard guard(storage_->device);
  validate_stream(stream);
  std::lock_guard<std::mutex> lock(storage_->mutex);
  if (!storage_->published) throw std::runtime_error("device tensor producer has not published its output");
  storage_->prune_consumers();
  completion_ = create_event(storage_->counters);
  const auto status = cudaStreamWaitEvent(stream_, storage_->ready, 0);
  if (status != cudaSuccess) {
    destroy_event(completion_, storage_->counters);
    completion_ = nullptr;
    check(status, "wait for device tensor producer");
  }
  ++storage_->active_read_leases;
}
WbppDeviceReadLease::~WbppDeviceReadLease() { finish(); }
WbppDeviceReadLease::WbppDeviceReadLease(WbppDeviceReadLease&& other) noexcept
    : storage_(std::move(other.storage_)), stream_(other.stream_), completion_(other.completion_) {
  other.completion_ = nullptr;
}
WbppDeviceReadLease& WbppDeviceReadLease::operator=(WbppDeviceReadLease&& other) noexcept {
  if (this != &other) {
    finish();
    storage_ = std::move(other.storage_);
    stream_ = other.stream_;
    completion_ = other.completion_;
    other.completion_ = nullptr;
  }
  return *this;
}
void WbppDeviceReadLease::finish() noexcept {
  if (!storage_) return;
  auto storage = std::move(storage_);
  auto event = completion_;
  completion_ = nullptr;
  WbppCudaDeviceGuardNoThrow guard(storage->device);
  if (!guard.ready()) {
    storage->consumer_safety_failed = true;
    {
      std::lock_guard<std::mutex> lock(storage->mutex);
      --storage->active_read_leases;
    }
    storage->consumers_finished.notify_all();
    return;
  }
  if (event && cudaEventRecord(event, stream_) == cudaSuccess) {
    try {
      std::lock_guard<std::mutex> lock(storage->mutex);
      storage->consumers.push_back(event);
      --storage->active_read_leases;
      storage->consumers_finished.notify_all();
      return;
    } catch (...) {
      // vector growth must not turn a noexcept lease destructor into a lost
      // GPU read. On rare host allocation failure complete this reader now.
      if (cudaEventSynchronize(event) != cudaSuccess) storage->consumer_safety_failed = true;
    }
  } else if (cudaStreamSynchronize(stream_) != cudaSuccess) {
    storage->consumer_safety_failed = true;
  }
  destroy_event(event, storage->counters);
  {
    std::lock_guard<std::mutex> lock(storage->mutex);
    --storage->active_read_leases;
  }
  storage->consumers_finished.notify_all();
}
const void* WbppDeviceReadLease::data() const noexcept { return storage_ ? storage_->pointer : nullptr; }
const WbppTensorSpec& WbppDeviceReadLease::spec() const {
  if (!storage_) throw std::runtime_error("device tensor read lease is empty");
  return storage_->spec;
}
int WbppDeviceReadLease::device_id() const {
  if (!storage_) throw std::runtime_error("device tensor read lease is empty");
  return storage_->device;
}

WbppDeviceTensor::WbppDeviceTensor(std::shared_ptr<WbppDeviceTensorStorage> storage)
    : storage_(std::move(storage)) {}
std::shared_ptr<WbppDeviceTensor> WbppDeviceTensor::allocate(
    const WbppTensorSpec& requested, int device, cudaStream_t stream,
    std::shared_ptr<WbppDeviceTensorCounters> counters) {
  const auto spec = glass_wbpp_tensor_spec(requested.dtype, requested.shape);
  WbppCudaDeviceGuard guard(device);
  validate_stream(stream);
  auto storage = std::make_shared<WbppDeviceTensorStorage>();
  storage->spec = spec;
  storage->device = device;
  storage->producer = stream;
  storage->counters = counters ? std::move(counters) : std::make_shared<WbppDeviceTensorCounters>();
  storage->async_allocation = memory_pools_supported(device);
  storage->arena=storage->counters->arena;
  cudaError_t status=cudaSuccess;
  if(storage->arena){storage->pointer=storage->arena->acquire(spec.nbytes);storage->async_allocation=true;}
  else {
#if CUDART_VERSION >= 11020
  if (storage->async_allocation) {
    status = cudaMallocAsync(&storage->pointer, spec.nbytes, stream);
    if (status == cudaErrorNotSupported || status == cudaErrorInvalidValue) {
      cudaGetLastError();
      storage->async_allocation = false;
      status = cudaMalloc(&storage->pointer, spec.nbytes);
    }
  } else
#endif
    status = cudaMalloc(&storage->pointer, spec.nbytes);
  }
  check(status, "allocate device tensor");
  ++storage->counters->allocations;
  if (storage->async_allocation) ++storage->counters->asynchronous_allocations;
  else ++storage->counters->legacy_allocations;
  ++storage->counters->live_tensors;
  peak(storage->counters->peak_device_bytes, storage->counters->live_device_bytes.fetch_add(spec.nbytes) + spec.nbytes);
  storage->ready = create_event(storage->counters);
  check(cudaEventRecord(storage->ready, stream), "record device tensor allocation readiness");
  storage->ready_recorded = true;
  return std::shared_ptr<WbppDeviceTensor>(new WbppDeviceTensor(std::move(storage)));
}
std::shared_ptr<WbppDeviceTensor> WbppDeviceTensor::allocate_like(
    const WbppTensorSpec& spec, cudaStream_t stream) const {
  return allocate(spec, storage_->device, stream, storage_->counters);
}
const WbppTensorSpec& WbppDeviceTensor::spec() const noexcept { return storage_->spec; }
int WbppDeviceTensor::device_id() const noexcept { return storage_->device; }
bool WbppDeviceTensor::asynchronous_allocation() const noexcept { return storage_->async_allocation; }
void WbppDeviceTensor::record_transfer_bytes(std::size_t h2d, std::size_t d2h,
                                            std::size_t d2d) const noexcept {
  storage_->counters->h2d_bytes.fetch_add(h2d);
  storage_->counters->d2h_bytes.fetch_add(d2h);
  storage_->counters->d2d_bytes.fetch_add(d2d);
}
bool WbppDeviceTensor::shares_accounting_domain(const WbppDeviceTensor& other) const noexcept {
  return storage_->counters == other.storage_->counters;
}
void WbppDeviceTensor::begin_workspace_scratch(cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(storage_->mutex);
  if (storage_->published || storage_->active_read_leases || storage_->retired)
    throw std::runtime_error("workspace scratch must remain unpublished and private");
  storage_->producer = stream;
  storage_->workspace_retirement_recorded = false;
}
void WbppDeviceTensor::record_workspace_retirement(cudaStream_t stream) {
  WbppCudaDeviceGuard guard(storage_->device);
  std::lock_guard<std::mutex> lock(storage_->mutex);
  if (storage_->published || storage_->active_read_leases || storage_->retired)
    throw std::runtime_error("workspace scratch must remain unpublished and private");
  const auto status = cudaEventRecord(storage_->ready, stream);
  if (status != cudaSuccess) {
    storage_->consumer_safety_failed = true;
    check(status, "record workspace scratch retirement");
  }
  storage_->ready_recorded = true;
  storage_->workspace_retirement_recorded = true;
}
bool WbppDeviceTensor::release_workspace_scratch() noexcept {
  std::lock_guard<std::mutex> lock(storage_->mutex);
  if (storage_->published || storage_->active_read_leases) return false;
  return storage_->retire();
}
void WbppDeviceTensor::invalidate_workspace_scratch() noexcept {
  storage_->consumer_safety_failed = true;
}
bool WbppDeviceTensor::published() const {
  std::lock_guard<std::mutex> lock(storage_->mutex);
  return storage_->published;
}
void* WbppDeviceTensor::mutable_data(cudaStream_t stream) {
  WbppCudaDeviceGuard guard(storage_->device);
  std::lock_guard<std::mutex> lock(storage_->mutex);
  if (storage_->published) throw std::runtime_error("published device tensors are immutable");
  if (stream != storage_->producer) throw std::invalid_argument("device tensor has a different producer stream");
  return storage_->pointer;
}
void WbppDeviceTensor::publish(cudaStream_t stream) {
  WbppCudaDeviceGuard guard(storage_->device);
  std::lock_guard<std::mutex> lock(storage_->mutex);
  if (storage_->published) throw std::runtime_error("device tensor was already published");
  if (stream != storage_->producer) throw std::invalid_argument("device tensor has a different producer stream");
  check(cudaEventRecord(storage_->ready, stream), "publish device tensor producer completion");
  storage_->ready_recorded = true;
  storage_->published = true;
}
WbppDeviceReadLease WbppDeviceTensor::read(cudaStream_t stream) const {
  return WbppDeviceReadLease(storage_, stream);
}
void WbppDeviceTensor::synchronize() const {
  WbppCudaDeviceGuard guard(storage_->device);
  std::unique_lock<std::mutex> lock(storage_->mutex);
  if (!storage_->published) throw std::runtime_error("device tensor producer has not published its output");
  storage_->consumers_finished.wait(lock, [&] { return storage_->active_read_leases == 0; });
  if (storage_->consumer_safety_failed)
    throw std::runtime_error("a CUDA tensor consumer failed; storage cannot be released");
  check(cudaEventSynchronize(storage_->ready), "wait for device tensor producer completion");
  for (auto event : storage_->consumers)
    check(cudaEventSynchronize(event), "wait for all device tensor consumer completions");
  storage_->prune_consumers();
}
bool WbppDeviceTensor::ready() const {
  WbppCudaDeviceGuard guard(storage_->device);
  std::lock_guard<std::mutex> lock(storage_->mutex);
  if (!storage_->published) return false;
  const auto status = cudaEventQuery(storage_->ready);
  if (status == cudaErrorNotReady) return false;
  check(status, "query device tensor producer completion");
  return true;
}
WbppDeviceTensorInfo WbppDeviceTensor::info() const {
  WbppCudaDeviceGuard guard(storage_->device);
  std::lock_guard<std::mutex> lock(storage_->mutex);
  WbppDeviceTensorInfo result;
  result.published = storage_->published;
  result.active_read_leases = storage_->active_read_leases;
  if (storage_->published) {
    const auto status = cudaEventQuery(storage_->ready);
    if (status != cudaErrorNotReady) check(status, "query device tensor producer completion");
    result.producer_ready = status == cudaSuccess;
  }
  storage_->prune_consumers();
  result.pending_consumer_events = storage_->consumers.size();
  result.consumers_complete = !result.active_read_leases && !result.pending_consumer_events;
  result.pending_release_bytes = result.producer_ready && result.consumers_complete ? 0 : storage_->spec.nbytes;
  return result;
}
void glass_wbpp_tensor_copy_rows(const WbppDeviceTensor& source,
    void* destination, int first, int rows, cudaStream_t stream) {
  const auto& spec = source.spec();
  if (spec.shape.size() != 2 || first < 0 || rows < 1 ||
      rows > spec.shape[0] || first > spec.shape[0] - rows || !destination)
    throw std::invalid_argument("invalid device tensor mono row stripe");
  WbppCudaDeviceGuard guard(source.device_id());
  cudaPointerAttributes attributes{};
  check(cudaPointerGetAttributes(&attributes, destination), "validate row stripe destination");
  if (attributes.type != cudaMemoryTypeDevice || attributes.device != source.device_id())
    throw std::invalid_argument("row stripe destination must be on the source GPU");
  const auto row_bytes = multiply(static_cast<std::size_t>(spec.shape[1]), itemsize(spec.dtype));
  auto lease = source.read(stream);
  const auto* start = static_cast<const unsigned char*>(lease.data()) + static_cast<std::size_t>(first) * row_bytes;
  check(cudaMemcpyAsync(destination, start, static_cast<std::size_t>(rows) * row_bytes,
                        cudaMemcpyDeviceToDevice, stream), "gather device tensor row stripe");
  source.storage_->counters->d2d_bytes.fetch_add(static_cast<std::size_t>(rows) * row_bytes);
}

struct WbppJobTransferContext::Impl {
  int device = -1, runtime = 0, driver = 0;
  bool pools = false;
  std::atomic<bool> closed{false};
  std::size_t slot_bytes = 0;
  mutable std::mutex uploads, downloads;
  cudaStream_t h2d = nullptr, d2h = nullptr;
  struct Slot {
    void* host = nullptr;
    cudaEvent_t done = nullptr;
    bool busy = false;
    std::size_t offset = 0, bytes = 0;
  };
  std::array<Slot, 2> upload_slots, download_slots;
  std::size_t next_upload = 0, next_download = 0;
  std::shared_ptr<WbppDeviceTensorCounters> counters = std::make_shared<WbppDeviceTensorCounters>();

  void require_open() const {
    if (closed.load()) throw std::runtime_error("job transfer context is closed");
  }
  void require_tensor(const WbppDeviceTensor& tensor) const {
    if (tensor.device_id() != device) throw std::invalid_argument("device tensor belongs to another GPU");
  }
  void release() noexcept {
    WbppCudaDeviceGuardNoThrow guard(device);
    if (!guard.ready()) return;
    if ((h2d && cudaStreamSynchronize(h2d) != cudaSuccess) ||
        (d2h && cudaStreamSynchronize(d2h) != cudaSuccess)) return;
    for (auto* population : {&upload_slots, &download_slots}) {
      for (auto& slot : *population) {
        destroy_event(slot.done, counters);
        if (slot.host && cudaFreeHost(slot.host) == cudaSuccess)
          counters->pinned_bytes.fetch_sub(slot_bytes);
        slot = {};
      }
    }
    if (h2d) cudaStreamDestroy(h2d);
    if (d2h) cudaStreamDestroy(d2h);
    h2d = d2h = nullptr;
  }
  ~Impl() { release(); }
};

WbppJobTransferContext::WbppJobTransferContext(int device, std::size_t slot_bytes)
    : impl_(std::make_unique<Impl>()) {
  if (device < 0 || !slot_bytes || slot_bytes > std::numeric_limits<std::size_t>::max() / 4)
    throw std::invalid_argument("invalid job transfer device or pinned slot capacity");
  int count = 0;
  check(cudaGetDeviceCount(&count), "query available CUDA devices");
  if (device >= count) throw std::invalid_argument("job transfer CUDA device is unavailable");
  auto& p = *impl_;
  p.device = device;
  p.slot_bytes = slot_bytes;
  WbppCudaDeviceGuard guard(device);
  check(cudaRuntimeGetVersion(&p.runtime), "query CUDA runtime version");
  check(cudaDriverGetVersion(&p.driver), "query CUDA driver version");
  p.pools = memory_pools_supported(device);
  check(cudaStreamCreateWithFlags(&p.h2d, cudaStreamNonBlocking), "create job H2D stream");
  check(cudaStreamCreateWithFlags(&p.d2h, cudaStreamNonBlocking), "create job D2H stream");
  for (auto* population : {&p.upload_slots, &p.download_slots}) {
    for (auto& slot : *population) {
      check(cudaHostAlloc(&slot.host, slot_bytes, cudaHostAllocDefault), "allocate owned job pinned slot");
      p.counters->pinned_bytes.fetch_add(slot_bytes);
      peak(p.counters->peak_pinned_bytes, p.counters->pinned_bytes.load());
      slot.done = create_event(p.counters);
    }
  }
}
WbppJobTransferContext::~WbppJobTransferContext() = default;

std::shared_ptr<WbppDeviceTensor> WbppJobTransferContext::allocate(
    const WbppTensorSpec& spec, cudaStream_t stream) {
  auto& p = *impl_;
  p.require_open();
  return WbppDeviceTensor::allocate(spec, p.device, stream, p.counters);
}
std::shared_ptr<WbppDeviceTensor> WbppJobTransferContext::allocate_upload(const WbppTensorSpec& spec) {
  auto& p = *impl_;
  std::lock_guard<std::mutex> lock(p.uploads);
  p.require_open();
  WbppCudaDeviceGuard guard(p.device);
  return WbppDeviceTensor::allocate(spec, p.device, p.h2d, p.counters);
}
void WbppJobTransferContext::upload_bytes(
    WbppDeviceTensor& tensor, std::size_t offset, const void* source, std::size_t bytes) {
  auto& p = *impl_;
  if (!source) throw std::invalid_argument("job byte upload requires host samples");
  validate_byte_range(tensor.spec(), offset, bytes);
  std::lock_guard<std::mutex> lock(p.uploads);
  p.require_open();
  p.require_tensor(tensor);
  WbppCudaDeviceGuard guard(p.device);
  auto* target = static_cast<unsigned char*>(tensor.mutable_data(p.h2d)) + offset;
  const auto* input = static_cast<const unsigned char*>(source);
  try {
    for (std::size_t copied = 0; copied < bytes;) {
      auto& slot = p.upload_slots[p.next_upload];
      p.next_upload = (p.next_upload + 1) % p.upload_slots.size();
      if (slot.busy) check(cudaEventSynchronize(slot.done), "wait for owned job upload slot");
      const auto size = std::min(p.slot_bytes, bytes - copied);
      std::memcpy(slot.host, input + copied, size);
      check(cudaMemcpyAsync(target + copied, slot.host, size, cudaMemcpyHostToDevice, p.h2d), "upload device tensor byte stripe");
      p.counters->h2d_bytes.fetch_add(size);
      check(cudaEventRecord(slot.done, p.h2d), "record owned job upload slot completion");
      slot.busy = true;
      copied += size;
    }
  } catch (...) {
    if (cudaStreamSynchronize(p.h2d) == cudaSuccess)
      for (auto& slot : p.upload_slots) slot.busy = false;
    throw;
  }
}
void WbppJobTransferContext::publish_upload(WbppDeviceTensor& tensor) {
  auto& p = *impl_;
  std::lock_guard<std::mutex> lock(p.uploads);
  p.require_open();
  p.require_tensor(tensor);
  // Validate both publication state and the context which owns its producer
  // stream. Same-device tensors from another context cannot be overwritten.
  tensor.mutable_data(p.h2d);
  tensor.publish(p.h2d);
}
std::shared_ptr<WbppDeviceTensor> WbppJobTransferContext::upload(
    const void* source, const WbppTensorSpec& requested) {
  auto& p = *impl_;
  const auto spec = glass_wbpp_tensor_spec(requested.dtype, requested.shape);
  if (!source) throw std::invalid_argument("job upload requires host samples");
  std::lock_guard<std::mutex> lock(p.uploads);
  p.require_open();
  WbppCudaDeviceGuard guard(p.device);
  auto result = WbppDeviceTensor::allocate(spec, p.device, p.h2d, p.counters);
  auto* target = static_cast<unsigned char*>(result->mutable_data(p.h2d));
  const auto* bytes = static_cast<const unsigned char*>(source);
  try {
    for (std::size_t offset = 0; offset < spec.nbytes;) {
      auto& slot = p.upload_slots[p.next_upload];
      p.next_upload = (p.next_upload + 1) % p.upload_slots.size();
      if (slot.busy) check(cudaEventSynchronize(slot.done), "wait for owned job upload slot");
      const auto size = std::min(p.slot_bytes, spec.nbytes - offset);
      std::memcpy(slot.host, bytes + offset, size);
      check(cudaMemcpyAsync(target + offset, slot.host, size, cudaMemcpyHostToDevice, p.h2d), "upload device tensor stripe");
      p.counters->h2d_bytes.fetch_add(size);
      check(cudaEventRecord(slot.done, p.h2d), "record owned job upload slot completion");
      slot.busy = true;
      offset += size;
    }
    result->publish(p.h2d);
    return result;
  } catch (...) {
    if (cudaStreamSynchronize(p.h2d) == cudaSuccess)
      for (auto& slot : p.upload_slots) slot.busy = false;
    throw;
  }
}
void WbppJobTransferContext::download(const WbppDeviceTensor& tensor, void* destination) {
  download_bytes(tensor, 0, destination, tensor.spec().nbytes);
}
void WbppJobTransferContext::download_bytes(
    const WbppDeviceTensor& tensor, std::size_t offset, void* destination, std::size_t bytes_to_copy) {
  auto& p = *impl_;
  if (!destination) throw std::invalid_argument("job download requires a host destination");
  validate_byte_range(tensor.spec(), offset, bytes_to_copy);
  std::lock_guard<std::mutex> lock(p.downloads);
  p.require_open();
  p.require_tensor(tensor);
  WbppCudaDeviceGuard guard(p.device);
  auto lease = tensor.read(p.d2h);
  const auto* bytes = static_cast<const unsigned char*>(lease.data()) + offset;
  auto* target = static_cast<unsigned char*>(destination);
  auto finish = [&](Impl::Slot& slot) {
    if (!slot.busy) return;
    check(cudaEventSynchronize(slot.done), "wait for owned job download slot");
    std::memcpy(target + slot.offset, slot.host, slot.bytes);
    slot.busy = false;
  };
  try {
    for (std::size_t copied = 0; copied < bytes_to_copy;) {
      auto& slot = p.download_slots[p.next_download];
      p.next_download = (p.next_download + 1) % p.download_slots.size();
      finish(slot);
      const auto size = std::min(p.slot_bytes, bytes_to_copy - copied);
      check(cudaMemcpyAsync(slot.host, bytes + copied, size, cudaMemcpyDeviceToHost, p.d2h), "download device tensor stripe");
      p.counters->d2h_bytes.fetch_add(size);
      check(cudaEventRecord(slot.done, p.d2h), "record owned job download slot completion");
      slot.offset = copied;
      slot.bytes = size;
      slot.busy = true;
      copied += size;
    }
    for (auto& slot : p.download_slots) finish(slot);
  } catch (...) {
    if (cudaStreamSynchronize(p.d2h) == cudaSuccess)
      for (auto& slot : p.download_slots) slot.busy = false;
    throw;
  }
}
std::shared_ptr<WbppDeviceTensor> WbppJobTransferContext::clone(const WbppDeviceTensor& tensor) {
  auto& p = *impl_;
  std::lock_guard<std::mutex> lock(p.uploads);
  p.require_open();
  p.require_tensor(tensor);
  WbppCudaDeviceGuard guard(p.device);
  auto lease = tensor.read(p.h2d);
  auto result = WbppDeviceTensor::allocate(tensor.spec(), p.device, p.h2d, p.counters);
  check(cudaMemcpyAsync(result->mutable_data(p.h2d), lease.data(), tensor.spec().nbytes,
                        cudaMemcpyDeviceToDevice, p.h2d), "clone device tensor");
  p.counters->d2d_bytes.fetch_add(tensor.spec().nbytes);
  result->publish(p.h2d);
  return result;
}
WbppJobTransferInfo WbppJobTransferContext::info() const {
  const auto& p = *impl_;
  const auto& c = *p.counters;
  WbppJobTransferInfo result;
  result.device_id = p.device;
  result.runtime_version = p.runtime;
  result.driver_version = p.driver;
  result.closed = p.closed.load();
  result.memory_pools_supported = p.pools;
  result.asynchronous_allocation = p.pools;
  result.pinned_slot_bytes = p.slot_bytes;
  result.pinned_bytes = c.pinned_bytes.load();
  result.h2d_bytes = c.h2d_bytes.load(); result.d2h_bytes = c.d2h_bytes.load(); result.d2d_bytes = c.d2d_bytes.load();
  result.allocations = c.allocations.load(); result.frees = c.frees.load(); result.live_tensors = c.live_tensors.load();
  result.live_device_bytes = c.live_device_bytes.load(); result.peak_device_bytes = c.peak_device_bytes.load();
  result.events_created = c.events_created.load(); result.live_events = c.live_events.load(); result.peak_events = c.peak_events.load();
  result.leaked_device_bytes = c.leaked_device_bytes.load();
  result.asynchronous_allocations = c.asynchronous_allocations.load();
  result.legacy_allocations = c.legacy_allocations.load();
  result.peak_pinned_bytes = c.peak_pinned_bytes.load();
  return result;
}
void WbppJobTransferContext::close() {
  auto& p = *impl_;
  std::scoped_lock lock(p.uploads, p.downloads);
  if (p.closed.load() && !p.h2d && !p.d2h) {
    if(p.counters->arena&&!p.counters->live_tensors.load())p.counters->arena->close();
    return;
  }
  p.closed = true;
  WbppCudaDeviceGuard guard(p.device);
  if (p.h2d) check(cudaStreamSynchronize(p.h2d), "drain job H2D stream");
  if (p.d2h) check(cudaStreamSynchronize(p.d2h), "drain job D2H stream");
  p.release();
  if(p.counters->arena&&!p.counters->live_tensors.load())p.counters->arena->close();
}
void WbppJobTransferContext::reserve_gpu_arena(std::size_t bytes){
  auto& p=*impl_;std::scoped_lock lock(p.uploads,p.downloads);p.require_open();
  if(p.counters->allocations.load()||p.counters->arena)throw std::logic_error("GPU arena must be configured before first tensor");
  p.counters->arena=std::make_shared<WbppFixedDeviceArena>(p.device,bytes);
}
WbppJobGpuArenaInfo WbppJobTransferContext::gpu_arena_info()const{
  auto arena=impl_->counters->arena;return arena?arena->info():WbppJobGpuArenaInfo{};
}
bool WbppJobTransferContext::owns(const WbppDeviceTensor& tensor) const noexcept {
  return impl_->counters == tensor.storage_->counters;
}

namespace py = pybind11;
namespace {
WbppDeviceDType python_dtype(py::handle value) {
  auto dtype = py::dtype::from_args(py::reinterpret_borrow<py::object>(value));
  if (!dtype.attr("isnative").cast<bool>())
    throw py::value_error("device tensor dtype must use native byte order");
  const auto kind = dtype.attr("kind").cast<std::string>();
  const auto size = dtype.itemsize();
  if (kind == "f" && size == 4) return WbppDeviceDType::F32;
  if (kind == "u" && size == 2) return WbppDeviceDType::U16;
  if (kind == "u" && size == 1) return WbppDeviceDType::U8;
  if (kind == "f" && size == 8) return WbppDeviceDType::F64;
  if (kind == "u" && size == 4) return WbppDeviceDType::U32;
  if (kind == "u" && size == 8) return WbppDeviceDType::U64;
  throw py::value_error("device tensor dtype must be float32, float64, uint8, uint16, uint32, or uint64");
}
std::vector<std::int64_t> python_shape(py::sequence shape) {
  std::vector<std::int64_t> result;
  result.reserve(shape.size());
  for (auto value : shape) {
    if (py::isinstance<py::bool_>(value)) throw py::value_error("device tensor dimensions must be integers, not bool");
    PyObject* index = PyNumber_Index(value.ptr());
    if (!index) throw py::error_already_set();
    auto integer = py::reinterpret_steal<py::object>(index);
    const auto dimension = PyLong_AsLongLong(integer.ptr());
    if (dimension == -1 && PyErr_Occurred()) throw py::error_already_set();
    result.push_back(dimension);
  }
  return result;
}
py::tuple shape_tuple(const WbppTensorSpec& spec) {
  py::tuple shape(spec.shape.size());
  for (std::size_t i = 0; i < spec.shape.size(); ++i) shape[i] = py::int_(spec.shape[i]);
  return shape;
}
py::dict spec_dict(const WbppTensorSpec& spec) {
  py::dict result;
  result["shape"] = shape_tuple(spec);
  result["dtype"] = py::dtype(glass_wbpp_tensor_dtype_name(spec.dtype));
  result["elements"] = spec.elements;
  result["nbytes"] = spec.nbytes;
  return result;
}
py::dict transfer_dict(const WbppJobTransferInfo& info) {
  py::dict result;
  result["device_id"] = info.device_id;
  result["runtime_version"] = info.runtime_version;
  result["driver_version"] = info.driver_version;
  result["closed"] = info.closed;
  result["memory_pools_supported"] = info.memory_pools_supported;
  result["asynchronous_allocation"] = info.asynchronous_allocation;
  result["allocation_policy"] = "cudaMallocAsync_when_supported_else_legacy_cudaMalloc";
  result["pinned_slot_bytes"] = info.pinned_slot_bytes;
  result["pinned_bytes"] = info.pinned_bytes;
  result["peak_pinned_bytes"] = info.peak_pinned_bytes;
  result["pinned_slot_count"] = 4;
  result["h2d_streams"] = 1; result["d2h_streams"] = 1;
  result["h2d_bytes"] = info.h2d_bytes; result["d2h_bytes"] = info.d2h_bytes; result["d2d_bytes"] = info.d2d_bytes;
  result["allocations"] = info.allocations; result["frees"] = info.frees; result["live_tensors"] = info.live_tensors;
  result["asynchronous_allocations"] = info.asynchronous_allocations;
  result["legacy_allocations"] = info.legacy_allocations;
  result["live_device_bytes"] = info.live_device_bytes; result["peak_device_bytes"] = info.peak_device_bytes;
  result["events_created"] = info.events_created; result["live_events"] = info.live_events; result["peak_events"] = info.peak_events;
  result["leaked_device_bytes"] = info.leaked_device_bytes;
  result["policy"] = "job_lifetime_bounded_owned_pinned_transfer_slots";
  return result;
}
}

void glass_wbpp_register_device_tensor(py::module_& module) {
  module.attr("cuda_device_tensor") = true;
#if defined(GLASS_WBPP_PER_THREAD_COMPUTE) && defined(CUDA_API_PER_THREAD_DEFAULT_STREAM)
  module.attr("cuda_compute_stream_mode") = "per_thread";
#else
  module.attr("cuda_compute_stream_mode") = "legacy";
#endif
  module.def("device_tensor_spec", [](py::sequence shape, py::object dtype) {
    return spec_dict(glass_wbpp_tensor_spec(python_dtype(dtype), python_shape(shape)));
  }, py::arg("shape"), py::arg("dtype"));
  py::class_<WbppDeviceTensor, std::shared_ptr<WbppDeviceTensor>>(module, "DeviceTensor")
      .def_property_readonly("shape", [](const WbppDeviceTensor& tensor) { return shape_tuple(tensor.spec()); })
      .def_property_readonly("dtype", [](const WbppDeviceTensor& tensor) { return py::dtype(glass_wbpp_tensor_dtype_name(tensor.spec().dtype)); })
      .def_property_readonly("nbytes", [](const WbppDeviceTensor& tensor) { return tensor.spec().nbytes; })
      .def_property_readonly("device_id", &WbppDeviceTensor::device_id)
      .def("shares_accounting_domain", &WbppDeviceTensor::shares_accounting_domain, py::arg("other"))
      .def("synchronize", &WbppDeviceTensor::synchronize, py::call_guard<py::gil_scoped_release>())
      .def("info", [](const WbppDeviceTensor& tensor) {
        auto result = spec_dict(tensor.spec());
        WbppDeviceTensorInfo info;
        { py::gil_scoped_release release; info = tensor.info(); }
        result["device_id"] = tensor.device_id();
        result["published"] = info.published; result["ready"] = info.producer_ready;
        result["producer_ready"] = info.producer_ready;
        result["active_read_leases"] = info.active_read_leases;
        result["pending_consumer_events"] = info.pending_consumer_events;
        result["consumers_complete"] = info.consumers_complete;
        result["pending_release_bytes"] = info.pending_release_bytes;
        result["allocation"] = tensor.asynchronous_allocation() ? "cudaMallocAsync" : "legacy_cudaMalloc";
        result["ownership"] = "immutable_shared_storage_with_all_consumer_events";
        return result;
      });
  auto create = [](int device, std::size_t slot_bytes,std::size_t reserved_bytes) {
    py::gil_scoped_release release;
    auto context=std::make_shared<WbppJobTransferContext>(device, slot_bytes);
    if(reserved_bytes)context->reserve_gpu_arena(reserved_bytes);
    return context;
  };
  py::class_<WbppJobTransferContext, std::shared_ptr<WbppJobTransferContext>>(module, "JobTransferContext")
      .def(py::init(create), py::arg("device_id") = 0, py::arg("pinned_slot_bytes") = 16 * 1024 * 1024,
           py::arg("reserved_gpu_bytes")=0)
      .def("allocate", [](WbppJobTransferContext& context, py::sequence shape, py::object dtype) {
        const auto spec = glass_wbpp_tensor_spec(python_dtype(dtype), python_shape(shape));
        py::gil_scoped_release release;
        return context.allocate_upload(spec);
      }, py::arg("shape"), py::arg("dtype"))
      .def("upload_bytes", [](WbppJobTransferContext& context, WbppDeviceTensor& tensor,
                               std::size_t offset, py::array chunk) {
        if (!(chunk.flags() & py::array::c_style) || python_dtype(chunk.dtype()) != WbppDeviceDType::U8)
          throw py::value_error("byte upload requires a C-contiguous uint8 array");
        const auto size = static_cast<std::size_t>(chunk.nbytes());
        const void* source = chunk.data();
        py::gil_scoped_release release;
        context.upload_bytes(tensor, offset, source, size);
      }, py::arg("tensor"), py::arg("offset"), py::arg("chunk"))
      .def("publish_upload", &WbppJobTransferContext::publish_upload,
          py::arg("tensor"), py::call_guard<py::gil_scoped_release>())
      .def("download_bytes", [](WbppJobTransferContext& context, const WbppDeviceTensor& tensor,
                                 std::size_t offset, std::size_t bytes) {
        validate_byte_range(tensor.spec(), offset, bytes);
        if (bytes > static_cast<std::size_t>(std::numeric_limits<py::ssize_t>::max()))
          throw py::value_error("byte download exceeds NumPy dimensions");
        py::array_t<std::uint8_t> result(static_cast<py::ssize_t>(bytes));
        auto* destination = result.mutable_data();
        { py::gil_scoped_release release; context.download_bytes(tensor, offset, destination, bytes); }
        return result;
      }, py::arg("tensor"), py::arg("offset"), py::arg("nbytes"))
      .def("upload", [](WbppJobTransferContext& context, py::array image) {
        if (!(image.flags() & py::array::c_style)) throw py::value_error("job upload requires a C-contiguous array");
        std::vector<std::int64_t> shape;
        for (py::ssize_t i = 0; i < image.ndim(); ++i) shape.push_back(image.shape(i));
        const auto spec = glass_wbpp_tensor_spec(python_dtype(image.dtype()), shape);
        const void* source = image.data();
        py::gil_scoped_release release;
        return context.upload(source, spec);
      }, py::arg("image"))
      .def("download", [](WbppJobTransferContext& context, const WbppDeviceTensor& tensor) {
        std::vector<py::ssize_t> shape;
        for (auto size : tensor.spec().shape) {
          if (static_cast<std::uint64_t>(size) > static_cast<std::uint64_t>(std::numeric_limits<py::ssize_t>::max()))
            throw py::value_error("device tensor shape exceeds NumPy dimensions");
          shape.push_back(static_cast<py::ssize_t>(size));
        }
        py::array result(py::dtype(glass_wbpp_tensor_dtype_name(tensor.spec().dtype)), shape);
        void* destination = result.mutable_data();
        { py::gil_scoped_release release; context.download(tensor, destination); }
        return result;
      }, py::arg("tensor"))
      .def("clone", &WbppJobTransferContext::clone, py::arg("tensor"), py::call_guard<py::gil_scoped_release>())
      .def("owns", &WbppJobTransferContext::owns, py::arg("tensor"))
      .def("info", [](const WbppJobTransferContext& context) {
        auto result=transfer_dict(context.info());const auto arena=context.gpu_arena_info();py::dict pool;
        pool["budget_bytes"]=arena.budget_bytes;pool["reserved_bytes"]=arena.reserved_bytes;
        pool["active_bytes"]=arena.active_bytes;pool["peak_active_bytes"]=arena.peak_active_bytes;
        pool["driver_allocations"]=arena.driver_allocations;pool["driver_frees"]=arena.driver_frees;pool["poisoned"]=arena.poisoned;
        pool["available_bytes"]=arena.available_bytes;pool["largest_free_bytes"]=arena.largest_free_bytes;
        pool["retirement_policy"]="confirmed_consumers_before_slice_reuse";
        result["gpu_arena"]=pool;if(arena.budget_bytes)result["allocation_policy"]="fixed_job_arena_no_pool_growth";
        return result; })
      .def("close", &WbppJobTransferContext::close, py::call_guard<py::gil_scoped_release>());
  module.def("create_job_transfer_context", create,
      py::arg("device_id") = 0, py::arg("pinned_slot_bytes") = 16 * 1024 * 1024,py::arg("reserved_gpu_bytes")=0);
  module.def("device_memory_info", [](int device) {
    std::size_t free_bytes=0,total_bytes=0;char pci_bus_id[32]={};
    {py::gil_scoped_release release;WbppCudaDeviceGuard guard(device);
      check(cudaMemGetInfo(&free_bytes,&total_bytes),"query global job device capacity");
      check(cudaDeviceGetPCIBusId(pci_bus_id,sizeof(pci_bus_id),device),"query job device PCI identity");}
    py::dict result;result["device_id"]=device;
    result["free_bytes"]=free_bytes;result["total_bytes"]=total_bytes;
    result["pci_bus_id"]=pci_bus_id;return result;
  }, py::arg("device_id")=0);
  module.def("prepare_job_cuda_context", [](int device,std::size_t required_stack) {
    if(!required_stack||required_stack>1024*1024)
      throw py::value_error("required CUDA stack bytes must lie in [1,1048576]");
    std::size_t old_stack=0,actual_stack=0,before=0,after=0,total=0;
    {py::gil_scoped_release release;WbppCudaDeviceGuard guard(device);
      check(cudaMemGetInfo(&before,&total),"query capacity before job context setup");
      check(cudaDeviceGetLimit(&old_stack,cudaLimitStackSize),"query job stack limit");
      if(old_stack<required_stack)
        check(cudaDeviceSetLimit(cudaLimitStackSize,required_stack),"prepare isolated job stack limit");
      check(cudaDeviceGetLimit(&actual_stack,cudaLimitStackSize),"query prepared job stack limit");
      check(cudaMemGetInfo(&after,&total),"query capacity after job context setup");}
    py::dict result;result["device_id"]=device;result["previous_stack_bytes_per_thread"]=old_stack;
    result["stack_bytes_per_thread"]=actual_stack;result["free_bytes_before"]=before;
    result["free_bytes_after"]=after;result["total_bytes"]=total;
    result["observed_capacity_delta_bytes"]=before>after?before-after:0;
    result["allocation_scope"]="CUDA context setup; later kernel local memory remains driver-managed";
    return result;
  },py::arg("device_id")=0,py::arg("required_stack_bytes")=32768);
}
