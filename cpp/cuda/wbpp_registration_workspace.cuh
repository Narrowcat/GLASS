#pragma once

// Include before Thrust so its metadata/scalar and temporary-copy traffic is
// classified into the same job as all explicitly owned registration buffers.
#include <cuda_runtime.h>
#include "wbpp_measurement_copy_accounting.cuh"
#include <limits>
#include <utility>

struct WbppRegistrationSortStats {
  std::size_t cooperative_attempts=0,legacy_attempts=0,budget_fallbacks=0;
  std::size_t maximum_cursor_bytes=0;
  std::size_t outer_cohort_requested_threads=1,outer_cohort_threads=1;
  bool outer_cohort_ptds=false;
};
inline thread_local WbppRegistrationSortStats* wbpp_registration_sort_stats=nullptr;
inline thread_local bool wbpp_registration_worker_stack_prepared=false;
struct WbppRegistrationWorkerStackScope {
  bool previous=wbpp_registration_worker_stack_prepared;
  WbppRegistrationWorkerStackScope(){wbpp_registration_worker_stack_prepared=true;}
  ~WbppRegistrationWorkerStackScope(){wbpp_registration_worker_stack_prepared=previous;}
};
struct WbppRegistrationSortStatsScope {
  WbppRegistrationSortStats* previous;
  explicit WbppRegistrationSortStatsScope(WbppRegistrationSortStats* value)
      :previous(wbpp_registration_sort_stats){wbpp_registration_sort_stats=value;}
  ~WbppRegistrationSortStatsScope(){wbpp_registration_sort_stats=previous;}
};

inline void wbpp_registration_checked(cudaError_t status) {
  if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
}
inline cudaError_t wbpp_registration_synchronize() {
  return wbpp_measurement_current_workspace ? cudaStreamSynchronize(nullptr) : cudaDeviceSynchronize();
}
inline cudaError_t wbpp_registration_copy(void* destination,const void* source,
                                        std::size_t bytes,cudaMemcpyKind kind) {
  if(!wbpp_measurement_current_workspace)return cudaMemcpy(destination,source,bytes,kind);
  auto status=cudaMemcpyAsync(destination,source,bytes,kind,nullptr);
  if(status==cudaSuccess)status=cudaStreamSynchronize(nullptr);
  return status;
}
inline void wbpp_registration_stack() {
  // All KD-tree and quadtree distortion walks are iterative; CUDA's default
  // 1024-byte stack suffices without reserving gigabytes of per-thread local memory.
  constexpr std::size_t kMinStack = 1024;
  if(!wbpp_measurement_current_workspace&&!wbpp_registration_worker_stack_prepared){
    std::size_t current=0;wbpp_registration_checked(cudaDeviceGetLimit(&current,cudaLimitStackSize));
    if(current<kMinStack)wbpp_registration_checked(cudaDeviceSetLimit(cudaLimitStackSize,kMinStack));
    return;
  }
  std::size_t size=0;wbpp_registration_checked(cudaDeviceGetLimit(&size,cudaLimitStackSize));
  if(size<kMinStack)throw std::runtime_error(
      "registration_context_stack_not_prepared: reserve and configure a 1024-byte CUDA stack before admitting distortion");
}

// Capture allocation ownership, rather than looking up TLS during destruction:
// OwnedSpline moves these buffers several times before its final transport.
template<class T> struct WbppRegistrationBuffer {
  T* p=nullptr;
  std::size_t count=0;
  WbppMeasurementWorkspace* owner=nullptr;
  WbppRegistrationBuffer()=default;
  explicit WbppRegistrationBuffer(std::size_t n):count(n),owner(wbpp_measurement_current_workspace) {
    if(n>std::numeric_limits<std::size_t>::max()/sizeof(T))throw std::overflow_error("registration buffer size overflow");
    if(!n)return;
    if(owner)p=static_cast<T*>(owner->allocate(n*sizeof(T)));
    else wbpp_registration_checked(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));
  }
  ~WbppRegistrationBuffer(){release();}
  WbppRegistrationBuffer(const WbppRegistrationBuffer&)=delete;
  WbppRegistrationBuffer& operator=(const WbppRegistrationBuffer&)=delete;
  WbppRegistrationBuffer(WbppRegistrationBuffer&& other) noexcept
      :p(other.p),count(other.count),owner(other.owner){other.p=nullptr;other.count=0;other.owner=nullptr;}
  WbppRegistrationBuffer& operator=(WbppRegistrationBuffer&& other) noexcept {
    if(this!=&other){release();p=other.p;count=other.count;owner=other.owner;
      other.p=nullptr;other.count=0;other.owner=nullptr;}
    return *this;
  }
  void release() noexcept {
    if(!p)return;
    if(owner)owner->deallocate(p);else cudaFree(p);
    p=nullptr;count=0;owner=nullptr;
  }
  void upload(const T* source){wbpp_registration_checked(wbpp_registration_copy(p,source,count*sizeof(T),cudaMemcpyHostToDevice));}
  void download(T* destination){wbpp_registration_checked(wbpp_registration_copy(destination,p,count*sizeof(T),cudaMemcpyDeviceToHost));}
};
