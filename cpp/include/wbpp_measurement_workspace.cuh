#pragma once
#include "wbpp_measurement_workspace.hpp"
#include <thrust/device_malloc_allocator.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/system/cuda/execution_policy.h>

template<class T> T wbpp_measurement_read(const T* pointer) {
  T value;auto status=cudaMemcpyAsync(&value,pointer,sizeof(T),cudaMemcpyDeviceToHost,nullptr);
  if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
  status=cudaStreamSynchronize(nullptr);
  if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));return value;
}

template<class T> struct WbppMeasurementAllocator : thrust::device_malloc_allocator<T> {
  using Base = thrust::device_malloc_allocator<T>;
  using pointer = typename Base::pointer;
  using size_type = typename Base::size_type;
  WbppMeasurementWorkspace* workspace = wbpp_measurement_current_workspace;
  template<class U> struct rebind { using other = WbppMeasurementAllocator<U>; };
  WbppMeasurementAllocator() = default;
  template<class U> WbppMeasurementAllocator(const WbppMeasurementAllocator<U>& other) : workspace(other.workspace) {}
  pointer allocate(size_type count) {
    if (!workspace) return Base::allocate(count);
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::overflow_error("measurement allocation overflow");
    return thrust::device_pointer_cast(static_cast<T*>(workspace->allocate(count * sizeof(T))));
  }
  void deallocate(pointer p, size_type count) {
    if (workspace) workspace->deallocate(thrust::raw_pointer_cast(p));
    else Base::deallocate(p, count);
  }
};
template<class T, class U> bool operator==(const WbppMeasurementAllocator<T>& a, const WbppMeasurementAllocator<U>& b) { return a.workspace == b.workspace; }
template<class T, class U> bool operator!=(const WbppMeasurementAllocator<T>& a, const WbppMeasurementAllocator<U>& b) { return !(a == b); }
template<class T> using WbppMeasurementVector = thrust::device_vector<T, WbppMeasurementAllocator<T>>;

// CUDA Thrust algorithms use this allocator for sort/scan/reduce/copy scratch;
// a device_vector allocator alone would leave those hidden allocations outside
// the reservation. The policy uses the original default CUDA stream/backend.
struct WbppMeasurementTemporaryAllocator {
  using value_type = char;
  char* allocate(std::ptrdiff_t bytes) {
    if (bytes < 0) throw std::overflow_error("negative Thrust scratch size");
    if (wbpp_measurement_current_workspace)
      return static_cast<char*>(wbpp_measurement_current_workspace->allocate(std::size_t(bytes)));
    void* pointer = nullptr;
    auto status = cudaMalloc(&pointer, std::size_t(bytes));
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return static_cast<char*>(pointer);
  }
  void deallocate(char* pointer, std::size_t) {
    if (wbpp_measurement_current_workspace) wbpp_measurement_current_workspace->deallocate(pointer);
    else if (pointer) cudaFree(pointer);
  }
};
inline thread_local WbppMeasurementTemporaryAllocator wbpp_measurement_temporary_allocator;
inline auto wbpp_measurement_policy() {
  return thrust::cuda::par(wbpp_measurement_temporary_allocator).on(nullptr);
}
