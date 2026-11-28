#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

// CUDA's selected device is thread-local. Public persistent handles must not
// inherit the device of whichever thread happens to call them next.
class WbppCudaDeviceGuard {
  int previous_ = -1;
  bool changed_ = false;
public:
  explicit WbppCudaDeviceGuard(int owner) {
    cudaError_t error = cudaGetDevice(&previous_);
    if (error != cudaSuccess)
      throw std::runtime_error(std::string("query caller CUDA device: ") + cudaGetErrorString(error));
    if (previous_ != owner) {
      error = cudaSetDevice(owner);
      if (error != cudaSuccess)
        throw std::runtime_error(std::string("select owning CUDA device: ") + cudaGetErrorString(error));
      changed_ = true;
    }
  }
  ~WbppCudaDeviceGuard() noexcept { if (changed_) cudaSetDevice(previous_); }
  WbppCudaDeviceGuard(const WbppCudaDeviceGuard&) = delete;
  WbppCudaDeviceGuard& operator=(const WbppCudaDeviceGuard&) = delete;
};

// Destructors cannot report runtime/context failures. If the owner cannot be
// selected, skip deallocation instead of freeing resources on a wrong GPU.
class WbppCudaDeviceGuardNoThrow {
  int previous_ = -1;
  bool changed_ = false, ready_ = false;
public:
  explicit WbppCudaDeviceGuardNoThrow(int owner) noexcept {
    if (owner < 0 || cudaGetDevice(&previous_) != cudaSuccess) return;
    if (previous_ != owner) {
      if (cudaSetDevice(owner) != cudaSuccess) return;
      changed_ = true;
    }
    ready_ = true;
  }
  ~WbppCudaDeviceGuardNoThrow() noexcept { if (changed_) cudaSetDevice(previous_); }
  bool ready() const noexcept { return ready_; }
  WbppCudaDeviceGuardNoThrow(const WbppCudaDeviceGuardNoThrow&) = delete;
  WbppCudaDeviceGuardNoThrow& operator=(const WbppCudaDeviceGuardNoThrow&) = delete;
};
