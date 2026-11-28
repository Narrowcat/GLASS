#pragma once
// Include after cuda_runtime.h and BEFORE Thrust/CUB headers. Forward CUDA's
// exact copy API; track successful calls only while a device workspace is live.
// Host-only macros intentionally do not affect CUDA device-pass declarations.
#include "wbpp_measurement_workspace.hpp"

inline bool wbpp_measurement_pointer_is_device(const void* pointer,const char* endpoint) {
  cudaPointerAttributes attributes{};
  const auto status=(::cudaPointerGetAttributes)(&attributes,pointer);
  if(status!=cudaSuccess)
    throw std::runtime_error(std::string("cudaMemcpyDefault accounting cannot classify ")+endpoint+
                             " pointer: "+cudaGetErrorString(status));
  // CUDA 11+ reports ordinary unregistered host addresses successfully. An
  // error is not reinterpreted as a host pointer: it can be an asynchronous
  // CUDA failure. Never clear CUDA's last-error state here.
  switch(attributes.type){
    case cudaMemoryTypeUnregistered:return false;
    case cudaMemoryTypeHost:
      if(attributes.hostPointer==pointer)return false;
      // A mapped host allocation can expose a distinct device-address alias.
      if(attributes.devicePointer==pointer)return true;
      throw std::runtime_error(std::string("cudaMemcpyDefault accounting cannot classify ")+endpoint+
                               " registered-host pointer alias");
    case cudaMemoryTypeDevice:return true;
    // Managed storage is a CUDA allocation for logical API copy direction;
    // page residency/migration is not a claim made by these byte counters.
    case cudaMemoryTypeManaged:return true;
    default:throw std::runtime_error(std::string("cudaMemcpyDefault accounting cannot classify ")+endpoint+
                                     " memory type "+std::to_string(int(attributes.type)));
  }
}
inline cudaMemcpyKind wbpp_measurement_default_copy_kind(void* destination,const void* source) {
  const bool source_device=wbpp_measurement_pointer_is_device(source,"source");
  const bool destination_device=wbpp_measurement_pointer_is_device(destination,"destination");
  return source_device?(destination_device?cudaMemcpyDeviceToDevice:cudaMemcpyDeviceToHost):
                       (destination_device?cudaMemcpyHostToDevice:cudaMemcpyHostToHost);
}
inline void wbpp_measurement_record_cuda_copy(void* destination,const void* source,std::size_t bytes,cudaMemcpyKind kind) {
  auto* workspace=wbpp_measurement_current_workspace;if(!workspace)return;
  if(!bytes)return; // Zero-byte CUDA copies may legally carry null pointers.
  if(kind==cudaMemcpyDefault){
    try{kind=wbpp_measurement_default_copy_kind(destination,source);}
    catch(...){workspace->record_unclassified_default_bytes(bytes);throw;}
  }
  switch(kind){
    case cudaMemcpyHostToDevice:workspace->record_transfer_bytes(bytes,0,0);break;
    case cudaMemcpyDeviceToHost:workspace->record_transfer_bytes(0,bytes,0);break;
    case cudaMemcpyDeviceToDevice:workspace->record_transfer_bytes(0,0,bytes);break;
    case cudaMemcpyHostToHost:break;
    case cudaMemcpyDefault:throw std::runtime_error("cudaMemcpyDefault accounting direction remained unresolved");
    default:break;
  }
}
inline cudaError_t wbpp_measurement_cudaMemcpy(void* destination,const void* source,std::size_t bytes,cudaMemcpyKind kind) {
  auto status=(::cudaMemcpy)(destination,source,bytes,kind);
  if(status==cudaSuccess)wbpp_measurement_record_cuda_copy(destination,source,bytes,kind);return status;
}
inline cudaError_t wbpp_measurement_cudaMemcpyAsync(void* destination,const void* source,std::size_t bytes,cudaMemcpyKind kind,cudaStream_t stream=nullptr) {
  auto status=(::cudaMemcpyAsync)(destination,source,bytes,kind,stream);
  if(status==cudaSuccess)wbpp_measurement_record_cuda_copy(destination,source,bytes,kind);return status;
}
#if !defined(__CUDA_ARCH__)
#define cudaMemcpy(...) wbpp_measurement_cudaMemcpy(__VA_ARGS__)
#define cudaMemcpyAsync(...) wbpp_measurement_cudaMemcpyAsync(__VA_ARGS__)
#endif
