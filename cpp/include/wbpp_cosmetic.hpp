#pragma once
#include <cstdint>
#include <vector>
#include <memory>
#include "wbpp_parity.hpp"
#include "wbpp_device_tensor.hpp"

namespace glass_wbpp {
struct CosmeticMapResult {
  std::vector<std::uint8_t> mask;
  double center, mad_low, mad_high, sigma_low, sigma_high;
  float threshold_low, threshold_high;
};
struct CosmeticDeviceStatistics {
  double center=0, mad_low=0, mad_high=0, sigma_low=0, sigma_high=0;
  float threshold_low=0, threshold_high=0;
  std::uint64_t low_count=0, high_count=0;
};
// All pointers below are caller-owned device allocations on the current GPU.
// Production operations use stream nullptr. The arena is reused sequentially
// by CUB sort/select and never silently grows or allocates outside the caller.
struct CosmeticDeviceWorkspace {
  float* residual=nullptr;               // N float32
  float* sorted=nullptr;                 // N float32
  double* stats=nullptr;                 // 7 doubles
  double* rows=nullptr;                  // 6*height doubles
  std::uint64_t* counters=nullptr;       // 3 uint64 counters
  void* algorithm_scratch=nullptr;
  std::size_t algorithm_scratch_bytes=0;
  // Optional borrowed telemetry receiver, never retained. Supplying it records
  // each successful copy enqueue, including transfers before a later failure.
  const WbppDeviceTensor* accounting=nullptr;
};
// Exact CUB temporary-storage query; no image computation/allocation/transfer.
// Requires an active CUDA device. The pure admission bound is separate.
std::size_t cosmetic_algorithm_scratch_bytes(std::size_t pixels);
std::size_t cosmetic_algorithm_scratch_bound(std::size_t pixels);
CosmeticDeviceStatistics cosmetic_map_device(const float* dark,std::uint8_t* mask,
    int width,int height,bool low,bool high,int low_sigma,int high_sigma,
    const CosmeticDeviceWorkspace& workspace);
std::size_t cosmetic_compact_indices_device(const std::uint8_t* mask,
    std::size_t* indices,std::size_t pixels,std::uint64_t* device_count,
    void* algorithm_scratch,std::size_t algorithm_scratch_bytes,
    const WbppDeviceTensor* accounting=nullptr);
void cosmetic_apply_indices_device(const float* image,const std::size_t* indices,
    std::size_t count,float* output,int width,int height,int radius,int sampling_step,
    std::uint64_t* validation_counter,const WbppDeviceTensor* accounting=nullptr);
std::size_t cosmetic_apply_device(const float* image,const std::uint8_t* mask,float* output,
    int width,int height,int radius,int sampling_step,std::size_t* indices,
    std::uint64_t* counters,void* algorithm_scratch,std::size_t algorithm_scratch_bytes,
    const WbppDeviceTensor* accounting=nullptr);

struct CosmeticDeviceEstimate {
  std::size_t pixels, algorithm_scratch_bound_bytes, map_workspace_bytes;
  std::size_t prepare_peak_extra_bytes, persistent_max_bytes, apply_extra_bytes;
};
CosmeticDeviceEstimate cosmetic_device_estimate(int width,int height);
struct CosmeticDeviceContextInfo {
  int width,height,device_id;
  bool closed,low,high;
  int low_sigma,high_sigma;
  std::size_t defect_count,persistent_bytes,prepare_workspace_bytes,prepare_peak_extra_bytes;
  std::size_t apply_count,device_copy_bytes,scalar_download_bytes;
  CosmeticDeviceStatistics statistics;
};
class CosmeticDeviceContext {
public:
  CosmeticDeviceContext(const WbppDeviceTensor& prepared_dark,
      bool low,bool high,int low_sigma,int high_sigma);
  ~CosmeticDeviceContext();
  CosmeticDeviceContext(const CosmeticDeviceContext&)=delete;
  CosmeticDeviceContext& operator=(const CosmeticDeviceContext&)=delete;
  std::shared_ptr<WbppDeviceTensor> apply(const WbppDeviceTensor& calibrated,
      int radius=1,int sampling_step=1);
  std::shared_ptr<WbppDeviceTensor> mask() const;
  CosmeticDeviceContextInfo info() const;
  void close();
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
CosmeticMapResult cosmetic_map_cuda(const float* dark, int width, int height,
                                   bool low, bool high, int low_sigma, int high_sigma);
void cosmetic_apply_cuda(const float* image, const std::uint8_t* mask, float* output,
                         int width, int height, int radius, int sampling_step = 1);
struct CosmeticCalibrationResult {
  WbppCalibrationStatistics calibration;
  CosmeticMapResult cosmetic;
};
CosmeticCalibrationResult calibrate_cosmetic_cuda(
    const float* image, const float* bias, const float* dark, const float* flat,
    float* output, int width, int height, const WbppCalibrationOptions& options,
    bool low, bool high, int low_sigma, int high_sigma, int radius);
}
