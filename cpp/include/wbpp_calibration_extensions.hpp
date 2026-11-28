#pragma once
#include <vector>
#include <cstdint>
#include <cstddef>
#include <memory>
#include <mutex>
#include <limits>
#include "wbpp_device_tensor.hpp"

// Single-compute-stream scratch owned/accounted by the same job as its anchor.
// Published artifacts are never used as mutable scratch. Reusable blocks are
// private unpublished tensors and are retired with their producer event.
class WbppCalibrationWorkspace {
public:
  explicit WbppCalibrationWorkspace(std::shared_ptr<WbppDeviceTensor> anchor,
      std::size_t budget_bytes = std::numeric_limits<std::size_t>::max());
  ~WbppCalibrationWorkspace();
  std::unique_lock<std::mutex> acquire();
  char* allocate(std::size_t bytes);
  void deallocate(char* address, std::size_t bytes) noexcept;
  std::size_t reserved_bytes() const;
  std::size_t peak_used_bytes() const;
  std::size_t budget_bytes() const;
  int device_id() const;
  bool shares_domain(const WbppDeviceTensor& tensor) const;
  void record_transfer(std::size_t h2d,std::size_t d2h,std::size_t d2d) const;
  void trim();
  void close();
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Thrust's temporary allocations use this allocator on device overloads, so
// radix-sort/reduction scratch is included in global job memory accounting.
struct WbppCalibrationAllocator {
  using value_type = char;
  std::shared_ptr<WbppCalibrationWorkspace> workspace;
  char* allocate(std::ptrdiff_t bytes) { return workspace->allocate(static_cast<std::size_t>(bytes)); }
  void deallocate(char* pointer, std::size_t bytes) { workspace->deallocate(pointer, bytes); }
};

namespace glass_wbpp {
void calibration_decode_u16_device(const std::uint16_t* input,float* output,std::size_t samples);
struct CalibrationRect { int x0,y0,x1,y1; };
struct OverscanRegion { CalibrationRect source,target; };
struct OverscanResult { std::vector<float> pixels,levels; int width,height,channels; };
OverscanResult overscan_cuda(const float* input,int width,int height,int channels,
                            const std::vector<OverscanRegion>& regions,
                            CalibrationRect crop,double pedestal);
struct FlatNormalizationResult { std::vector<float> pixels; std::vector<double> scales; };
FlatNormalizationResult normalize_flat_cuda(const float* input,int width,int height,int channels,
                                            double clipping,const std::vector<int>& cfa_pattern);
std::vector<float> calibrate_prepared_cuda(const float* target,int width,int height,int channels,
    const float* bias,int bias_channels,const float* dark,int dark_channels,
    const float* normalized_flat,int flat_channels,const std::vector<float>& factors);
struct FinalizedCalibration { std::vector<float> pixels; int pedestal; std::uint64_t low,high,tail; };
FinalizedCalibration finish_calibration_cuda(const float* input,int width,int height,int channels,
                                            bool automatic,int literal,double limit);

// Device overloads: inputs are immutable; caller supplies unpublished output.
// Returned vectors contain only scalar audit data, never complete images.
std::vector<float> overscan_device(const float* input,float* output,int width,int height,int channels,
    const std::vector<OverscanRegion>& regions,CalibrationRect crop,double pedestal,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace);
std::vector<double> normalize_flat_device(const float* input,float* output,int width,int height,int channels,
    double clipping,const std::vector<int>& cfa_pattern,const std::shared_ptr<WbppCalibrationWorkspace>& workspace);
void calibrate_prepared_device(const float* target,float* output,int width,int height,int channels,
    const float* bias,int bias_channels,const float* dark,int dark_channels,
    const float* normalized_flat,int flat_channels,const std::vector<float>& factors,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace);
FinalizedCalibration finish_calibration_device(const float* input,float* output,int width,int height,int channels,
    bool automatic,int literal,double limit,const std::shared_ptr<WbppCalibrationWorkspace>& workspace);
}
