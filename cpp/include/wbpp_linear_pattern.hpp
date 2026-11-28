#pragma once
#include <array>
#include <cstddef>
#include <vector>
#include <memory>
#include "wbpp_device_tensor.hpp"
namespace glass_wbpp {
struct LinearPatternResult {
 std::vector<float> pixels, small_scale, large_scale, pattern, partial;
 std::vector<std::array<int,3>> lines;
 std::vector<std::array<double,3>> statistics;
 std::vector<std::vector<float>> layers;
 double background_median=0,background_mad=0,model_median=0,model_mad=0;
};
struct LinearPatternSequenceResult {
 std::vector<float> pixels;
 std::array<LinearPatternResult,2> stages;
 std::size_t image_upload_bytes=0,image_download_bytes=0,workspace_bytes=0;
};
LinearPatternResult linear_pattern_wavelet_cuda(const float*,int,int,int,bool,int channels=1);
LinearPatternResult linear_pattern_detect_cuda(const float*,int,int,bool,int,bool,int channels=1);
LinearPatternResult linear_pattern_apply_cuda(const float*,int,int,bool,int,
 const std::vector<std::array<int,3>>&,bool,int channels=1);
// Columns then rows on one resident image. This is a synchronous default-stream
// API: no caller-provided stream is accepted or implicitly mixed with stream 0.
LinearPatternSequenceResult linear_pattern_apply_sequence_cuda(const float*,int,int,int,
 const std::vector<std::array<int,3>>&,const std::vector<std::array<int,3>>&,bool,int channels=1);

struct LinearPatternDeviceMemory {
 std::size_t output_bytes=0,sort_scratch_bytes=0,persistent_upper_bound_bytes=0,initialization_peak_bytes=0;
};
struct LinearPatternDeviceInfo {
 int width=0,height=0,channels=1,device_id=0,mode=1,rejection_limit=5;
 bool closed=false;
 std::size_t persistent_device_bytes=0,template_device_bytes=0,workspace_bytes=0;
 LinearPatternDeviceMemory budget;
 std::size_t host_control_payload_bytes=0;
};
struct LinearPatternDeviceResult {
 std::shared_ptr<WbppDeviceTensor> pixels;
 std::vector<LinearPatternResult> stages;
 std::size_t scalar_download_bytes=0;
};
LinearPatternDeviceMemory linear_pattern_device_memory(const WbppDeviceTensor&,int mode,int rejection);
class LinearPatternDeviceContext {
public:
 static std::shared_ptr<LinearPatternDeviceContext> prepare(const WbppDeviceTensor&,int mode,int rejection);
 ~LinearPatternDeviceContext();
 LinearPatternDeviceContext(const LinearPatternDeviceContext&)=delete;
 LinearPatternDeviceContext& operator=(const LinearPatternDeviceContext&)=delete;
 LinearPatternDeviceResult apply_device(const WbppDeviceTensor&);
 LinearPatternDeviceInfo info()const;
 std::vector<LinearPatternResult> detections()const;
 void close();
private:
 struct Impl;
 explicit LinearPatternDeviceContext(std::unique_ptr<Impl>);
 std::unique_ptr<Impl> impl_;
};
}
