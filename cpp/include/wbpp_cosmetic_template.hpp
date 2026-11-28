#pragma once
#include <cstdint>
#include <memory>
#include <vector>
#include "wbpp_device_tensor.hpp"

namespace glass_wbpp {
struct CosmeticTemplateDefect {
  bool enabled = false, is_row = false, is_range = false;
  int address = 0, begin = 0, end = 0;
};
struct CosmeticTemplateOptions {
  bool cfa = false, master = false, hot_dark = false, cold_dark = false;
  bool automatic = false, hot_auto = false, cold_auto = false, list = false;
  bool master_nonzero_only = false;
  float amount = 1, hot_level = 1, cold_level = 0, hot_sigma = 3, cold_sigma = 3;
  std::vector<CosmeticTemplateDefect> defects;
};
struct CosmeticTemplateResult {
  std::uint64_t dark_hot = 0, dark_cold = 0, auto_hot = 0, auto_cold = 0, listed = 0;
  std::uint64_t input_clipped_low = 0, input_clipped_high = 0;
  bool undefined_row_geometry = false;
  double center = 0, deviation = 0;
};
CosmeticTemplateResult cosmetic_template_cuda(const float* image, const float* dark,
    float* output, int width, int height, const CosmeticTemplateOptions& options);

struct CosmeticTemplateDeviceMemory {
  std::size_t workspace_bytes = 0, template_upper_bound_bytes = 0;
  std::size_t persistent_upper_bound_bytes = 0, construction_workspace_bytes = 0;
  std::size_t peak_construction_upper_bound_bytes = 0, output_bytes = 0;
  std::size_t peak_process_upper_bound_bytes = 0, audit_d2h_bytes_per_frame = 0;
  std::size_t radix_scratch_bytes = 0, selection_scratch_bytes = 0;
};
struct CosmeticTemplateDeviceInfo {
  CosmeticTemplateDeviceMemory requirements;
  std::size_t persistent_device_bytes = 0, template_device_bytes = 0;
  std::size_t construction_metadata_h2d_bytes = 0, audit_d2h_bytes = 0, d2d_bytes = 0;
  std::size_t frames_processed = 0;
  int device_id = -1, channels = 0, master_channels = 0;
  bool closed = false;
  std::vector<std::int64_t> shape;
};
struct CosmeticTemplateDeviceResult {
  std::shared_ptr<WbppDeviceTensor> pixels;
  std::vector<CosmeticTemplateResult> channels;
};
CosmeticTemplateDeviceMemory cosmetic_template_device_requirements(
    const WbppDeviceTensor& anchor, const CosmeticTemplateOptions& options,
    const WbppDeviceTensor* master_dark = nullptr);

// All owned device allocations are derived from the anchor's accounting domain.
// The context does not retain the anchor/master frame and owns one reusable
// workspace. Calls are serialized; outputs are independently owned immutable
// tensors and remain valid after close(). Compute uses only the null stream.
class CosmeticTemplateDeviceContext {
public:
  CosmeticTemplateDeviceContext(const WbppDeviceTensor& anchor,
      const CosmeticTemplateOptions& options, const WbppDeviceTensor* master_dark = nullptr);
  ~CosmeticTemplateDeviceContext();
  CosmeticTemplateDeviceContext(const CosmeticTemplateDeviceContext&) = delete;
  CosmeticTemplateDeviceContext& operator=(const CosmeticTemplateDeviceContext&) = delete;
  CosmeticTemplateDeviceResult process(const WbppDeviceTensor& input);
  CosmeticTemplateDeviceInfo info() const;
  void close();
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}
