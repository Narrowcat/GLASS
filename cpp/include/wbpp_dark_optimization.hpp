#pragma once
#include <cstdint>
#include <vector>
#include <memory>
#include <string>
class WbppCalibrationWorkspace;

struct WbppDarkOptimizationResult {
  std::vector<float> factors;
  std::vector<double> medians, mads, thresholds;
  std::vector<std::uint64_t> retained;
  std::vector<int> evaluations;
  int x, y, width, height;
  bool disabled;
  // Where each objective pass combined its row partials, in row order:
  // "device_serial" (the serial CUDA search), "device" (one CUDA thread),
  // "host" (native CPU, the same IEEE double operations; chosen only when the
  // calling thread rounds to nearest without flush-to-zero or
  // denormals-are-zero), or "none" (optimization disabled).
  std::string row_combination = "none";
  // Host combination only: pageable RAM held for the search, row partials
  // and status read back, and host-computed means/objective values passed as
  // kernel launch arguments. Synchronizations count every search readback.
  std::uint64_t host_row_buffer_bytes = 0;
  std::uint64_t readback_bytes = 0;
  std::uint64_t host_value_argument_bytes = 0;
  int synchronizations = 0;
};

// Inputs are host planar float32 normalized intensities. Image statistics,
// threshold preparation, objective row sums and every minimization decision
// execute on CUDA. The ordered combination of an objective pass's row sums
// runs on CUDA or on the native host (see row_combination).
WbppDarkOptimizationResult glass_wbpp_dark_optimization(
    const float* target, const float* prepared_dark, int width, int height,
    int target_channels, int dark_channels, float low, float threshold,
    int window, int cfa_bin, bool parallel_objective = false);
WbppDarkOptimizationResult glass_wbpp_dark_optimization_device(
    const float* target, const float* prepared_dark, int width, int height,
    int target_channels, int dark_channels, float low, float threshold,
    int window, int cfa_bin, const std::shared_ptr<WbppCalibrationWorkspace>& workspace);
