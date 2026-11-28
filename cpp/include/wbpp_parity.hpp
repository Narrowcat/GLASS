#pragma once

#include <cstddef>
#include <cstdint>

// ImageIntegration's RejectionWinsorization() iterates until the relative
// sigma change is below .0005, with no iteration cap. A pixel whose samples
// mostly equal the median makes sigma shrink by at most that factor per
// step, so it legitimately needs a few 10^4 steps (seen on a 30-frame bias).
// Even shrinking from 1 to the smallest double takes under 1.5e6 steps; this
// bound only stops a sequence that would never finish in PixInsight either.
constexpr int kWbppWinsorizationIterationLimit = 10000000;

// Standalone host-array primitives. They do not alter the resident engine.
void glass_wbpp_ln_launch(
    const double* input, double* output, const double* scales, const double* offsets,
    int width, int height, int grid_width, int grid_height,
    int reference_width, int reference_height, int origin_x, int origin_y,
    double bias, double global_scale, double global_target, double global_reference,
    bool imageintegration_arithmetic);

void glass_wbpp_esd_launch(
    double* samples, const std::uint8_t* valid, std::uint8_t* rejected,
    double* sorted, int* indices, const double* thresholds, const int* iterations,
    int frames, std::size_t pixels, int threshold_stride, bool individual_candidates,
    int local_normalization_row_width);

void glass_wbpp_average_launch(
    const double* samples, const double* weights, const std::uint8_t* accepted,
    double* output, std::uint32_t* coverage, double* weight_sum,
    int frames, std::size_t pixels);

struct WbppCalibrationOptions {
  double input_pedestal_dn, bias_pedestal_dn, dark_pedestal_dn, flat_pedestal_dn;
  double flat_clipping_fraction, auto_pedestal_limit;
  int literal_pedestal_dn;
  bool calibrate_dark, automatic_pedestal;
};

struct WbppCalibrationStatistics {
  double flat_scale;
  float flat_reciprocal;
  float flat_scalar_reciprocal;
  int output_pedestal_dn;
  std::uint64_t invalid_inputs, invalid_calibrated;
  std::uint64_t flat_guarded, clipped_low, clipped_high, auto_tail_count;
};

// All pointers refer to device allocations. Inputs may be modified in place.
// Sorting, reductions, pedestal selection and image arithmetic execute on CUDA.
WbppCalibrationStatistics glass_wbpp_calibrate(
    float* target, float* bias, float* dark, float* flat, std::size_t pixels,
    const WbppCalibrationOptions& options);

// Split at the native cosmetic-correction insertion point. Prepared masters
// and target stay on the device; finish chooses pedestal from the corrected
// target before truncation. The ordinary calibration entry point calls both.
WbppCalibrationStatistics glass_wbpp_calibrate_pre_output(
    float* target, float* bias, float* dark, float* flat, std::size_t pixels,
    const WbppCalibrationOptions& options);
WbppCalibrationStatistics glass_wbpp_calibrate_finish(
    float* target, std::size_t pixels, const WbppCalibrationOptions& options,
    const WbppCalibrationStatistics& initial);
