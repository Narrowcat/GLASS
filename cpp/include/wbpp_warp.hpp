#pragma once

#include <cstddef>
#include <cstdint>
namespace pybind11 { class module_; }

struct WbppWarpOptions {
  double matrix[9];
  int source_width, source_height, output_width, output_height;
  int reference_width;
  int interpolation, filter_radius;
  int origin_x, origin_y;
  double clamping_threshold, fill_value;
  double filter_coefficients[7];
  bool use_lut, clip_output;
};

struct WbppWarpStatistics {
  std::uint64_t invalid_source, inside, outside, clipped_low, clipped_high, invalid_output;
};

// Device-only image/coordinate/filter arithmetic; LUT is a constant table.
void glass_wbpp_warp_validate(
    const void* source, bool source_double, std::size_t count, WbppWarpStatistics* statistics);
void glass_wbpp_warp_launch(
    const void* source, bool source_double, void* output, bool output_double,
    std::uint8_t* valid, std::uint8_t* row_pairs, const double* coordinate_map,
    const double* constant_lut, const WbppWarpOptions& options,
    WbppWarpStatistics* statistics);

// Native integer-source interpolation and UInt16 quantization, then Float32
// reciprocal conversion. The LUT contains Float32 Lanczos values at 1/65535.
void glass_wbpp_warp_uint16_launch(
    const std::uint16_t* source, float* output, std::uint8_t* valid,
    const double* coordinate_map, const float* constant_lut,
    const WbppWarpOptions& options, WbppWarpStatistics* statistics);

void glass_wbpp_register_warp(pybind11::module_& module);
