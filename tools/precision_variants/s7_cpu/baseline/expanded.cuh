#pragma once
#include "wbpp_warp.hpp"
#include "wbpp_final_integration.hpp"
#include "wbpp_masters.hpp"
#include "wbpp_real.cuh"
namespace s7_baseline_expanded {
__device__ void increment(std::uint64_t* count) {
  atomicAdd(reinterpret_cast<unsigned long long*>(count), 1ULL);
}
__global__ void prepare(const float* raw, double* values, std::uint8_t* valid,
                        const double* pedestals, int frames, std::size_t pixels, WbppFinalCounts* counts, bool pedestal_dn16) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(frames) * pixels) return;
  if (!isfinite(raw[i])) increment(&counts->invalid_input);
  if (raw[i] < 0) increment(&counts->clipped_low);
  if (raw[i] > 1) increment(&counts->clipped_high);
  const float bounded = fminf(1.f, fmaxf(0.f, raw[i]));
  // Current incremental II reader (RVA 0x7f5ec) fuses original DN16 times the
  // reciprocal conversion with Double subtraction, then stores Float32.
  // Already-normalized lower-level inputs retain their explicit subtraction.
  const float value = pedestals ? static_cast<float>(pedestal_dn16 ?
      __fma_rn(-pedestals[i / pixels], 1.0 / 65535.0, double(bounded)) :
      double(bounded) - pedestals[i / pixels]) : bounded;
  values[i] = value;
  valid[i] = value > 0;
}
__global__ void global_normalize(const double* raw, double* output, const double* statistics,
                                 int frames, std::size_t pixels, bool rejection, bool double_output) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(frames) * pixels) return;
  const int frame = static_cast<int>(i / pixels);
  if (raw[i] == 0 || (rejection && frame == 0)) { output[i] = raw[i]; return; }
  const double* s = statistics + frame * 6;
  const double scale = (statistics[3] / s[3] + statistics[4] / s[4]) * .5;
  const double value = __fma_rn(raw[i] - s[0], scale, statistics[0]);
  output[i] = double_output ? value : static_cast<float>(value);
}
__device__ void insert(double* sorted, int count, std::size_t stride, double value) {
  int position = count;
  while (position && sorted[static_cast<std::size_t>(position - 1) * stride] > value) {
    sorted[static_cast<std::size_t>(position) * stride] = sorted[static_cast<std::size_t>(position - 1) * stride];
    --position;
  }
  sorted[static_cast<std::size_t>(position) * stride] = value;
}
__device__ float median(const double* sorted, int count, std::size_t stride, bool double_output) {
  if (double_output) {
    const double upper = sorted[static_cast<std::size_t>(count / 2) * stride];
    return static_cast<float>(count & 1 ? upper :
      (upper + sorted[static_cast<std::size_t>(count / 2 - 1) * stride]) * .5);
  }
  const float upper = static_cast<float>(sorted[static_cast<std::size_t>(count / 2) * stride]);
  return count & 1 ? upper : __fmul_rn(__fadd_rn(upper,
      static_cast<float>(sorted[static_cast<std::size_t>(count / 2 - 1) * stride])), .5f);
}
__global__ void combine(const double* normalized, const double* weights,
                        const std::uint8_t* valid, const std::uint8_t* rejected,
                        double* scratch, float* output, std::uint32_t* coverage,
                        float* low, float* high, int frames, std::size_t pixels,
                        int combination, bool weighted, bool double_output, WbppFinalCounts* counts) {
  const std::size_t pixel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= pixels) return;
  int low_count = 0, high_count = 0, eligible = 0, contributors = 0;
  double sum = 0, denominator = 0;
  double* sorted = scratch + pixel;
  for (int frame = 0; frame < frames; ++frame) {
    const std::size_t i = static_cast<std::size_t>(frame) * pixels + pixel;
    if (!valid[i]) { ++low_count; increment(&counts->range_low); }
    if (rejected[i] & 1) { if (valid[i]) ++low_count; increment(&counts->statistical_low); }
    if (rejected[i] & 2) { ++high_count; increment(&counts->statistical_high); }
    if (!valid[i] || rejected[i]) continue;
    ++eligible;
    const double value = normalized[i];
    if (combination == 0) {
      if (weighted && value == 0) { increment(&counts->normalized_zero); continue; }
      const double weight = weighted ? weights[frame] : 1.;
      sum += weight * value;
      denominator += weight;
    } else {
      insert(sorted, contributors, pixels, value);
    }
    ++contributors;
  }
  coverage[pixel] = contributors;
  low[pixel] = static_cast<float>(double(low_count) / frames);
  high[pixel] = static_cast<float>(double(high_count) / frames);
  float value = 0;
  if (!eligible) {
    for (int frame = 0; frame < frames; ++frame)
      insert(sorted, frame, pixels, normalized[static_cast<std::size_t>(frame) * pixels + pixel]);
    value = median(sorted, frames, pixels, double_output);
    increment(&counts->fallback);
  } else if (!contributors) {
    increment(&counts->fallback);
  } else if (combination == 0) {
    value = static_cast<float>(sum / denominator);
  } else if (combination == 1) {
    value = median(sorted, contributors, pixels, double_output);
  } else {
    value = static_cast<float>(sorted[static_cast<std::size_t>(combination == 2 ? 0 : contributors - 1) * pixels]);
  }
  output[pixel] = value;
  if (!isfinite(value)) increment(&counts->invalid_output);
}
__global__ void subtract_locations(double* statistics, const double* pedestals, int frames, bool dn16) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < frames) statistics[i * 6] = dn16 ?
      __fma_rn(-pedestals[i], 1.0 / 65535.0, statistics[i * 6]) : statistics[i * 6] - pedestals[i];
}
__global__ void metadata_values(const double* statistics, const double* weights,
                                 const double* pedestals, double* output, int frames, bool dn16) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= frames) return;
  double* row = output + i * 5;
  row[0] = statistics[i * 6];
  row[1] = statistics[0];
  row[2] = (statistics[3] / statistics[i * 6 + 3] +
            statistics[4] / statistics[i * 6 + 4]) * .5;
  row[3] = pedestals ? (dn16 ? pedestals[i] * (1.0 / 65535.0) : pedestals[i]) : 0;
  row[4] = weights[i] / weights[0];
}
__global__ void diagnostic_values(const double* statistics, double low, double high, double* result) {
  const double scale_low = statistics[3], scale_high = statistics[4];
  result[0] = .991 * (scale_low == 0 ? scale_high : scale_high == 0 ? scale_low :
                      __fma_rn(scale_high, .5, scale_low * .5));
  result[1] = low == 0 ? high : high == 0 ? low : __fma_rn(high, .5, low * .5);
}
__global__ void weight_values(const double* raw, double* normalized, std::uint8_t* selected,
                               const double* pedestals, double* normalized_pedestals,
                               int frames, double min_weight, bool dn16) {
  double maximum = 0;
  for (int i = 0; i < frames; ++i) maximum = fmax(maximum, raw[i]);
  const double inverse = 1.0 / maximum;
  for (int i = 0; i < frames; ++i) {
    // Current II optimizes its common divisor to one reciprocal followed by
    // multiplication. XDRZ stores this same m_weights vector divided by ref.
    const double value = raw[i] * inverse;
    normalized[i] = value;
    selected[i] = isfinite(value) && value > 0 && value >= min_weight;
    normalized_pedestals[i] = dn16 ? pedestals[i] * (1.0 / 65535.0) : pedestals[i];
  }
}
}
