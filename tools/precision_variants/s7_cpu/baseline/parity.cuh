#pragma once
#include "wbpp_warp.hpp"
#include "wbpp_final_integration.hpp"
#include "wbpp_masters.hpp"
#include "wbpp_real.cuh"
namespace s7_baseline_parity {
__global__ void esd_mask(
    const double* samples, const std::uint8_t* valid, std::uint8_t* rejected,
    double* sorted, int* indices, const double* thresholds, const int* iterations,
    int frames, std::size_t pixels, int threshold_stride, bool individual_candidates) {
  const std::size_t pixel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= pixels) return;
  int n = 0;
  for (int frame = 0; frame < frames; ++frame) {
    const std::size_t src = static_cast<std::size_t>(frame) * pixels + pixel;
    rejected[src] = 0;
    if (!valid[src]) continue;
    const double value = samples[src];
    int insert = n;
    while (insert > 0) {
      const std::size_t previous = static_cast<std::size_t>(insert - 1) * pixels + pixel;
      if (sorted[previous] <= value) break;
      const std::size_t destination = static_cast<std::size_t>(insert) * pixels + pixel;
      sorted[destination] = sorted[previous];
      indices[destination] = indices[previous];
      --insert;
    }
    const std::size_t destination = static_cast<std::size_t>(insert) * pixels + pixel;
    sorted[destination] = value;
    indices[destination] = frame;
    ++n;
  }
  if (n < 3) return;
  const double median = n % 2
      ? sorted[static_cast<std::size_t>(n / 2) * pixels + pixel]
      : (sorted[static_cast<std::size_t>(n / 2 - 1) * pixels + pixel] +
         sorted[static_cast<std::size_t>(n / 2) * pixels + pixel]) / 2.0;
  int low_end = -1;
  int high_begin = n;
  for (int step = 0; step < iterations[n]; ++step) {
    const int remaining = n - step;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
      const std::size_t k = static_cast<std::size_t>(i) * pixels + pixel;
      if (indices[k] >= 0) sum += sorted[k];
    }
    const double mean = sum / remaining;
    double squared = 0.0;
    double residual_sum = 0.0;
    for (int i = 0; i < n; ++i) {
      const std::size_t k = static_cast<std::size_t>(i) * pixels + pixel;
      if (indices[k] < 0) continue;
      const double delta = sorted[k] - mean;
      squared += delta * delta;
      residual_sum += delta;
    }
    const double variance =
        (squared - residual_sum * residual_sum / remaining) / (remaining - 1);
    const double sigma = sqrt(fmax(0.0, variance));
    if (1.0 + sigma == 1.0) break;
    double statistic = -1.0;
    int candidate = -1;
    for (int i = 0; i < n; ++i) {
      const std::size_t k = static_cast<std::size_t>(i) * pixels + pixel;
      if (indices[k] < 0) continue;
      const double deviation = fabs(sorted[k] - mean) / sigma;
      if (deviation > statistic) {
        statistic = deviation;
        candidate = i;
      }
    }
    const std::size_t selected = static_cast<std::size_t>(candidate) * pixels + pixel;
    if (statistic > thresholds[static_cast<std::size_t>(n) * threshold_stride + step]) {
      if (individual_candidates)
        rejected[static_cast<std::size_t>(indices[selected]) * pixels + pixel] =
            sorted[selected] <= median ? 1 : 2;
      else if (sorted[selected] <= median) low_end = max(low_end, candidate);
      else high_begin = min(high_begin, candidate);
    }
    indices[selected] = ~indices[selected];
  }
  if (individual_candidates) return;
  for (int i = 0; i < n; ++i) {
    if (i > low_end && i < high_begin) continue;
    const int marked = indices[static_cast<std::size_t>(i) * pixels + pixel];
    const int original = marked < 0 ? ~marked : marked;
    rejected[static_cast<std::size_t>(original) * pixels + pixel] = i <= low_end ? 1 : 2;
  }
}
__global__ void weighted_average(
    const double* samples, const double* weights, const std::uint8_t* accepted,
    double* output, std::uint32_t* coverage, double* weight_sum,
    int frames, std::size_t pixels) {
  const std::size_t pixel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= pixels) return;
  double sum = 0.0;
  double norm = 0.0;
  std::uint32_t count = 0;
  for (int frame = 0; frame < frames; ++frame) {
    const std::size_t index = static_cast<std::size_t>(frame) * pixels + pixel;
    if (accepted[index] && weights[frame] > 0.0) {
      sum += samples[index] * weights[frame];
      norm += weights[frame];
      ++count;
    }
  }
  output[pixel] = norm > 0.0 ? sum / norm : nan("");
  weight_sum[pixel] = norm;
  coverage[pixel] = count;
}
}
