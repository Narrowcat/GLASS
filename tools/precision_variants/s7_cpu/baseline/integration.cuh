#pragma once
#include "wbpp_warp.hpp"
#include "wbpp_final_integration.hpp"
#include "wbpp_masters.hpp"
#include "wbpp_real.cuh"
namespace s7_baseline_integration {
__device__ void increment(std::uint64_t* value) {
  atomicAdd(reinterpret_cast<unsigned long long*>(value), 1ULL);
}
__device__ double strided_median(const double* p, int n, std::size_t stride) {
  const float upper = static_cast<float>(p[static_cast<std::size_t>(n / 2) * stride]);
  return n & 1 ? upper : __fmul_rn(__fadd_rn(upper,
      static_cast<float>(p[static_cast<std::size_t>(n / 2 - 1) * stride])), .5f);
}
__device__ double strided_deviation(const double* p, int n, std::size_t stride, double center) {
  double square = 0, residual = 0;
  for (int i = 0; i < n; ++i) {
    const double d = p[static_cast<std::size_t>(i) * stride] - center;
    square += d * d;
    residual += d;
  }
  return sqrt(fmax(0.0, (square - residual * residual / n) / (n - 1)));
}
__device__ double strided_mean(const double* p, int n, std::size_t stride) {
  double sum = 0;
  for (int i = 0; i < n; ++i) sum += p[static_cast<std::size_t>(i) * stride];
  return sum / n;
}
__device__ int compact_rejection(double* sorted, int* ids, const std::uint8_t* flags,
                                int count, std::size_t stride) {
  int remaining = 0;
  for (int i = 0; i < count; ++i) {
    const std::size_t j = static_cast<std::size_t>(i) * stride;
    if (!flags[static_cast<std::size_t>(ids[j]) * stride]) {
      sorted[static_cast<std::size_t>(remaining) * stride] = sorted[j];
      ids[static_cast<std::size_t>(remaining++) * stride] = ids[j];
    }
  }
  return remaining;
}
__device__ bool strided_winsorized(double* sorted, int* ids, std::uint8_t* flags,
                                   int count, std::size_t stride, double* work, double* scratch,
                                   const WbppRejectionOptions& o) {
  const int maximum_passes = count;
  for (int pass = 0; pass <= maximum_passes; ++pass) {
    if (count < 3) return true;
    double center = strided_median(sorted, count, stride);
    // Two rank selections per sample avoid frame-count-sized thread-local
    // arrays. All work matrices retain coalesced neighbouring-pixel access.
    for (int i = 0; i < count; ++i) {
      const double sample = sorted[static_cast<std::size_t>(i) * stride];
      for (int j = 0; j < count; ++j)
        scratch[static_cast<std::size_t>(j) * stride] = fabs(sample - sorted[static_cast<std::size_t>(j) * stride]);
      work[static_cast<std::size_t>(i) * stride] =
        s7_baseline_robust::select_rank(scratch, count, count / 2, stride);
    }
    const double finite_sample[10] = {0, 0, .743, 1.851, .954, 1.351, .993, 1.198, 1.005, 1.131};
    const double correction = count < 10 ? finite_sample[count] : count & 1 ? count / (count - .9) : 1.;
    double sigma = 1.1926 * correction * s7_baseline_robust::select_rank(work, count, (count - 1) / 2, stride);
    for (int i = 0; i < count; ++i) work[static_cast<std::size_t>(i) * stride] = sorted[static_cast<std::size_t>(i) * stride];
    bool converged = false;
    for (int iteration = 0; iteration < 10000; ++iteration) {
      if (1 + sigma == 1) { converged = true; break; }
      const double lo = center - 1.5 * sigma, hi = center + 1.5 * sigma;
      for (int i = 0; i < count; ++i) {
        double& value = work[static_cast<std::size_t>(i) * stride];
        if (value < lo) value = pass == 0 && value <= center - o.winsorization_cutoff * sigma ? center : lo;
        else if (value > hi) value = pass == 0 && value >= center + o.winsorization_cutoff * sigma ? center : hi;
      }
      center = strided_mean(work, count, stride);
      const double previous = sigma;
      sigma = 1.134 * strided_deviation(work, count, stride, center);
      if (iteration >= 1 && fabs(previous - sigma) / previous < .0005) { converged = true; break; }
    }
    if (!converged) return false;
    if (1 + sigma == 1) return true;
    bool changed = false;
    for (int i = 0; i < count; ++i) {
      const std::size_t k = static_cast<std::size_t>(i) * stride;
      if (o.clip_low && (center - sorted[k]) / sigma > o.sigma_low) {
        flags[static_cast<std::size_t>(ids[k]) * stride] = 1; changed = true;
      } else if (o.clip_high && (sorted[k] - center) / sigma > o.sigma_high) {
        flags[static_cast<std::size_t>(ids[k]) * stride] = 2; changed = true;
      }
    }
    if (!changed) return true;
    count = compact_rejection(sorted, ids, flags, count, stride);
    // Every pass removes at least one value; the original count bounds passes.
  }
  return false;
}
__global__ void generic_rejection(const double* samples, const std::uint8_t* valid,
                                  std::uint8_t* flags, int frames, std::size_t pixels,
                                  WbppRejectionOptions o, WbppRejectionWorkspace w) {
  const std::size_t pixel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= pixels) return;
  double* sorted = w.sorted + pixel;
  int* ids = w.indices + pixel;
  std::uint8_t* out = flags + pixel;
  int count = 0;
  if (w.slope) w.slope[pixel] = 0;
  for (int frame = 0; frame < frames; ++frame) {
    const std::size_t k = static_cast<std::size_t>(frame) * pixels;
    out[k] = 0;
    if (valid && !valid[k + pixel]) continue;
    const double value = samples[k + pixel];
    int pos = count;
    while (pos && sorted[static_cast<std::size_t>(pos - 1) * pixels] > value) {
      sorted[static_cast<std::size_t>(pos) * pixels] = sorted[static_cast<std::size_t>(pos - 1) * pixels];
      ids[static_cast<std::size_t>(pos) * pixels] = ids[static_cast<std::size_t>(pos - 1) * pixels];
      --pos;
    }
    sorted[static_cast<std::size_t>(pos) * pixels] = value;
    ids[static_cast<std::size_t>(pos) * pixels] = frame;
    ++count;
  }
  if (count < 2 || o.method == WbppRejectionMethod::None) return;
  bool ok = true;
  if (o.method == WbppRejectionMethod::Percentile) {
    const double center = strided_median(sorted, count, pixels);
    if (1 + center != 1) for (int i = 0; i < count; ++i) {
      const std::size_t k = static_cast<std::size_t>(i) * pixels;
      if (o.clip_low && (center - sorted[k]) / center > o.percentile_low)
        out[static_cast<std::size_t>(ids[k]) * pixels] |= 1;
      if (o.clip_high && (sorted[k] - center) / center > o.percentile_high)
        out[static_cast<std::size_t>(ids[k]) * pixels] |= 2;
    }
  } else if (o.method == WbppRejectionMethod::Sigma) {
    while (count >= 3) {
      const double sigma = strided_deviation(sorted, count, pixels, strided_mean(sorted, count, pixels));
      if (1 + sigma == 1) break;
      const double center = strided_median(sorted, count, pixels);
      for (int i = 0; i < count; ++i) {
        const std::size_t k = static_cast<std::size_t>(i) * pixels;
        if (o.clip_low && (center - sorted[k]) / sigma > o.sigma_low)
          out[static_cast<std::size_t>(ids[k]) * pixels] |= 1;
        if (o.clip_high && (sorted[k] - center) / sigma > o.sigma_high)
          out[static_cast<std::size_t>(ids[k]) * pixels] |= 2;
      }
      const int remaining = compact_rejection(sorted, ids, out, count, pixels);
      if (remaining == count) break;
      count = remaining;
    }
  } else if (o.method == WbppRejectionMethod::Winsorized) {
    ok = strided_winsorized(sorted, ids, out, count, pixels, w.scratch0 + pixel, w.scratch1 + pixel, o);
  } else if (o.method == WbppRejectionMethod::LinearFit) {
    float slope = 0;
    ok = s7_baseline_robust::linear_fit(sorted, ids, out, count, pixels,
        w.scratch0 + pixel, w.scratch1 + pixel, o.linear_fit_low, o.linear_fit_high,
        o.clip_low, o.clip_high, &slope);
    if (w.slope) w.slope[pixel] = slope;
  } else if (o.method == WbppRejectionMethod::RCR) {
    ok = s7_baseline_robust::rcr(sorted, ids, out, count, pixels,
        w.scratch0 + pixel, w.scratch1 + pixel, o.rcr_limit, o.clip_low, o.clip_high);
  }
  if (!ok && w.failures) increment(w.failures);
}
__global__ void small_rejection(const double* samples, const std::uint8_t* valid,
                                std::uint8_t* rejected, int frames, std::size_t pixels,
                                int mode, float low, float high, float sigma_low, float sigma_high,
                                WbppFinalCounts* counts) {
  const std::size_t pixel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= pixels) return;
  double values[64]; std::uint8_t flags[64]; int indices[64], count = 0;
  for (int frame = 0; frame < frames; ++frame) {
    const std::size_t k = static_cast<std::size_t>(frame) * pixels + pixel;
    rejected[k] = 0;
    if (valid[k]) { values[count] = samples[k]; indices[count] = frame; ++count; }
  }
  const bool ok = mode == 2 ? s7_baseline_rejection::percentile<64>(values, flags, count, low, high) :
    s7_baseline_rejection::winsorized<64>(values, flags, count, sigma_low, sigma_high, 5.0f);
  if (!ok) { increment(&counts->rejection_failures); return; }
  for (int i = 0; i < count; ++i) rejected[static_cast<std::size_t>(indices[i]) * pixels + pixel] = flags[i];
}
template<class T> __device__ double median(const T* sorted, std::size_t n) {
  if (!n) return 0;
  return n & 1 ? double(sorted[n / 2]) : (double(sorted[n / 2 - 1]) + double(sorted[n / 2])) * .5;
}
__global__ void reference_centers(const float* sorted, std::size_t n, double* statistics) {
  const double center = median(sorted, n);
  std::size_t left = 0, right = n;
  while (left < right) {
    const std::size_t middle = (left + right) / 2;
    if (double(sorted[middle]) <= center) left = middle + 1;
    else right = middle;
  }
  statistics[0] = center;
  statistics[1] = left ? center - median(sorted, left) : 0;
  statistics[2] = left < n ? median(sorted + left, n - left) - center : 0;
  statistics[5] = static_cast<double>(n);
}
__global__ void reference_deviations(const float* sorted, double* deviations,
                                     std::size_t n, const double* statistics) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) deviations[i] = fabs(double(sorted[i]) - statistics[0]);
}
__global__ void reference_mad_fallback(const double* deviations, std::size_t n, double* statistics) {
  if (1.0 + statistics[1] == 1.0 || 1.0 + statistics[2] == 1.0)
    statistics[1] = statistics[2] = median(deviations, n);
}
__global__ void reference_finish(const double* rows, int height, double* statistics) {
  double sum[6] = {}, error[6] = {};
  for (int y = 0; y < height; ++y) for (int j = 0; j < 6; ++j) {
    const double term = rows[static_cast<std::size_t>(y) * 6 + j] - error[j];
    const double next = sum[j] + term;
    error[j] = (next - sum[j]) - term;
    sum[j] = next;
  }
  for (int j = 0; j < 6; ++j) sum[j] -= error[j];
  for (int side = 0; side < 2; ++side) {
    const double denominator = sum[2 * side + 1] * sum[2 * side + 1];
    statistics[3 + side] = sum[4 + side] >= 2 && 1.0 + denominator != 1.0 ?
      sqrt(sum[4 + side] * sum[2 * side] / denominator) : 0;
  }
}
__global__ void reference_normalize(const double* raw, double* output, const double* stats,
                                    int frames, std::size_t pixels) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(frames) * pixels) return;
  const int frame = static_cast<int>(i / pixels);
  const double* s = stats + frame * 6;
  const double scale = (stats[3] / s[3] + stats[4] / s[4]) * .5;
  // Native compiler's affine FMA behavior is validated by the additive probe.
  output[i] = raw[i] == 0 ? 0 : static_cast<float>(__fma_rn(raw[i] - s[0], scale, stats[0]));
}
}
