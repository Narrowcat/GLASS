#pragma once
#include "wbpp_warp.hpp"
#include "wbpp_final_integration.hpp"
#include "wbpp_masters.hpp"
#include "wbpp_real.cuh"
namespace s7_baseline_masters {
constexpr int capacity=64;
__device__ void sort(double* values, int n) {
  for (int i = 1; i < n; ++i) {
    const double x = values[i];
    int j = i;
    while (j > 0 && values[j - 1] > x) {
      values[j] = values[j - 1];
      --j;
    }
    values[j] = x;
  }
}
__device__ double median(const double* sorted, int n) {
  return n & 1 ? sorted[n / 2] : (sorted[n / 2 - 1] + sorted[n / 2]) * 0.5;
}
__device__ double sn(const double* values, int n) {
  if (n < 2) return 0.0;
  double inner[capacity], distances[capacity];
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) distances[j] = fabs(values[i] - values[j]);
    sort(distances, n);
    inner[i] = distances[n / 2];
  }
  sort(inner, n);
  const double corrections[10] = {0, 0, .743, 1.851, .954, 1.351, .993, 1.198, 1.005, 1.131};
  const double correction = n < 10 ? corrections[n] : (n & 1 ? n / (n - .9) : 1.0);
  return 1.1926 * correction * inner[(n - 1) / 2];
}
__device__ double deviation(const double* data, int n, double mean) {
  double sum = 0.0, residual = 0.0;
  for (int i = 0; i < n; ++i) {
    const double d = data[i] - mean;
    sum += d * d;
    residual += d;
  }
  return sqrt(fmax(0.0, (sum - residual * residual / n) / (n - 1)));
}
__device__ bool winsorized(
    const double* samples, std::uint8_t* flags, int n,
    float sigma_low, float sigma_high, float cutoff) {
  double retained[capacity], work[capacity];
  for (int pass = 0; pass <= n; ++pass) {
    int count = 0;
    for (int i = 0; i < n; ++i) if (!flags[i]) retained[count++] = samples[i];
    if (count < 3) return true;
    sort(retained, count);
    // ImageIntegration's RejectionDataItem::value is Float32. Its median
    // expression adds the two central samples before conversion to double.
    // This boundary matters at real sigma-threshold decisions; generic PCL
    // WinsorizedSigmaClippingRejection instead takes a double-array median.
    double center = count & 1 ? retained[count / 2] :
        static_cast<double>(__fmul_rn(__fadd_rn(static_cast<float>(retained[count / 2 - 1]),
                                              static_cast<float>(retained[count / 2])), .5f));
    double scale = sn(retained, count);
    for (int i = 0; i < count; ++i) work[i] = retained[i];
    bool converged = false;
    for (int iteration = 0; iteration < 10000; ++iteration) {
      if (1.0 + scale == 1.0) { converged = true; break; }
      const double lower = center - 1.5 * scale, upper = center + 1.5 * scale;
      for (int i = 0; i < count; ++i) {
        if (work[i] < lower)
          work[i] = pass == 0 && work[i] <= center - cutoff * scale ? center : lower;
        else if (work[i] > upper)
          work[i] = pass == 0 && work[i] >= center + cutoff * scale ? center : upper;
      }
      double sum = 0.0;
      for (int i = 0; i < count; ++i) sum += work[i];
      center = sum / count;
      const double previous = scale;
      scale = 1.134 * deviation(work, count, center);
      if (iteration >= 1 && fabs(previous - scale) / previous < .0005) {
        converged = true;
        break;
      }
    }
    if (!converged) return false;
    if (1.0 + scale == 1.0) return true;
    bool changed = false;
    for (int i = 0; i < n; ++i) {
      if (flags[i]) continue;
      if ((center - samples[i]) / scale > sigma_low) { flags[i] = 1; changed = true; }
      else if ((samples[i] - center) / scale > sigma_high) { flags[i] = 2; changed = true; }
    }
    if (!changed) return true;
  }
  return false;
}
__device__ void esd(
    const double* samples, std::uint8_t* flags, int n,
    const double* thresholds, int iterations) {
  double ordered[capacity];
  int indices[capacity];
  for (int i = 0; i < n; ++i) {
    int j = i;
    while (j > 0 && ordered[j - 1] > samples[i]) {
      ordered[j] = ordered[j - 1]; indices[j] = indices[j - 1]; --j;
    }
    ordered[j] = samples[i]; indices[j] = i;
  }
  const double middle = median(ordered, n);
  for (int step = 0; step < iterations; ++step) {
    const int remaining = n - step;
    double sum = 0.0;
    for (int i = 0; i < n; ++i) if (indices[i] >= 0) sum += ordered[i];
    const double mean = sum / remaining;
    double squared = 0.0, residual = 0.0;
    for (int i = 0; i < n; ++i) if (indices[i] >= 0) {
      const double d = ordered[i] - mean; squared += d * d; residual += d;
    }
    const double sigma = sqrt(fmax(0.0,
        (squared - residual * residual / remaining) / (remaining - 1)));
    if (1.0 + sigma == 1.0) break;
    int selected = -1;
    double statistic = -1.0;
    for (int i = 0; i < n; ++i) if (indices[i] >= 0) {
      const double d = fabs(ordered[i] - mean) / sigma;
      if (d > statistic) { selected = i; statistic = d; }
    }
    if (statistic > thresholds[step]) flags[indices[selected]] = ordered[selected] <= middle ? 1 : 2;
    indices[selected] = -1;
  }
}
__global__ void set_location(
    const float* sorted, std::size_t n, double* locations,
    std::uint64_t* counts, int frame) {
  locations[frame] = n & 1 ? static_cast<double>(sorted[n / 2]) :
      (static_cast<double>(sorted[n / 2 - 1]) + sorted[n / 2]) * 0.5;
  counts[frame] = n;
}
__global__ void set_scales(double* scales, const double* locations, int count, bool flat) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) scales[i] = flat ? locations[0] / locations[i] : 1.0;
}
__global__ void combine(
    const float* frames, float* output, std::uint32_t* low, std::uint32_t* high,
    std::uint32_t* coverage, const double* scales, const double* thresholds,
    int iterations, int count, std::size_t pixels, WbppMasterOptions options,
    unsigned int* failures) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= pixels) return;
  double samples[capacity];
  std::uint8_t flags[capacity];
  for (int i = 0; i < count; ++i) {
    // II uses separate output/rejection buffers with the same ratio for these
    // two normalization modes; both are rounded to Float32 before rejection.
    samples[i] = static_cast<float>(static_cast<double>(frames[static_cast<std::size_t>(i) * pixels + p]) * scales[i]);
    flags[i] = 0;
  }
  if (options.rejection == 1 && !winsorized(samples, flags, count,
      options.sigma_low, options.sigma_high, options.winsorization_cutoff)) atomicAdd(failures, 1U);
  if (options.rejection == 2) esd(samples, flags, count, thresholds, iterations);
  double sum = 0.0;
  std::uint32_t lo = 0, hi = 0, accepted = 0;
  for (int i = 0; i < count; ++i) {
    lo += flags[i] == 1; hi += flags[i] == 2;
    if (!flags[i]) { sum += samples[i]; ++accepted; }
  }
  if (accepted) sum /= accepted;
  else { sort(samples, count); sum = median(samples, count); }
  output[p] = fminf(1.0f, fmaxf(0.0f, static_cast<float>(sum)));
  low[p] = lo; high[p] = hi; coverage[p] = accepted;
}
__global__ void prepare_streamed(const float* frames, const float* bias, const float* dark,
    double* samples, const double* scales, int count, std::size_t pixels, bool calibrate,
    bool round_samples) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= pixels * count) return;
  const std::size_t p = i % pixels;
  float value = frames[i];
  if (calibrate) {
    if (bias && dark) value = __fsub_rn(value, __fadd_rn(bias[p], dark[p]));
    else if (bias) value = __fsub_rn(value, bias[p]);
    else if (dark) value = __fsub_rn(value, dark[p]);
    value = fminf(1.f, fmaxf(0.f, __fadd_rn(value, 0.f)));
  }
  const double normalized = static_cast<double>(value) * scales[i / pixels];
  // ImageIntegration's second MapIntegrationEngine pass (large-scale
  // rejection enabled) retains its normalized samples in double precision.
  samples[i] = round_samples ? static_cast<double>(static_cast<float>(normalized)) : normalized;
}
__device__ void insert_strided(double* scratch, std::size_t pixels, std::size_t p,
                              int n, double value) {
  int j = n;
  while (j && scratch[static_cast<std::size_t>(j - 1) * pixels + p] > value) {
    scratch[static_cast<std::size_t>(j) * pixels + p] =
        scratch[static_cast<std::size_t>(j - 1) * pixels + p];
    --j;
  }
  scratch[static_cast<std::size_t>(j) * pixels + p] = value;
}
__device__ double combination_median(const double* scratch, std::size_t pixels,
                                    std::size_t p, int n, bool float_median) {
  if (n & 1) return scratch[static_cast<std::size_t>(n / 2) * pixels + p];
  if (!float_median) return (scratch[static_cast<std::size_t>(n / 2 - 1) * pixels + p] +
                            scratch[static_cast<std::size_t>(n / 2) * pixels + p]) * .5;
  // II's accepted-sample buffer is Float32, including the addition before
  // multiplication by the double literal 0.5. Preserve the rounding boundary.
  return static_cast<double>(__fadd_rn(
      static_cast<float>(scratch[static_cast<std::size_t>(n / 2 - 1) * pixels + p]),
      static_cast<float>(scratch[static_cast<std::size_t>(n / 2) * pixels + p]))) * .5;
}
__global__ void combine_streamed(const double* samples, const std::uint8_t* flags,
    double* scratch, float* output, std::uint32_t* low, std::uint32_t* high,
    std::uint32_t* coverage, int count, std::size_t pixels, int combination, bool float_median) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= pixels) return;
  std::uint32_t lo = 0, hi = 0, n = 0;
  double value = combination == 2 ? INFINITY : combination == 3 ? -INFINITY : 0.0;
  for (int i = 0; i < count; ++i) {
    const std::size_t j = static_cast<std::size_t>(i) * pixels + p;
    const unsigned int flag = flags[j];
    lo += (flag & 1) != 0; hi += (flag & 2) != 0;
    if (!flag) {
      const double sample = samples[j];
      if (combination == 0) value += sample;
      else if (combination == 1) insert_strided(scratch, pixels, p, n, sample);
      else if (combination == 2) value = fmin(value, sample);
      else value = fmax(value, sample);
      ++n;
    }
  }
  if (!n) {
    for (int i = 0; i < count; ++i)
      insert_strided(scratch, pixels, p, i, samples[static_cast<std::size_t>(i) * pixels + p]);
    value = combination_median(scratch, pixels, p, count, float_median);
  } else if (combination == 0) value /= n;
  else if (combination == 1) value = combination_median(scratch, pixels, p, n, float_median);
  output[p] = fminf(1.f, fmaxf(0.f, static_cast<float>(value)));
  low[p] = lo; high[p] = hi; coverage[p] = n;
}
}
