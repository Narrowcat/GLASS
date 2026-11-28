#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

// Standalone scientific CUDA helpers. Samples are compacted eligible Float32
// rejection-buffer values promoted exactly to double, in original frame order.
// Caller owns validity, normalization, negative-row shifts and group-level Auto
// selection. Flags are written in input order: bit1 low / bit2 high rejection.
namespace s7_baseline_rejection {

template<int Capacity>
__device__ inline void sort(double* values, int count) {
  for (int i = 1; i < count; ++i) {
    const double value = values[i];
    int position = i;
    while (position > 0 && values[position - 1] > value) {
      values[position] = values[position - 1];
      --position;
    }
    values[position] = value;
  }
}

__device__ inline double sample_median(const double* sorted, int count) {
  if (count < 2) return count ? sorted[0] : 0.0;
  if (count & 1) return sorted[count / 2];
  // RejectionDataItem::value is float. Native II adds before promoting the
  // result, unlike the generic PCL helper operating on a double vector.
  return static_cast<double>(__fmul_rn(__fadd_rn(
      static_cast<float>(sorted[count / 2 - 1]),
      static_cast<float>(sorted[count / 2])), .5f));
}

template<int Capacity>
__device__ inline double sn_scale(const double* samples, int count) {
  if (count < 2) return 0.0;
  double inner[Capacity], distances[Capacity];
  for (int i = 0; i < count; ++i) {
    for (int j = 0; j < count; ++j) distances[j] = fabs(samples[i] - samples[j]);
    sort<Capacity>(distances, count);
    inner[i] = distances[count / 2];
  }
  sort<Capacity>(inner, count);
  const double finite_sample[10] = {0, 0, .743, 1.851, .954, 1.351, .993, 1.198, 1.005, 1.131};
  const double correction = count < 10 ? finite_sample[count] :
      (count & 1 ? count / (count - .9) : 1.0);
  return 1.1926 * correction * inner[(count - 1) / 2];
}

__device__ inline double sample_deviation(const double* data, int count, double mean) {
  double squared = 0.0, residual = 0.0;
  for (int i = 0; i < count; ++i) {
    const double difference = data[i] - mean;
    squared += difference * difference;
    residual += difference;
  }
  return sqrt(fmax(0.0, (squared - residual * residual / count) / (count - 1)));
}

template<int Capacity>
__device__ inline bool percentile(
    const double* samples, std::uint8_t* flags, int count,
    float low = .2f, float high = .1f, bool clip_low = true, bool clip_high = true) {
  static_assert(Capacity > 0, "rejection capacity must be positive");
  if (count < 0 || count > Capacity || !isfinite(low) || !isfinite(high) ||
      low < 0 || high < 0) return false;
  double ordered[Capacity];
  int indices[Capacity];
  for (int i = 0; i < count; ++i) {
    flags[i] = 0;
    int position = i;
    while (position > 0 && ordered[position - 1] > samples[i]) {
      ordered[position] = ordered[position - 1];
      indices[position] = indices[position - 1];
      --position;
    }
    ordered[position] = samples[i]; indices[position] = i;
  }
  if (count < 2) return true;
  const double center = sample_median(ordered, count);
  if (1.0 + center == 1.0) return true;
  // One pass relative to the original median, not a fraction of sorted ranks
  // and not iterative sigma clipping. Preserve native tail stopping order.
  if (clip_low) for (int i = 0; i < count; ++i) {
    if ((center - ordered[i]) / center <= low) break;
    flags[indices[i]] |= 1;
  }
  if (clip_high) for (int i = count - 1; i >= 0; --i) {
    if ((ordered[i] - center) / center <= high) break;
    flags[indices[i]] |= 2;
  }
  return true;
}

template<int Capacity>
__device__ inline bool winsorized(
    const double* samples, std::uint8_t* flags, int count,
    float sigma_low = 4.0f, float sigma_high = 3.0f, float cutoff = 5.0f,
    bool clip_low = true, bool clip_high = true) {
  static_assert(Capacity > 0, "rejection capacity must be positive");
  if (count < 0 || count > Capacity || !isfinite(sigma_low) || !isfinite(sigma_high) ||
      !isfinite(cutoff) || sigma_low < 0 || sigma_high < 0 || cutoff < 1) return false;
  for (int i = 0; i < count; ++i) flags[i] = 0;
  double retained[Capacity], work[Capacity];
  for (int pass = 0; pass <= count; ++pass) {
    int remaining = 0;
    for (int i = 0; i < count; ++i) if (!flags[i]) retained[remaining++] = samples[i];
    if (remaining < 3) return true;
    sort<Capacity>(retained, remaining);
    double center = sample_median(retained, remaining);
    double sigma = sn_scale<Capacity>(retained, remaining);
    for (int i = 0; i < remaining; ++i) work[i] = retained[i];
    bool converged = false;
    for (int iteration = 0; iteration < 10000; ++iteration) {
      if (1.0 + sigma == 1.0) { converged = true; break; }
      const double lower = center - 1.5 * sigma, upper = center + 1.5 * sigma;
      for (int i = 0; i < remaining; ++i) {
        if (work[i] < lower)
          work[i] = pass == 0 && work[i] <= center - cutoff * sigma ? center : lower;
        else if (work[i] > upper)
          work[i] = pass == 0 && work[i] >= center + cutoff * sigma ? center : upper;
      }
      double sum = 0.0;
      for (int i = 0; i < remaining; ++i) sum += work[i];
      center = sum / remaining;
      const double previous = sigma;
      sigma = 1.134 * sample_deviation(work, remaining, center);
      if (iteration >= 1 && fabs(previous - sigma) / previous < .0005) {
        converged = true; break;
      }
    }
    if (!converged) return false;
    if (1.0 + sigma == 1.0) return true;
    bool changed = false;
    for (int i = 0; i < count; ++i) {
      if (flags[i]) continue;
      if (clip_low && (center - samples[i]) / sigma > sigma_low) {
        flags[i] = 1; changed = true;
      } else if (clip_high && (samples[i] - center) / sigma > sigma_high) {
        flags[i] = 2; changed = true;
      }
    }
    if (!changed) return true;
  }
  return false;
}

}  // namespace s7_baseline_rejection
