#include "wbpp_final_integration_expanded.hpp"
#include "wbpp_real.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>

namespace {
void check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
unsigned blocks(std::size_t count) { return static_cast<unsigned>((count + 255) / 256); }
__device__ void increment(std::uint64_t* count) {
  atomicAdd(reinterpret_cast<unsigned long long*>(count), 1ULL);
}
template<class Real>
__global__ void prepare(const float* raw, double* values, std::uint8_t* valid,
                        const double* pedestals, int frames, std::size_t pixels, WbppFinalCounts* counts, bool pedestal_dn16) {
  using namespace glass_real;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(frames) * pixels) return;
  if (!isfinite_(raw[i])) increment(&counts->invalid_input);
  if (raw[i] < 0) increment(&counts->clipped_low);
  if (raw[i] > 1) increment(&counts->clipped_high);
  const float bounded = fminf(1.f, fmaxf(0.f, raw[i]));
  // Current incremental II reader (RVA 0x7f5ec) fuses original DN16 times the
  // reciprocal conversion with Double subtraction, then stores Float32.
  // Already-normalized lower-level inputs retain their explicit subtraction.
  const float value = pedestals ? static_cast<float>(pedestal_dn16 ?
      fma_rn(-Real(pedestals[i / pixels]), Real(1.0) / Real(65535.0), Real(bounded)) :
      Real(bounded) - Real(pedestals[i / pixels])) : bounded;
  values[i] = value;
  valid[i] = value > 0;
}
__global__ void shift_rows(double* samples, const std::uint8_t* valid,
                           int frames, int width, std::size_t pixels) {
  __shared__ float minima[256];
  const std::size_t row = blockIdx.x, population = static_cast<std::size_t>(frames) * width;
  float minimum = 0;
  for (std::size_t k = threadIdx.x; k < population; k += 256) {
    const std::size_t i = (k / width) * pixels + row * width + k % width;
    if (valid[i]) minimum = fminf(minimum, static_cast<float>(samples[i]));
  }
  minima[threadIdx.x] = minimum;
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (threadIdx.x < stride) minima[threadIdx.x] = fminf(minima[threadIdx.x], minima[threadIdx.x + stride]);
    __syncthreads();
  }
  if (minima[0] < 0) for (std::size_t k = threadIdx.x; k < population; k += 256) {
    const std::size_t i = (k / width) * pixels + row * width + k % width;
    if (valid[i]) samples[i] = __fsub_rn(static_cast<float>(samples[i]), minima[0]);
  }
}
template<class Real>
__global__ void global_normalize(const double* raw, double* output, const double* statistics,
                                 int frames, std::size_t pixels, bool rejection, bool double_output) {
  using namespace glass_real;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(frames) * pixels) return;
  const int frame = static_cast<int>(i / pixels);
  if (Real(raw[i]) == 0 || (rejection && frame == 0)) { output[i] = to_double(Real(raw[i])); return; }
  const double* s = statistics + frame * 6;
  const Real scale = (Real(statistics[3]) / Real(s[3]) + Real(statistics[4]) / Real(s[4])) * Real(.5);
  const Real value = fma_rn(Real(raw[i]) - Real(s[0]), scale, Real(statistics[0]));
  output[i] = to_double(double_output ? value : Real(static_cast<float>(value)));
}
__global__ void normalization_finish(const double* raw, double* normalized, std::size_t count,
                                     bool double_output, WbppFinalCounts* counts) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const double value = raw[i] == 0 ? 0 : double_output ? normalized[i] : static_cast<float>(normalized[i]);
  normalized[i] = value;
  if (!isfinite(value)) increment(&counts->invalid_normalized);
  if (value < 0) increment(&counts->negative_normalized);
}
__device__ void insert(double* sorted, int count, std::size_t stride, double value) {
  int position = count;
  while (position && sorted[static_cast<std::size_t>(position - 1) * stride] > value) {
    sorted[static_cast<std::size_t>(position) * stride] = sorted[static_cast<std::size_t>(position - 1) * stride];
    --position;
  }
  sorted[static_cast<std::size_t>(position) * stride] = value;
}
template<class Real>
__device__ float median(const double* sorted, int count, std::size_t stride, bool double_output) {
  using namespace glass_real;
  if (double_output) {
    const Real upper = Real(sorted[static_cast<std::size_t>(count / 2) * stride]);
    return static_cast<float>(count & 1 ? upper :
      (upper + Real(sorted[static_cast<std::size_t>(count / 2 - 1) * stride])) * Real(.5));
  }
  const float upper = static_cast<float>(Real(sorted[static_cast<std::size_t>(count / 2) * stride]));
  return count & 1 ? upper : __fmul_rn(__fadd_rn(upper,
      static_cast<float>(Real(sorted[static_cast<std::size_t>(count / 2 - 1) * stride]))), .5f);
}
template<class Real>
__global__ void combine(const double* normalized, const double* weights,
                        const std::uint8_t* valid, const std::uint8_t* rejected,
                        double* scratch, float* output, std::uint32_t* coverage,
                        float* low, float* high, int frames, std::size_t pixels,
                        int combination, bool weighted, bool double_output, WbppFinalCounts* counts) {
  using namespace glass_real;
  const std::size_t pixel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= pixels) return;
  int low_count = 0, high_count = 0, eligible = 0, contributors = 0;
  Real sum = 0, denominator = 0;
  double* sorted = scratch + pixel;
  for (int frame = 0; frame < frames; ++frame) {
    const std::size_t i = static_cast<std::size_t>(frame) * pixels + pixel;
    if (!valid[i]) { ++low_count; increment(&counts->range_low); }
    if (rejected[i] & 1) { if (valid[i]) ++low_count; increment(&counts->statistical_low); }
    if (rejected[i] & 2) { ++high_count; increment(&counts->statistical_high); }
    if (!valid[i] || rejected[i]) continue;
    ++eligible;
    const Real value = normalized[i];
    if (combination == 0) {
      if (weighted && normalized[i] == 0) { increment(&counts->normalized_zero); continue; }
      const Real weight = weighted ? Real(weights[frame]) : Real(1.);
      sum += weight * value;
      denominator += weight;
    } else {
      insert(sorted, contributors, pixels, normalized[i]);
    }
    ++contributors;
  }
  coverage[pixel] = contributors;
  low[pixel] = static_cast<float>(Real(low_count) / frames);
  high[pixel] = static_cast<float>(Real(high_count) / frames);
  float value = 0;
  if (!eligible) {
    for (int frame = 0; frame < frames; ++frame)
      insert(sorted, frame, pixels, normalized[static_cast<std::size_t>(frame) * pixels + pixel]);
    value = median<Real>(sorted, frames, pixels, double_output);
    increment(&counts->fallback);
  } else if (!contributors) {
    increment(&counts->fallback);
  } else if (combination == 0) {
    value = static_cast<float>(sum / denominator);
  } else if (combination == 1) {
    value = median<Real>(sorted, contributors, pixels, double_output);
  } else {
    value = static_cast<float>(sorted[static_cast<std::size_t>(combination == 2 ? 0 : contributors - 1) * pixels]);
  }
  output[pixel] = value;
  if (!isfinite_(value)) increment(&counts->invalid_output);
}
__global__ void export_mask(const std::uint8_t* valid, const std::uint8_t* rejected,
                            std::uint8_t* flags, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) flags[i] = rejected[i] | (valid[i] ? 0 : 4);
}
__global__ void import_mask(const std::uint8_t* flags, std::uint8_t* rejected, std::size_t count) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) rejected[i] = flags[i] & 3;
}
__global__ void mask_side(const std::uint8_t* flags, std::uint8_t* side, std::size_t count, unsigned bit) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) side[i] = bool(flags[i] & bit);
}
__global__ void mask_union(std::uint8_t* flags, const std::uint8_t* support, std::size_t count, unsigned bit) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count && support[i]) flags[i] |= bit;
}
template<class Real>
__global__ void subtract_locations(double* statistics, const double* pedestals, int frames, bool dn16) {
  using namespace glass_real;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < frames) statistics[i * 6] = to_double(dn16 ?
      fma_rn(-Real(pedestals[i]), Real(1.0) / Real(65535.0), Real(statistics[i * 6])) : Real(statistics[i * 6]) - Real(pedestals[i]));
}
template<class Real>
__global__ void metadata_values(const double* statistics, const double* weights,
                                 const double* pedestals, double* output, int frames, bool dn16) {
  using namespace glass_real;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= frames) return;
  double* row = output + i * 5;
  row[0] = to_double(Real(statistics[i * 6]));
  row[1] = to_double(Real(statistics[0]));
  row[2] = to_double((Real(statistics[3]) / Real(statistics[i * 6 + 3]) +
            Real(statistics[4]) / Real(statistics[i * 6 + 4])) * Real(.5));
  row[3] = to_double(pedestals ? (dn16 ? Real(pedestals[i]) * (Real(1.0) / Real(65535.0)) : Real(pedestals[i])) : 0);
  row[4] = to_double(Real(weights[i]) / Real(weights[0]));
}
template<class Real>
__global__ void diagnostic_values(const double* statistics, double low_arg, double high_arg, double* result) {
  using namespace glass_real;
  const Real low(low_arg), high(high_arg);
  const Real scale_low = Real(statistics[3]), scale_high = Real(statistics[4]);
  result[0] = to_double(Real(.991) * (scale_low == 0 ? scale_high : scale_high == 0 ? scale_low :
                      fma_rn(scale_high, Real(.5), scale_low * Real(.5))));
  result[1] = to_double(low == 0 ? high : high == 0 ? low : fma_rn(high, Real(.5), low * Real(.5)));
}
template<class Real>
__global__ void weight_values(const double* raw, double* normalized, std::uint8_t* selected,
                               const double* pedestals, double* normalized_pedestals,
                               int frames, double min_weight, bool dn16) {
  using namespace glass_real;
  Real maximum = 0;
  for (int i = 0; i < frames; ++i) maximum = max_(maximum, Real(raw[i]));
  const Real inverse = Real(1.0) / maximum;
  for (int i = 0; i < frames; ++i) {
    // Current II optimizes its common divisor to one reciprocal followed by
    // multiplication. XDRZ stores this same m_weights vector divided by ref.
    const Real value = Real(raw[i]) * inverse;
    normalized[i] = to_double(value);
    selected[i] = isfinite_(value) && value > 0 && to_double(value) >= min_weight;
    normalized_pedestals[i] = to_double(dn16 ? Real(pedestals[i]) * (Real(1.0) / Real(65535.0)) : Real(pedestals[i]));
  }
}
}

void glass_wbpp_final_prepare_expanded(const float* raw, double* values, std::uint8_t* valid,
    const double* pedestals, int frames, std::size_t pixels, WbppFinalCounts* counts, bool pedestal_dn16) {
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    prepare<Real><<<blocks(static_cast<std::size_t>(frames) * pixels), 256>>>(raw, values, valid, pedestals, frames, pixels, counts, pedestal_dn16);
  });
  check(cudaGetLastError());
}
void glass_wbpp_final_shift_rows(double* samples, const std::uint8_t* valid, int frames, int width, std::size_t pixels) {
  shift_rows<<<static_cast<unsigned>(pixels / width), 256>>>(samples, valid, frames, width, pixels);
  check(cudaGetLastError());
}
void glass_wbpp_final_global_normalize(const double* raw, double* output, const double* statistics,
    int frames, std::size_t pixels, bool rejection, bool double_output) {
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    global_normalize<Real><<<blocks(static_cast<std::size_t>(frames) * pixels), 256>>>(raw, output, statistics, frames, pixels, rejection, double_output);
  });
  check(cudaGetLastError());
}
void glass_wbpp_final_normalization_finish(const double* raw, double* normalized, std::size_t count,
    bool double_output, WbppFinalCounts* counts) {
  normalization_finish<<<blocks(count), 256>>>(raw, normalized, count, double_output, counts);
  check(cudaGetLastError());
}
void glass_wbpp_final_combine_expanded(const double* normalized, const double* weights,
    const std::uint8_t* valid, const std::uint8_t* rejected, double* scratch,
    float* output, std::uint32_t* coverage, float* low, float* high,
    int frames, std::size_t pixels, int combination, bool weighted, bool double_output, WbppFinalCounts* counts) {
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    combine<Real><<<blocks(pixels), 256>>>(normalized, weights, valid, rejected, scratch, output, coverage,
                                 low, high, frames, pixels, combination, weighted, double_output, counts);
  });
  check(cudaGetLastError());
}
void glass_wbpp_final_mask_export(const std::uint8_t* valid, const std::uint8_t* rejected, std::uint8_t* flags, std::size_t count) {
  export_mask<<<blocks(count), 256>>>(valid, rejected, flags, count); check(cudaGetLastError());
}
void glass_wbpp_final_mask_import(const std::uint8_t* flags, std::uint8_t* rejected, std::size_t count) {
  import_mask<<<blocks(count), 256>>>(flags, rejected, count); check(cudaGetLastError());
}
void glass_wbpp_final_mask_side(const std::uint8_t* flags, std::uint8_t* side, std::size_t count, unsigned bit) {
  mask_side<<<blocks(count), 256>>>(flags, side, count, bit); check(cudaGetLastError());
}
void glass_wbpp_final_mask_union(std::uint8_t* flags, const std::uint8_t* support, std::size_t count, unsigned bit) {
  mask_union<<<blocks(count), 256>>>(flags, support, count, bit); check(cudaGetLastError());
}
void glass_wbpp_final_metadata(double* statistics, const double* weights,
    const double* pedestals, double* metadata, int frames, bool pedestal_dn16) {
  if (pedestals) glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    subtract_locations<Real><<<blocks(frames), 256>>>(statistics, pedestals, frames, pedestal_dn16);
  });
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    metadata_values<Real><<<blocks(frames), 256>>>(statistics, weights, pedestals, metadata, frames, pedestal_dn16);
  });
  check(cudaGetLastError());
}
void glass_wbpp_final_weights(const double* raw_weights, double* normalized_weights,
    std::uint8_t* selected, const double* pedestals, double* normalized_pedestals,
    int frames, double min_weight, bool pedestal_dn16) {
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    weight_values<Real><<<1, 1>>>(raw_weights, normalized_weights, selected, pedestals,
                          normalized_pedestals, frames, min_weight, pedestal_dn16);
  });
  check(cudaGetLastError());
}
void glass_wbpp_final_diagnostic_scalars(const double* statistics,
    double noise_scale_low, double noise_scale_high, double* result) {
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    diagnostic_values<Real><<<1, 1>>>(statistics, noise_scale_low, noise_scale_high, result);
  });
  check(cudaGetLastError());
}
