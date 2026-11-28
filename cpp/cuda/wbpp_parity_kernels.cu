#include "wbpp_parity.hpp"
#include "wbpp_real.cuh"

#include <cuda_runtime.h>
#include <cuda/std/functional>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>

namespace {

// Cardinal cubic B-spline basis, evaluated from its symmetric definition.
__device__ double bspline(double distance) {
  const double a = fabs(distance);
  if (a < 1.0) return (4.0 + a * a * (3.0 * a - 6.0)) / 6.0;
  if (a < 2.0) {
    const double b = 2.0 - a;
    return b * b * b / 6.0;
  }
  return 0.0;
}

__device__ double surface(
    const double* grid, int width, int height, double x, double y) {
  const int base_x = static_cast<int>(x);
  const int base_y = static_cast<int>(y);
  double result = 0.0;
  for (int dy = -1; dy <= 2; ++dy) {
    const int row = max(0, min(height - 1, base_y + dy));
    double row_value = 0.0;
    for (int dx = -1; dx <= 2; ++dx) {
      // PCL's XY interpolation reflects the last horizontal tap when the
      // central column is at the right edge (rows use replication).
      const int column = base_x == width - 1 && dx == 2
          ? max(0, width - 2) : max(0, min(width - 1, base_x + dx));
      row_value += grid[static_cast<std::size_t>(row) * width + column] *
                   bspline(x - (base_x + dx));
    }
    result += row_value * bspline(y - (base_y + dy));
  }
  return result;
}

// Native ImageIntegration uses a separable row evaluator. Its installed
// AVX2/FMA arithmetic is captured explicitly here, rather than enabling
// contraction/reassociation for unrelated kernels. Independent native LN
// probes distinguish these operations from the generic XY evaluator above.
__device__ double ii_bspline(double distance) {
  const double a = fabs(distance);
  if (a < 1.0) return (4.0 - 6.0 * a * a + 3.0 * a * a * a) * (1.0 / 6.0);
  const double b = fmax(2.0 - a, 0.0);
  return b * b * b * (1.0 / 6.0);
}

__device__ double ii_surface(
    const double* grid, int width, int height, double x, double y) {
  const int base_x = static_cast<int>(x);
  const int base_y = static_cast<int>(y);
  double wx[4], wy[4], columns[4];
  for (int i = 0; i < 4; ++i) {
    wx[i] = ii_bspline(x - (base_x + i - 1));
    wy[i] = ii_bspline(y - (base_y + i - 1));
  }
  for (int dx = 0; dx < 4; ++dx) {
    const int column = base_x == width - 1 && dx == 3
        ? max(0, width - 2) : max(0, min(width - 1, base_x + dx - 1));
    int row = max(0, min(height - 1, base_y - 1));
    double value = grid[static_cast<std::size_t>(row) * width + column] * wy[0];
    for (int dy = 1; dy < 4; ++dy) {
      row = max(0, min(height - 1, base_y + dy - 1));
      value = fma(grid[static_cast<std::size_t>(row) * width + column], wy[dy], value);
    }
    columns[dx] = value;
  }
  return ((columns[3] * wx[3] + columns[2] * wx[2]) + columns[1] * wx[1]) +
         columns[0] * wx[0];
}

__global__ void apply_ln(
    const double* input, double* output, const double* scales, const double* offsets,
    int width, int height, int grid_width, int grid_height,
    int reference_width, int reference_height, int origin_x, int origin_y,
    double bias, double global_scale, double global_target, double global_reference,
    bool imageintegration_arithmetic) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t size = static_cast<std::size_t>(width) * height;
  if (i >= size) return;
  const int x = static_cast<int>(i % width) + origin_x;
  const int y = static_cast<int>(i / width) + origin_y;
  const double gx = (static_cast<double>(grid_width) / reference_width) * x;
  const double gy = (static_cast<double>(grid_height) / reference_height) * y;
  if (imageintegration_arithmetic) {
    const double a = ii_surface(scales, grid_width, grid_height, gx, gy);
    const double b = ii_surface(offsets, grid_width, grid_height, gx, gy);
    output[i] = fma(a * global_scale, input[i] - bias,
                    fma(b - global_target, global_scale, global_reference));
    return;
  }
  const double a = surface(scales, grid_width, grid_height, gx, gy);
  const double b = surface(offsets, grid_width, grid_height, gx, gy);
  output[i] = ((a * (input[i] - bias) + b) - global_target) *
              global_scale + global_reference;
}

// Each thread owns one pixel's sample population. Transposed scratch keeps
// accesses by adjacent pixel threads coalesced, even during sequential ESD.
// A negative index marks a candidate removed from the next iteration; ~index
// recovers its original input position for final tail-mask construction.
__global__ void shift_local_rejection_rows(
    double* samples, const std::uint8_t* valid, int frames,
    std::size_t pixels, int width) {
  __shared__ double minima[256];
  const std::size_t row = blockIdx.x;
  const std::size_t population = static_cast<std::size_t>(frames) * width;
  double minimum = 0.0;
  for (std::size_t i = threadIdx.x; i < population; i += blockDim.x) {
    const std::size_t position = (i / width) * pixels + row * width + i % width;
    if (valid[position]) minimum = fmin(minimum, samples[position]);
  }
  minima[threadIdx.x] = minimum;
  __syncthreads();
  for (int stride = 128; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      minima[threadIdx.x] = fmin(minima[threadIdx.x], minima[threadIdx.x + stride]);
    __syncthreads();
  }
  if (minima[0] >= 0) return;
  const float shift = static_cast<float>(minima[0]);
  for (std::size_t i = threadIdx.x; i < population; i += blockDim.x) {
    const std::size_t position = (i / width) * pixels + row * width + i % width;
    if (valid[position])
      samples[position] = static_cast<float>(samples[position]) - shift;
  }
}

template<class Real>
__global__ void esd_mask(
    const double* samples, const std::uint8_t* valid, std::uint8_t* rejected,
    double* sorted, int* indices, const double* thresholds, const int* iterations,
    int frames, std::size_t pixels, int threshold_stride, bool individual_candidates) {
  using namespace glass_real;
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
  const Real median = n % 2
      ? Real(sorted[static_cast<std::size_t>(n / 2) * pixels + pixel])
      : (Real(sorted[static_cast<std::size_t>(n / 2 - 1) * pixels + pixel]) +
         Real(sorted[static_cast<std::size_t>(n / 2) * pixels + pixel])) / Real(2.0);
  int low_end = -1;
  int high_begin = n;
  for (int step = 0; step < iterations[n]; ++step) {
    const int remaining = n - step;
    Real sum = Real(0.0);
    for (int i = 0; i < n; ++i) {
      const std::size_t k = static_cast<std::size_t>(i) * pixels + pixel;
      if (indices[k] >= 0) sum += Real(sorted[k]);
    }
    const Real mean = sum / remaining;
    Real squared = Real(0.0);
    Real residual_sum = Real(0.0);
    for (int i = 0; i < n; ++i) {
      const std::size_t k = static_cast<std::size_t>(i) * pixels + pixel;
      if (indices[k] < 0) continue;
      const Real delta = Real(sorted[k]) - mean;
      squared += delta * delta;
      residual_sum += delta;
    }
    const Real variance =
        (squared - residual_sum * residual_sum / remaining) / (remaining - 1);
    const Real sigma = sqrt_(max_(Real(0.0), variance));
    if (1.0 + to_double(sigma) == 1.0) break;
    Real statistic = -Real(1.0);
    int candidate = -1;
    for (int i = 0; i < n; ++i) {
      const std::size_t k = static_cast<std::size_t>(i) * pixels + pixel;
      if (indices[k] < 0) continue;
      const Real deviation = abs_(Real(sorted[k]) - mean) / sigma;
      if (deviation > statistic) {
        statistic = deviation;
        candidate = i;
      }
    }
    const std::size_t selected = static_cast<std::size_t>(candidate) * pixels + pixel;
    if (to_double(statistic) > thresholds[static_cast<std::size_t>(n) * threshold_stride + step]) {
      if (individual_candidates)
        rejected[static_cast<std::size_t>(indices[selected]) * pixels + pixel] =
            sorted[selected] <= to_double(median) ? 1 : 2;
      else if (sorted[selected] <= to_double(median)) low_end = max(low_end, candidate);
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

template<class Real>
__global__ void weighted_average(
    const double* samples, const double* weights, const std::uint8_t* accepted,
    double* output, std::uint32_t* coverage, double* weight_sum,
    int frames, std::size_t pixels) {
  using namespace glass_real;
  const std::size_t pixel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= pixels) return;
  Real sum = Real(0.0);
  Real norm = Real(0.0);
  std::uint32_t count = 0;
  for (int frame = 0; frame < frames; ++frame) {
    const std::size_t index = static_cast<std::size_t>(frame) * pixels + pixel;
    if (accepted[index] && weights[frame] > 0.0) {
      sum += Real(samples[index]) * Real(weights[frame]);
      norm += Real(weights[frame]);
      ++count;
    }
  }
  output[pixel] = to_double(norm > Real(0.0) ? sum / norm : Real(nan("")));
  weight_sum[pixel] = to_double(norm);
  coverage[pixel] = count;
}

__device__ void increment(std::uint64_t* value) {
  atomicAdd(reinterpret_cast<unsigned long long*>(value), 1ULL);
}

__global__ void prepare_calibration(
    float* target, float* bias, float* dark, float* flat, std::size_t n,
    WbppCalibrationOptions options, WbppCalibrationStatistics* stats) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  bool invalid = !isfinite(target[i]);
  target[i] -= static_cast<float>(options.input_pedestal_dn / 65535.0);
  if (bias) {
    invalid = invalid || !isfinite(bias[i]);
    bias[i] -= static_cast<float>(options.bias_pedestal_dn / 65535.0);
  }
  if (dark) {
    invalid = invalid || !isfinite(dark[i]);
    dark[i] -= static_cast<float>(options.dark_pedestal_dn / 65535.0);
    if (options.calibrate_dark && bias) dark[i] -= bias[i];
  }
  if (flat) {
    invalid = invalid || !isfinite(flat[i]);
    flat[i] -= static_cast<float>(options.flat_pedestal_dn / 65535.0);
  }
  invalid = invalid || !isfinite(target[i]) || (bias && !isfinite(bias[i])) ||
            (dark && !isfinite(dark[i])) || (flat && !isfinite(flat[i]));
  if (invalid) increment(&stats->invalid_inputs);
}

struct TrimmedFlatSample {
  const float* ordered;
  std::size_t low, high;
  __device__ double operator()(float value) const {
    return value >= ordered[low] && value <= ordered[high] ? static_cast<double>(value) : 0.0;
  }
};

struct InPedestalTail {
  __device__ bool operator()(float value) const {
    return value < 2.0f * 1.1920928955078125e-7f;
  }
};

__global__ void set_flat_scale(
    WbppCalibrationStatistics* stats, double numerator, std::size_t denominator) {
  stats->flat_scale = numerator / static_cast<double>(denominator);
  const float scale = static_cast<float>(stats->flat_scale);
  const unsigned int bits = __float_as_uint(scale);
  const unsigned int exponent = (bits >> 23) & 255;
  if ((bits >> 31) || exponent == 0 || exponent >= 190) {
    stats->flat_reciprocal = nanf("");
    return;
  }
  // Independent integer reconstruction of the tested x86 reciprocal estimate:
  // all 2^23 mantissas were checked against the installed native CPU profile.
  // Native IC refines this 12-fraction-bit midpoint estimate with one FMA step.
  const unsigned int bin = (bits & 0x7fffffU) >> 12;
  const unsigned int divisor = 4097U + 2U * bin;
  const unsigned int q = (33554432U + divisor / 2U) / divisor;
  const float estimate = __uint_as_float(((253U - exponent) << 23) | ((q - 4096U) << 11));
  const float square = __fmul_rn(estimate, estimate);
  const float twice = __fadd_rn(estimate, estimate);
  stats->flat_reciprocal = __fmaf_rn(-square, scale, twice);
  stats->flat_scalar_reciprocal = __fdiv_rn(1.0f, scale);
}

__global__ void calibrate_samples(
    float* target, const float* bias, const float* dark, const float* flat,
    std::size_t n, WbppCalibrationStatistics* stats) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float sample = target[i];
  if (flat) {
    if (bias) sample -= bias[i];
    if (dark) sample -= dark[i];
    // Native pixel-operation thread boundaries are aligned to 64 samples;
    // only the final incomplete 16-sample vector uses a scalar reciprocal.
    const float reciprocal = i < (n / 16) * 16 ? stats->flat_reciprocal : stats->flat_scalar_reciprocal;
    const float normalized = flat[i] * reciprocal;
    if (normalized < 1.0e-15f) increment(&stats->flat_guarded);
    sample /= fmaxf(normalized, 1.0e-15f);
  } else if (bias && dark) {
    sample -= bias[i] + dark[i];
  } else if (bias) {
    sample -= bias[i];
  } else if (dark) {
    sample -= dark[i];
  }
  target[i] = sample;
  if (!isfinite(sample)) increment(&stats->invalid_calibrated);
}

__global__ void choose_output_pedestal(
    WbppCalibrationStatistics* stats, const float* sorted_tail,
    std::size_t tail_count, std::size_t rank, int literal, bool automatic) {
  stats->auto_tail_count = tail_count;
  int dn = literal;
  if (automatic) {
    dn = 0;
    if (rank > 0 && tail_count >= rank) {
      const float requested = __fmul_rn(fabsf(sorted_tail[rank - 1]), 65535.0f);
      // x86 vcvtss2si returns INT_MIN on overflow, then native IC clamps it
      // upward to one. PTX integer conversion saturates, so emulate explicitly.
      dn = requested >= 2147483648.0f ? 1 :
           requested >= 1000.0f ? 1000 : max(1, __float2int_rn(requested));
    }
  }
  stats->output_pedestal_dn = dn;
}

__global__ void finish_calibration(
    float* target, std::size_t n, WbppCalibrationStatistics* stats) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float shifted = target[i] + static_cast<float>(stats->output_pedestal_dn / 65535.0);
  if (shifted < 0) increment(&stats->clipped_low);
  if (shifted > 1) increment(&stats->clipped_high);
  target[i] = fminf(1.0f, fmaxf(0.0f, shifted));
}

void calibration_checked(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

}  // namespace

void glass_wbpp_ln_launch(
    const double* input, double* output, const double* scales, const double* offsets,
    int width, int height, int grid_width, int grid_height,
    int reference_width, int reference_height, int origin_x, int origin_y,
    double bias, double global_scale, double global_target, double global_reference,
    bool imageintegration_arithmetic) {
  const std::size_t n = static_cast<std::size_t>(width) * height;
  apply_ln<<<static_cast<unsigned int>((n + 127) / 128), 128>>>(
      input, output, scales, offsets, width, height, grid_width, grid_height,
      reference_width, reference_height, origin_x, origin_y,
      bias, global_scale, global_target, global_reference, imageintegration_arithmetic);
}

void glass_wbpp_esd_launch(
    double* samples, const std::uint8_t* valid, std::uint8_t* rejected,
    double* sorted, int* indices, const double* thresholds, const int* iterations,
    int frames, std::size_t pixels, int threshold_stride, bool individual_candidates,
    int local_normalization_row_width) {
  if (local_normalization_row_width > 0)
    shift_local_rejection_rows<<<static_cast<unsigned int>(pixels / local_normalization_row_width), 256>>>(
        samples, valid, frames, pixels, local_normalization_row_width);
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    esd_mask<Real><<<static_cast<unsigned int>((pixels + 127) / 128), 128>>>(
      samples, valid, rejected, sorted, indices, thresholds, iterations,
      frames, pixels, threshold_stride, individual_candidates);
  });
}

void glass_wbpp_average_launch(
    const double* samples, const double* weights, const std::uint8_t* accepted,
    double* output, std::uint32_t* coverage, double* weight_sum,
    int frames, std::size_t pixels) {
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    weighted_average<Real><<<static_cast<unsigned int>((pixels + 127) / 128), 128>>>(
      samples, weights, accepted, output, coverage, weight_sum, frames, pixels);
  });
}

WbppCalibrationStatistics glass_wbpp_calibrate_pre_output(
    float* target, float* bias, float* dark, float* flat, std::size_t pixels,
    const WbppCalibrationOptions& options) {
  thrust::device_vector<WbppCalibrationStatistics> state(1);
  auto* stats = thrust::raw_pointer_cast(state.data());
  calibration_checked(cudaMemset(stats, 0, sizeof(*stats)), "initialize calibration statistics");
  WbppCalibrationStatistics result{};
  auto read_statistics = [&]() {
    calibration_checked(cudaGetLastError(), "calibration kernel launch");
    calibration_checked(cudaMemcpy(&result, stats, sizeof(result), cudaMemcpyDeviceToHost),
                        "download calibration statistics");
  };
  const auto blocks = static_cast<unsigned int>((pixels + 255) / 256);
  prepare_calibration<<<blocks, 256>>>(target, bias, dark, flat, pixels, options, stats);
  read_statistics();
  if (result.invalid_inputs)
    throw std::invalid_argument("calibration inputs or pedestal subtraction contain nonfinite samples");
  thrust::device_vector<float> scratch(flat ? pixels : 0);
  if (flat) {
    // Native IC stores clipping as Float32 and multiplies a Float32 count.
    // These are shape/parameter indices; image-dependent statistics stay on GPU.
    const float fractional_count = static_cast<float>(pixels) * static_cast<float>(options.flat_clipping_fraction);
    const std::size_t trim = std::max<std::size_t>(1, static_cast<std::size_t>(fractional_count));
    if (2 * trim >= pixels)
      throw std::invalid_argument("master flat has too few pixels for symmetric trimming");
    auto flat_begin = thrust::device_pointer_cast(flat);
    thrust::copy(flat_begin, flat_begin + pixels, scratch.begin());
    thrust::sort(scratch.begin(), scratch.end());
    const double sum = thrust::transform_reduce(
        flat_begin, flat_begin + pixels,
        TrimmedFlatSample{thrust::raw_pointer_cast(scratch.data()), trim, pixels - trim - 1},
        0.0, cuda::std::plus<double>());
    set_flat_scale<<<1, 1>>>(stats, sum, pixels - 2 * trim);
    read_statistics();
    if (!std::isfinite(result.flat_scale) || result.flat_scale <= 2.2204460492503131e-16)
      throw std::invalid_argument("flat scaling factor is zero, negative or insignificant");
    if (!std::isfinite(result.flat_reciprocal))
      throw std::invalid_argument("flat scaling factor is outside the validated reciprocal range");
  }
  calibrate_samples<<<blocks, 256>>>(target, bias, dark, flat, pixels, stats);
  read_statistics();
  if (result.invalid_calibrated)
    throw std::invalid_argument("calibration produced nonfinite samples before pedestal and clipping");
  return result;
}

WbppCalibrationStatistics glass_wbpp_calibrate_finish(
    float* target, std::size_t pixels, const WbppCalibrationOptions& options,
    const WbppCalibrationStatistics& initial) {
  thrust::device_vector<WbppCalibrationStatistics> state(1);
  auto* stats = thrust::raw_pointer_cast(state.data());
  calibration_checked(cudaMemcpy(stats, &initial, sizeof(initial), cudaMemcpyHostToDevice),
                      "restore pre-output calibration statistics");
  WbppCalibrationStatistics result{};
  const auto blocks = static_cast<unsigned int>((pixels + 255) / 256);
  thrust::device_vector<float> scratch(options.automatic_pedestal ? pixels : 0);
  auto values = thrust::device_pointer_cast(target);
  std::size_t tail_count = 0;
  const std::size_t rank = static_cast<std::size_t>(
      static_cast<double>(static_cast<float>(options.auto_pedestal_limit)) * pixels);
  if (options.automatic_pedestal) {
    auto end = thrust::copy_if(values, values + pixels, scratch.begin(), InPedestalTail{});
    tail_count = static_cast<std::size_t>(end - scratch.begin());
    if (tail_count && rank == 0)
      throw std::invalid_argument("auto pedestal tail rank is zero; native behavior is unsupported");
    if (rank > 0 && tail_count >= rank) thrust::sort(scratch.begin(), end);
  }
  choose_output_pedestal<<<1, 1>>>(stats, thrust::raw_pointer_cast(scratch.data()), tail_count,
                                  rank, options.literal_pedestal_dn, options.automatic_pedestal);
  finish_calibration<<<blocks, 256>>>(target, pixels, stats);
  calibration_checked(cudaGetLastError(), "calibration finish kernel launch");
  calibration_checked(cudaMemcpy(&result, stats, sizeof(result), cudaMemcpyDeviceToHost),
                      "download finished calibration statistics");
  return result;
}

WbppCalibrationStatistics glass_wbpp_calibrate(
    float* target, float* bias, float* dark, float* flat, std::size_t pixels,
    const WbppCalibrationOptions& options) {
  auto stats = glass_wbpp_calibrate_pre_output(target, bias, dark, flat, pixels, options);
  return glass_wbpp_calibrate_finish(target, pixels, options, stats);
}
