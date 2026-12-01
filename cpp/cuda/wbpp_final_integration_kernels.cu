#include "wbpp_final_integration.hpp"
#include "wbpp_real.cuh"
#include "wbpp_measurement_workspace.cuh"
#include "wbpp_rejection_device.cuh"
#include "wbpp_robust_rejection_device.cuh"
#include "wbpp_parity.hpp"
#include "wbpp_sorted_distance_rank.hpp"

#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/extrema.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/sort.h>
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace {
void checked(cudaError_t code) {
  if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
__device__ void increment(std::uint64_t* value) {
  atomicAdd(reinterpret_cast<unsigned long long*>(value), 1ULL);
}

template<class Real>
__device__ Real strided_median(const double* p, int n, std::size_t stride) {
  using namespace glass_real;
  const float upper = static_cast<float>(p[static_cast<std::size_t>(n / 2) * stride]);
  return n & 1 ? upper : __fmul_rn(__fadd_rn(upper,
      static_cast<float>(p[static_cast<std::size_t>(n / 2 - 1) * stride])), .5f);
}
template<class Real>
__device__ Real strided_deviation(const double* p, int n, std::size_t stride, Real center) {
  using namespace glass_real;
  Real square = 0, residual = 0;
  for (int i = 0; i < n; ++i) {
    const Real d = Real(p[static_cast<std::size_t>(i) * stride]) - center;
    square += d * d;
    residual += d;
  }
  return sqrt_(max_(Real(0.0), (square - residual * residual / n) / (n - 1)));
}
template<class Real>
__device__ Real strided_mean(const double* p, int n, std::size_t stride) {
  using namespace glass_real;
  Real sum = 0;
  for (int i = 0; i < n; ++i) sum += Real(p[static_cast<std::size_t>(i) * stride]);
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
struct SortedSampleDistance {
  const double* sorted;
  std::size_t stride;
  double sample;
  __host__ __device__ __forceinline__ double operator()(int index) const {
    return glass_real::to_double(glass_real::abs_(sample - sorted[static_cast<std::size_t>(index) * stride]));
  }
};
template<class Real>
__device__ bool strided_winsorized(double* sorted, int* ids, std::uint8_t* flags,
                                   int count, std::size_t stride, double* work, double* scratch,
                                   const WbppRejectionOptions& o) {
  using namespace glass_real;
  const int maximum_passes = count;
  for (int pass = 0; pass <= maximum_passes; ++pass) {
    if (count < 3) return true;
    Real center = strided_median<Real>(sorted, count, stride);
    // FP64: select the same upper median from the two sorted distance halves,
    // without writing and partitioning n distances for each sample. The outer
    // lower-median selection, all scale arithmetic and iterations are unchanged.
    for (int i = 0; i < count; ++i) {
      const Real sample = Real(sorted[static_cast<std::size_t>(i) * stride]);
      if constexpr (std::is_same_v<Real, double>) {
        work[static_cast<std::size_t>(i) * stride] = glass_wbpp_rejection::sorted_distance_rank(
            count, i, count / 2, SortedSampleDistance{sorted, stride, sample});
      } else {
        for (int j = 0; j < count; ++j)
          scratch[static_cast<std::size_t>(j) * stride] = to_double(abs_(sample - Real(sorted[static_cast<std::size_t>(j) * stride])));
        work[static_cast<std::size_t>(i) * stride] = to_double(glass_wbpp_robust_rejection::select_rank(scratch, count, count / 2, stride));
      }
    }
    const Real finite_sample[10] = {0, 0, Real(.743), Real(1.851), Real(.954), Real(1.351), Real(.993), Real(1.198), Real(1.005), Real(1.131)};
    const Real correction = count < 10 ? finite_sample[count] : count & 1 ? count / (count - Real(.9)) : Real(1.);
    Real sigma = Real(1.1926) * correction * Real(glass_wbpp_robust_rejection::select_rank(work, count, (count - 1) / 2, stride));
    for (int i = 0; i < count; ++i) work[static_cast<std::size_t>(i) * stride] = to_double(Real(sorted[static_cast<std::size_t>(i) * stride]));
    bool converged = false;
    for (int iteration = 0; iteration < kWbppWinsorizationIterationLimit; ++iteration) {
      if (1.0 + to_double(sigma) == 1.0) { converged = true; break; }
      const Real lo = center - Real(1.5) * sigma, hi = center + Real(1.5) * sigma;
      for (int i = 0; i < count; ++i) {
        Real value = Real(work[static_cast<std::size_t>(i) * stride]);
        if (value < lo) value = pass == 0 && value <= center - o.winsorization_cutoff * sigma ? center : lo;
        else if (value > hi) value = pass == 0 && value >= center + o.winsorization_cutoff * sigma ? center : hi;
        work[static_cast<std::size_t>(i) * stride] = to_double(value);
      }
      center = strided_mean<Real>(work, count, stride);
      const Real previous = sigma;
      sigma = Real(1.134) * strided_deviation<Real>(work, count, stride, center);
      if (iteration >= 1 && to_double(abs_(previous - sigma) / previous) < .0005) { converged = true; break; }
    }
    if (!converged) return false;
    if (1.0 + to_double(sigma) == 1.0) return true;
    bool changed = false;
    for (int i = 0; i < count; ++i) {
      const std::size_t k = static_cast<std::size_t>(i) * stride;
      if (o.clip_low && (center - Real(sorted[k])) / sigma > o.sigma_low) {
        flags[static_cast<std::size_t>(ids[k]) * stride] = 1; changed = true;
      } else if (o.clip_high && (Real(sorted[k]) - center) / sigma > o.sigma_high) {
        flags[static_cast<std::size_t>(ids[k]) * stride] = 2; changed = true;
      }
    }
    if (!changed) return true;
    count = compact_rejection(sorted, ids, flags, count, stride);
    // Every pass removes at least one value; the original count bounds passes.
  }
  return false;
}

template<class Real>
__global__ void generic_rejection(const double* samples, const std::uint8_t* valid,
                                  std::uint8_t* flags, int frames, std::size_t pixels,
                                  WbppRejectionOptions o, WbppRejectionWorkspace w) {
  using namespace glass_real;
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
    const Real center = strided_median<Real>(sorted, count, pixels);
    if (1.0 + to_double(center) != 1.0) for (int i = 0; i < count; ++i) {
      const std::size_t k = static_cast<std::size_t>(i) * pixels;
      if (o.clip_low && (center - Real(sorted[k])) / center > o.percentile_low)
        out[static_cast<std::size_t>(ids[k]) * pixels] |= 1;
      if (o.clip_high && (Real(sorted[k]) - center) / center > o.percentile_high)
        out[static_cast<std::size_t>(ids[k]) * pixels] |= 2;
    }
  } else if (o.method == WbppRejectionMethod::Sigma) {
    while (count >= 3) {
      const Real sigma = strided_deviation<Real>(sorted, count, pixels, strided_mean<Real>(sorted, count, pixels));
      if (1.0 + to_double(sigma) == 1.0) break;
      const Real center = strided_median<Real>(sorted, count, pixels);
      for (int i = 0; i < count; ++i) {
        const std::size_t k = static_cast<std::size_t>(i) * pixels;
        if (o.clip_low && (center - Real(sorted[k])) / sigma > o.sigma_low)
          out[static_cast<std::size_t>(ids[k]) * pixels] |= 1;
        if (o.clip_high && (Real(sorted[k]) - center) / sigma > o.sigma_high)
          out[static_cast<std::size_t>(ids[k]) * pixels] |= 2;
      }
      const int remaining = compact_rejection(sorted, ids, out, count, pixels);
      if (remaining == count) break;
      count = remaining;
    }
  } else if (o.method == WbppRejectionMethod::Winsorized) {
    ok = strided_winsorized<Real>(sorted, ids, out, count, pixels, w.scratch0 + pixel, w.scratch1 + pixel, o);
  } else if (o.method == WbppRejectionMethod::LinearFit) {
    float slope = 0;
    ok = glass_wbpp_robust_rejection::linear_fit<Real>(sorted, ids, out, count, pixels,
        w.scratch0 + pixel, w.scratch1 + pixel, o.linear_fit_low, o.linear_fit_high,
        o.clip_low, o.clip_high, &slope);
    if (w.slope) w.slope[pixel] = slope;
  } else if (o.method == WbppRejectionMethod::RCR) {
    ok = glass_wbpp_robust_rejection::rcr<Real>(sorted, ids, out, count, pixels,
        w.scratch0 + pixel, w.scratch1 + pixel, o.rcr_limit, o.clip_low, o.clip_high);
  }
  if (!ok && w.failures) increment(w.failures);
}
__global__ void rejection_sides(std::uint8_t* flags, std::size_t n, unsigned mask) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) flags[i] &= mask;
}
__global__ void prepare(const float* raw, double* clipped, std::uint8_t* valid,
                        std::size_t size, WbppFinalCounts* counts) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size) return;
  const float value = raw[i];
  if (!isfinite(value)) increment(&counts->invalid_input);
  if (value < 0) increment(&counts->clipped_low);
  if (value > 1) increment(&counts->clipped_high);
  const float bounded = fminf(1.0f, fmaxf(0.0f, value));
  clipped[i] = bounded;
  valid[i] = bounded > 0;
}
__global__ void promote(const float* raw, double* values, std::size_t size, WbppFinalCounts* counts) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < size) {
    values[i] = raw[i];
    if (!isfinite(raw[i])) increment(&counts->invalid_input);
  }
}
__global__ void normalized_samples(const double* clipped, double* normalized,
                                   std::size_t size, WbppFinalCounts* counts) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size) return;
  // ImageIntegration stores LN output as Float32, and never applies LN to a
  // zero input. Retain these exact Float32 values in the reused double kernels.
  const float value = clipped[i] == 0 ? 0.0f : static_cast<float>(normalized[i]);
  normalized[i] = value;
  if (!isfinite(value)) increment(&counts->invalid_normalized);
  if (value < 0) increment(&counts->negative_normalized);
}
__global__ void accepted_samples(const double* normalized, const std::uint8_t* valid,
                                 const std::uint8_t* rejected, std::uint8_t* accepted,
                                 float* low, float* high, int frames, std::size_t pixels,
                                 WbppFinalCounts* counts) {
  const std::size_t pixel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= pixels) return;
  int low_count = 0, high_count = 0;
  for (int frame = 0; frame < frames; ++frame) {
    const std::size_t i = static_cast<std::size_t>(frame) * pixels + pixel;
    if (!valid[i]) { ++low_count; increment(&counts->range_low); }
    if (rejected[i] & 1) {
      ++low_count;
      increment(&counts->statistical_low);
    }
    if (rejected[i] & 2) {
      ++high_count;
      increment(&counts->statistical_high);
    }
    const bool statistical_accepted = valid[i] && !rejected[i];
    if (statistical_accepted && normalized[i] == 0) increment(&counts->normalized_zero);
    accepted[i] = statistical_accepted && normalized[i] != 0;
  }
  low[pixel] = static_cast<float>(static_cast<double>(low_count) / frames);
  high[pixel] = static_cast<float>(static_cast<double>(high_count) / frames);
}
__global__ void output_samples(const double* average, const std::uint32_t* coverage,
                               const double* normalized, const std::uint8_t* valid,
                               const std::uint8_t* rejected, double* scratch, int frames,
                               float* output, std::size_t size, WbppFinalCounts* counts) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size) return;
  float value = coverage[i] ? static_cast<float>(average[i]) : 0.0f;
  if (!coverage[i]) {
    increment(&counts->fallback);
    int statistical_accepted = 0;
    for (int frame = 0; frame < frames; ++frame) {
      const std::size_t k = static_cast<std::size_t>(frame) * size + i;
      statistical_accepted += valid[k] && !rejected[k];
    }
    if (!statistical_accepted) {
      // All range/statistical samples rejected: native II uses the median of
      // every output-normalized original sample, including its zero sentinels.
      for (int frame = 0; frame < frames; ++frame) {
        const double sample = normalized[static_cast<std::size_t>(frame) * size + i];
        int position = frame;
        while (position && scratch[static_cast<std::size_t>(position - 1) * size + i] > sample) {
          scratch[static_cast<std::size_t>(position) * size + i] = scratch[static_cast<std::size_t>(position - 1) * size + i];
          --position;
        }
        scratch[static_cast<std::size_t>(position) * size + i] = sample;
      }
      const float upper = static_cast<float>(scratch[static_cast<std::size_t>(frames / 2) * size + i]);
      value = frames & 1 ? upper : __fmul_rn(__fadd_rn(upper,
        static_cast<float>(scratch[static_cast<std::size_t>(frames / 2 - 1) * size + i])), .5f);
    }
  }
  output[i] = value;
  if (!isfinite(output[i])) increment(&counts->invalid_output);
}
template<class Real>
__global__ void small_rejection(const double* samples, const std::uint8_t* valid,
                                std::uint8_t* rejected, int frames, std::size_t pixels,
                                int mode, float low, float high, float sigma_low, float sigma_high,
                                WbppFinalCounts* counts) {
  using namespace glass_real;
  const std::size_t pixel = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= pixels) return;
  double values[64]; std::uint8_t flags[64]; int indices[64], count = 0;
  for (int frame = 0; frame < frames; ++frame) {
    const std::size_t k = static_cast<std::size_t>(frame) * pixels + pixel;
    rejected[k] = 0;
    if (valid[k]) { values[count] = samples[k]; indices[count] = frame; ++count; }
  }
  const bool ok = mode == 2 ? glass_wbpp_rejection::percentile<64, Real>(values, flags, count, low, high) :
    glass_wbpp_rejection::winsorized<64, Real>(values, flags, count, sigma_low, sigma_high, 5.0f);
  if (!ok) { increment(&counts->rejection_failures); return; }
  for (int i = 0; i < count; ++i) rejected[static_cast<std::size_t>(indices[i]) * pixels + pixel] = flags[i];
}
__device__ float vector_division_reciprocal(float divisor) {
  // Current II FloatPixelTraits scalar division: RCPPS followed by one
  // Newton correction (2*r - divisor*(r*r)), with the last operation fused.
  // This is the same independently verified x86 estimate used by IC flats.
  // Here divisor is finite and > 1. RCPPS flushes tiny estimates to zero.
  const unsigned int bits = __float_as_uint(divisor);
  const unsigned int exponent = bits >> 23;
  if (exponent >= 253) return 0.f;
  const unsigned int bin = (bits & 0x7fffffU) >> 12;
  const unsigned int denominator = 4097U + 2U * bin;
  const unsigned int q = (33554432U + denominator / 2U) / denominator;
  const float estimate = __uint_as_float(((253U - exponent) << 23) | ((q - 4096U) << 11));
  return __fmaf_rn(-__fmul_rn(estimate, estimate), divisor, __fadd_rn(estimate, estimate));
}

template<class Real>
__global__ void rescale(float* image, std::size_t size, float minimum, float maximum) {
  using namespace glass_real;
  __shared__ float reciprocal[2];
  if (minimum >= 0 && maximum > 1) {
    if (threadIdx.x == 0) {
      reciprocal[0] = vector_division_reciprocal(maximum);
      reciprocal[1] = __fdiv_rn(1.f, maximum);
    }
    __syncthreads();
  }
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size) return;
  if (minimum < 0) {
    if (maximum == minimum) image[i] = fminf(1.0f, fmaxf(0.0f, minimum));
    else {
      const float delta = __fsub_rn(image[i], minimum);
      const Real scale = Real(1.0) / (static_cast<Real>(maximum) - minimum);
      image[i] = static_cast<float>(static_cast<Real>(delta) * scale);
    }
  } else if (maximum > 1) {
    // II DLL RVA 0x3fc09..0x3fcd5: vector groups of 16 use the refined
    // estimate; the remaining samples multiply by RN32(1 / maximum).
    // Python supplies 16-aligned chunks, so only the image tail is scalar.
    image[i] = __fmul_rn(image[i], reciprocal[i < (size / 16) * 16 ? 0 : 1]);
  }
}
unsigned blocks(std::size_t n) { return static_cast<unsigned>((n + 255) / 256); }

struct InStatisticsRange {
  bool clip = true;
  __host__ __device__ bool operator()(float value) const {
    return !clip || (value > static_cast<float>(1.0 / 65535.0) &&
           value < static_cast<float>(1.0 - 1.0 / 65535.0));
  }
};
struct Nonfinite {
  __host__ __device__ bool operator()(float value) const { return !isfinite(value); }
};
template<class T, class A> T* ptr(thrust::device_vector<T, A>& values) { return thrust::raw_pointer_cast(values.data()); }
template<class Real = double, class T> __device__ Real median(const T* sorted, std::size_t n) {
  using namespace glass_real;
  if (!n) return 0;
  return n & 1 ? Real(sorted[n / 2]) : (Real(sorted[n / 2 - 1]) + Real(sorted[n / 2])) * Real(.5);
}
template<class Real>
__global__ void reference_centers(const float* sorted, std::size_t n, double* statistics) {
  using namespace glass_real;
  const Real center = median<Real>(sorted, n);
  std::size_t left = 0, right = n;
  while (left < right) {
    const std::size_t middle = (left + right) / 2;
    if (Real(Real(sorted[middle])) <= center) left = middle + 1;
    else right = middle;
  }
  statistics[0] = to_double(center);
  statistics[1] = to_double(left ? center - median<Real>(sorted, left) : 0);
  statistics[2] = to_double(left < n ? median<Real>(sorted + left, n - left) - center : 0);
  statistics[5] = static_cast<double>(n);
}
template<class Real>
__global__ void reference_deviations(const float* sorted, double* deviations,
                                     std::size_t n, const double* statistics) {
  using namespace glass_real;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) deviations[i] = to_double(abs_(Real(Real(sorted[i])) - Real(statistics[0])));
}
template<class Real>
__global__ void reference_mad_fallback(const double* deviations, std::size_t n, double* statistics) {
  using namespace glass_real;
  if (1.0 + statistics[1] == 1.0 || 1.0 + statistics[2] == 1.0)
    statistics[1] = statistics[2] = to_double(median<Real>(deviations, n));
}
// Independently expressed same 16-lane row reduction as the current PCL image
// statistics path. A compacted global reduction changes rounding boundaries.
template<class Real>
__global__ void reference_rows(const float* image, int width, int height,
                               const double* statistics, double* rows, bool clip) {
  using namespace glass_real;
  const int y = blockIdx.x, lane = threadIdx.x;
  if (y >= height || lane >= 16) return;
  __shared__ Real sums[6][16];
  Real local[6] = {};
  const Real center = Real(statistics[0]), kl = 9 * Real(statistics[1]), kh = 9 * Real(statistics[2]);
  const bool usable = kl > 0 && kh > 0;
  const Real il = usable ? Real(1.0) / kl : 0, ih = usable ? Real(1.0) / kh : 0;
  for (int x = lane; x < width; x += 16) {
    const float value = image[static_cast<std::size_t>(y) * width + x];
    if (!InStatisticsRange{clip}(value)) continue;
    const Real delta = Real(value) - center;
    const int side = delta <= 0 ? 0 : 1;
    local[4 + side] += 1;
    const Real z = delta * (side ? ih : il);
    if (usable && abs_(z) < 1) {
      const Real q = fma_rn(-z, z, Real(1.0)), square = q * q, term = delta * square;
      local[2 * side] += term * term;
      local[2 * side + 1] += q * fma_rn(Real(5.0), q, -Real(4.0));
    }
  }
  for (int j = 0; j < 6; ++j) sums[j][lane] = local[j];
  __syncthreads();
  for (int stride = 1; stride < 16; stride *= 2) {
    if (lane % (2 * stride) == 0)
      for (int j = 0; j < 6; ++j) sums[j][lane] += sums[j][lane + stride];
    __syncthreads();
  }
  if (lane == 0) for (int j = 0; j < 6; ++j) rows[static_cast<std::size_t>(y) * 6 + j] = to_double(sums[j][0]);
}
template<class Real>
__global__ void reference_finish(const double* rows, int height, double* statistics) {
  using namespace glass_real;
  Real sum[6] = {}, error[6] = {};
  for (int y = 0; y < height; ++y) for (int j = 0; j < 6; ++j) {
    const Real term = Real(rows[static_cast<std::size_t>(y) * 6 + j]) - error[j];
    const Real next = sum[j] + term;
    error[j] = (next - sum[j]) - term;
    sum[j] = next;
  }
  for (int j = 0; j < 6; ++j) sum[j] -= error[j];
  for (int side = 0; side < 2; ++side) {
    const Real denominator = sum[2 * side + 1] * sum[2 * side + 1];
    statistics[3 + side] = to_double(sum[4 + side] >= 2 && 1.0 + to_double(denominator) != 1.0 ?
      sqrt_(sum[4 + side] * sum[2 * side] / denominator) : 0);
  }
}
// Exact order statistics of the in-range samples without sorting. In-range
// samples are finite floats in (1/65535, 1-1/65535), so their IEEE bit
// patterns order like their values and every rank resolves to the bits a
// sorted copy holds there. Up to four ranks are refined per pass, 8 bits a pass.
struct RankSelection {
  unsigned long long remaining[4];
  unsigned prefix[4];
  int count;
};
__global__ void statistics_counts(const float* image, std::size_t n, unsigned long long* counts) {
  unsigned long long nonfinite = 0, usable = 0;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const float value = image[i];
    nonfinite += Nonfinite{}(value);
    usable += InStatisticsRange{true}(value);
  }
  for (int offset = 16; offset; offset /= 2) {
    nonfinite += __shfl_down_sync(0xffffffffu, nonfinite, offset);
    usable += __shfl_down_sync(0xffffffffu, usable, offset);
  }
  if ((threadIdx.x & 31) == 0) {
    if (nonfinite) atomicAdd(counts, nonfinite);
    if (usable) atomicAdd(counts + 1, usable);
  }
}
__global__ void rank_histogram(const float* image, std::size_t n, const RankSelection* selection,
                               int shift, unsigned long long* histogram) {
  __shared__ unsigned local[4 * 256];
  const int ranks = selection->count;
  for (int i = threadIdx.x; i < ranks * 256; i += blockDim.x) local[i] = 0;
  __syncthreads();
  const unsigned high = shift == 24 ? 0u : 0xffffffffu << (shift + 8);
  unsigned prefix[4];
  for (int r = 0; r < ranks; ++r) prefix[r] = selection->prefix[r];
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const float value = image[i];
    if (!InStatisticsRange{true}(value)) continue;
    const unsigned key = __float_as_uint(value), bin = (key >> shift) & 255u;
    for (int r = 0; r < ranks; ++r)
      if ((key & high) == prefix[r]) atomicAdd(local + r * 256 + bin, 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < ranks * 256; i += blockDim.x)
    if (local[i]) atomicAdd(histogram + i, static_cast<unsigned long long>(local[i]));
}
__global__ void rank_choose(RankSelection* selection, unsigned long long* histogram, int shift) {
  const int r = threadIdx.x;
  if (r < selection->count) {
    unsigned long long below = 0;
    for (int bin = 0; bin < 256; ++bin) {
      const unsigned long long next = below + histogram[r * 256 + bin];
      if (next > selection->remaining[r]) {
        selection->remaining[r] -= below;
        selection->prefix[r] |= static_cast<unsigned>(bin) << shift;
        break;
      }
      below = next;
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < 4 * 256; i += blockDim.x) histogram[i] = 0;
}
__global__ void count_at_most(const float* image, std::size_t n, const double* center,
                              unsigned long long* count) {
  unsigned long long local = 0;
  const double limit = *center;
  for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const float value = image[i];
    local += InStatisticsRange{true}(value) && double(value) <= limit;
  }
  for (int offset = 16; offset; offset /= 2) local += __shfl_down_sync(0xffffffffu, local, offset);
  if ((threadIdx.x & 31) == 0 && local) atomicAdd(count, local);
}
// The sorted path's median(): one middle value, or the mean of two in double.
template<class Real>
__device__ Real selected_median(const RankSelection* s, int first, bool even) {
  using namespace glass_real;
  const Real upper = Real(__uint_as_float(s->prefix[first + (even ? 1 : 0)]));
  return even ? (Real(__uint_as_float(s->prefix[first])) + upper) * Real(.5) : upper;
}
template<class Real>
__global__ void selected_center(const RankSelection* s, bool even, double* statistics) {
  using namespace glass_real;
  statistics[0] = to_double(selected_median<Real>(s, 0, even));
}
template<class Real>
__global__ void selected_sides(const RankSelection* s, std::size_t n, std::size_t left,
                               double* statistics) {
  using namespace glass_real;
  const Real center = Real(statistics[0]);
  int next = 0;
  statistics[1] = 0.0;
  if (left) {
    statistics[1] = to_double(center - selected_median<Real>(s, next, (left & 1) == 0));
    next += (left & 1) ? 1 : 2;
  }
  statistics[2] = to_double(left < n ? selected_median<Real>(s, next, ((n - left) & 1) == 0) - center : 0);
  statistics[5] = static_cast<double>(n);
}
template<class Real>
__global__ void reference_normalize(const double* raw, double* output, const double* stats,
                                    int frames, std::size_t pixels) {
  using namespace glass_real;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(frames) * pixels) return;
  const int frame = static_cast<int>(i / pixels);
  const double* s = stats + frame * 6;
  const Real scale = (Real(stats[3]) / Real(s[3]) + Real(stats[4]) / Real(s[4])) * Real(.5);
  // Native compiler's affine FMA behavior is validated by the additive probe.
  output[i] = Real(raw[i]) == 0 ? 0 : static_cast<float>(fma_rn(Real(raw[i]) - Real(s[0]), scale, Real(stats[0])));
}
}

void glass_wbpp_final_prepare(const float* raw, double* clipped, std::uint8_t* valid,
                            std::size_t size, WbppFinalCounts* counts) {
  prepare<<<blocks(size), 256>>>(raw, clipped, valid, size, counts);
  checked(cudaGetLastError());
}
void glass_wbpp_final_promote(const float* raw, double* values, std::size_t size, WbppFinalCounts* counts) {
  promote<<<blocks(size), 256>>>(raw, values, size, counts);
  checked(cudaGetLastError());
}
void glass_wbpp_final_normalized(const double* clipped, double* normalized,
                               std::size_t size, WbppFinalCounts* counts) {
  normalized_samples<<<blocks(size), 256>>>(clipped, normalized, size, counts);
  checked(cudaGetLastError());
}
void glass_wbpp_final_accept(const double* normalized, const std::uint8_t* valid,
                            const std::uint8_t* rejected, std::uint8_t* accepted,
                            float* low, float* high, int frames, std::size_t pixels,
                            WbppFinalCounts* counts) {
  accepted_samples<<<blocks(pixels), 256>>>(normalized, valid, rejected, accepted,
                                         low, high, frames, pixels, counts);
  checked(cudaGetLastError());
}
void glass_wbpp_final_output(const double* average, const std::uint32_t* coverage,
                            const double* normalized, const std::uint8_t* valid,
                            const std::uint8_t* rejected, double* scratch, int frames,
                            float* output, std::size_t pixels, WbppFinalCounts* counts) {
  output_samples<<<blocks(pixels), 256>>>(average, coverage, normalized, valid, rejected,
                                         scratch, frames, output, pixels, counts);
  checked(cudaGetLastError());
}
void glass_wbpp_final_reject(const double* samples, const std::uint8_t* valid,
                            std::uint8_t* rejected, int frames, std::size_t pixels,
                            int mode, float low, float high, float sigma_low, float sigma_high,
                            WbppFinalCounts* counts) {
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    small_rejection<Real><<<blocks(pixels), 256>>>(samples, valid, rejected, frames, pixels,
                                         mode, low, high, sigma_low, sigma_high, counts);
  });
  checked(cudaGetLastError());
}
namespace {
__device__ unsigned int g_final_range_minmax[2];
std::mutex g_final_range_mutex;

__device__ __forceinline__ unsigned int float_to_ordered_u32(float v) {
  const float vn = (v == 0.0f) ? 0.0f : v;
  const unsigned int u = __float_as_uint(vn);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

inline float ordered_u32_to_float(unsigned int o) {
  const unsigned int u = (o & 0x80000000u) ? (o & 0x7fffffffu) : ~o;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

__global__ void final_range_init_kernel() {
  g_final_range_minmax[0] = 0xffffffffu;
  g_final_range_minmax[1] = 0x00000000u;
}

__global__ void final_range_reduce_kernel(const float* __restrict__ image, std::size_t pixels) {
  __shared__ unsigned int smin[256];
  __shared__ unsigned int smax[256];
  unsigned int lo = 0xffffffffu;
  unsigned int hi = 0x00000000u;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = tid; i < pixels; i += stride) {
    const float v = image[i];
    if (!isnan(v)) {
      const unsigned int o = float_to_ordered_u32(v);
      if (o < lo) lo = o;
      if (o > hi) hi = o;
    }
  }
  smin[threadIdx.x] = lo;
  smax[threadIdx.x] = hi;
  __syncthreads();
  for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      if (smin[threadIdx.x + s] < smin[threadIdx.x]) smin[threadIdx.x] = smin[threadIdx.x + s];
      if (smax[threadIdx.x + s] > smax[threadIdx.x]) smax[threadIdx.x] = smax[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (smin[0] != 0xffffffffu) atomicMin(&g_final_range_minmax[0], smin[0]);
    if (smax[0] != 0x00000000u) atomicMax(&g_final_range_minmax[1], smax[0]);
  }
}
}  // namespace

void glass_wbpp_final_range(const float* image, std::size_t pixels,
                           float& minimum, float& maximum) {
  if (!pixels) {
    minimum = 0.0f;
    maximum = 0.0f;
    return;
  }
  // Avoid unpooled Thrust cudaMalloc/cudaFree per tile (causes ~850 ms WDDM
  // driver stalls on consumer Blackwell GPUs while a fixed arena is resident).
  std::lock_guard<std::mutex> lock(g_final_range_mutex);
  const int grid = static_cast<int>(std::min<std::size_t>((pixels + 255) / 256, 1024));
  final_range_init_kernel<<<1, 1>>>();
  final_range_reduce_kernel<<<grid, 256>>>(image, pixels);
  checked(cudaGetLastError());
  unsigned int host_out[2] = {0xffffffffu, 0x00000000u};
  checked(cudaMemcpyFromSymbolAsync(host_out, g_final_range_minmax, sizeof(host_out),
                                    0, cudaMemcpyDeviceToHost, nullptr));
  checked(cudaStreamSynchronize(nullptr));
  if (host_out[0] == 0xffffffffu) {
    float first = 0.0f;
    checked(cudaMemcpyAsync(&first, image, sizeof(float), cudaMemcpyDeviceToHost, nullptr));
    checked(cudaStreamSynchronize(nullptr));
    minimum = first;
    maximum = first;
    return;
  }
  minimum = ordered_u32_to_float(host_out[0]);
  maximum = ordered_u32_to_float(host_out[1]);
}
void glass_wbpp_final_rescale(float* image, std::size_t pixels, float minimum, float maximum) {
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    rescale<Real><<<blocks(pixels), 256>>>(image, pixels, minimum, maximum);
  });
  checked(cudaGetLastError());
}

void glass_wbpp_final_reference_statistics(const float* image, int width, int height, double* statistics) {
  glass_wbpp_final_reference_statistics(image, width, height, statistics, true);
}
void glass_wbpp_final_reference_statistics(const float* image, int width, int height, double* statistics,
                                          bool require_usable_scale) {
  const std::size_t n = static_cast<std::size_t>(width) * height;
  WbppMeasurementVector<float> source(n);
  checked(cudaMemcpy(ptr(source), image, n * sizeof(float), cudaMemcpyHostToDevice));
  glass_wbpp_final_reference_statistics_device(ptr(source), width, height, statistics, require_usable_scale);
}
namespace {
// Original whole-sort implementation, used without usable-scale clipping and
// as the fallback when the BWMV scales need the MAD of all deviations.
void reference_statistics_sorted(const float* image, int width, int height,
                                 double* statistics, bool require_usable_scale) {
  const std::size_t n = static_cast<std::size_t>(width) * height;
  const auto begin = thrust::device_pointer_cast(image);
  WbppMeasurementVector<float> sorted(n);
  if (thrust::count_if(wbpp_measurement_policy(), begin, begin + n, Nonfinite{}) != 0)
    throw std::invalid_argument("nonfinite reference integration source samples");
  const auto end = thrust::copy_if(wbpp_measurement_policy(), begin, begin + n, sorted.begin(), InStatisticsRange{require_usable_scale});
  const std::size_t count = end - sorted.begin();
  if (count < 2 && require_usable_scale) throw std::invalid_argument("reference integration has fewer than two usable location samples");
  if (!count) {
    for (int j = 0; j < 6; ++j) statistics[j] = 0;
    return;
  }
  thrust::sort(wbpp_measurement_policy(), sorted.begin(), end);
  WbppMeasurementVector<double> stats(6, 0), deviations(count), rows(static_cast<std::size_t>(height) * 6);
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    reference_centers<Real><<<1, 1>>>(ptr(sorted), count, ptr(stats));
  });
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    reference_deviations<Real><<<blocks(count), 256>>>(ptr(sorted), ptr(deviations), count, ptr(stats));
  });
  thrust::sort(wbpp_measurement_policy(), deviations.begin(), deviations.end());
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    reference_mad_fallback<Real><<<1, 1>>>(ptr(deviations), count, ptr(stats));
  });
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    reference_rows<Real><<<height, 16>>>(image, width, height, ptr(stats), ptr(rows), require_usable_scale);
  });
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    reference_finish<Real><<<1, 1>>>(ptr(rows), height, ptr(stats));
  });
  checked(cudaGetLastError());
  checked(cudaMemcpy(statistics, ptr(stats), 6 * sizeof(double), cudaMemcpyDeviceToHost));
  if (require_usable_scale && !(statistics[3] > 0 && statistics[4] > 0))
    throw std::invalid_argument("reference integration has zero or insignificant BWMV scale");
}

// Refine every requested rank of the in-range samples to its exact float bits.
void select_ranks(const float* image, std::size_t n, const std::vector<unsigned long long>& ranks,
                  RankSelection* selection, unsigned long long* histogram, unsigned grid) {
  RankSelection host{};
  host.count = static_cast<int>(ranks.size());
  for (std::size_t r = 0; r < ranks.size(); ++r) host.remaining[r] = ranks[r];
  checked(cudaMemcpy(selection, &host, sizeof(host), cudaMemcpyHostToDevice));
  for (int shift = 24; shift >= 0; shift -= 8) {
    rank_histogram<<<grid, 256>>>(image, n, selection, shift, histogram);
    rank_choose<<<1, 256>>>(selection, histogram, shift);
  }
  checked(cudaGetLastError());
}
}

void glass_wbpp_final_reference_statistics_device(const float* image, int width, int height,
                                                 double* statistics, bool require_usable_scale) {
  if (!require_usable_scale) {
    reference_statistics_sorted(image, width, height, statistics, false);
    return;
  }
  const std::size_t n = static_cast<std::size_t>(width) * height;
  int device = 0, sms = 0;
  checked(cudaGetDevice(&device));
  checked(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
  const unsigned grid = static_cast<unsigned>(std::max(1, sms * 8));
  WbppMeasurementVector<unsigned long long> counts(3, 0), histogram(4 * 256, 0);
  WbppMeasurementVector<RankSelection> selection(1);
  WbppMeasurementVector<double> stats(6, 0), rows(static_cast<std::size_t>(height) * 6);
  statistics_counts<<<grid, 256>>>(image, n, ptr(counts));
  checked(cudaGetLastError());
  unsigned long long host_counts[2];
  checked(cudaMemcpy(host_counts, ptr(counts), sizeof(host_counts), cudaMemcpyDeviceToHost));
  if (host_counts[0] != 0) throw std::invalid_argument("nonfinite reference integration source samples");
  const std::size_t count = host_counts[1];
  if (count < 2) throw std::invalid_argument("reference integration has fewer than two usable location samples");
  // Location: the median of all in-range samples.
  const bool even = (count & 1) == 0;
  select_ranks(image, n, even ? std::vector<unsigned long long>{count / 2 - 1, count / 2}
                              : std::vector<unsigned long long>{count / 2},
               ptr(selection), ptr(histogram), grid);
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    selected_center<Real><<<1, 1>>>(ptr(selection), even, ptr(stats));
  });
  // left = samples <= center, as the sorted path's upper-bound search finds.
  count_at_most<<<grid, 256>>>(image, n, ptr(stats), ptr(counts) + 2);
  checked(cudaGetLastError());
  unsigned long long left = 0;
  checked(cudaMemcpy(&left, ptr(counts) + 2, sizeof(left), cudaMemcpyDeviceToHost));
  // Sides: medians of the lower [0,left) and upper [left,count) rank ranges.
  std::vector<unsigned long long> ranks;
  if (left) {
    if (left & 1) ranks.push_back(left / 2);
    else { ranks.push_back(left / 2 - 1); ranks.push_back(left / 2); }
  }
  if (left < count) {
    const unsigned long long m = count - left;
    if (m & 1) ranks.push_back(left + m / 2);
    else { ranks.push_back(left + m / 2 - 1); ranks.push_back(left + m / 2); }
  }
  select_ranks(image, n, ranks, ptr(selection), ptr(histogram), grid);
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    selected_sides<Real><<<1, 1>>>(ptr(selection), count, left, ptr(stats));
  });
  checked(cudaGetLastError());
  double sides[3];
  checked(cudaMemcpy(sides, ptr(stats), sizeof(sides), cudaMemcpyDeviceToHost));
  if (1.0 + sides[1] == 1.0 || 1.0 + sides[2] == 1.0) {
    // The MAD fallback needs all deviations: keep the original path exactly.
    reference_statistics_sorted(image, width, height, statistics, true);
    return;
  }
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    reference_rows<Real><<<height, 16>>>(image, width, height, ptr(stats), ptr(rows), true);
  });
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    reference_finish<Real><<<1, 1>>>(ptr(rows), height, ptr(stats));
  });
  checked(cudaGetLastError());
  checked(cudaMemcpy(statistics, ptr(stats), 6 * sizeof(double), cudaMemcpyDeviceToHost));
  if (!(statistics[3] > 0 && statistics[4] > 0))
    throw std::invalid_argument("reference integration has zero or insignificant BWMV scale");
}
namespace {
template<class T> __global__ void copy_coefficients(const T* source, double* destination,
    std::size_t count, std::uint64_t* invalid) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) {
    const double value = source[i];
    destination[i] = value;
    if (!isfinite(value)) atomicAdd(reinterpret_cast<unsigned long long*>(invalid), 1ULL);
  }
}
}
void glass_wbpp_final_copy_coefficients(const void* source, double* destination,
    std::size_t count, bool float32_source, std::uint64_t* invalid) {
  if (float32_source) copy_coefficients<<<blocks(count), 256>>>(static_cast<const float*>(source), destination, count, invalid);
  else copy_coefficients<<<blocks(count), 256>>>(static_cast<const double*>(source), destination, count, invalid);
  checked(cudaGetLastError());
}

void glass_wbpp_final_reference_normalize(const double* clipped, double* output,
                                         const double* statistics, int frames, std::size_t pixels) {
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    reference_normalize<Real><<<blocks(static_cast<std::size_t>(frames) * pixels), 256>>>(
    clipped, output, statistics, frames, pixels);
  });
  checked(cudaGetLastError());
}

void glass_wbpp_reject_launch(double* samples, const std::uint8_t* valid,
                             std::uint8_t* flags, int frames, std::size_t pixels,
                             const WbppRejectionOptions& o,
                             const WbppRejectionWorkspace& w) {
  if (frames < 1 || frames > 4096 || !pixels || !samples || !flags || !w.sorted || !w.indices)
    throw std::invalid_argument("invalid generic rejection dimensions or workspace");
  if (int(o.method) < 0 || int(o.method) > 6)
    throw std::invalid_argument("unsupported generic rejection method");
  if (o.method == WbppRejectionMethod::ESD) {
    if (!valid || !o.esd_critical_values || !o.esd_iterations || o.esd_table_stride < 0)
      throw std::invalid_argument("ESD requires validity and threshold device tables");
    glass_wbpp_esd_launch(samples, valid, flags, w.sorted, w.indices,
        o.esd_critical_values, o.esd_iterations, frames, pixels, o.esd_table_stride, true, 0);
    checked(cudaGetLastError());
    if (!o.clip_low || !o.clip_high) {
      rejection_sides<<<blocks(static_cast<std::size_t>(frames) * pixels), 256>>>(
        flags, static_cast<std::size_t>(frames) * pixels, (o.clip_low ? 1 : 0) | (o.clip_high ? 2 : 0));
      checked(cudaGetLastError());
    }
    if (w.slope) checked(cudaMemset(w.slope, 0, pixels * sizeof(float)));
    return;
  }
  if ((o.method == WbppRejectionMethod::Winsorized || o.method == WbppRejectionMethod::LinearFit ||
       o.method == WbppRejectionMethod::RCR) && (!w.scratch0 || !w.scratch1))
    throw std::invalid_argument("rejection method requires two scratch matrices");
  glass_real::dispatch(glass_real::Component::integration, [&](auto tag) {
    using Real = decltype(tag);
    generic_rejection<Real><<<blocks(pixels), 256>>>(samples, valid, flags, frames, pixels, o, w);
  });
  checked(cudaGetLastError());
}
