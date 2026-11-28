#include "wbpp_measurement_rcr_context.hpp"
#include "wbpp_ln_estimator.hpp"
#include "wbpp_star_detector.hpp"
#include "wbpp_real.cuh"
#include <type_traits>

#include <cuda_runtime.h>
#include "wbpp_measurement_copy_accounting.cuh"
#include "wbpp_measurement_workspace.cuh"
#include <math_constants.h>
#include <thrust/count.h>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/device_allocator.h>
#include <thrust/extrema.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/remove.h>
#include <thrust/tuple.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <limits>
#include <new>

// LN's private scratch follows the explicitly single/default compute stream.
// A memory-pool allocator avoids legacy cudaFree's device-wide transfer stall;
// old toolkits/devices retain an explicit legacy allocator fallback.
bool glass_ln_async_scratch_supported() {
#if CUDART_VERSION >= 11020
  int device=0; cudaGetDevice(&device);
  thread_local int cached_device=-1;
  thread_local bool cached_supported=false;
  if(cached_device!=device) {
    int supported=0;
    const auto error=cudaDeviceGetAttribute(&supported,cudaDevAttrMemoryPoolsSupported,device);
    cached_device=device; cached_supported=error==cudaSuccess && supported!=0;
    if(error!=cudaSuccess) cudaGetLastError();
  }
  return cached_supported;
#else
  return false;
#endif
}
void* glass_ln_scratch_allocate(std::size_t bytes) {
  if(wbpp_measurement_current_workspace) return wbpp_measurement_current_workspace->allocate(bytes);
  void* result=nullptr;
  cudaError_t error;
#if CUDART_VERSION >= 11020
  if(glass_ln_async_scratch_supported()) error=cudaMallocAsync(&result,bytes,nullptr);
  else
#endif
    error=cudaMalloc(&result,bytes);
  if(error==cudaErrorMemoryAllocation) throw std::bad_alloc();
  if(error!=cudaSuccess) throw std::runtime_error(std::string("LN scratch allocation: ")+cudaGetErrorString(error));
  return result;
}
void glass_ln_scratch_free(void* pointer) noexcept {
  if(!pointer)return;
  if(wbpp_measurement_current_workspace) {
    try {wbpp_measurement_current_workspace->deallocate(pointer);} catch(...) {}
    return;
  }
#if CUDART_VERSION >= 11020
  if(glass_ln_async_scratch_supported()) {cudaFreeAsync(pointer,nullptr);return;}
#endif
  cudaFree(pointer);
}
template<class T> struct GlassLNAsyncAllocator : thrust::device_allocator<T> {
  using Base=thrust::device_allocator<T>;
  using pointer=typename Base::pointer;
  using size_type=typename Base::size_type;
  WbppMeasurementWorkspace* workspace=wbpp_measurement_current_workspace;
  template<class U> struct rebind {using other=GlassLNAsyncAllocator<U>;};
  GlassLNAsyncAllocator()=default;
  template<class U> GlassLNAsyncAllocator(const GlassLNAsyncAllocator<U>& other):workspace(other.workspace) {}
  pointer allocate(size_type n) {
    if(n>std::numeric_limits<std::size_t>::max()/sizeof(T)) throw std::overflow_error("LN scratch size overflow");
    return thrust::device_pointer_cast(static_cast<T*>(workspace ? workspace->allocate(n*sizeof(T)) : glass_ln_scratch_allocate(n*sizeof(T))));
  }
  void deallocate(pointer p,size_type) {
    if(workspace)workspace->deallocate(thrust::raw_pointer_cast(p));
    else glass_ln_scratch_free(thrust::raw_pointer_cast(p));
  }
};
template<class T,class U> bool operator==(const GlassLNAsyncAllocator<T>& a,const GlassLNAsyncAllocator<U>& b){return a.workspace==b.workspace;}
template<class T,class U> bool operator!=(const GlassLNAsyncAllocator<T>& a,const GlassLNAsyncAllocator<U>& b){return !(a==b);}
template<class T> using GlassLNVector=thrust::device_vector<T,GlassLNAsyncAllocator<T>>;
struct GlassLNTemporaryAllocator {
  using value_type=char;
  char* allocate(std::ptrdiff_t bytes) {
    if(bytes<0)throw std::overflow_error("negative LN Thrust scratch size");
    return static_cast<char*>(glass_ln_scratch_allocate(std::size_t(bytes)));
  }
  void deallocate(char* pointer,std::size_t){glass_ln_scratch_free(pointer);}
};
inline thread_local GlassLNTemporaryAllocator glass_ln_temporary_allocator;
inline auto glass_ln_policy(){return thrust::cuda::par(glass_ln_temporary_allocator).on(nullptr);}
WbppLNWorkspaceScope::WbppLNWorkspaceScope(WbppMeasurementWorkspace* value)
    :previous_(wbpp_measurement_current_workspace){wbpp_measurement_current_workspace=value;}
WbppLNWorkspaceScope::~WbppLNWorkspaceScope(){wbpp_measurement_current_workspace=previous_;}
WbppMeasurementWorkspace* WbppLNWorkspaceScope::current(){return wbpp_measurement_current_workspace;}
cudaError_t glass_ln_copy(void* target,const void* source,std::size_t bytes,cudaMemcpyKind kind) {
  if(!wbpp_measurement_current_workspace) return cudaMemcpy(target,source,bytes,kind);
  auto error=cudaMemcpyAsync(target,source,bytes,kind,nullptr);
  if(error==cudaSuccess) {
    // Image-independent coefficient vectors can be local host storage. Keep
    // the legacy host-lifetime guarantee while only waiting on compute stream
    // 0; job H2D/D2H nonblocking streams remain independent.
    if(kind==cudaMemcpyDeviceToHost || kind==cudaMemcpyHostToDevice)error=cudaStreamSynchronize(nullptr);
  }
  return error;
}
template<class T> T glass_ln_read(const T* pointer) {
  T result;const auto error=glass_ln_copy(&result,pointer,sizeof(T),cudaMemcpyDeviceToHost);
  if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));
  return result;
}

__global__ void glass_ln_validate_finite(const float* image,std::size_t count,unsigned* bad) {
  const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<count && !isfinite(image[i])) atomicExch(bad,1u);
}
void glass_wbpp_ln_validate_device_image(const float* image,std::size_t count) {
  GlassLNVector<unsigned> bad(1);
  cudaMemsetAsync(thrust::raw_pointer_cast(bad.data()),0,sizeof(unsigned),nullptr);
  glass_ln_validate_finite<<<static_cast<unsigned>((count+255)/256),256>>>(image,count,thrust::raw_pointer_cast(bad.data()));
  auto error=cudaGetLastError();
  if(error!=cudaSuccess) throw std::runtime_error(std::string("LN finite validation: ")+cudaGetErrorString(error));
  unsigned result=0;
  error=glass_ln_copy(&result,thrust::raw_pointer_cast(bad.data()),sizeof(result),cudaMemcpyDeviceToHost);
  if(error!=cudaSuccess) throw std::runtime_error(std::string("LN finite validation completion: ")+cudaGetErrorString(error));
  if(result) throw std::invalid_argument("LN image has nonfinite samples");
}


// Independent CUDA implementation of the measured LN background contract.
// This file uses no PCL runtime, headers, source, or native-generated model.
// Numerical specification: circular multiway order statistics; Mitchell-
// Netravali reduction; clamped Keys interpolation; separable Gaussian.
// It is an integration fragment, intended to be included once in a .cu file.

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>


// Control parameters retain their original values in every precision mode.
// Real changes arithmetic only; all public work and image buffers keep their ABI.
template<class Real> __device__ int ln_int_rn(Real x) {
  return glass_real::to_int(glass_real::rint_(x));
}
template<class T> __host__ __device__ int ln_cast_int(T x) {
  if constexpr (std::is_integral<T>::value) return static_cast<int>(x);
  else return glass_real::to_int(x);
}
template<class Real> __device__ Real ln_ceil(Real x) {
  return -glass_real::floor_(-x);
}
// erfinv/erf have no df64 primitive. They deliberately retain Double evaluation
// for df64; fp32 uses CUDA's Float32 functions. These are reported DP islands.
template<class Real> __device__ Real ln_erf(Real x) {
  if constexpr (std::is_same<Real,float>::value) return erff(x);
  else return Real(erf(glass_real::to_double(x)));
}
template<class Real> __device__ Real ln_erfinv(Real x) {
  if constexpr (std::is_same<Real,float>::value) return erfinvf(x);
  else return Real(erfinv(glass_real::to_double(x)));
}
template<class Real> struct LNArithmeticResult {
  Real location = Real(0), scale = Real(0);
  int begin = 0, end = 0, iterations = 0, status = 0;
  __device__ LNArithmeticResult() : location(0),scale(0) {}
  __device__ LNArithmeticResult(const GlassLNRobustResult& r)
      :location(r.location), scale(r.scale), begin(r.begin), end(r.end),
       iterations(r.iterations), status(r.status) {}
  __device__ operator GlassLNRobustResult() const {
    GlassLNRobustResult r;
    r.location=glass_real::to_double(location);r.scale=glass_real::to_double(scale);
    r.begin=begin;r.end=end;r.iterations=iterations;r.status=status;return r;
  }
};

namespace glass_ln_background {

inline void cuda_check(cudaError_t status, const char* action) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}

struct Settings {
  int layers;
  double downsample;
  float sigma;
  int gaussian_size;
  // Explicit baseline profile, not an assumed universal PixInsight constant.
  int separable_threshold;
};

inline Settings settings(int scale, int separable_threshold = 17) {
  if (separable_threshold < 1)
    throw std::invalid_argument("Gaussian separable threshold must be positive");
  Settings p{};
  p.separable_threshold = separable_threshold;
  switch (scale) {
    case 32: p.layers = 4; p.downsample = .5; break;
    case 64: p.layers = 5; p.downsample = .5; break;
    case 128: p.layers = 6; p.downsample = .5; break;
    case 192: p.layers = 6; p.downsample = 1.0 / 3; break;
    case 256: p.layers = 6; p.downsample = .25; break;
    case 384: p.layers = 6; p.downsample = 1.0 / 6; break;
    case 512: p.layers = 6; p.downsample = .125; break;
    case 768: p.layers = 7; p.downsample = 1.0 / 6; break;
    case 1024: p.layers = 7; p.downsample = .125; break;
    case 1536: p.layers = 8; p.downsample = 1.0 / 6; break;
    case 2048: p.layers = 8; p.downsample = .125; break;
    case 3072: p.layers = 8; p.downsample = 1.0 / 12; break;
    case 4096: p.layers = 9; p.downsample = .125; break;
    case 6144: p.layers = 9; p.downsample = 1.0 / 12; break;
    case 8192: p.layers = 9; p.downsample = .0625; break;
    default: throw std::invalid_argument("background scale must be an effective LN scale");
  }
  p.sigma = static_cast<float>((scale >> 2) * 0.32950511449113046 * p.downsample);
  const float radius = p.sigma * 3.0348541736602783f;
  p.gaussian_size = 2 * std::max(1, static_cast<int>(std::nearbyint(radius))) + 1;
  return p;
}

inline int resized_length(int original, double ratio) {
  return static_cast<int>(std::nearbyint(original * ratio));
}

namespace detail {

__device__ __forceinline__ int bound(int a, int n) {
  return a < 0 ? 0 : (a < n ? a : n - 1);
}

// Reflection about the outside edge of the first/last pixel (edge duplicated).
__device__ __forceinline__ int mirror(int a, int n) {
  if (a < 0) return -a - 1;
  if (a >= n) return 2 * n - 1 - a;
  return a;
}

__device__ __forceinline__ float unit_sample(double value) {
  return static_cast<float>(value < 0 ? 0 : (value > 1 ? 1 : value));
}

__global__ void nearest_kernel(const float* source, float* target,
    int sw, int sh, int tw, int th, int channels) {
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(tw) * th;
  if (id >= plane * channels) return;
  const int x = static_cast<int>(id % tw);
  const int y = static_cast<int>((id / tw) % th);
  const int sx = bound(static_cast<int>(x * (double(sw) / tw) + .5), sw);
  const int sy = bound(static_cast<int>(y * (double(sh) / th) + .5), sh);
  const std::size_t offset = (id / plane) * static_cast<std::size_t>(sw) * sh;
  target[id] = unit_sample(source[offset + static_cast<std::size_t>(sy) * sw + sx]);
}

__global__ void bilinear_kernel(const float* source, float* target,
    int sw, int sh, int tw, int th, int channels) {
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(tw) * th;
  if (id >= plane * channels) return;
  const double x = (id % tw) * (double(sw) / tw);
  const double y = ((id / tw) % th) * (double(sh) / th);
  const int x0 = bound(static_cast<int>(x), sw), x1 = bound(x0 + 1, sw);
  const int y0 = bound(static_cast<int>(y), sh), y1 = bound(y0 + 1, sh);
  const double a = x - x0, b = y - y0, aa = 1 - a;
  source += (id / plane) * static_cast<std::size_t>(sw) * sh;
  const double p00 = source[static_cast<std::size_t>(y0) * sw + x0];
  const double p10 = source[static_cast<std::size_t>(y0) * sw + x1];
  const double p01 = source[static_cast<std::size_t>(y1) * sw + x0];
  const double p11 = source[static_cast<std::size_t>(y1) * sw + x1];
  const double top = fma(aa, p00, __dmul_rn(a, p10));
  const double bottom = fma(aa, p01, __dmul_rn(a, p11));
  const double top_scaled = fma(-b, top, top);
  target[id] = unit_sample(fma(b, bottom, top_scaled));
}

__device__ float rank_middle(float* samples, int count) {
  const int wanted = count / 2;
  int left = 0, right = count - 1;
  while (left < right) {
    const float pivot = samples[left + (right - left) / 2];
    int i = left, j = right;
    while (i <= j) {
      while (samples[i] < pivot) ++i;
      while (samples[j] > pivot) --j;
      if (i <= j) {
        const float temp = samples[i]; samples[i++] = samples[j]; samples[j--] = temp;
      }
    }
    if (wanted <= j) right = j;
    else if (wanted >= i) left = i;
    else break;
  }
  return samples[wanted];
}

__global__ void multiway_median_kernel(const float* source, float* target,
    int width, int height, int channels, int size) {
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(width) * height;
  if (id >= plane * channels) return;
  if (size > width || size > height) { target[id] = 0; return; }
  const int x = static_cast<int>(id % width), y = static_cast<int>((id / width) % height);
  source += (id / plane) * plane;
  const int r = size / 2;
  float samples[81];
  double medians[2];
  for (int way = 0; way < 2; ++way) {
    // Two disks: the wide radius is r+1/2, the narrow radius is r.
    const int four_radius_squared = way == 0 ? size * size : 4 * r * r;
    int count = 0;
    for (int dy = -r; dy <= r; ++dy)
      for (int dx = -r; dx <= r; ++dx)
        if (4 * (dx * dx + dy * dy) <= four_radius_squared)
          samples[count++] = source[static_cast<std::size_t>(mirror(y + dy, height)) * width + mirror(x + dx, width)];
    medians[way] = rank_middle(samples, count);
  }
  target[id] = static_cast<float>((medians[0] + medians[1]) * .5);
}

__device__ __forceinline__ double mitchell(double x) {
  x = fabs(x);
  // B=C=1/3 in the standard Mitchell-Netravali family. Expanded polynomial
  // coefficients retain the defining arithmetic rather than decimal fits.
  constexpr double b = 1.0 / 3, c = 1.0 / 3;
  constexpr double p3 = (12 - 9*b - 6*c) / 6;
  constexpr double p2 = (-18 + 12*b + 6*c) / 6;
  constexpr double p0 = (6 - 2*b) / 6;
  constexpr double q3 = (-b - 6*c) / 6;
  constexpr double q2 = (6*b + 30*c) / 6;
  constexpr double q1 = (-12*b - 48*c) / 6;
  constexpr double q0 = (8*b + 24*c) / 6;
  return x < 1 ? p0 + x*x*(p2 + x*p3) : q0 + x*(q1 + x*(q2 + x*q3));
}

__global__ void mitchell_kernel(const float* source, float* target,
    int sw, int sh, int tw, int th, int channels, int radius) {
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(tw) * th;
  if (id >= plane * channels) return;
  const double x = (id % tw) * (double(sw) / tw);
  const double y = ((id / tw) % th) * (double(sh) / th);
  const int cx = bound(__double2int_rn(x), sw), cy = bound(__double2int_rn(y), sh);
  const double dx = x - cx, dy = y - cy;
  const int rx = min(radius, sw), ry = min(radius, sh);
  const double fx = 2.0 / (rx + .5), fy = 2.0 / (ry + .5);
  source += (id / plane) * static_cast<std::size_t>(sw) * sh;
  double weights[171], result = 0, outer_weight = 0, inner_weight = 0;
  if (rx >= ry) {
    for (int j = -rx; j <= rx; ++j)
      inner_weight += (weights[j + rx] = mitchell(fx * (j - dx)));
    for (int i = -ry; i <= ry; ++i) {
      const double w = mitchell(fy * (i - dy));
      double row = 0;
      const std::size_t offset = static_cast<std::size_t>(mirror(cy + i, sh)) * sw;
      for (int j = -rx; j <= rx; ++j)
        row += double(source[offset + mirror(cx + j, sw)]) * weights[j + rx];
      result += (row / inner_weight) * w;
      outer_weight += w;
    }
  } else {
    for (int i = -ry; i <= ry; ++i)
      inner_weight += (weights[i + ry] = mitchell(fy * (i - dy)));
    for (int j = -rx; j <= rx; ++j) {
      const double w = mitchell(fx * (j - dx));
      double column = 0;
      const int sx = mirror(cx + j, sw);
      for (int i = -ry; i <= ry; ++i)
        column += double(source[static_cast<std::size_t>(mirror(cy + i, sh)) * sw + sx]) * weights[i + ry];
      result += (column / inner_weight) * w;
      outer_weight += w;
    }
  }
  target[id] = unit_sample(result / outer_weight);
}

__device__ __forceinline__ void keys_weights(double t, double* w) {
  // Keys cubic, a=-1/2, written in a factored basis for independent evaluation.
  const double t2 = t*t, t3 = t2*t;
  const double half_t = t*.5, half_t2 = t2*.5, half_t3 = t3*.5;
  const double twice_t2 = t2 + t2, one_half_t3 = t3 + half_t3;
  w[0] = t2 - half_t3 - half_t;
  w[1] = one_half_t3 - twice_t2 - half_t2 + 1;
  w[2] = twice_t2 - one_half_t3 + half_t;
  w[3] = half_t3 - half_t2;
}

__device__ __forceinline__ double keys_sum(const double* p, const double* w) {
  // Native Keys interpolation fuses the first product in each pair. Preserve
  // the second product's separate rounding under the global --fmad=false.
  const double central = fma(p[1], w[1], __dmul_rn(p[2], w[2]));
  const double lobes = fma(p[0], w[0], __dmul_rn(p[3], w[3]));
  return -lobes < central * double(.3f) ? central + lobes : central / (w[1] + w[2]);
}

__global__ void keys_kernel(const float* source, float* target,
    int sw, int sh, int tw, int th, int channels) {
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(tw) * th;
  if (id >= plane * channels) return;
  const double x = (id % tw) * (double(sw) / tw), y = ((id / tw) % th) * (double(sh) / th);
  const int ix = bound(static_cast<int>(x), sw), iy = bound(static_cast<int>(y), sh);
  int xs[4] = {bound(ix - 1, sw), ix, bound(ix + 1, sw), bound(ix + 2, sw)};
  // The final horizontal neighbor reflects at the last source column;
  // vertical neighbors in the XY interpolator remain clamped.
  if (ix == sw - 1) xs[3] = max(0, sw - 2);
  double wx[4], wy[4], rows[4];
  keys_weights(x - ix, wx); keys_weights(y - iy, wy);
  source += (id / plane) * static_cast<std::size_t>(sw) * sh;
  for (int i = 0; i < 4; ++i) {
    double values[4];
    const std::size_t offset = static_cast<std::size_t>(bound(iy + i - 1, sh)) * sw;
    for (int j = 0; j < 4; ++j) values[j] = source[offset + xs[j]];
    rows[i] = keys_sum(values, wx);
  }
  target[id] = unit_sample(keys_sum(rows, wy));
}

__global__ void gaussian_weights_kernel(float* row, float* column, float sigma, int size) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int radius = size / 2;
  const double denominator = 2.0 * sigma * sigma;
  double weight = 0;
  for (int i = 0; i < size; ++i) {
    const double x = i - radius;
    row[i] = static_cast<float>(exp(-(x*x) / denominator));
    weight += double(row[i]);
  }
  const double row_scale = 1.0 / weight;
  const double column_scale = 1.0 / ((weight * weight) * row_scale);
  for (int i = 0; i < size; ++i) {
    column[i] = static_cast<float>(row[i] * column_scale);
    row[i] = static_cast<float>(row[i] * row_scale);
  }
}

__global__ void gaussian_matrix_kernel(float* weights, float sigma, int size) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  const int radius = size / 2;
  const double denominator = 2.0 * sigma * sigma;
  double sum = 0;
  for (int y = -radius; y <= radius; ++y)
    for (int x = -radius; x <= radius; ++x) {
      const int i = (y + radius) * size + x + radius;
      weights[i] = static_cast<float>(exp(-(double(x)*x + double(y)*y) / denominator));
      sum += weights[i];
    }
  for (int i = 0; i < size * size; ++i) weights[i] = static_cast<float>(weights[i] / sum);
}

__global__ void gaussian_matrix_pass_kernel(const float* source, float* target,
    int width, int height, int channels, const float* weights, int size, int spacing = 1) {
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(width) * height;
  if (id >= plane * channels) return;
  source += (id / plane) * plane;
  const int x = static_cast<int>(id % width), y = static_cast<int>((id / width) % height), radius = size / 2;
  float acc = 0;
  const int count = size * size;
  for (int begin = 0, group = 3; begin < count; ) {
    float partial = 0;
    for (int j = 0; j < group; ++j) {
      const int k = begin + j;
      const float v = source[std::size_t(mirror(y + (k / size - radius) * spacing, height)) * width + mirror(x + (k % size - radius) * spacing, width)];
      if (group == 1)
        partial = fmaf(weights[k], v, acc);
      else if (j == 1 || (j > 1 && x >= (width / (group == 3 ? 16 : 8)) * (group == 3 ? 16 : 8)))
        partial = fmaf(weights[k], v, partial);
      else partial = __fadd_rn(partial, __fmul_rn(weights[k], v));
    }
    acc = group == 1 ? partial : __fadd_rn(acc, partial);
    begin += group;
    const int left = count - begin;
    group = left >= 8 ? 8 : (left >= 4 ? 4 : (left >= 2 ? 2 : 1));
  }
  target[id] = acc;
}

__device__ __forceinline__ float convolution_sample(const float* source,
    int x, int y, int width, int height, int k, int radius, bool vertical) {
  if (vertical) y = mirror(y + k - radius, height);
  else x = mirror(x + k - radius, width);
  return source[static_cast<std::size_t>(y) * width + x];
}

__global__ void gaussian_pass_kernel(const float* source, float* target,
    int width, int height, int channels, const float* weights, int size, bool vertical) {
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(width) * height;
  if (id >= plane * channels) return;
  source += (id / plane) * plane;
  const int x = static_cast<int>(id % width), y = static_cast<int>((id / width) % height), radius = size / 2;
  float accumulator = 0;
  if (size <= 9) {
    accumulator = weights[0] * convolution_sample(source, x, y, width, height, 0, radius, vertical);
    for (int k = 1; k < size; ++k)
      accumulator = fmaf(weights[k], convolution_sample(source, x, y, width, height, k, radius, vertical), accumulator);
  } else {
    // The baseline SIMD arithmetic uses mixed multiply/add and FMA. Its
    // scalar row tail uses sequential FMA. Retain these rounding boundaries
    // explicitly on CUDA; the column pass restarts them in 2048-pixel strips.
    int begin = 0, group = 3;
    while (begin < size) {
      float partial = weights[begin] * convolution_sample(source, x, y, width, height, begin, radius, vertical);
      const int cx = vertical ? x % 2048 : x;
      const int cw = vertical ? min(2048, width - (x / 2048) * 2048) : width;
      for (int k = begin + 1; k < begin + group; ++k) {
        const bool use_fma = k == begin + 1 || cx >= (cw / (group == 3 ? 16 : 8)) * (group == 3 ? 16 : 8);
        const float sample = convolution_sample(source, x, y, width, height, k, radius, vertical);
        partial = use_fma ? fmaf(weights[k], sample, partial) : __fadd_rn(partial, __fmul_rn(weights[k], sample));
      }
      accumulator = group == 1 ? fmaf(weights[begin], convolution_sample(source, x, y, width, height, begin, radius, vertical), accumulator) : (begin == 0 ? partial : __fadd_rn(accumulator, partial));
      begin += group;
      const int left = size - begin;
      group = left >= 8 ? 8 : (left >= 4 ? 4 : (left >= 2 ? 2 : 1));
    }
  }
  target[id] = accumulator;
}

template<class Real>
__device__ __forceinline__ float unit_sample_r(Real value) {
  using namespace glass_real;
  return to_float(value < 0 ? 0 : (value > 1 ? 1 : value));
}

template<class Real>
__global__ void nearest_kernel_r(const float* source, float* target,
    int sw, int sh, int tw, int th, int channels) {
  using namespace glass_real;
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(tw) * th;
  if (id >= plane * channels) return;
  const int x = ln_cast_int(id % tw);
  const int y = ln_cast_int((id / tw) % th);
  const int sx = bound(ln_cast_int(x * (Real(sw) / tw) + Real(.5)), sw);
  const int sy = bound(ln_cast_int(y * (Real(sh) / th) + Real(.5)), sh);
  const std::size_t offset = (id / plane) * static_cast<std::size_t>(sw) * sh;
  target[id] = unit_sample_r<Real>(source[offset + static_cast<std::size_t>(sy) * sw + sx]);
}

template<class Real>
__global__ void bilinear_kernel_r(const float* source, float* target,
    int sw, int sh, int tw, int th, int channels) {
  using namespace glass_real;
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(tw) * th;
  if (id >= plane * channels) return;
  const Real x = (id % tw) * (Real(sw) / tw);
  const Real y = ((id / tw) % th) * (Real(sh) / th);
  const int x0 = bound(to_int(x), sw), x1 = bound(x0 + 1, sw);
  const int y0 = bound(to_int(y), sh), y1 = bound(y0 + 1, sh);
  const Real a = x - x0, b = y - y0, aa = 1 - a;
  source += (id / plane) * static_cast<std::size_t>(sw) * sh;
  const Real p00 = source[static_cast<std::size_t>(y0) * sw + x0];
  const Real p10 = source[static_cast<std::size_t>(y0) * sw + x1];
  const Real p01 = source[static_cast<std::size_t>(y1) * sw + x0];
  const Real p11 = source[static_cast<std::size_t>(y1) * sw + x1];
  const Real top = fma_rn(aa, p00, mul_rn(a, p10));
  const Real bottom = fma_rn(aa, p01, mul_rn(a, p11));
  const Real top_scaled = fma_rn(-b, top, top);
  target[id] = unit_sample_r<Real>(fma_rn(b, bottom, top_scaled));
}

template<class Real>
__global__ void multiway_median_kernel_r(const float* source, float* target,
    int width, int height, int channels, int size) {
  using namespace glass_real;
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(width) * height;
  if (id >= plane * channels) return;
  if (size > width || size > height) { target[id] = 0; return; }
  const int x = ln_cast_int(id % width), y = ln_cast_int((id / width) % height);
  source += (id / plane) * plane;
  const int r = size / 2;
  float samples[81];
  Real medians[2];
  for (int way = 0; way < 2; ++way) {
    // Two disks: the wide radius is r+1/2, the narrow radius is r.
    const int four_radius_squared = way == 0 ? size * size : 4 * r * r;
    int count = 0;
    for (int dy = -r; dy <= r; ++dy)
      for (int dx = -r; dx <= r; ++dx)
        if (4 * (dx * dx + dy * dy) <= four_radius_squared)
          samples[count++] = source[static_cast<std::size_t>(mirror(y + dy, height)) * width + mirror(x + dx, width)];
    medians[way] = rank_middle(samples, count);
  }
  target[id] = to_float((medians[0] + medians[1]) * Real(.5));
}

template<class Real>
__device__ __forceinline__ Real mitchell_r(Real x) {
  using namespace glass_real;
  x = abs_(x);
  // B=C=1/3 in the standard Mitchell-Netravali family. Expanded polynomial
  // coefficients retain the defining arithmetic rather than decimal fits.
  const Real b = Real(1.0) / 3, c = Real(1.0) / 3;
  const Real p3 = (12 - 9*b - 6*c) / 6;
  const Real p2 = (-18 + 12*b + 6*c) / 6;
  const Real p0 = (6 - 2*b) / 6;
  const Real q3 = (-b - 6*c) / 6;
  const Real q2 = (6*b + 30*c) / 6;
  const Real q1 = (-12*b - 48*c) / 6;
  const Real q0 = (8*b + 24*c) / 6;
  return x < 1 ? p0 + x*x*(p2 + x*p3) : q0 + x*(q1 + x*(q2 + x*q3));
}

template<class Real>
__global__ void mitchell_kernel_r(const float* source, float* target,
    int sw, int sh, int tw, int th, int channels, int radius) {
  using namespace glass_real;
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(tw) * th;
  if (id >= plane * channels) return;
  const Real x = (id % tw) * (Real(sw) / tw);
  const Real y = ((id / tw) % th) * (Real(sh) / th);
  const int cx = bound(ln_int_rn(x), sw), cy = bound(ln_int_rn(y), sh);
  const Real dx = x - cx, dy = y - cy;
  const int rx = min(radius, sw), ry = min(radius, sh);
  const Real fx = Real(2.0) / (rx + Real(.5)), fy = Real(2.0) / (ry + Real(.5));
  source += (id / plane) * static_cast<std::size_t>(sw) * sh;
  Real weights[171], result = 0, outer_weight = 0, inner_weight = 0;
  if (rx >= ry) {
    for (int j = -rx; j <= rx; ++j)
      inner_weight += (weights[j + rx] = mitchell_r<Real>(fx * (j - dx)));
    for (int i = -ry; i <= ry; ++i) {
      const Real w = mitchell_r<Real>(fy * (i - dy));
      Real row = 0;
      const std::size_t offset = static_cast<std::size_t>(mirror(cy + i, sh)) * sw;
      for (int j = -rx; j <= rx; ++j)
        row += Real(source[offset + mirror(cx + j, sw)]) * weights[j + rx];
      result += (row / inner_weight) * w;
      outer_weight += w;
    }
  } else {
    for (int i = -ry; i <= ry; ++i)
      inner_weight += (weights[i + ry] = mitchell_r<Real>(fy * (i - dy)));
    for (int j = -rx; j <= rx; ++j) {
      const Real w = mitchell_r<Real>(fx * (j - dx));
      Real column = 0;
      const int sx = mirror(cx + j, sw);
      for (int i = -ry; i <= ry; ++i)
        column += Real(source[static_cast<std::size_t>(mirror(cy + i, sh)) * sw + sx]) * weights[i + ry];
      result += (column / inner_weight) * w;
      outer_weight += w;
    }
  }
  target[id] = unit_sample_r<Real>(result / outer_weight);
}

template<class Real>
__device__ __forceinline__ void keys_weights_r(Real t, Real* w) {
  using namespace glass_real;
  // Keys cubic, a=-1/2, written in a factored basis for independent evaluation.
  const Real t2 = t*t, t3 = t2*t;
  const Real half_t = t*Real(.5), half_t2 = t2*Real(.5), half_t3 = t3*Real(.5);
  const Real twice_t2 = t2 + t2, one_half_t3 = t3 + half_t3;
  w[0] = t2 - half_t3 - half_t;
  w[1] = one_half_t3 - twice_t2 - half_t2 + 1;
  w[2] = twice_t2 - one_half_t3 + half_t;
  w[3] = half_t3 - half_t2;
}

template<class Real>
__device__ __forceinline__ Real keys_sum_r(const Real* p, const Real* w) {
  using namespace glass_real;
  // Native Keys interpolation fuses the first product in each pair. Preserve
  // the second product's separate rounding under the global --fmad=false.
  const Real central = fma_rn(p[1], w[1], mul_rn(p[2], w[2]));
  const Real lobes = fma_rn(p[0], w[0], mul_rn(p[3], w[3]));
  return -lobes < central * Real(.3f) ? central + lobes : central / (w[1] + w[2]);
}

template<class Real>
__global__ void keys_kernel_r(const float* source, float* target,
    int sw, int sh, int tw, int th, int channels) {
  using namespace glass_real;
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(tw) * th;
  if (id >= plane * channels) return;
  const Real x = (id % tw) * (Real(sw) / tw), y = ((id / tw) % th) * (Real(sh) / th);
  const int ix = bound(to_int(x), sw), iy = bound(to_int(y), sh);
  int xs[4] = {bound(ix - 1, sw), ix, bound(ix + 1, sw), bound(ix + 2, sw)};
  // The final horizontal neighbor reflects at the last source column;
  // vertical neighbors in the XY interpolator remain clamped.
  if (ix == sw - 1) xs[3] = max(0, sw - 2);
  Real wx[4], wy[4], rows[4];
  keys_weights_r<Real>(x - ix, wx); keys_weights_r<Real>(y - iy, wy);
  source += (id / plane) * static_cast<std::size_t>(sw) * sh;
  for (int i = 0; i < 4; ++i) {
    Real values[4];
    const std::size_t offset = static_cast<std::size_t>(bound(iy + i - 1, sh)) * sw;
    for (int j = 0; j < 4; ++j) values[j] = source[offset + xs[j]];
    rows[i] = keys_sum_r<Real>(values, wx);
  }
  target[id] = unit_sample_r<Real>(keys_sum_r<Real>(rows, wy));
}

inline unsigned blocks(std::size_t count) { return static_cast<unsigned>((count + 127) / 128); }

struct DeviceStorage {
  float* data = nullptr;
  explicit DeviceStorage(std::size_t count) {
    data=static_cast<float*>(glass_ln_scratch_allocate(count*sizeof(float)));
  }
  ~DeviceStorage() { glass_ln_scratch_free(data); }
  DeviceStorage(const DeviceStorage&) = delete;
  DeviceStorage& operator=(const DeviceStorage&) = delete;
};

}  // namespace detail

// All pointers address CUDA allocations. Images are planar Float32, with no
// row padding. All image evaluation stays on the caller's CUDA stream.
inline void resize_nearest(const float* input, float* output,
    int sw, int sh, int dw, int dh, int channels, cudaStream_t stream = nullptr) {
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      detail::nearest_kernel<<<detail::blocks(std::size_t(dw) * dh * channels), 128, 0, stream>>>(input, output, sw, sh, dw, dh, channels);
    else
      detail::nearest_kernel_r<Real><<<detail::blocks(std::size_t(dw) * dh * channels), 128, 0, stream>>>(input, output, sw, sh, dw, dh, channels);
  });
  cuda_check(cudaGetLastError(), "LN nearest resample");
}

inline void resize_bilinear(const float* input, float* output,
    int sw, int sh, int dw, int dh, int channels, cudaStream_t stream = nullptr) {
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      detail::bilinear_kernel<<<detail::blocks(std::size_t(dw) * dh * channels), 128, 0, stream>>>(input, output, sw, sh, dw, dh, channels);
    else
      detail::bilinear_kernel_r<Real><<<detail::blocks(std::size_t(dw) * dh * channels), 128, 0, stream>>>(input, output, sw, sh, dw, dh, channels);
  });
  cuda_check(cudaGetLastError(), "LN bilinear resample");
}

// a contains input on entry and residual on return (pointer may be exchanged
// with b). a,b,c each provide width*height*channels float samples.
inline void median_residual(float*& a, float*& b, float* c,
    int width, int height, int channels, int layers, cudaStream_t stream = nullptr) {
  if (width < 1 || height < 1 || channels < 1 || layers < 1 || layers > 9)
    throw std::invalid_argument("invalid LN median residual geometry");
  const std::size_t count = std::size_t(width) * height * channels;
  for (int layer = 0; layer < layers; ++layer) {
    const int size = 1 + (2 << layer);
    if (size <= 9) {
      glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
        using Real = decltype(tag);
        if constexpr (std::is_same<Real, double>::value)
          detail::multiway_median_kernel<<<detail::blocks(count), 128, 0, stream>>>(a, b, width, height, channels, size);
        else
          detail::multiway_median_kernel_r<Real><<<detail::blocks(count), 128, 0, stream>>>(a, b, width, height, channels, size);
      });
    } else {
      const double ratio = 9.0 / size;
      const int dw = resized_length(width, ratio), dh = resized_length(height, ratio);
      if (dw < 1 || dh < 1) throw std::invalid_argument("LN median residual reduces to an empty image");
      const int radius = static_cast<int>(1.5 * (double(size) / 9));
      const std::size_t small_count = std::size_t(dw) * dh * channels;
      glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
        using Real = decltype(tag);
        if constexpr (std::is_same<Real, double>::value)
          detail::mitchell_kernel<<<detail::blocks(small_count), 128, 0, stream>>>(a, b, width, height, dw, dh, channels, radius);
        else
          detail::mitchell_kernel_r<Real><<<detail::blocks(small_count), 128, 0, stream>>>(a, b, width, height, dw, dh, channels, radius);
      });
      glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
        using Real = decltype(tag);
        if constexpr (std::is_same<Real, double>::value)
          detail::multiway_median_kernel<<<detail::blocks(small_count), 128, 0, stream>>>(b, c, dw, dh, channels, 9);
        else
          detail::multiway_median_kernel_r<Real><<<detail::blocks(small_count), 128, 0, stream>>>(b, c, dw, dh, channels, 9);
      });
      glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
        using Real = decltype(tag);
        if constexpr (std::is_same<Real, double>::value)
          detail::keys_kernel<<<detail::blocks(count), 128, 0, stream>>>(c, b, dw, dh, width, height, channels);
        else
          detail::keys_kernel_r<Real><<<detail::blocks(count), 128, 0, stream>>>(c, b, dw, dh, width, height, channels);
      });
    }
    cuda_check(cudaGetLastError(), "LN multiscale median residual");
    std::swap(a, b);
  }
}

inline void gaussian(const float* input, float* scratch, float* output,
    int width, int height, int channels, const Settings& p, cudaStream_t stream = nullptr) {
  // Native uses FFT when its Gaussian support spans an image dimension.
  // Valid LN geometries avoid that branch; never substitute zero or a
  // different boundary condition for it.
  if (p.gaussian_size >= width || p.gaussian_size >= height)
    throw std::invalid_argument("LN background FFT branch is not implemented for this geometry");
  if (p.gaussian_size < p.separable_threshold) {
    detail::DeviceStorage matrix(std::size_t(p.gaussian_size) * p.gaussian_size);
    detail::gaussian_matrix_kernel<<<1, 1, 0, stream>>>(matrix.data, p.sigma, p.gaussian_size);
    detail::gaussian_matrix_pass_kernel<<<detail::blocks(std::size_t(width) * height * channels), 128, 0, stream>>>(input, output, width, height, channels, matrix.data, p.gaussian_size);
    cuda_check(cudaGetLastError(), "LN background matrix Gaussian");
    return;
  }
  detail::DeviceStorage filters(2 * p.gaussian_size);
  detail::gaussian_weights_kernel<<<1, 1, 0, stream>>>(filters.data, filters.data + p.gaussian_size, p.sigma, p.gaussian_size);
  const unsigned grid = detail::blocks(std::size_t(width) * height * channels);
  detail::gaussian_pass_kernel<<<grid, 128, 0, stream>>>(input, scratch, width, height, channels, filters.data, p.gaussian_size, false);
  detail::gaussian_pass_kernel<<<grid, 128, 0, stream>>>(scratch, output, width, height, channels, filters.data + p.gaussian_size, p.gaussian_size, true);
  cuda_check(cudaGetLastError(), "LN background Gaussian");
}

// Pure background function: does not perform rejection, source filling,
// normalization bias subtraction, or local coefficient grid generation.
// scale is the already quantized/effective LN process scale.
inline void estimate(const float* input, float* output,
    int width, int height, int channels, int scale, cudaStream_t stream = nullptr,
    int separable_threshold = 17) {
  if (!input || !output || width < 1 || height < 1 || channels < 1)
    throw std::invalid_argument("invalid LN background image");
  const Settings p = settings(scale, separable_threshold);
  const int dw = resized_length(width, p.downsample), dh = resized_length(height, p.downsample);
  if (dw < 1 || dh < 1) throw std::invalid_argument("LN background reduces to an empty image");
  const std::size_t count = std::size_t(dw) * dh * channels;
  detail::DeviceStorage first(count), second(count), third(count);
  float* a = first.data; float* b = second.data; float* c = third.data;
  resize_nearest(input, a, width, height, dw, dh, channels, stream);
  median_residual(a, b, c, dw, dh, channels, p.layers, stream);
  gaussian(a, b, c, dw, dh, channels, p, stream);
  resize_bilinear(c, output, dw, dh, width, height, channels, stream);
}

}  // namespace glass_ln_background


#include <cuda_runtime.h>

// Independent arithmetic expression of the Double B-spline evaluation used
// by the native LN repair grid. Development evidence: ImageCalibration
// BicubicBSplineInterpolation<double>::operator(), RVA 0x9d7f0, plus public
// tensor-product cubic B-spline formulas. No native code is called at runtime.
// This fragment still requires validation against a clipped-pixel oracle.
namespace glass_ln_fill_math {

struct CubicWeights {
  double w[4];
  double cube;
  double complement_cube;
};

__device__ __forceinline__ CubicWeights weights(double t) {
  constexpr double sixth = 1.0 / 6.0;
  const double square = __dmul_rn(t, t);
  const double cube = __dmul_rn(square, t);
  const double complement = __dsub_rn(1.0, t);
  const double complement_square = fma(-complement, t, complement);
  const double complement_cube = fma(-complement_square, t, complement_square);
  CubicWeights result;
  result.cube = cube;
  result.complement_cube = complement_cube;
  result.w[0] = __dmul_rn(complement_cube, sixth);
  result.w[1] = fma(sixth, fma(3.0, cube, -__dmul_rn(6.0, square)), 2.0 / 3.0);
  result.w[2] = __dadd_rn(fma(.5, t, fma(.5, square, -__dmul_rn(.5, cube))), sixth);
  result.w[3] = __dmul_rn(cube, sixth);
  return result;
}

// top_left is the sample preceding floor(x),floor(y) in each direction;
// fx,fy are the fractional parts. The repair grid already has two pad cells.
__device__ __forceinline__ double interpolate(
    const double* top_left, int stride, double fx, double fy) {
  const CubicWeights x = weights(fx), y = weights(fy);
  double row[4];
  for (int j = 0; j < 4; ++j) {
    const double* p = top_left + j * stride;
    const double left = fma(x.w[0], p[0], __dmul_rn(x.w[1], p[1]));
    const double right = (j == 0 || j == 3)
        ? fma(x.w[3], p[3], __dmul_rn(x.w[2], p[2]))
        : fma(x.w[2], p[2], __dmul_rn(x.w[3], p[3]));
    row[j] = __dadd_rn(left, right);
  }
  // Outer rows share the final reciprocal-six multiply in the baseline
  // evaluator; expanding to four separately weighted rows changes rounding.
  double value = __dmul_rn(fma(y.complement_cube, row[0], __dmul_rn(y.cube, row[3])), 1.0 / 6.0);
  value = fma(y.w[1], row[1], value);
  return fma(y.w[2], row[2], value);
}

template<class Real> struct CubicWeightsR {
  Real w[4], cube, complement_cube;
};
template<class Real>
__device__ __forceinline__ CubicWeightsR<Real> weights_r(Real t) {
  using namespace glass_real;
  const Real sixth = Real(1.0) / Real(6.0);
  const Real square = mul_rn(t, t);
  const Real cube = mul_rn(square, t);
  const Real complement = sub_rn(Real(1.0), t);
  const Real complement_square = fma_rn(-complement, t, complement);
  const Real complement_cube = fma_rn(-complement_square, t, complement_square);
  CubicWeightsR<Real> result;
  result.cube = cube;
  result.complement_cube = complement_cube;
  result.w[0] = mul_rn(complement_cube, sixth);
  result.w[1] = fma_rn(sixth, fma_rn(Real(3.0), cube, -mul_rn(Real(6.0), square)), Real(2.0) / Real(3.0));
  result.w[2] = add_rn(fma_rn(Real(.5), t, fma_rn(Real(.5), square, -mul_rn(Real(.5), cube))), sixth);
  result.w[3] = mul_rn(cube, sixth);
  return result;
}

template<class Real>
__device__ __forceinline__ Real interpolate_r(
    const double* top_left, int stride, Real fx, Real fy) {
  using namespace glass_real;
  const CubicWeightsR<Real> x = weights_r<Real>(fx), y = weights_r<Real>(fy);
  Real row[4];
  for (int j = 0; j < 4; ++j) {
    const double* p = top_left + j * stride;
    const Real left = fma_rn(x.w[0], Real(p[0]), mul_rn(x.w[1], Real(p[1])));
    const Real right = (j == 0 || j == 3)
        ? fma_rn(x.w[3], Real(p[3]), mul_rn(x.w[2], Real(p[2])))
        : fma_rn(x.w[2], Real(p[2]), mul_rn(x.w[3], Real(p[3])));
    row[j] = add_rn(left, right);
  }
  // Outer rows share the final reciprocal-six multiply in the baseline
  // evaluator; expanding to four separately weighted rows changes rounding.
  Real value = mul_rn(fma_rn(y.complement_cube, row[0], mul_rn(y.cube, row[3])), Real(1.0) / Real(6.0));
  value = fma_rn(y.w[1], row[1], value);
  return fma_rn(y.w[2], row[2], value);
}

}  // namespace glass_ln_fill_math


namespace {

void check(cudaError_t result, const char* operation) {
  if (result != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

// Independent order statistic selection, used only on device work buffers.
__device__ double select_k(double* a, int n, int wanted) {
  int lo = 0, hi = n - 1;
  while (lo < hi) {
    const double pivot = a[lo + (hi - lo) / 2];
    int left = lo, right = hi;
    while (left <= right) {
      while (a[left] < pivot) ++left;
      while (a[right] > pivot) --right;
      if (left <= right) {
        const double tmp = a[left]; a[left] = a[right]; a[right] = tmp;
        ++left; --right;
      }
    }
    if (wanted <= right) hi = right;
    else if (wanted >= left) lo = left;
    else break;
  }
  return a[wanted];
}

__device__ double median_work(double* data, int n) {
  const double upper = select_k(data, n, n / 2);
  if (n & 1) return upper;
  return 0.5 * (upper + select_k(data, n, n / 2 - 1));
}

__device__ double sorted_median(const double* values, int n) {
  if (n & 1) return values[n / 2];
  return 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

__device__ void heap_sort(double* a, int n) {
  for (int root = n / 2 - 1; root >= 0; --root) {
    int p = root;
    for (;;) {
      int child = 2 * p + 1;
      if (child >= n) break;
      if (child + 1 < n && a[child] < a[child + 1]) ++child;
      if (!(a[p] < a[child])) break;
      const double tmp = a[p]; a[p] = a[child]; a[child] = tmp;
      p = child;
    }
  }
  for (int end = n - 1; end > 0; --end) {
    const double tmp = a[0]; a[0] = a[end]; a[end] = tmp;
    int p = 0;
    for (;;) {
      int child = 2 * p + 1;
      if (child >= end) break;
      if (child + 1 < end && a[child] < a[child + 1]) ++child;
      if (!(a[p] < a[child])) break;
      const double swap = a[p]; a[p] = a[child]; a[child] = swap;
      p = child;
    }
  }
}

__device__ double correction(int count) {
  return 1.0 / (1.0 - 2.9442 * pow(static_cast<double>(count), -1.073));
}

// The slope derivative of the L1 line objective. Intercept is the median of
// y-b*x. Tiny relative residuals contribute no derivative (the robust fit's
// documented numerical dead zone). The fit has an intercept; it is not OLS.
__device__ double l1_objective(
    const double* x, const double* y, int n, double slope,
    double* work, double& intercept) {
  for (int k = 0; k < n; ++k) work[k] = fma(-slope, x[k], y[k]);
  intercept = median_work(work, n);
  double derivative = 0;
  for (int k = 0; k < n; ++k) {
    double residual = fma(-slope, x[k], y[k] - intercept);
    if (y[k] != 0) residual /= fabs(y[k]);
    if (fabs(residual) > 2.5e-16)
      derivative += residual >= 0 ? x[k] : -x[k];
  }
  return derivative;
}

__device__ double l1_at_one(
    const double* x, const double* y, int n, double* work) {
  // Four-lane accumulation records a reproducible order instead of depending
  // on a CUDA reduction tree or implicit FMA contraction.
  double sx[4] = {}, sy[4] = {}, sxy[4] = {}, sxx[4] = {};
  int k = 0;
  for (; k + 4 <= n; k += 4)
    for (int lane = 0; lane < 4; ++lane) {
      const double xx = x[k + lane], yy = y[k + lane];
      sx[lane] += xx; sy[lane] += yy;
      sxy[lane] = fma(xx, yy, sxy[lane]);
      sxx[lane] = fma(xx, xx, sxx[lane]);
    }
  double px[2] = {sx[0] + sx[2], sx[1] + sx[3]};
  double py[2] = {sy[0] + sy[2], sy[1] + sy[3]};
  double pxy[2] = {sxy[0] + sxy[2], sxy[1] + sxy[3]};
  double pxx[2] = {sxx[0] + sxx[2], sxx[1] + sxx[3]};
  if (n - k == 3) {
    for (int lane = 0; lane < 2; ++lane) {
      const double xx = x[k + lane], yy = y[k + lane];
      px[lane] += xx; py[lane] += yy;
      pxy[lane] = fma(xx, yy, pxy[lane]);
      pxx[lane] = fma(xx, xx, pxx[lane]);
    }
    k += 2;
  }
  double sumx = px[0] + px[1], sumy = py[0] + py[1];
  double sumxy = pxy[0] + pxy[1], sumxx = pxx[0] + pxx[1];
  for (; k < n; ++k) {
    sumx += x[k]; sumy += y[k]; sumxy += x[k] * y[k];
    sumxx = fma(x[k], x[k], sumxx);
  }
  const double denominator = fma(sumxx, static_cast<double>(n), -(sumx * sumx));
  if (!(denominator > 0)) return CUDART_NAN;
  double a = fma(-sumx, sumxy, sumxx * sumy) / denominator;
  double b = fma(-sumx, sumy, n * sumxy) / denominator;
  double squares[4] = {};
  k = 0;
  for (; k + 4 <= n; k += 4)
    for (int lane = 0; lane < 4; ++lane) {
      const double r = fma(-b, x[k + lane], y[k + lane] - a);
      squares[lane] = fma(r, r, squares[lane]);
    }
  double sq[2] = {squares[0] + squares[2], squares[1] + squares[3]};
  if (n - k >= 2) {
    for (int lane = 0; lane < 2; ++lane) {
      const double r = fma(-b, x[k + lane], y[k + lane] - a);
      sq[lane] = fma(r, r, sq[lane]);
    }
    k += 2;
  }
  double residual_square = sq[0] + sq[1];
  for (; k < n; ++k) {
    const double r = fma(-b, x[k], y[k] - a);
    residual_square = fma(r, r, residual_square);
  }
  const double slope_variance = residual_square * (1.0 / denominator);
  if (slope_variance > 0) {
    const double step_scale = sqrt(slope_variance);
    double first = b;
    double ffirst = l1_objective(x, y, n, b, work, a);
    double second = b + (ffirst >= 0 ? 3 * step_scale : -3 * step_scale);
    if (second != b) {
      double fsecond = l1_objective(x, y, n, second, work, a);
      double step = second - first;
      for (int expand = 0; ffirst * fsecond > 0 && expand < 256; ++expand) {
        step = (second - first) * 1.6;
        b = second + step;
        first = second; ffirst = fsecond; second = b;
        fsecond = l1_objective(x, y, n, second, work, a);
      }
      if (ffirst * fsecond > 0) return CUDART_NAN;
      for (int iteration = 0; fabs(step) > step_scale * 0.01 && iteration < 256; ++iteration) {
        b = fma(step, 0.5, first);
        if (b == first || b == second) break;
        const double derivative = l1_objective(x, y, n, b, work, a);
        if (derivative * ffirst >= 0) { first = b; ffirst = derivative; }
        else second = b;
        step = second - first;
      }
    }
  }
  return a + b;
}

__device__ double robust_deviation(
    const double* values, int n, double center, int phase,
    double* deviations, double* quantiles, double* work) {
  if (n < 2) return 0;
  for (int k = 0; k < n; ++k) deviations[k] = fabs(values[k] - center);
  const int fit_count = static_cast<int>(0.683 * n + 0.317);
  if (phase != 0 || fit_count < 8)
    return correction(n) * select_k(deviations, n, static_cast<int>(0.683 * n));
  heap_sort(deviations, n);
  for (int k = 0; k < fit_count; ++k)
    quantiles[k] = 1.4142135623730950488 * erfinv((k + 1.0 - 0.317) / n);
  const double at_one = l1_at_one(quantiles, deviations, fit_count, work);
  if (isfinite(at_one)) return correction(n) * at_one;
  return correction(n) * deviations[static_cast<int>(0.683 * n)];
}

__device__ double probability(double z) {
  return 0.5 * (1.0 - erf(z * 0.7071067811865475244));
}

// Builtin Double vectors use the common 16-lane compensated statistics
// contract. PSFScale's custom sample objects use generic ordered arithmetic.
// Keep these distinct: algebraically equal reductions change boundary bits.
__device__ void vector_moments(const double* values, int count, double center,
                               double& sum, double& squares) {
  double total[2] = {}, correction[2] = {};
  for (int start = 0; start < count; start += 65536) {
    double lane_sum[2][16] = {}, lane_error[2][16] = {};
    const int end = min(count, start + 65536);
    for (int i = start; i < end; ++i) {
      const int lane = (i - start) % 16;
      const double d = __dsub_rn(values[i], center);
      const double term[2] = {d, __dmul_rn(d, d)};
      for (int k = 0; k < 2; ++k) {
        const double y = __dsub_rn(term[k], lane_error[k][lane]);
        const double t = __dadd_rn(lane_sum[k][lane], y);
        lane_error[k][lane] = __dsub_rn(__dsub_rn(t, lane_sum[k][lane]), y);
        lane_sum[k][lane] = t;
      }
    }
    for (int span = 1; span < 16; span *= 2)
      for (int lane = 0; lane < 16; lane += 2 * span)
        for (int k = 0; k < 2; ++k) {
          lane_sum[k][lane] = __dadd_rn(lane_sum[k][lane], lane_sum[k][lane + span]);
          lane_error[k][lane] = __dadd_rn(lane_error[k][lane], lane_error[k][lane + span]);
        }
    for (int k = 0; k < 2; ++k) {
      const double block = __dsub_rn(lane_sum[k][0], lane_error[k][0]);
      const double y = __dsub_rn(block, correction[k]);
      const double t = __dadd_rn(total[k], y);
      correction[k] = __dsub_rn(__dsub_rn(t, total[k]), y);
      total[k] = t;
    }
  }
  sum = __dsub_rn(total[0], correction[0]);
  squares = __dsub_rn(total[1], correction[1]);
}

__global__ void robust_kernel(
    const double* values, int n, double threshold, int large_sample,
    double* scratch, GlassLNRobustResult* result) {
  if (threadIdx.x || blockIdx.x) return;
  GlassLNRobustResult r;
  r.end = n;
  if (n <= 0) { r.status = 1; *result = r; return; }
  for (int phase = 0; phase < 3; ++phase) {
    for (;;) {
      const int count = r.end - r.begin;
      if (count <= 0) { r.status = 2; *result = r; return; }
      ++r.iterations;
      const double* active = values + r.begin;
      if (phase < 2) {
        r.location = sorted_median(active, count);
        r.scale = robust_deviation(active, count, r.location, phase,
                                   scratch, scratch + n, scratch + 2 * n);
      } else {
        double sum = 0;
        for (int k = 0; k < count; ++k) sum += active[k];
        if (large_sample != 0) {
          double unused = 0;
          vector_moments(active, count, 0, sum, unused);
        }
        r.location = sum / count;
        double squares = 0, residuals = 0;
        for (int k = 0; k < count; ++k) {
          const double d = active[k] - r.location;
          squares += d * d; residuals += d;
        }
        if (large_sample != 0)
          vector_moments(active, count, r.location, residuals, squares);
        r.scale = count > 1 ? sqrt(fmax(0.0,
            (squares - residuals * residuals / count) / (count - 1))) : 0;
      }
      if (!isfinite(r.location) || !isfinite(r.scale)) {
        r.status = 3; *result = r; return;
      }
      if (1.0 + r.scale == 1.0 || count < 3) { *result = r; return; }
      if (large_sample == 0 || count <= large_sample + (large_sample >> 1)) {
        const double p_low = count * probability((r.location - values[r.begin]) / r.scale);
        const double p_high = count * probability((values[r.end - 1] - r.location) / r.scale);
        if (p_low >= threshold && p_high >= threshold) break;
        if (p_high < p_low) --r.end; else ++r.begin;
      } else {
        const int limit = static_cast<int>(nearbyint(static_cast<double>(count) / large_sample));
        int removed = 0;
        for (int k = 0; k < limit && r.begin < r.end &&
             count * probability((r.location - values[r.begin]) / r.scale) < threshold; ++k) {
          ++r.begin; ++removed;
        }
        for (int k = 0; k < limit && r.begin < r.end &&
             count * probability((values[r.end - 1] - r.location) / r.scale) < threshold; ++k) {
          --r.end; ++removed;
        }
        if (!removed) break;
      }
    }
  }
  *result = r;
}

template<class Real>
__device__ Real median_work_r(double* data, int n) {
  using namespace glass_real;
  const Real upper = select_k(data, n, n / 2);
  if (n & 1) return upper;
  return Real(0.5) * (upper + Real(select_k(data, n, n / 2 - 1)));
}

template<class Real>
__device__ Real sorted_median_r(const double* values, int n) {
  using namespace glass_real;
  if (n & 1) return Real(values[n / 2]);
  return Real(0.5) * (Real(values[n / 2 - 1]) + Real(values[n / 2]));
}

template<class Real>
__device__ Real correction_r(int count) {
  using namespace glass_real;
  return Real(1.0) / (Real(1.0) - Real(2.9442) * pow_(Real(count), -Real(1.073)));
}

template<class Real>
__device__ Real l1_objective_r(
    const double* x, const double* y, int n, Real slope,
    double* work, Real& intercept) {
  using namespace glass_real;
  for (int k = 0; k < n; ++k) work[k] = to_double(Real(fma_rn(-slope, Real(x[k]), Real(y[k]))));
  intercept = median_work_r<Real>(work, n);
  Real derivative = 0;
  for (int k = 0; k < n; ++k) {
    Real residual = fma_rn(-slope, Real(x[k]), Real(y[k]) - intercept);
    if (Real(y[k]) != 0) residual /= abs_(Real(y[k]));
    if (abs_(residual) > Real(2.5e-16))
      derivative += residual >= 0 ? Real(x[k]) : -Real(x[k]);
  }
  return derivative;
}

template<class Real>
__device__ Real l1_at_one_r(
    const double* x, const double* y, int n, double* work) {
  using namespace glass_real;
  // Four-lane accumulation records a reproducible order instead of depending
  // on a CUDA reduction tree or implicit FMA contraction.
  Real sx[4] = {}, sy[4] = {}, sxy[4] = {}, sxx[4] = {};
  int k = 0;
  for (; k + 4 <= n; k += 4)
    for (int lane = 0; lane < 4; ++lane) {
      const Real xx = Real(x[k + lane]), yy = Real(y[k + lane]);
      sx[lane] += xx; sy[lane] += yy;
      sxy[lane] = fma_rn(xx, yy, sxy[lane]);
      sxx[lane] = fma_rn(xx, xx, sxx[lane]);
    }
  Real px[2] = {sx[0] + sx[2], sx[1] + sx[3]};
  Real py[2] = {sy[0] + sy[2], sy[1] + sy[3]};
  Real pxy[2] = {sxy[0] + sxy[2], sxy[1] + sxy[3]};
  Real pxx[2] = {sxx[0] + sxx[2], sxx[1] + sxx[3]};
  if (n - k == 3) {
    for (int lane = 0; lane < 2; ++lane) {
      const Real xx = Real(x[k + lane]), yy = Real(y[k + lane]);
      px[lane] += xx; py[lane] += yy;
      pxy[lane] = fma_rn(xx, yy, pxy[lane]);
      pxx[lane] = fma_rn(xx, xx, pxx[lane]);
    }
    k += 2;
  }
  Real sumx = px[0] + px[1], sumy = py[0] + py[1];
  Real sumxy = pxy[0] + pxy[1], sumxx = pxx[0] + pxx[1];
  for (; k < n; ++k) {
    sumx += Real(x[k]); sumy += Real(y[k]); sumxy += Real(x[k]) * Real(y[k]);
    sumxx = fma_rn(Real(x[k]), Real(x[k]), sumxx);
  }
  const Real denominator = fma_rn(sumxx, Real(n), -(sumx * sumx));
  if (!(denominator > 0)) return Real(CUDART_NAN);
  Real a = fma_rn(-sumx, sumxy, sumxx * sumy) / denominator;
  Real b = fma_rn(-sumx, sumy, n * sumxy) / denominator;
  Real squares[4] = {};
  k = 0;
  for (; k + 4 <= n; k += 4)
    for (int lane = 0; lane < 4; ++lane) {
      const Real r = fma_rn(-b, Real(x[k + lane]), Real(y[k + lane]) - a);
      squares[lane] = fma_rn(r, r, squares[lane]);
    }
  Real sq[2] = {squares[0] + squares[2], squares[1] + squares[3]};
  if (n - k >= 2) {
    for (int lane = 0; lane < 2; ++lane) {
      const Real r = fma_rn(-b, Real(x[k + lane]), Real(y[k + lane]) - a);
      sq[lane] = fma_rn(r, r, sq[lane]);
    }
    k += 2;
  }
  Real residual_square = sq[0] + sq[1];
  for (; k < n; ++k) {
    const Real r = fma_rn(-b, Real(x[k]), Real(y[k]) - a);
    residual_square = fma_rn(r, r, residual_square);
  }
  const Real slope_variance = residual_square * (Real(1.0) / denominator);
  if (slope_variance > 0) {
    const Real step_scale = sqrt_(slope_variance);
    Real first = b;
    Real ffirst = l1_objective_r<Real>(x, y, n, b, work, a);
    Real second = b + (ffirst >= 0 ? 3 * step_scale : -3 * step_scale);
    if (second != b) {
      Real fsecond = l1_objective_r<Real>(x, y, n, second, work, a);
      Real step = second - first;
      for (int expand = 0; ffirst * fsecond > 0 && expand < 256; ++expand) {
        step = (second - first) * Real(1.6);
        b = second + step;
        first = second; ffirst = fsecond; second = b;
        fsecond = l1_objective_r<Real>(x, y, n, second, work, a);
      }
      if (ffirst * fsecond > 0) return Real(CUDART_NAN);
      for (int iteration = 0; abs_(step) > step_scale * Real(0.01) && iteration < 256; ++iteration) {
        b = fma_rn(step, Real(0.5), first);
        if (b == first || b == second) break;
        const Real derivative = l1_objective_r<Real>(x, y, n, b, work, a);
        if (derivative * ffirst >= 0) { first = b; ffirst = derivative; }
        else second = b;
        step = second - first;
      }
    }
  }
  return a + b;
}

template<class Real>
__device__ Real robust_deviation_r(
    const double* values, int n, Real center, int phase,
    double* deviations, double* quantiles, double* work) {
  using namespace glass_real;
  if (n < 2) return 0;
  for (int k = 0; k < n; ++k) deviations[k] = to_double(Real(abs_(Real(values[k]) - center)));
  const int fit_count = ln_cast_int(0.683 * n + 0.317);
  if (phase != 0 || fit_count < 8)
    return correction_r<Real>(n) * Real(select_k(deviations, n, ln_cast_int(0.683 * n)));
  heap_sort(deviations, n);
  for (int k = 0; k < fit_count; ++k)
    quantiles[k] = to_double(Real(Real(1.4142135623730950488) * ln_erfinv((k + Real(1.0) - Real(0.317)) / n)));
  const Real at_one = l1_at_one_r<Real>(quantiles, deviations, fit_count, work);
  if (isfinite_(at_one)) return correction_r<Real>(n) * at_one;
  return correction_r<Real>(n) * Real(deviations[ln_cast_int(0.683 * n)]);
}

template<class Real>
__device__ Real probability_r(Real z) {
  using namespace glass_real;
  return Real(0.5) * (Real(1.0) - ln_erf(z * Real(0.7071067811865475244)));
}

template<class Real>
__device__ void vector_moments_r(const double* values, int count, Real center,
                               Real& sum, Real& squares) {
  using namespace glass_real;
  Real total[2] = {}, correction[2] = {};
  for (int start = 0; start < count; start += 65536) {
    Real lane_sum[2][16] = {}, lane_error[2][16] = {};
    const int end = min(count, start + 65536);
    for (int i = start; i < end; ++i) {
      const int lane = (i - start) % 16;
      const Real d = sub_rn(Real(values[i]), center);
      const Real term[2] = {d, mul_rn(d, d)};
      for (int k = 0; k < 2; ++k) {
        const Real y = sub_rn(term[k], lane_error[k][lane]);
        const Real t = add_rn(lane_sum[k][lane], y);
        lane_error[k][lane] = sub_rn(sub_rn(t, lane_sum[k][lane]), y);
        lane_sum[k][lane] = t;
      }
    }
    for (int span = 1; span < 16; span *= 2)
      for (int lane = 0; lane < 16; lane += 2 * span)
        for (int k = 0; k < 2; ++k) {
          lane_sum[k][lane] = add_rn(lane_sum[k][lane], lane_sum[k][lane + span]);
          lane_error[k][lane] = add_rn(lane_error[k][lane], lane_error[k][lane + span]);
        }
    for (int k = 0; k < 2; ++k) {
      const Real block = sub_rn(lane_sum[k][0], lane_error[k][0]);
      const Real y = sub_rn(block, correction[k]);
      const Real t = add_rn(total[k], y);
      correction[k] = sub_rn(sub_rn(t, total[k]), y);
      total[k] = t;
    }
  }
  sum = sub_rn(total[0], correction[0]);
  squares = sub_rn(total[1], correction[1]);
}

template<class Real>
__global__ void robust_kernel_r(
    const double* values, int n, double threshold_value, int large_sample,
    double* scratch, GlassLNRobustResult* result) {
  using namespace glass_real;
  const Real threshold(threshold_value);
  if (threadIdx.x || blockIdx.x) return;
  LNArithmeticResult<Real> r;
  r.end = n;
  if (n <= 0) { r.status = 1; *result = r; return; }
  for (int phase = 0; phase < 3; ++phase) {
    for (;;) {
      const int count = r.end - r.begin;
      if (count <= 0) { r.status = 2; *result = r; return; }
      ++r.iterations;
      const double* active = values + r.begin;
      if (phase < 2) {
        r.location = sorted_median_r<Real>(active, count);
        r.scale = robust_deviation_r<Real>(active, count, r.location, phase,
                                   scratch, scratch + n, scratch + 2 * n);
      } else {
        Real sum = 0;
        for (int k = 0; k < count; ++k) sum += Real(active[k]);
        if (large_sample != 0) {
          Real unused = 0;
          vector_moments_r<Real>(active, count, 0, sum, unused);
        }
        r.location = sum / count;
        Real squares = 0, residuals = 0;
        for (int k = 0; k < count; ++k) {
          const Real d = Real(active[k]) - r.location;
          squares += d * d; residuals += d;
        }
        if (large_sample != 0)
          vector_moments_r<Real>(active, count, r.location, residuals, squares);
        r.scale = count > 1 ? sqrt_(max_(Real(0.0),
            (squares - residuals * residuals / count) / (count - 1))) : 0;
      }
      if (!isfinite_(r.location) || !isfinite_(r.scale)) {
        r.status = 3; *result = r; return;
      }
      if (1.0 + to_double(r.scale) == 1.0 || count < 3) { *result = r; return; }
      if (large_sample == 0 || count <= large_sample + (large_sample >> 1)) {
        const Real p_low = count * probability_r<Real>((r.location - Real(values[r.begin])) / r.scale);
        const Real p_high = count * probability_r<Real>((Real(values[r.end - 1]) - r.location) / r.scale);
        if (p_low >= threshold && p_high >= threshold) break;
        if (p_high < p_low) --r.end; else ++r.begin;
      } else {
        const int limit = static_cast<int>(nearbyint(static_cast<double>(count) / large_sample));
        int removed = 0;
        for (int k = 0; k < limit && r.begin < r.end &&
             count * probability_r<Real>((r.location - Real(values[r.begin])) / r.scale) < threshold; ++k) {
          ++r.begin; ++removed;
        }
        for (int k = 0; k < limit && r.begin < r.end &&
             count * probability_r<Real>((Real(values[r.end - 1]) - r.location) / r.scale) < threshold; ++k) {
          --r.end; ++removed;
        }
        if (!removed) break;
      }
    }
  }
  *result = r;
}

#include "wbpp_measurement_rcr_cooperative.cuh"

struct MatchCell {
  double x0, y0, x1, y1;
  int begin, end;
};

// Reconstruct the stable NW,NE,SW,SE leaf traversal on device. Native PSF
// matching searches a closed rectangle, then preserves its first equidistant
// candidate. A global leaf rank gives that same rule without per-query trees.
__global__ void matching_leaf_ranks(const double* target, int count, int xy,
    int* order, int* scratch, int* ranks, MatchCell* pending) {
  if (threadIdx.x || blockIdx.x) return;
  int valid = 0;
  double x0 = CUDART_INF, y0 = CUDART_INF, x1 = -CUDART_INF, y1 = -CUDART_INF;
  for (int i = 0; i < count; ++i) {
    ranks[i] = count;
    const double* p = target + 5 * i;
    if (!(p[4] > 0) || !isfinite(p[4]) || !isfinite(p[xy]) || !isfinite(p[xy+1])) continue;
    order[valid++] = i;
    x0 = fmin(x0, p[xy]); x1 = fmax(x1, p[xy]);
    y0 = fmin(y0, p[xy+1]); y1 = fmax(y1, p[xy+1]);
  }
  int size = 0;
  if (valid) pending[size++] = {x0, y0, x1, y1, 0, valid};
  while (size) {
    const MatchCell c = pending[--size];
    const double mx = (c.x0 + c.x1) / 2, my = (c.y0 + c.y1) / 2;
    if (c.end - c.begin <= 40 || !isfinite(mx) || !isfinite(my) ||
        mx-c.x0 < 1.e-8 || c.x1-mx < 1.e-8 ||
        my-c.y0 < 1.e-8 || c.y1-my < 1.e-8) continue;
    int populations[4] = {};
    for (int k = c.begin; k < c.end; ++k) {
      const double* p = target + 5 * order[k];
      ++populations[(p[xy] > mx) + 2 * (p[xy+1] > my)];
    }
    int offsets[5] = {c.begin};
    for (int q = 0; q < 4; ++q) offsets[q+1] = offsets[q] + populations[q];
    int next[4] = {offsets[0], offsets[1], offsets[2], offsets[3]};
    for (int k = c.begin; k < c.end; ++k) {
      const double* p = target + 5 * order[k];
      scratch[next[(p[xy] > mx) + 2 * (p[xy+1] > my)]++] = order[k];
    }
    for (int k = c.begin; k < c.end; ++k) order[k] = scratch[k];
    // At most three pending siblings per subdivision; 4096 slots cover the
    // entire finite Double exponent range down to the 1e-8 stop criterion.
    for (int q = 3; q >= 0; --q) if (populations[q]) {
      pending[size++] = {(q&1) ? mx : c.x0, (q&2) ? my : c.y0,
                        (q&1) ? c.x1 : mx, (q&2) ? c.y1 : my,
                        offsets[q], offsets[q+1]};
    }
  }
  for (int k = 0; k < valid; ++k) ranks[order[k]] = k;
}

__global__ void match_kernel(
    const double* reference, int nr, const double* target, int nt,
    double tolerance, bool barycenters, const int* ranks, int* matches, double* ratios) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nr) return;
  matches[i] = -1; ratios[i] = CUDART_NAN;
  const double* r = reference + 5 * i;
  if (!(r[4] > 0) || !isfinite(r[4])) return;
  const int xy = barycenters ? 2 : 0;
  if (!isfinite(r[xy]) || !isfinite(r[xy + 1])) return;
  double nearest = CUDART_INF;
  int selected = -1;
  for (int j = 0; j < nt; ++j) {
    const double* t = target + 5 * j;
    if (!(t[4] > 0) || !isfinite(t[4])) continue;
    const double dx = t[xy] - r[xy], dy = t[xy + 1] - r[xy + 1];
    if (!isfinite(dx) || !isfinite(dy) || t[xy] < r[xy]-tolerance ||
        t[xy] > r[xy]+tolerance || t[xy+1] < r[xy+1]-tolerance ||
        t[xy+1] > r[xy+1]+tolerance) continue;
    const double distance = dx * dx + dy * dy;
    if (selected < 0 || distance < nearest || (distance == nearest && ranks[j] < ranks[selected])) {
      nearest = distance; selected = j;
    }
  }
  if (selected >= 0) {
    matches[i] = selected;
    ratios[i] = r[4] / target[5 * selected + 4];
  }
}

struct InvalidRatio {
  template <typename Tuple>
  __host__ __device__ bool operator()(const Tuple& item) const {
    const double x = thrust::get<0>(item);
    return !(x > 0) || !isfinite(x);
  }
};

struct ValidPSF {
  const double* catalog;
  __host__ __device__ bool operator()(int i) const {
    const double signal = catalog[5 * i + 4];
    return signal > 0 && isfinite(signal);
  }
};

__device__ int mirror(int coordinate, int size) {
  if (coordinate < 0) return -coordinate - 1;
  if (coordinate >= size) return 2 * size - coordinate - 1;
  return coordinate;
}

__device__ double broad_bspline(double distance) {
  const double t = fabs(distance);
  if (t < 1) return (0.5 * t - 1.0) * t * t + 2.0 / 3.0;
  if (t < 2) return ((1.0 - t / 6.0) * t - 2.0) * t + 4.0 / 3.0;
  return 0;
}

template<class Real>
__device__ Real broad_bspline_r(Real distance) {
  using namespace glass_real;
  const Real t = abs_(distance);
  if (t < 1) return (Real(0.5) * t - Real(1.0)) * t * t + Real(2.0) / Real(3.0);
  if (t < 2) return ((Real(1.0) - t / Real(6.0)) * t - Real(2.0)) * t + Real(4.0) / Real(3.0);
  return 0;
}

__global__ void model_horizontal(
    const float* reference, const float* target, int width, int height,
    int grid_width, int scale, float ratio, bool no_scale,
    double* intermediate, double* weights) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= grid_width * height) return;
  const int x = index % grid_width, y = index / grid_width;
  const int radius = min(width, scale);
  const double position = x * (static_cast<double>(width) / grid_width);
  const int center = __double2int_rn(position);
  const double fraction = position - center;
  const double factor = 2.0 / (radius + 0.5);
  double sum = 0, denominator = 0;
  for (int offset = -radius; offset <= radius; ++offset) {
    const double weight = broad_bspline((offset - fraction) * factor);
    const int column = mirror(center + offset, width);
    const int pixel = y * width + column;
    const float value = no_scale ? reference[pixel] - target[pixel] :
        fmaf(-ratio, target[pixel], reference[pixel]);
    sum += static_cast<double>(value) * weight;
    denominator += weight;
  }
  intermediate[index] = sum;
  if (y == 0) weights[x] = denominator;
}

template<class Real>
__global__ void model_horizontal_r(
    const float* reference, const float* target, int width, int height,
    int grid_width, int scale, float ratio, bool no_scale,
    double* intermediate, double* weights) {
  using namespace glass_real;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= grid_width * height) return;
  const int x = index % grid_width, y = index / grid_width;
  const int radius = min(width, scale);
  const Real position = x * (Real(width) / grid_width);
  const int center = ln_int_rn(position);
  const Real fraction = position - center;
  const Real factor = Real(2.0) / (radius + Real(0.5));
  Real sum = 0, denominator = 0;
  for (int offset = -radius; offset <= radius; ++offset) {
    const Real weight = broad_bspline_r<Real>((offset - fraction) * factor);
    const int column = mirror(center + offset, width);
    const int pixel = y * width + column;
    const float value = no_scale ? reference[pixel] - target[pixel] :
        fmaf(-ratio, target[pixel], reference[pixel]);
    sum += Real(value) * weight;
    denominator += weight;
  }
  intermediate[index] = to_double(Real(sum));
  if (y == 0) weights[x] = to_double(Real(denominator));
}

__global__ void model_vertical(
    const double* intermediate, const double* weights, int height,
    int grid_width, int grid_height, int scale, float ratio,
    float* scaling, float* offset) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= grid_width * grid_height) return;
  const int x = index % grid_width, y = index / grid_width;
  const int radius = min(height, scale);
  const double position = y * (static_cast<double>(height) / grid_height);
  const int center = __double2int_rn(position);
  const double fraction = position - center;
  const double factor = 2.0 / (radius + 0.5);
  double sum = 0, denominator = 0;
  for (int delta = -radius; delta <= radius; ++delta) {
    const double weight = broad_bspline((delta - fraction) * factor);
    const int row = mirror(center + delta, height);
    sum += (intermediate[row * grid_width + x] / weights[x]) * weight;
    denominator += weight;
  }
  offset[index] = static_cast<float>(sum / denominator);
  scaling[index] = ratio;
}

template<class Real>
__global__ void model_vertical_r(
    const double* intermediate, const double* weights, int height,
    int grid_width, int grid_height, int scale, float ratio,
    float* scaling, float* offset) {
  using namespace glass_real;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= grid_width * grid_height) return;
  const int x = index % grid_width, y = index / grid_width;
  const int radius = min(height, scale);
  const Real position = y * (Real(height) / grid_height);
  const int center = ln_int_rn(position);
  const Real fraction = position - center;
  const Real factor = Real(2.0) / (radius + Real(0.5));
  Real sum = 0, denominator = 0;
  for (int delta = -radius; delta <= radius; ++delta) {
    const Real weight = broad_bspline_r<Real>((delta - fraction) * factor);
    const int row = mirror(center + delta, height);
    sum += (Real(intermediate[row * grid_width + x]) / Real(weights[x])) * weight;
    denominator += weight;
  }
  offset[index] = to_float(Real(static_cast<float>(sum / denominator)));
  scaling[index] = ratio;
}

__global__ void clipping(float* image, std::uint8_t* mask, int pixels, double low, float high) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= pixels) return;
  const float value = image[i];
  const bool rejected = value <= low || value >= high || value == 0;
  mask[i] = rejected ? 255 : 0;
  if (rejected) image[i] = 0;
}

__device__ float select_float(float* data, int count, int rank) {
  int left = 0, right = count - 1;
  while (left < right) {
    const float pivot = data[left + (right - left) / 2];
    int i = left, j = right;
    while (i <= j) {
      while (data[i] < pivot) ++i;
      while (data[j] > pivot) --j;
      if (i <= j) { const float t = data[i]; data[i] = data[j]; data[j] = t; ++i; --j; }
    }
    if (rank <= j) right = j;
    else if (rank >= i) left = i;
    else break;
  }
  return data[rank];
}

__global__ void sampling_nodes(
    const float* image, int width, int height, int delta,
    int columns, int rows, float* scratch, double* nodes) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= columns * rows) return;
  const int x = (width % delta) / 2 + (index % columns) * delta;
  const int y = (height % delta) / 2 + (index / columns) * delta;
  double* node = nodes + 3 * index;
  node[0] = x; node[1] = y; node[2] = 0;
  if (image[y * width + x] == 0) return;
  const int radius = delta / 2, side = 2 * radius + 1;
  float* values = scratch + static_cast<std::size_t>(index) * side * side;
  int count = 0;
  for (int yy = max(0, y - radius); yy <= min(height - 1, y + radius); ++yy)
    for (int xx = max(0, x - radius); xx <= min(width - 1, x + radius); ++xx) {
      const float value = image[yy * width + xx];
      if (value > 0 && value < 1) values[count++] = value;
    }
  if (!count) return;
  const double upper = select_float(values, count, count / 2);
  node[2] = count & 1 ? upper : 0.5 * (upper + static_cast<double>(select_float(values, count, count / 2 - 1)));
}

template<class Real>
__global__ void sampling_nodes_r(
    const float* image, int width, int height, int delta,
    int columns, int rows, float* scratch, double* nodes) {
  using namespace glass_real;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= columns * rows) return;
  const int x = (width % delta) / 2 + (index % columns) * delta;
  const int y = (height % delta) / 2 + (index / columns) * delta;
  double* node = nodes + 3 * index;
  node[0] = to_double(Real(x)); node[1] = to_double(Real(y)); node[2] = to_double(Real(0));
  if (image[y * width + x] == 0) return;
  const int radius = delta / 2, side = 2 * radius + 1;
  float* values = scratch + static_cast<std::size_t>(index) * side * side;
  int count = 0;
  for (int yy = max(0, y - radius); yy <= min(height - 1, y + radius); ++yy)
    for (int xx = max(0, x - radius); xx <= min(width - 1, x + radius); ++xx) {
      const float value = image[yy * width + xx];
      if (value > 0 && value < 1) values[count++] = value;
    }
  if (!count) return;
  const Real upper = select_float(values, count, count / 2);
  node[2] = to_double(Real(count & 1 ? upper : Real(0.5) * (upper + Real(select_float(values, count, count / 2 - 1)))));
}

// Replacement for sampling_geometry + shepard_grid only. Nodes retain raw
// pixel x,y throughout. Grid initialization passes integer image coordinates
// (column*16,row*16); normalization occurs exactly once, inside evaluation.
// Independent expression of the measured arithmetic contract at 0x72710 and
// 0x72bc0; no native binary is loaded by this implementation.

__global__ void sampling_geometry(double* nodes, int count, double* geometry) {
  if (threadIdx.x || blockIdx.x) return;
  double xsum = 0, ysum = 0;
  int valid = 0;
  for (int k = 0; k < count; ++k) {
    const double* p = nodes + 3 * k;
    if (1.0 + p[2] != 1.0) {
      xsum = __dadd_rn(xsum, p[0]);
      ysum = __dadd_rn(ysum, p[1]);
      ++valid;
    }
  }
  geometry[3] = valid;
  if (valid < 16) return;
  const double cx = __ddiv_rn(xsum, double(valid));
  const double cy = __ddiv_rn(ysum, double(valid));
  double furthest = 0;
  for (int k = 0; k < count; ++k) {
    const double* p = nodes + 3 * k;
    if (1.0 + p[2] != 1.0) {
      const double dx = __dsub_rn(p[0], cx), dy = __dsub_rn(p[1], cy);
      const double distance = __dsqrt_rn(fma(dy, dy, __dmul_rn(dx, dx)));
      furthest = fmax(furthest, distance);
    }
  }
  geometry[0] = cx;
  geometry[1] = cy;
  geometry[2] = __ddiv_rn(1.0, furthest);
}

template<class Real>
__global__ void sampling_geometry_r(double* nodes, int count, double* geometry) {
  using namespace glass_real;
  if (threadIdx.x || blockIdx.x) return;
  Real xsum = 0, ysum = 0;
  int valid = 0;
  for (int k = 0; k < count; ++k) {
    const double* p = nodes + 3 * k;
    if (1.0 + p[2] != 1.0) {
      xsum = add_rn(xsum, Real(p[0]));
      ysum = add_rn(ysum, Real(p[1]));
      ++valid;
    }
  }
  geometry[3] = to_double(Real(valid));
  if (valid < 16) return;
  const Real cx = div_rn(xsum, Real(valid));
  const Real cy = div_rn(ysum, Real(valid));
  Real furthest = 0;
  for (int k = 0; k < count; ++k) {
    const double* p = nodes + 3 * k;
    if (1.0 + p[2] != 1.0) {
      const Real dx = sub_rn(Real(p[0]), cx), dy = sub_rn(Real(p[1]), cy);
      const Real distance = sqrt_(fma_rn(dy, dy, mul_rn(dx, dx)));
      furthest = max_(furthest, distance);
    }
  }
  geometry[0] = to_double(Real(cx));
  geometry[1] = to_double(Real(cy));
  geometry[2] = to_double(Real(div_rn(Real(1.0), furthest)));
}

// sampling_nodes writes nonnegative integer pixel coordinates. The host gate
// proves count*max(width,height)<=2^53; every possible partial sum is therefore
// an exact Double integer, so this reduction preserves the ordered scalar
// centroid. Node values, validity, distance arithmetic and the zero-seeded
// maximum retain the original operations. No additional device scratch.
__global__ void sampling_geometry_cooperative(const double* nodes, int count, double* geometry) {
  constexpr int threads = 256;
  __shared__ double xs[threads], ys[threads], cx, cy;
  __shared__ int valid[threads];
  double xsum = 0, ysum = 0;
  int selected = 0;
  for (int k = threadIdx.x; k < count; k += threads) {
    const double* p = nodes + 3 * k;
    if (1.0 + p[2] != 1.0) {
      xsum = __dadd_rn(xsum, p[0]);
      ysum = __dadd_rn(ysum, p[1]);
      ++selected;
    }
  }
  xs[threadIdx.x] = xsum; ys[threadIdx.x] = ysum; valid[threadIdx.x] = selected;
  __syncthreads();
  for (int stride = threads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride) {
      xs[threadIdx.x] = __dadd_rn(xs[threadIdx.x], xs[threadIdx.x + stride]);
      ys[threadIdx.x] = __dadd_rn(ys[threadIdx.x], ys[threadIdx.x + stride]);
      valid[threadIdx.x] += valid[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    geometry[3] = valid[0];
    if (valid[0] >= 16) {
      cx = __ddiv_rn(xs[0], double(valid[0]));
      cy = __ddiv_rn(ys[0], double(valid[0]));
      geometry[0] = cx; geometry[1] = cy;
    }
  }
  __syncthreads();
  if (valid[0] < 16) return;
  double furthest = 0;
  for (int k = threadIdx.x; k < count; k += threads) {
    const double* p = nodes + 3 * k;
    if (1.0 + p[2] != 1.0) {
      const double dx = __dsub_rn(p[0], cx), dy = __dsub_rn(p[1], cy);
      const double distance = __dsqrt_rn(fma(dy, dy, __dmul_rn(dx, dx)));
      furthest = fmax(furthest, distance);
    }
  }
  xs[threadIdx.x] = furthest;
  __syncthreads();
  for (int stride = threads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride) xs[threadIdx.x] = fmax(xs[threadIdx.x], xs[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) geometry[2] = __ddiv_rn(1.0, xs[0]);
}

template<class Real>
__global__ void sampling_geometry_cooperative_r(const double* nodes, int count, double* geometry) {
  using namespace glass_real;
  constexpr int threads = 256;
  __shared__ __align__(8) unsigned char arithmetic[sizeof(Real)*(2*threads+2)];
  Real* xs=reinterpret_cast<Real*>(arithmetic);
  Real* ys=xs+threads; Real& cx=ys[threads]; Real& cy=ys[threads+1];
  __shared__ int valid[threads];
  Real xsum = 0, ysum = 0;
  int selected = 0;
  for (int k = threadIdx.x; k < count; k += threads) {
    const double* p = nodes + 3 * k;
    if (1.0 + p[2] != 1.0) {
      xsum = add_rn(xsum, Real(p[0]));
      ysum = add_rn(ysum, Real(p[1]));
      ++selected;
    }
  }
  xs[threadIdx.x] = xsum; ys[threadIdx.x] = ysum; valid[threadIdx.x] = selected;
  __syncthreads();
  for (int stride = threads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride) {
      xs[threadIdx.x] = add_rn(xs[threadIdx.x], xs[threadIdx.x + stride]);
      ys[threadIdx.x] = add_rn(ys[threadIdx.x], ys[threadIdx.x + stride]);
      valid[threadIdx.x] += valid[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    geometry[3] = to_double(Real(valid[0]));
    if (valid[0] >= 16) {
      cx = div_rn(xs[0], Real(valid[0]));
      cy = div_rn(ys[0], Real(valid[0]));
      geometry[0] = to_double(Real(cx)); geometry[1] = to_double(Real(cy));
    }
  }
  __syncthreads();
  if (valid[0] < 16) return;
  Real furthest = 0;
  for (int k = threadIdx.x; k < count; k += threads) {
    const double* p = nodes + 3 * k;
    if (1.0 + p[2] != 1.0) {
      const Real dx = sub_rn(Real(p[0]), cx), dy = sub_rn(Real(p[1]), cy);
      const Real distance = sqrt_(fma_rn(dy, dy, mul_rn(dx, dx)));
      furthest = max_(furthest, distance);
    }
  }
  xs[threadIdx.x] = furthest;
  __syncthreads();
  for (int stride = threads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride) xs[threadIdx.x] = max_(xs[threadIdx.x], xs[threadIdx.x + stride]);
    __syncthreads();
  }
  if (threadIdx.x == 0) geometry[2] = to_double(Real(div_rn(Real(1.0), xs[0])));
}

__global__ void shepard_grid(
    const double* nodes, const double* geometry, int columns, int rows,
    int width, int height, int delta, int grid_width, int grid_height, double* grid) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= grid_width * grid_height) return;
  const int x = (index % grid_width) * 16, y = (index / grid_width) * 16;
  const double inv_distance = geometry[2];
  const double qx = __dmul_rn(__dsub_rn(double(x), geometry[0]), inv_distance);
  const double qy = __dmul_rn(__dsub_rn(double(y), geometry[1]), inv_distance);
  const int x0 = (width % delta) / 2, y0 = (height % delta) / 2;
  double value = CUDART_NAN;
  for (double radius = 0.1; ; radius = __dadd_rn(radius, 0.1)) {
    const double span = __dmul_rn(radius, __ddiv_rn(1.0, inv_distance));
    const int first_x = max(0, static_cast<int>(floor((x - x0 - span) / delta)) - 1);
    const int last_x = min(columns - 1, static_cast<int>(ceil((x - x0 + span) / delta)) + 1);
    const int first_y = max(0, static_cast<int>(floor((y - y0 - span) / delta)) - 1);
    const int last_y = min(rows - 1, static_cast<int>(ceil((y - y0 + span) / delta)) + 1);
    const double radius_squared = __dmul_rn(radius, radius);
    const double inverse_radius = __ddiv_rn(1.0, radius);
    double sum = 0, weights = 0;
    int support = 0;
    for (int yy = first_y; yy <= last_y; ++yy)
      for (int xx = first_x; xx <= last_x; ++xx) {
        const double* p = nodes + 3 * (yy * columns + xx);
        if (1.0 + p[2] == 1.0) continue;
        const double dx = __dsub_rn(__dmul_rn(__dsub_rn(p[0], geometry[0]), inv_distance), qx);
        const double dy = fma(__dsub_rn(p[1], geometry[1]), inv_distance, -qy);
        const double squared_distance = __dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy));
        if (squared_distance < radius_squared) {
          const double factor = __dsub_rn(1.0, __dmul_rn(__dsqrt_rn(squared_distance), inverse_radius));
          const double square = __dmul_rn(factor, factor);
          const double weight = __dmul_rn(square, square);
          weights = __dadd_rn(weights, weight);
          sum = __dadd_rn(sum, __dmul_rn(weight, p[2]));
          ++support;
        }
      }
    if (support >= 3 && weights != 0) { value = __ddiv_rn(sum, weights); break; }
    // The native helper gives up with zero only after a sufficient support
    // count and zero total weight at a radius >= 1; preserve this rare branch.
    if (support >= 3 && weights == 0 && radius >= 1) { value = 0; break; }
  }
  const int stride = grid_width + 4;
  grid[(index / grid_width + 2) * stride + index % grid_width + 2] = value;
}

template<class Real>
__global__ void shepard_grid_r(
    const double* nodes, const double* geometry, int columns, int rows,
    int width, int height, int delta, int grid_width, int grid_height, double* grid) {
  using namespace glass_real;
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= grid_width * grid_height) return;
  const int x = (index % grid_width) * 16, y = (index / grid_width) * 16;
  const Real inv_distance = Real(geometry[2]);
  const Real qx = mul_rn(sub_rn(Real(x), Real(geometry[0])), inv_distance);
  const Real qy = mul_rn(sub_rn(Real(y), Real(geometry[1])), inv_distance);
  const int x0 = (width % delta) / 2, y0 = (height % delta) / 2;
  Real value = Real(CUDART_NAN);
  for (Real radius = Real(0.1); ; radius = add_rn(radius, Real(0.1))) {
    const Real span = mul_rn(radius, div_rn(Real(1.0), inv_distance));
    const int first_x = max(0, ln_cast_int(floor_((x - x0 - span) / delta)) - 1);
    const int last_x = min(columns - 1, ln_cast_int(ln_ceil((x - x0 + span) / delta)) + 1);
    const int first_y = max(0, ln_cast_int(floor_((y - y0 - span) / delta)) - 1);
    const int last_y = min(rows - 1, ln_cast_int(ln_ceil((y - y0 + span) / delta)) + 1);
    const Real radius_squared = mul_rn(radius, radius);
    const Real inverse_radius = div_rn(Real(1.0), radius);
    Real sum = 0, weights = 0;
    int support = 0;
    for (int yy = first_y; yy <= last_y; ++yy)
      for (int xx = first_x; xx <= last_x; ++xx) {
        const double* p = nodes + 3 * (yy * columns + xx);
        if (1.0 + p[2] == 1.0) continue;
        const Real dx = sub_rn(mul_rn(sub_rn(Real(p[0]), Real(geometry[0])), inv_distance), qx);
        const Real dy = fma_rn(sub_rn(Real(p[1]), Real(geometry[1])), inv_distance, -qy);
        const Real squared_distance = add_rn(mul_rn(dx, dx), mul_rn(dy, dy));
        if (squared_distance < radius_squared) {
          const Real factor = sub_rn(Real(1.0), mul_rn(sqrt_(squared_distance), inverse_radius));
          const Real square = mul_rn(factor, factor);
          const Real weight = mul_rn(square, square);
          weights = add_rn(weights, weight);
          sum = add_rn(sum, mul_rn(weight, Real(p[2])));
          ++support;
        }
      }
    if (support >= 3 && weights != 0) { value = div_rn(sum, weights); break; }
    // The native helper gives up with zero only after a sufficient support
    // count and zero total weight at a radius >= 1; preserve this rare branch.
    if (support >= 3 && weights == 0 && radius >= 1) { value = 0; break; }
  }
  const int stride = grid_width + 4;
  grid[(index / grid_width + 2) * stride + index % grid_width + 2] = to_double(Real(value));
}

__device__ double extrapolate(double a, double b, double c, int step) {
  return a + step * (a - b) + (step * (step + 1) / 2) * ((a - b) - (b - c));
}

template<class Real>
__device__ Real extrapolate_r(Real a, Real b, Real c, int step) {
  using namespace glass_real;
  return a + step * (a - b) + (step * (step + 1) / 2) * ((a - b) - (b - c));
}

__global__ void pad_grid_x(double* grid, int width, int height) {
  const int y = blockIdx.x * blockDim.x + threadIdx.x;
  if (y >= height) return;
  double* row = grid + (y + 2) * (width + 4);
  for (int k = 1; k <= 2; ++k) {
    row[2 - k] = extrapolate(row[2], row[3], row[4], k);
    row[width + 1 + k] = extrapolate(row[width + 1], row[width], row[width - 1], k);
  }
}

template<class Real>
__global__ void pad_grid_x_r(double* grid, int width, int height) {
  using namespace glass_real;
  const int y = blockIdx.x * blockDim.x + threadIdx.x;
  if (y >= height) return;
  double* row = grid + (y + 2) * (width + 4);
  for (int k = 1; k <= 2; ++k) {
    row[2 - k] = to_double(Real(extrapolate_r<Real>(Real(row[2]), Real(row[3]), Real(row[4]), k)));
    row[width + 1 + k] = to_double(Real(extrapolate_r<Real>(Real(row[width + 1]), Real(row[width]), Real(row[width - 1]), k)));
  }
}

__global__ void pad_grid_y(double* grid, int width, int height) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = width + 4;
  if (x >= stride) return;
  for (int k = 1; k <= 2; ++k) {
    grid[(2 - k) * stride + x] = extrapolate(grid[2 * stride + x], grid[3 * stride + x], grid[4 * stride + x], k);
    grid[(height + 1 + k) * stride + x] = extrapolate(grid[(height + 1) * stride + x], grid[height * stride + x], grid[(height - 1) * stride + x], k);
  }
}

template<class Real>
__global__ void pad_grid_y_r(double* grid, int width, int height) {
  using namespace glass_real;
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = width + 4;
  if (x >= stride) return;
  for (int k = 1; k <= 2; ++k) {
    grid[(2 - k) * stride + x] = to_double(Real(extrapolate_r<Real>(Real(grid[2 * stride + x]), Real(grid[3 * stride + x]), Real(grid[4 * stride + x]), k)));
    grid[(height + 1 + k) * stride + x] = to_double(Real(extrapolate_r<Real>(Real(grid[(height + 1) * stride + x]), Real(grid[height * stride + x]), Real(grid[(height - 1) * stride + x]), k)));
  }
}

__global__ void interpolate_zeros(float* image, int width, int height, const double* grid, int grid_width,
                                  double* background) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width * height || (background == nullptr && image[i] != 0)) return;
  const double x = (i % width) / 16.0 + 2, y = (i / width) / 16.0 + 2;
  const int bx = static_cast<int>(x), by = static_cast<int>(y);
  const double value = glass_ln_fill_math::interpolate(
      grid + (by - 1) * (grid_width + 4) + bx - 1, grid_width + 4, x - bx, y - by);
  if (background != nullptr) background[i] = value;
  if (image[i] == 0) image[i] = static_cast<float>(value);
}

template<class Real>
__global__ void interpolate_zeros_r(float* image, int width, int height, const double* grid, int grid_width,
                                  double* background) {
  using namespace glass_real;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width * height || (background == nullptr && image[i] != 0)) return;
  const Real x = (i % width) / Real(16.0) + 2, y = (i / width) / Real(16.0) + 2;
  const int bx = to_int(x), by = to_int(y);
  const Real value = glass_ln_fill_math::interpolate_r<Real>(
      grid + (by - 1) * (grid_width + 4) + bx - 1, grid_width + 4, x - bx, y - by);
  if (background != nullptr) background[i] = to_double(Real(value));
  if (image[i] == 0) image[i] = to_float(value);
}

__global__ void wavelet_noise_scale(double* noise) {
  if (!threadIdx.x && !blockIdx.x)
    *noise = static_cast<double>(static_cast<float>(*noise * 4.982561038148384));
}

template<class Real>
__global__ void wavelet_noise_scale_r(double* noise) {
  using namespace glass_real;
  if (!threadIdx.x && !blockIdx.x)
    *noise = to_double(to_float(Real(*noise) * Real(4.982561038148384)));
}

__global__ void ln_noise_weights(float* weights) {
  if (blockIdx.x || threadIdx.x) return;
  // LN uses the rounded two-dimensional B3 matrix, not the separable exact
  // binomial filter used by the public stellar measurement estimator.
  const float raw[25] = {
    .003906f,.015625f,.023438f,.015625f,.003906f,
    .015625f,.062500f,.093750f,.062500f,.015625f,
    .023438f,.093750f,.140625f,.093750f,.023438f,
    .015625f,.062500f,.093750f,.062500f,.015625f,
    .003906f,.015625f,.023438f,.015625f,.003906f};
  double sum = 0;
  for (int i = 0; i < 25; ++i) sum += static_cast<double>(raw[i]);
  for (int i = 0; i < 25; ++i) weights[i] = static_cast<float>(static_cast<double>(raw[i]) / sum);
}

__global__ void ln_noise_detail(const float* first, const float* second, float* detail, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) detail[i] = __fsub_rn(first[i], second[i]);
}

void ln_wavelet(const float* image, int width, int height, float* output) {
  const int count = width * height;
  GlassLNVector<float> first(count), second(count), weights(25);
  float* a = thrust::raw_pointer_cast(first.data());
  float* b = thrust::raw_pointer_cast(second.data());
  float* w = thrust::raw_pointer_cast(weights.data());
  ln_noise_weights<<<1, 1>>>(w);
  glass_ln_background::detail::gaussian_matrix_pass_kernel<<<(count + 255) / 256, 256>>>(
      image, a, width, height, 1, w, 5, 1);
  glass_ln_background::detail::gaussian_matrix_pass_kernel<<<(count + 255) / 256, 256>>>(
      a, b, width, height, 1, w, 5, 2);
  ln_noise_detail<<<(count + 255) / 256, 256>>>(a, b, output, count);
  check(cudaGetLastError(), "LN wavelet detail");
}

void ln_noise(const float* image, int width, int height, double* output) {
  GlassLNVector<float> detail(width * height);
  float* wavelet = thrust::raw_pointer_cast(detail.data());
  ln_wavelet(image, width, height, wavelet);
  glass_wbpp_star_noise_ksigma(wavelet, width, height, output);
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      wavelet_noise_scale<<<1, 1>>>(output);
    else
      wavelet_noise_scale_r<Real><<<1, 1>>>(output);
  });
  check(cudaGetLastError(), "LN wavelet noise estimate");
}

__global__ void reference_reject(
    float* ref, const float* aux, const double* ref_grid, const double* aux_grid,
    const double* ref_noise, const double* aux_noise, std::uint8_t* mask,
    int count, float reference_threshold, float target_threshold) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float aux_cut = reference_threshold * static_cast<float>(*aux_noise);
  const float ref_cut = target_threshold * static_cast<float>(*ref_noise);
  if (static_cast<double>(aux[i]) < aux_grid[i] + static_cast<double>(aux_cut) &&
      static_cast<double>(ref[i]) > ref_grid[i] + static_cast<double>(ref_cut)) {
    mask[i] = 255;
    ref[i] = 0;
  }
}

template<class Real>
__global__ void reference_reject_r(
    float* ref, const float* aux, const double* ref_grid, const double* aux_grid,
    const double* ref_noise, const double* aux_noise, std::uint8_t* mask,
    int count, float reference_threshold, float target_threshold) {
  using namespace glass_real;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float aux_cut = reference_threshold * static_cast<float>(*aux_noise);
  const float ref_cut = target_threshold * static_cast<float>(*ref_noise);
  if (Real(aux[i]) < Real(aux_grid[i]) + Real(aux_cut) &&
      Real(ref[i]) > Real(ref_grid[i]) + Real(ref_cut)) {
    mask[i] = 255;
    ref[i] = 0;
  }
}

__global__ void protect_reference(
    const float* saved, const float* background,
    const double* noise, std::uint8_t* protection, int count, float threshold) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float above_background = static_cast<float>(static_cast<double>(threshold) * (*noise));
  const float limit = background[i] + above_background;
  protection[i] = saved[i] == 0 || saved[i] >= limit ? 255 : 0;
}

template<class Real>
__global__ void protect_reference_r(
    const float* saved, const float* background,
    const double* noise, std::uint8_t* protection, int count, float threshold) {
  using namespace glass_real;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float above_background = to_float(Real(threshold) * Real(*noise));
  const float limit = background[i] + above_background;
  protection[i] = saved[i] == 0 || saved[i] >= limit ? 255 : 0;
}

__global__ void reject_target(
    float* target, const double* initial_background, const double* noise,
    const std::uint8_t* protection, std::uint8_t* rejected,
    int count, float threshold) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float limit = static_cast<float>(*noise) * threshold;
  if (!protection[i] && static_cast<double>(target[i]) > initial_background[i] + static_cast<double>(limit)) {
    target[i] = 0; rejected[i] = 255;
  }
}

template<class Real>
__global__ void reject_target_r(
    float* target, const double* initial_background, const double* noise,
    const std::uint8_t* protection, std::uint8_t* rejected,
    int count, float threshold) {
  using namespace glass_real;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float limit = static_cast<float>(*noise) * threshold;
  if (!protection[i] && Real(target[i]) > Real(initial_background[i]) + Real(limit)) {
    target[i] = 0; rejected[i] = 255;
  }
}

int count_rejected(std::uint8_t* map, int count) {
  return static_cast<int>(thrust::count(glass_ln_policy(), thrust::device_pointer_cast(map),
                                      thrust::device_pointer_cast(map + count), 255));
}

}  // namespace

GlassLNRobustResult glass_wbpp_ln_robust(
    double* values, int* indices, int count, double rejection_limit,
    int large_sample_size, double* scratch) {
  thrust::stable_sort_by_key(glass_ln_policy(), thrust::device_pointer_cast(values),
      thrust::device_pointer_cast(values + count), thrust::device_pointer_cast(indices));
  auto* output=static_cast<GlassLNRobustResult*>(glass_ln_scratch_allocate(sizeof(GlassLNRobustResult)));
  GlassLNRobustResult result;
  try {
    glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
      using Real = decltype(tag);
      if constexpr (std::is_same<Real, double>::value)
        robust_kernel<<<1, 1>>>(values, count, rejection_limit, large_sample_size, scratch, output);
      else
        robust_kernel_r<Real><<<1, 1>>>(values, count, rejection_limit, large_sample_size, scratch, output);
    });
    check(cudaGetLastError(), "LN robust launch");
    check(glass_ln_copy(&result, output, sizeof(result), cudaMemcpyDeviceToHost), "LN robust result");
  } catch (...) { glass_ln_scratch_free(output); throw; }
  glass_ln_scratch_free(output);
  return result;
}

// RCR's serial scheduling route is independent of Component::ln.
static GlassLNRobustResult measurement_rcr_serial_selected(
    double* values,int* indices,int count,double rejection_limit,
    int large_sample_size,double* scratch){
  thrust::stable_sort_by_key(glass_ln_policy(),thrust::device_pointer_cast(values),
      thrust::device_pointer_cast(values+count),thrust::device_pointer_cast(indices));
  auto* output=static_cast<GlassLNRobustResult*>(glass_ln_scratch_allocate(sizeof(GlassLNRobustResult)));
  GlassLNRobustResult result;
  try{
    glass_real::dispatch(glass_real::Component::rcr,[&](auto tag){
      using Real=decltype(tag);
      if constexpr(std::is_same<Real,double>::value)
        robust_kernel<<<1,1>>>(values,count,rejection_limit,large_sample_size,scratch,output);
      else
        measurement_rcr_precision::serial_kernel<Real><<<1,1>>>(values,count,rejection_limit,large_sample_size,scratch,output);
    });
    check(cudaGetLastError(),"measurement serial RCR launch");
    check(glass_ln_copy(&result,output,sizeof(result),cudaMemcpyDeviceToHost),"measurement serial RCR result");
  }catch(...){glass_ln_scratch_free(output);throw;}
  glass_ln_scratch_free(output);return result;
}

GlassLNRobustResult glass_wbpp_measurement_robust_cooperative(
    double* values,int* indices,int count,double rejection_limit,int large_sample_size,
    double* scratch,bool& used) {
  used=false;
  // Routing is a workspace/scheduling capacity, never a data truncation.
  if(count<64||count>measurement_rcr_cooperative::maximum_count)
    return measurement_rcr_serial_selected(values,indices,count,rejection_limit,large_sample_size,scratch);
  thrust::stable_sort_by_key(glass_ln_policy(),thrust::device_pointer_cast(values),
      thrust::device_pointer_cast(values+count),thrust::device_pointer_cast(indices));
  GlassLNVector<unsigned char> take(count);
  GlassLNVector<int> selection_left(count),selection_right(count);
  GlassLNVector<unsigned char> output(sizeof(GlassLNRobustResult));
  auto* device_result=reinterpret_cast<GlassLNRobustResult*>(thrust::raw_pointer_cast(output.data()));
  glass_real::dispatch(glass_real::Component::rcr,[&](auto tag){
    using Real=decltype(tag);
    if constexpr(std::is_same<Real,double>::value){
      measurement_rcr_cooperative::kernel<<<1,measurement_rcr_cooperative::threads>>>(values,count,
          rejection_limit,large_sample_size,scratch,thrust::raw_pointer_cast(take.data()),device_result,
          thrust::raw_pointer_cast(selection_left.data()),thrust::raw_pointer_cast(selection_right.data()));
    }else{
      measurement_rcr_precision::kernel<Real><<<1,measurement_rcr_cooperative::threads>>>(values,count,
          rejection_limit,large_sample_size,scratch,thrust::raw_pointer_cast(take.data()),device_result,
          thrust::raw_pointer_cast(selection_left.data()),thrust::raw_pointer_cast(selection_right.data()));
    }
  });
  check(cudaGetLastError(),"measurement cooperative RCR launch");
  GlassLNRobustResult result;
  check(glass_ln_copy(&result,device_result,sizeof(result),cudaMemcpyDeviceToHost),"measurement cooperative RCR result");
  if(result.status==measurement_rcr_cooperative::retry_serial_status){
    // The original sorted values are immutable during cooperative work. Retry
    // the complete old GPU kernel from its original begin/end/phase state.
    robust_kernel<<<1,1>>>(values,count,rejection_limit,large_sample_size,scratch,device_result);
    check(cudaGetLastError(),"measurement numerical-guard serial RCR launch");
    check(glass_ln_copy(&result,device_result,sizeof(result),cudaMemcpyDeviceToHost),"measurement serial RCR result");
  }else used=true;
  return result;
}

void glass_wbpp_ln_match(
    const double* reference, int reference_count, const double* target, int target_count,
    double tolerance, bool barycenters, int* matches, double* ratios) {
  GlassLNVector<int> ranks(target_count), order(target_count), scratch(target_count);
  GlassLNVector<MatchCell> pending(4096);
  matching_leaf_ranks<<<1, 1>>>(target, target_count, barycenters ? 2 : 0,
      thrust::raw_pointer_cast(order.data()), thrust::raw_pointer_cast(scratch.data()),
      thrust::raw_pointer_cast(ranks.data()), thrust::raw_pointer_cast(pending.data()));
  match_kernel<<<(reference_count + 127) / 128, 128>>>(
      reference, reference_count, target, target_count, tolerance, barycenters,
      thrust::raw_pointer_cast(ranks.data()), matches, ratios);
  check(cudaGetLastError(), "LN PSF matching launch");
}

int glass_wbpp_ln_compact_ratios(double* ratios, int* identities, int count) {
  auto ids = thrust::device_pointer_cast(identities);
  thrust::sequence(glass_ln_policy(), ids, ids + count);
  auto first = thrust::make_zip_iterator(thrust::make_tuple(thrust::device_pointer_cast(ratios), ids));
  return static_cast<int>(thrust::remove_if(glass_ln_policy(), first, first + count, InvalidRatio()) - first);
}

int glass_wbpp_ln_valid_psf_count(const double* catalog, int count) {
  return static_cast<int>(thrust::count_if(glass_ln_policy(),
      thrust::make_counting_iterator(0), thrust::make_counting_iterator(count), ValidPSF{catalog}));
}

void glass_wbpp_ln_build_model(
    const float* reference_background, const float* target_background,
    int width, int height, int grid_width, int grid_height, int scale,
    float relative_scale, bool no_scale, float* scaling, float* zero_offset,
    double* horizontal, double* horizontal_weight) {
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      model_horizontal<<<(grid_width * height + 127) / 128, 128>>>(
      reference_background, target_background, width, height, grid_width, scale,
      relative_scale, no_scale, horizontal, horizontal_weight);
    else
      model_horizontal_r<Real><<<(grid_width * height + 127) / 128, 128>>>(
      reference_background, target_background, width, height, grid_width, scale,
      relative_scale, no_scale, horizontal, horizontal_weight);
  });
  check(cudaGetLastError(), "LN coefficient horizontal filter");
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      model_vertical<<<(grid_width * grid_height + 127) / 128, 128>>>(
      horizontal, horizontal_weight, height, grid_width, grid_height, scale,
      no_scale ? 1.0f : relative_scale, scaling, zero_offset);
    else
      model_vertical_r<Real><<<(grid_width * grid_height + 127) / 128, 128>>>(
      horizontal, horizontal_weight, height, grid_width, grid_height, scale,
      no_scale ? 1.0f : relative_scale, scaling, zero_offset);
  });
  check(cudaGetLastError(), "LN coefficient vertical filter");
}

GlassLNFillResult glass_wbpp_ln_clip_fill(
    float* image, std::uint8_t* rejected, int width, int height,
    int sampling_delta, double low, float high, double* interpolated_background, bool apply_clipping) {
  GlassLNFillResult result;
  const int pixels = width * height;
  if (apply_clipping) {
    clipping<<<(pixels + 255) / 256, 256>>>(image, rejected, pixels, low, high);
    check(cudaGetLastError(), "LN clipping");
  }
  result.clipped = static_cast<int>(thrust::count(glass_ln_policy(),
      thrust::device_pointer_cast(rejected), thrust::device_pointer_cast(rejected + pixels), 255));
  const int columns = (width - 1 - (width % sampling_delta) / 2) / sampling_delta + 1;
  const int rows = (height - 1 - (height % sampling_delta) / 2) / sampling_delta + 1;
  const int side = 2 * (sampling_delta / 2) + 1;
  const int count = columns * rows;
  GlassLNVector<float> scratch(static_cast<std::size_t>(count) * side * side);
  GlassLNVector<double> nodes(static_cast<std::size_t>(count) * 3), geometry(4);
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      sampling_nodes<<<(count + 127) / 128, 128>>>(image, width, height, sampling_delta,
      columns, rows, thrust::raw_pointer_cast(scratch.data()), thrust::raw_pointer_cast(nodes.data()));
    else
      sampling_nodes_r<Real><<<(count + 127) / 128, 128>>>(image, width, height, sampling_delta,
      columns, rows, thrust::raw_pointer_cast(scratch.data()), thrust::raw_pointer_cast(nodes.data()));
  });
  check(cudaGetLastError(), "LN background sampling");
  if (std::uint64_t(count) * std::uint64_t(std::max(width, height)) <= (std::uint64_t(1) << 53))
    glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
      using Real = decltype(tag);
      if constexpr (std::is_same<Real, double>::value)
        sampling_geometry_cooperative<<<1, 256>>>(thrust::raw_pointer_cast(nodes.data()), count, thrust::raw_pointer_cast(geometry.data()));
      else
        sampling_geometry_cooperative_r<Real><<<1, 256>>>(thrust::raw_pointer_cast(nodes.data()), count, thrust::raw_pointer_cast(geometry.data()));
    });
  else
    glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
      using Real = decltype(tag);
      if constexpr (std::is_same<Real, double>::value)
        sampling_geometry<<<1, 1>>>(thrust::raw_pointer_cast(nodes.data()), count, thrust::raw_pointer_cast(geometry.data()));
      else
        sampling_geometry_r<Real><<<1, 1>>>(thrust::raw_pointer_cast(nodes.data()), count, thrust::raw_pointer_cast(geometry.data()));
    });
  double valid = 0;
  check(glass_ln_copy(&valid, thrust::raw_pointer_cast(geometry.data()) + 3, sizeof(double), cudaMemcpyDeviceToHost), "LN sample support");
  result.valid_nodes = static_cast<int>(valid);
  if (result.valid_nodes < 16)
    throw GlassLNDataError("LN clipping repair needs at least 16 valid background nodes");
  scratch.clear(); scratch.shrink_to_fit();
  const int gw = 1 + (width + 15) / 16, gh = 1 + (height + 15) / 16;
  GlassLNVector<double> grid(static_cast<std::size_t>(gw + 4) * (gh + 4));
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      shepard_grid<<<(gw * gh + 127) / 128, 128>>>(
      thrust::raw_pointer_cast(nodes.data()), thrust::raw_pointer_cast(geometry.data()),
      columns, rows, width, height, sampling_delta, gw, gh, thrust::raw_pointer_cast(grid.data()));
    else
      shepard_grid_r<Real><<<(gw * gh + 127) / 128, 128>>>(
      thrust::raw_pointer_cast(nodes.data()), thrust::raw_pointer_cast(geometry.data()),
      columns, rows, width, height, sampling_delta, gw, gh, thrust::raw_pointer_cast(grid.data()));
  });
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      pad_grid_x<<<(gh + 127) / 128, 128>>>(thrust::raw_pointer_cast(grid.data()), gw, gh);
    else
      pad_grid_x_r<Real><<<(gh + 127) / 128, 128>>>(thrust::raw_pointer_cast(grid.data()), gw, gh);
  });
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      pad_grid_y<<<(gw + 4 + 127) / 128, 128>>>(thrust::raw_pointer_cast(grid.data()), gw, gh);
    else
      pad_grid_y_r<Real><<<(gw + 4 + 127) / 128, 128>>>(thrust::raw_pointer_cast(grid.data()), gw, gh);
  });
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      interpolate_zeros<<<(pixels + 255) / 256, 256>>>(image, width, height,
      thrust::raw_pointer_cast(grid.data()), gw, interpolated_background);
    else
      interpolate_zeros_r<Real><<<(pixels + 255) / 256, 256>>>(image, width, height,
      thrust::raw_pointer_cast(grid.data()), gw, interpolated_background);
  });
  check(cudaGetLastError(), "LN clipped sample interpolation");
  return result;
}

void glass_wbpp_ln_background_raw(const float* input, float* output,
    int width, int height, int scale, int separable_threshold) {
  glass_ln_background::estimate(input, output, width, height, 1, scale, nullptr, separable_threshold);
}

GlassLNBackgroundResult glass_wbpp_ln_reference_background(
    const float* original, const float* auxiliary, float* background,
    std::uint8_t* protected_pixels, std::uint8_t* rejection_map,
    int width, int height, const GlassLNBackgroundOptions& o,
    float* ratio_input, std::uint8_t* structure_map) {
  GlassLNBackgroundResult result;
  const int pixels = width * height;
  GlassLNVector<float> storage(pixels), saved_storage(pixels);
  float* ref = thrust::raw_pointer_cast(storage.data());
  check(glass_ln_copy(ref, original, static_cast<std::size_t>(pixels) * sizeof(float), cudaMemcpyDeviceToDevice), "LN reference copy");
  clipping<<<(pixels + 255) / 256, 256>>>(ref, rejection_map, pixels, o.low, o.high);
  result.clipped = count_rejected(rejection_map, pixels);
  GlassLNVector<double> noise(1, 0.0);
  double* ref_noise = thrust::raw_pointer_cast(noise.data());
  if (o.rejection) {
    ln_noise(ref, width, height, ref_noise);
  }
  if (o.rejection && o.reference_rejection) {
    if (auxiliary == nullptr)
      throw std::invalid_argument("LN reference rejection requires the first distinct enabled target");
    GlassLNVector<float> aux_storage(pixels);
    float* aux = thrust::raw_pointer_cast(aux_storage.data());
    check(glass_ln_copy(aux, auxiliary, static_cast<std::size_t>(pixels) * sizeof(float), cudaMemcpyDeviceToDevice), "LN reference auxiliary copy");
    GlassLNVector<std::uint8_t> aux_mask(pixels);
    GlassLNVector<double> ref_grid(pixels), aux_grid(pixels), aux_noise(1, 0.0);
    glass_wbpp_ln_clip_fill(ref, rejection_map, width, height, o.sampling_delta, o.low, o.high,
        thrust::raw_pointer_cast(ref_grid.data()), false);
    glass_wbpp_ln_clip_fill(aux, thrust::raw_pointer_cast(aux_mask.data()), width, height,
        o.sampling_delta, o.low, o.high, thrust::raw_pointer_cast(aux_grid.data()), true);
    ln_noise(aux, width, height, thrust::raw_pointer_cast(aux_noise.data()));
    glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
      using Real = decltype(tag);
      if constexpr (std::is_same<Real, double>::value)
        reference_reject<<<(pixels + 255) / 256, 256>>>(ref, aux,
        thrust::raw_pointer_cast(ref_grid.data()), thrust::raw_pointer_cast(aux_grid.data()),
        ref_noise, thrust::raw_pointer_cast(aux_noise.data()), rejection_map, pixels,
        o.reference_threshold, o.target_threshold);
      else
        reference_reject_r<Real><<<(pixels + 255) / 256, 256>>>(ref, aux,
        thrust::raw_pointer_cast(ref_grid.data()), thrust::raw_pointer_cast(aux_grid.data()),
        ref_noise, thrust::raw_pointer_cast(aux_noise.data()), rejection_map, pixels,
        o.reference_threshold, o.target_threshold);
    });
  }
  float* saved = thrust::raw_pointer_cast(saved_storage.data());
  check(glass_ln_copy(saved, ref, static_cast<std::size_t>(pixels) * sizeof(float), cudaMemcpyDeviceToDevice), "LN saved reference state");
  const auto fill = glass_wbpp_ln_clip_fill(ref, rejection_map, width, height,
      o.sampling_delta, o.low, o.high, nullptr, false);
  result.sampling_nodes = fill.valid_nodes;
  result.rejected = count_rejected(rejection_map, pixels) - result.clipped;
  glass_wbpp_ln_background_raw(ref, background, width, height, o.scale, o.separable_threshold);
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      protect_reference<<<(pixels + 255) / 256, 256>>>(saved, background, ref_noise,
      protected_pixels, pixels, o.reference_threshold);
    else
      protect_reference_r<Real><<<(pixels + 255) / 256, 256>>>(saved, background, ref_noise,
      protected_pixels, pixels, o.reference_threshold);
  });
  check(cudaGetLastError(), "LN reference protection mask");
  check(glass_ln_copy(&result.noise, ref_noise, sizeof(double), cudaMemcpyDeviceToHost), "LN reference noise audit");
  if (o.multiscale) {
    if (ratio_input == nullptr || structure_map == nullptr)
      throw std::invalid_argument("Multiscale reference state requires ratio and mask buffers");
    check(glass_ln_copy(ratio_input, saved, static_cast<std::size_t>(pixels)*sizeof(float), cudaMemcpyDeviceToDevice),
          "LN multiscale reference ratio state");
    glass_wbpp_ln_multiscale_mask(ref, background, saved, structure_map, width, height,
        o.structure_layers, o.saturation, o.saturation_relative);
  }
  return result;
}

__global__ void clear_rejected_structure(float* image, const std::uint8_t* mask, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count && mask[i]) image[i] = 0;
}

GlassLNBackgroundResult glass_wbpp_ln_target_background(
    const float* original, const std::uint8_t* protected_pixels,
    float* background, std::uint8_t* rejection_map, int width, int height,
    const GlassLNBackgroundOptions& o, std::uint8_t* structure_map) {
  GlassLNBackgroundResult result;
  const int pixels = width * height;
  GlassLNVector<float> storage(pixels), filtered(pixels);
  float* target = thrust::raw_pointer_cast(storage.data());
  float* temporary = thrust::raw_pointer_cast(filtered.data());
  check(glass_ln_copy(target, original, static_cast<std::size_t>(pixels) * sizeof(float), cudaMemcpyDeviceToDevice), "LN target copy");
  GlassLNVector<double> initial_grid(o.rejection ? pixels : 0), noise(1, 0.0);
  const auto fill = glass_wbpp_ln_clip_fill(target, rejection_map, width, height, o.sampling_delta,
      static_cast<double>(static_cast<float>(o.low)), o.high,
      o.rejection ? thrust::raw_pointer_cast(initial_grid.data()) : nullptr, true);
  result.clipped = fill.clipped; result.sampling_nodes = fill.valid_nodes;
  if (o.hot_pixel_radius > 0) {
    glass_wbpp_star_median_filter(target, temporary, width, height, o.hot_pixel_radius);
    std::swap(target, temporary);
  }
  if (o.noise_reduction_radius > 0) {
    glass_wbpp_star_gaussian_filter(target, temporary, width, height,
        2 * o.noise_reduction_radius + 1, 3);
    std::swap(target, temporary);
  }
  if (o.rejection) {
    double* target_noise = thrust::raw_pointer_cast(noise.data());
    ln_noise(target, width, height, target_noise);
    glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
      using Real = decltype(tag);
      if constexpr (std::is_same<Real, double>::value)
        reject_target<<<(pixels + 255) / 256, 256>>>(target,
        thrust::raw_pointer_cast(initial_grid.data()), target_noise,
        protected_pixels, rejection_map, pixels, o.target_threshold);
      else
        reject_target_r<Real><<<(pixels + 255) / 256, 256>>>(target,
        thrust::raw_pointer_cast(initial_grid.data()), target_noise,
        protected_pixels, rejection_map, pixels, o.target_threshold);
    });
    const auto repaired = glass_wbpp_ln_clip_fill(target, rejection_map, width, height,
        o.sampling_delta, o.low, o.high, nullptr, false);
    result.sampling_nodes = repaired.valid_nodes;
    check(glass_ln_copy(&result.noise, target_noise, sizeof(double), cudaMemcpyDeviceToHost), "LN target noise audit");
  }
  result.rejected = count_rejected(rejection_map, pixels) - result.clipped;
  glass_wbpp_ln_background_raw(target, background, width, height, o.scale, o.separable_threshold);
  if (o.multiscale) {
    if (structure_map == nullptr) throw std::invalid_argument("Multiscale target requires a mask buffer");
    check(glass_ln_copy(target, original, static_cast<std::size_t>(pixels)*sizeof(float), cudaMemcpyDeviceToDevice),
          "LN multiscale restore original target");
    clear_rejected_structure<<<(pixels+255)/256, 256>>>(target, rejection_map, pixels);
    glass_wbpp_ln_clip_fill(target, rejection_map, width, height,
        o.sampling_delta, o.low, o.high, nullptr, false);
    glass_wbpp_ln_multiscale_mask(target, background, original, structure_map, width, height,
        o.structure_layers, o.saturation, o.saturation_relative);
  }
  return result;
}

float glass_wbpp_ln_maximum(const float* image, int count) {
  const auto begin = thrust::device_pointer_cast(image);
  return glass_ln_read(thrust::raw_pointer_cast(thrust::max_element(glass_ln_policy(), begin, begin + count)));
}

struct UnitRange {
  __host__ __device__ bool operator()(float sample) const {
    return sample > 0 && sample < 1;
  }
};

__global__ void range_median_result(const float* sorted, int count, double* result) {
  if (blockIdx.x || threadIdx.x) return;
  if (!count) { *result = 0; return; }
  const double upper = sorted[count / 2];
  *result = count & 1 ? upper : (upper + static_cast<double>(sorted[count / 2 - 1])) * .5;
}

template<class Real>
__global__ void range_median_result_r(const float* sorted, int count, double* result) {
  using namespace glass_real;
  if (blockIdx.x || threadIdx.x) return;
  if (!count) { *result = 0; return; }
  const Real upper = sorted[count / 2];
  *result = to_double(count & 1 ? upper : (upper + Real(sorted[count / 2 - 1])) * Real(.5));
}

void glass_wbpp_ln_wavelet(const float* image, float* output, int width, int height) {
  ln_wavelet(image, width, height, output);
}

double glass_wbpp_ln_range_median(const float* image, int count) {
  GlassLNVector<float> samples(count);
  const auto first = thrust::device_pointer_cast(image);
  const auto end = thrust::copy_if(glass_ln_policy(), first, first + count, samples.begin(), UnitRange());
  const int valid = static_cast<int>(end - samples.begin());
  thrust::sort(glass_ln_policy(), samples.begin(), end);
  GlassLNVector<double> output(1);
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      range_median_result<<<1, 1>>>(thrust::raw_pointer_cast(samples.data()), valid,
                               thrust::raw_pointer_cast(output.data()));
    else
      range_median_result_r<Real><<<1, 1>>>(thrust::raw_pointer_cast(samples.data()), valid,
                               thrust::raw_pointer_cast(output.data()));
  });
  check(cudaGetLastError(), "LN global range median");
  return glass_ln_read(thrust::raw_pointer_cast(output.data()));
}

namespace {
__device__ void process_spline_weights(double d, double* w, bool vertical) {
  const double square = d*d, cube = square*d, one_minus = 1-d, sixth = 1.0/6.0;
  if (vertical) {
    const double squared_complement = fma(-one_minus, d, one_minus);
    w[0] = fma(-squared_complement, d, squared_complement)*sixth;
    w[1] = fma(sixth, fma(cube, 3.0, -(square*6.0)), 2.0/3.0);
    w[2] = fma(d, .5, fma(square, .5, -(cube*.5))) + sixth;
  } else {
    w[0] = (one_minus*one_minus)*(one_minus*sixth);
    const double tripled_cube = cube*3;
    w[1] = (tripled_cube-square*6)*sixth + 2.0/3.0;
    w[2] = ((square*.5-tripled_cube*sixth)+d*.5)+sixth;
  }
  w[3] = cube*sixth;
}

__device__ double process_spline(const float* grid, int gw, int gh, double x, double y) {
  const int bx = static_cast<int>(x), by = static_cast<int>(y);
  double wx[4], wy[4], column[4];
  process_spline_weights(x-bx, wx, false);
  process_spline_weights(y-by, wy, true);
  for (int tx = 0; tx < 4; ++tx) {
    const int ix = bx == gw-1 && tx == 3 ? max(0, gw-2) : max(0, min(gw-1, bx+tx-1));
    double value = static_cast<double>(grid[max(0, min(gh-1, by-1))*gw+ix]) * wy[0];
    for (int ty = 1; ty < 4; ++ty) {
      const double sample = grid[max(0, min(gh-1, by+ty-1))*gw+ix];
      value = ty == 1 || ix >= (gw/4)*4 ? fma(sample, wy[ty], value) : value + sample*wy[ty];
    }
    column[tx] = value;
  }
  double result = column[0] * wx[0];
  for (int tx = 1; tx < 4; ++tx) result = fma(column[tx], wx[tx], result);
  return result;
}

__global__ void apply_process_kernel(const float* input, float* output,
    const float* a, const float* b, int width, int height,
    int gw, int gh, double bias, bool truncate) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width*height) return;
  const float raw = input[i];
  if (raw == 0) { output[i] = raw; return; }
  const double x = (static_cast<double>(gw)/width) * (i%width);
  const double y = (static_cast<double>(gh)/height) * (i/width);
  const double av = process_spline(a, gw, gh, x, y), bv = process_spline(b, gw, gh, x, y);
  float result = static_cast<float>(fma(av, static_cast<double>(raw)-bias, bv));
  if (truncate) result = fminf(1, fmaxf(0, result));
  output[i] = result;
}
template<class Real>
__device__ void process_spline_weights_r(Real d, Real* w, bool vertical) {
  using namespace glass_real;
  const Real square = d*d, cube = square*d, one_minus = 1-d, sixth = Real(1.0)/Real(6.0);
  if (vertical) {
    const Real squared_complement = fma_rn(-one_minus, d, one_minus);
    w[0] = fma_rn(-squared_complement, d, squared_complement)*sixth;
    w[1] = fma_rn(sixth, fma_rn(cube, Real(3.0), -(square*Real(6.0))), Real(2.0)/Real(3.0));
    w[2] = fma_rn(d, Real(.5), fma_rn(square, Real(.5), -(cube*Real(.5)))) + sixth;
  } else {
    w[0] = (one_minus*one_minus)*(one_minus*sixth);
    const Real tripled_cube = cube*3;
    w[1] = (tripled_cube-square*6)*sixth + Real(2.0)/Real(3.0);
    w[2] = ((square*Real(.5)-tripled_cube*sixth)+d*Real(.5))+sixth;
  }
  w[3] = cube*sixth;
}

template<class Real>
__device__ Real process_spline_r(const float* grid, int gw, int gh, Real x, Real y) {
  using namespace glass_real;
  const int bx = to_int(x), by = to_int(y);
  Real wx[4], wy[4], column[4];
  process_spline_weights_r<Real>(x-bx, wx, false);
  process_spline_weights_r<Real>(y-by, wy, true);
  for (int tx = 0; tx < 4; ++tx) {
    const int ix = bx == gw-1 && tx == 3 ? max(0, gw-2) : max(0, min(gw-1, bx+tx-1));
    Real value = Real(grid[max(0, min(gh-1, by-1))*gw+ix]) * wy[0];
    for (int ty = 1; ty < 4; ++ty) {
      const Real sample = grid[max(0, min(gh-1, by+ty-1))*gw+ix];
      value = ty == 1 || ix >= (gw/4)*4 ? fma_rn(sample, wy[ty], value) : value + sample*wy[ty];
    }
    column[tx] = value;
  }
  Real result = column[0] * wx[0];
  for (int tx = 1; tx < 4; ++tx) result = fma_rn(column[tx], wx[tx], result);
  return result;
}

template<class Real>
__global__ void apply_process_kernel_r(const float* input, float* output,
    const float* a, const float* b, int width, int height,
    int gw, int gh, double bias_value, bool truncate) {
  using namespace glass_real;
  const Real bias(bias_value);
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width*height) return;
  const float raw = input[i];
  if (raw == 0) { output[i] = raw; return; }
  const Real x = (Real(gw)/width) * (i%width);
  const Real y = (Real(gh)/height) * (i/width);
  const Real av = process_spline_r<Real>(a, gw, gh, x, y), bv = process_spline_r<Real>(b, gw, gh, x, y);
  float result = to_float(fma_rn(av, Real(raw)-bias, bv));
  if (truncate) result = fminf(1, fmaxf(0, result));
  output[i] = result;
}
}  // namespace

void glass_wbpp_ln_apply_process(const float* image, float* output,
    const float* scaling, const float* zero_offset, int width, int height,
    int grid_width, int grid_height, double bias, bool truncate) {
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      apply_process_kernel<<<(width*height+255)/256, 256>>>(image, output,
      scaling, zero_offset, width, height, grid_width, grid_height, bias, truncate);
    else
      apply_process_kernel_r<Real><<<(width*height+255)/256, 256>>>(image, output,
      scaling, zero_offset, width, height, grid_width, grid_height, bias, truncate);
  });
  check(cudaGetLastError(), "LN process model application");
}

#include "wbpp_ln_multiscale.cuh"


namespace measurement_rcr_lut_experiment {
__global__ void generate(double* values,const std::uint64_t* offsets,int max_count){
  const int n=int(blockIdx.y)+12,k=int(blockIdx.x)*blockDim.x+threadIdx.x;
  if(n<=max_count&&k<static_cast<int>(0.683*n+0.317))
    values[offsets[n]+k]=1.4142135623730950488*erfinv((k+1.0-0.317)/n);
}
__global__ void probe(WbppMeasurementRcrLutView table,int n,double* old_values,double* cached_values){
  const int k=int(blockIdx.x)*blockDim.x+threadIdx.x;
  if(k<static_cast<int>(0.683*n+0.317)){
    old_values[k]=1.4142135623730950488*erfinv((k+1.0-0.317)/n);
    cached_values[k]=table.values[table.offsets[n]+k];
  }
}
}
void glass_wbpp_measurement_rcr_generate(double* values,const std::uint64_t* offsets,int max_count){
  const int fit=static_cast<int>(0.683*max_count+0.317);
  measurement_rcr_lut_experiment::generate<<<dim3((fit+255)/256,max_count-11),256>>>(values,offsets,max_count);
  check(cudaGetLastError(),"measurement count LUT generation");
}
void glass_wbpp_measurement_rcr_quantile_probe(const WbppMeasurementRcrLutView& table,int n,
                                             double* old_values,double* cached_values){
  if(n<12||n>table.max_count)throw std::invalid_argument("quantile probe count outside prepared LUT");
  const int fit=static_cast<int>(0.683*n+0.317);
  measurement_rcr_lut_experiment::probe<<<(fit+255)/256,256>>>(table,n,old_values,cached_values);
  check(cudaGetLastError(),"measurement count LUT bit probe");
}
void glass_wbpp_measurement_robust_triplet(double* values,int* ids,int n,double* scratch,
    const WbppMeasurementRcrLutView& table,GlassLNRobustResult* results,bool* used){
  for(int j=0;j<3;++j)used[j]=false;
  if(n<64||n>8192||n>table.max_count){
    // Unsupported counts evaluate the complete old route, without truncation.
    for(int j=0;j<3;++j)results[j]=glass_wbpp_measurement_robust_cooperative(
        values+std::size_t(j)*n,ids+std::size_t(j)*n,n,.5,20000,
        scratch+std::size_t(j)*3*n,used[j]);
    return;
  }
  for(int j=0;j<3;++j){auto* row=values+std::size_t(j)*n;auto* index=ids+std::size_t(j)*n;
    thrust::stable_sort_by_key(glass_ln_policy(),thrust::device_pointer_cast(row),
        thrust::device_pointer_cast(row+n),thrust::device_pointer_cast(index));}
  GlassLNVector<unsigned char> take(std::size_t(3)*n),raw_output(3*sizeof(GlassLNRobustResult));
  GlassLNVector<int> selection_left(std::size_t(3)*n),selection_right(std::size_t(3)*n);
  GlassLNVector<unsigned char> raw_tasks(3*sizeof(WbppMeasurementRcrBatchTask));
  auto* output=reinterpret_cast<GlassLNRobustResult*>(thrust::raw_pointer_cast(raw_output.data()));
  auto* tasks=reinterpret_cast<WbppMeasurementRcrBatchTask*>(thrust::raw_pointer_cast(raw_tasks.data()));
  WbppMeasurementRcrBatchTask host_tasks[3];
  for(int j=0;j<3;++j)host_tasks[j]={values+std::size_t(j)*n,n,.5,20000,
      scratch+std::size_t(j)*3*n,thrust::raw_pointer_cast(take.data())+std::size_t(j)*n,output+j,
      thrust::raw_pointer_cast(selection_left.data())+std::size_t(j)*n,
      thrust::raw_pointer_cast(selection_right.data())+std::size_t(j)*n};
  check(glass_ln_copy(tasks,host_tasks,sizeof(host_tasks),cudaMemcpyHostToDevice),"measurement triplet tasks");
  glass_real::dispatch(glass_real::Component::rcr,[&](auto tag){
    using Real=decltype(tag);
    if constexpr(std::is_same<Real,double>::value)
      measurement_rcr_cooperative::kernel_batch3<<<3,measurement_rcr_cooperative::threads>>>(tasks,table);
    else
      measurement_rcr_precision::kernel_batch3<Real><<<3,measurement_rcr_cooperative::threads>>>(tasks,table);
  });
  check(cudaGetLastError(),"measurement triplet RCR launch");
  check(glass_ln_copy(results,output,3*sizeof(GlassLNRobustResult),cudaMemcpyDeviceToHost),"measurement triplet RCR states");
  for(int j=0;j<3;++j){
    if(results[j].status==measurement_rcr_cooperative::retry_serial_status){
      // Retry the original scalar algorithm from the ORIGINAL sorted row.
      robust_kernel<<<1,1>>>(values+std::size_t(j)*n,n,.5,20000,scratch+std::size_t(j)*3*n,output+j);
      check(cudaGetLastError(),"measurement triplet numeric-guard fallback");
      check(glass_ln_copy(results+j,output+j,sizeof(GlassLNRobustResult),cudaMemcpyDeviceToHost),"measurement triplet serial state");
    }else used[j]=true;
  }
}

void glass_wbpp_measurement_robust_batch(double* values,int* ids,const std::vector<int>& counts,
    double* scratch,const WbppMeasurementRcrLutView& table,GlassLNRobustResult* results,
    unsigned char* used){
  const std::size_t rows=3*counts.size();
  std::fill(used,used+rows,0);
  std::vector<std::size_t> starts(rows);std::size_t total=0;
  std::vector<std::size_t> eligible;
  for(std::size_t j=0;j<rows;++j){const int n=counts[j/3];starts[j]=total;total+=n;
    if(n>=64&&n<=8192&&n<=table.max_count)eligible.push_back(j);
  }
  // Unsupported frames retain the full original per-frame route.
  for(std::size_t f=0;f<counts.size();++f){const int n=counts[f];
    if(!n)continue;
    if(n<64||n>8192||n>table.max_count){bool route[3];
      glass_wbpp_measurement_robust_triplet(values+starts[3*f],ids+starts[3*f],n,
          scratch+3*starts[3*f],table,results+3*f,route);
      for(int k=0;k<3;++k)used[3*f+k]=route[k];
    }
  }
  if(eligible.empty())return;
  for(auto j:eligible){auto* row=values+starts[j];auto* index=ids+starts[j];const int n=counts[j/3];
    thrust::stable_sort_by_key(glass_ln_policy(),thrust::device_pointer_cast(row),
        thrust::device_pointer_cast(row+n),thrust::device_pointer_cast(index));}
  GlassLNVector<unsigned char> take(total),raw_output(rows*sizeof(GlassLNRobustResult)),
      raw_tasks(eligible.size()*sizeof(WbppMeasurementRcrBatchTask));
  GlassLNVector<int> selection_left(total),selection_right(total);
  auto* output=reinterpret_cast<GlassLNRobustResult*>(thrust::raw_pointer_cast(raw_output.data()));
  auto* tasks=reinterpret_cast<WbppMeasurementRcrBatchTask*>(thrust::raw_pointer_cast(raw_tasks.data()));
  std::vector<WbppMeasurementRcrBatchTask> host_tasks;
  for(auto j:eligible)host_tasks.push_back({values+starts[j],counts[j/3],.5,20000,
      scratch+3*starts[j],thrust::raw_pointer_cast(take.data())+starts[j],output+j,
      thrust::raw_pointer_cast(selection_left.data())+starts[j],thrust::raw_pointer_cast(selection_right.data())+starts[j]});
  check(glass_ln_copy(tasks,host_tasks.data(),host_tasks.size()*sizeof(host_tasks[0]),cudaMemcpyHostToDevice),"measurement batch tasks");
  glass_real::dispatch(glass_real::Component::rcr,[&](auto tag){
    using Real=decltype(tag);
    if constexpr(std::is_same<Real,double>::value)
      measurement_rcr_cooperative::kernel_batch3<<<unsigned(eligible.size()),measurement_rcr_cooperative::threads>>>(tasks,table);
    else
      measurement_rcr_precision::kernel_batch3<Real><<<unsigned(eligible.size()),measurement_rcr_cooperative::threads>>>(tasks,table);
  });
  check(cudaGetLastError(),"measurement multiframe RCR launch");
  for(auto j:eligible){check(glass_ln_copy(results+j,output+j,sizeof(GlassLNRobustResult),cudaMemcpyDeviceToHost),"measurement batch state");
    if(results[j].status==measurement_rcr_cooperative::retry_serial_status){
      robust_kernel<<<1,1>>>(values+starts[j],counts[j/3],.5,20000,scratch+3*starts[j],output+j);
      check(cudaGetLastError(),"measurement batch numeric-guard fallback");
      check(glass_ln_copy(results+j,output+j,sizeof(GlassLNRobustResult),cudaMemcpyDeviceToHost),"measurement batch serial state");
    }else used[j]=1;
  }
}
