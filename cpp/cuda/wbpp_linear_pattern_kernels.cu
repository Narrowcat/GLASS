#include "wbpp_linear_pattern.hpp"
#include "wbpp_measurement.hpp"
#include "wbpp_real.cuh"
#include <type_traits>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/copy.h>
#include <cub/device/device_radix_sort.cuh>
#include <thrust/device_ptr.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <cstddef>
#include <limits>
#include <mutex>
#include <utility>
#include <vector>

namespace glass_wbpp {
namespace lps_detail {
void cuda_check(cudaError_t status,const char* op) {
  if(status!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(status));
}
template<class T> T* ptr(thrust::device_vector<T>& v){return thrust::raw_pointer_cast(v.data());}

// The device API owns all scratch through the same job's DeviceTensor counters.
// Host entry points retain their existing Thrust allocations. Scratch is private
// and unpublished; published frame storage is only accessed through read leases.
template<class T> class JobBuffer {
 thrust::device_vector<T> legacy_;
 std::shared_ptr<WbppDeviceTensor> anchor_,owned_;
 T* data_=nullptr;std::size_t size_=0,capacity_=0;
public:
 explicit JobBuffer(std::shared_ptr<WbppDeviceTensor> anchor={}):anchor_(std::move(anchor)){}
 JobBuffer(const JobBuffer&)=delete;JobBuffer& operator=(const JobBuffer&)=delete;
 bool job_owned()const{return bool(anchor_);}
 const WbppDeviceTensor* accounting()const{return anchor_.get();}
 T* data(){return anchor_?data_:thrust::raw_pointer_cast(legacy_.data());}
 std::size_t size()const{return anchor_?size_:legacy_.size();}
 std::size_t capacity()const{return anchor_?capacity_:legacy_.capacity();}
 auto begin(){return thrust::device_pointer_cast(data());}
 auto end(){return begin()+size();}
 void reserve(std::size_t n){
  if(!anchor_){legacy_.reserve(n);return;}if(n<=capacity_)return;
  if(n>std::size_t(std::numeric_limits<std::int64_t>::max())/sizeof(T))throw std::overflow_error("LPS workspace size overflow");
  auto next=anchor_->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,{std::int64_t(n*sizeof(T))}),nullptr);
  auto* p=static_cast<T*>(next->mutable_data(nullptr));
  if(size_){cuda_check(cudaMemcpyAsync(p,data_,size_*sizeof(T),cudaMemcpyDeviceToDevice,nullptr),"grow LPS job scratch");
   anchor_->record_transfer_bytes(0,0,size_*sizeof(T));}
  owned_=std::move(next);data_=p;capacity_=n;
 }
 void resize(std::size_t n){
  if(!anchor_){legacy_.resize(n);return;}reserve(n);
  if(n>size_)cuda_check(cudaMemsetAsync(data_+size_,0,(n-size_)*sizeof(T),nullptr),"initialize LPS job scratch");
  size_=n;
 }
 void swap(JobBuffer& other){legacy_.swap(other.legacy_);anchor_.swap(other.anchor_);owned_.swap(other.owned_);
  std::swap(data_,other.data_);std::swap(size_,other.size_);std::swap(capacity_,other.capacity_);}
};
template<class T>T* ptr(JobBuffer<T>& value){return value.data();}
void device_copy(void* destination,const void* source,std::size_t bytes,const char* operation,bool job,const WbppDeviceTensor* accounting=nullptr){
 cuda_check(job?cudaMemcpyAsync(destination,source,bytes,cudaMemcpyDeviceToDevice,nullptr):
                 cudaMemcpy(destination,source,bytes,cudaMemcpyDeviceToDevice),operation);
 if(accounting)accounting->record_transfer_bytes(0,0,bytes);
}
void scalar_read(void* destination,const void* source,std::size_t bytes,const char* operation,bool job,const WbppDeviceTensor* accounting=nullptr){
 if(!bytes)return;
 if(job){cuda_check(cudaMemcpyAsync(destination,source,bytes,cudaMemcpyDeviceToHost,nullptr),operation);
  if(accounting)accounting->record_transfer_bytes(0,bytes,0);
  cuda_check(cudaStreamSynchronize(nullptr),"wait for LPS compute audit");}
 else cuda_check(cudaMemcpy(destination,source,bytes,cudaMemcpyDeviceToHost),operation);
}
class DeviceGuard {
 int previous_=0;bool changed_=false;
public:
 explicit DeviceGuard(int device){cuda_check(cudaGetDevice(&previous_),"get LPS device");changed_=previous_!=device;
  if(changed_)cuda_check(cudaSetDevice(device),"set LPS device");}
 ~DeviceGuard(){if(changed_)cudaSetDevice(previous_);}
};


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

template<class Real>
__device__ __forceinline__ float unit_sample_r(Real value) {
  return glass_real::to_float(value < Real(0) ? Real(0) : (value > Real(1) ? Real(1) : value));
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

#include "wbpp_lps_median_networks.cuh"

__global__ void multiway_median_kernel(const float* source, float* target,
    int width, int height, int channels, int size) {
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(width) * height;
  if (id >= plane * channels) return;
  if (size > width || size > height) { target[id] = 0; return; }
  const int x = static_cast<int>(id % width), y = static_cast<int>((id / width) % height);
  source += (id / plane) * plane;
  if(size==3 || size==5 || size==9) {
    float wide,narrow;
    if(size==3){wide=lps_disk_3_0(source,width,height,x,y);narrow=lps_disk_3_1(source,width,height,x,y);}
    else if(size==5){wide=lps_disk_5_0(source,width,height,x,y);narrow=lps_disk_5_1(source,width,height,x,y);}
    else{wide=lps_disk_9_0(source,width,height,x,y);narrow=lps_disk_9_1(source,width,height,x,y);}
    target[id]=static_cast<float>((double(wide)+double(narrow))*.5);
    return;
  }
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

template<class Real>
__device__ __forceinline__ Real mitchell_r(Real x) {
  x = glass_real::abs_(x);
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
  return x < 1 ? Real(p0) + x*x*(Real(p2) + x*Real(p3)) : Real(q0) + x*(Real(q1) + x*(Real(q2) + x*Real(q3)));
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

template<class Real>
__global__ void mitchell_kernel_r(const float* source, float* target,
    int sw, int sh, int tw, int th, int channels, int radius) {
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(tw) * th;
  if (id >= plane * channels) return;
  const Real x = (id % tw) * (Real(sw) / tw);
  const Real y = ((id / tw) % th) * (Real(sh) / th);
  const int cx = bound(glass_real::to_int(glass_real::rint_(x)), sw), cy = bound(glass_real::to_int(glass_real::rint_(y)), sh);
  const Real dx = x - cx, dy = y - cy;
  const int rx = min(radius, sw), ry = min(radius, sh);
  const Real fx = Real(2.0) / (rx + Real(.5)), fy = Real(2.0) / (ry + Real(.5));
  source += (id / plane) * static_cast<std::size_t>(sw) * sh;
  Real weights[171], result = 0, outer_weight = 0, inner_weight = 0;
  if (rx >= ry) {
    for (int j = -rx; j <= rx; ++j)
      inner_weight += (weights[j + rx] = mitchell_r(fx * (j - dx)));
    for (int i = -ry; i <= ry; ++i) {
      const Real w = mitchell_r(fy * (i - dy));
      Real row = 0;
      const std::size_t offset = static_cast<std::size_t>(mirror(cy + i, sh)) * sw;
      for (int j = -rx; j <= rx; ++j)
        row += Real(source[offset + mirror(cx + j, sw)]) * weights[j + rx];
      result += (row / inner_weight) * w;
      outer_weight += w;
    }
  } else {
    for (int i = -ry; i <= ry; ++i)
      inner_weight += (weights[i + ry] = mitchell_r(fy * (i - dy)));
    for (int j = -rx; j <= rx; ++j) {
      const Real w = mitchell_r(fx * (j - dx));
      Real column = 0;
      const int sx = mirror(cx + j, sw);
      for (int i = -ry; i <= ry; ++i)
        column += Real(source[static_cast<std::size_t>(mirror(cy + i, sh)) * sw + sx]) * weights[i + ry];
      result += (column / inner_weight) * w;
      outer_weight += w;
    }
  }
  target[id] = unit_sample_r(result / outer_weight);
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

template<class Real>
__device__ __forceinline__ void keys_weights_r(Real t, Real* w) {
  // Keys cubic, a=-1/2, written in a factored basis for independent evaluation.
  const Real t2 = t*t, t3 = t2*t;
  const Real half_t = t*Real(.5), half_t2 = t2*Real(.5), half_t3 = t3*Real(.5);
  const Real twice_t2 = t2 + t2, one_half_t3 = t3 + half_t3;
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

template<class Real>
__device__ __forceinline__ Real keys_sum_r(const Real* p, const Real* w) {
  // Native Keys interpolation fuses the first product in each pair. Preserve
  // the second product's separate rounding under the global --fmad=false.
  const Real central = glass_real::fma_rn(p[1], w[1], glass_real::mul_rn(p[2], w[2]));
  const Real lobes = glass_real::fma_rn(p[0], w[0], glass_real::mul_rn(p[3], w[3]));
  return -lobes < central * Real(.3f) ? central + lobes : central / (w[1] + w[2]);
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

template<class Real>
__global__ void keys_kernel_r(const float* source, float* target,
    int sw, int sh, int tw, int th, int channels) {
  const std::size_t id = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  const std::size_t plane = static_cast<std::size_t>(tw) * th;
  if (id >= plane * channels) return;
  const Real x = (id % tw) * (Real(sw) / tw), y = ((id / tw) % th) * (Real(sh) / th);
  const int ix = bound(glass_real::to_int(x), sw), iy = bound(glass_real::to_int(y), sh);
  int xs[4] = {bound(ix - 1, sw), ix, bound(ix + 1, sw), bound(ix + 2, sw)};
  // The final horizontal neighbor reflects at the last source column;
  // vertical neighbors in the XY interpolator remain clamped.
  if (ix == sw - 1) xs[3] = max(0, sw - 2);
  Real wx[4], wy[4], rows[4];
  keys_weights_r(x - ix, wx); keys_weights_r(y - iy, wy);
  source += (id / plane) * static_cast<std::size_t>(sw) * sh;
  for (int i = 0; i < 4; ++i) {
    Real values[4];
    const std::size_t offset = static_cast<std::size_t>(bound(iy + i - 1, sh)) * sw;
    for (int j = 0; j < 4; ++j) values[j] = source[offset + xs[j]];
    rows[i] = keys_sum_r(values, wx);
  }
  target[id] = unit_sample_r(keys_sum_r(rows, wy));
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

inline unsigned blocks(std::size_t count) { return static_cast<unsigned>((count + 127) / 128); }

// Exact multi-output forms of gaussian_pass_kernel for the MWT sizes 3, 5, 9
// and 9+8m. Every output keeps its tap order, its groups (3, then 8s, then 4
// and 2) and each tap's FMA or separately rounded multiply/add; a thread
// computes consecutive outputs along the pass (8 in a row, 16 in a column),
// so neighbours share sample loads and every weight load. Other sizes use the
// reference.
constexpr int kGaussianOutputs = 8, kGaussianColumnOutputs = 16, kGaussianThreads = 128;

// Rounding of a grouped (size > 9) output, from gaussian_pass_kernel's
// use_fma: 0 fuses only each group's second tap, 1 also the third tap of the
// leading group of three, 2 every tap after the first (the scalar tail).
__device__ __forceinline__ int gaussian_mode(int cx, int cw) {
  return cx >= (cw / 8) * 8 ? 2 : (cx >= (cw / 16) * 16 ? 1 : 0);
}

// window[i] is the sample at tap begin+i of output 0; output p uses window[p+i].
template<int G, bool fused, int Q>
__device__ __forceinline__ void gaussian_group(const float* __restrict__ weights, int begin,
    const float* window, float (&accumulator)[Q], bool first) {
  float w[G];
#pragma unroll
  for (int j = 0; j < G; ++j) w[j] = weights[begin + j];
#pragma unroll
  for (int p = 0; p < Q; ++p) {
    float partial = __fmul_rn(w[0], window[p]);
    partial = fmaf(w[1], window[p + 1], partial);
#pragma unroll
    for (int j = 2; j < G; ++j)
      partial = fused ? fmaf(w[j], window[p + j], partial) : __fadd_rn(partial, __fmul_rn(w[j], window[p + j]));
    accumulator[p] = first ? partial : __fadd_rn(accumulator[p], partial);
  }
}

template<int G, bool fused, int Q, class Load>
__device__ __forceinline__ void gaussian_step(const float* __restrict__ weights, int begin,
    const Load& load, float (&accumulator)[Q], bool first) {
  float window[G + Q - 1];
#pragma unroll
  for (int i = 0; i < G + Q - 1; ++i) window[i] = load(begin + i);
  gaussian_group<G, fused>(weights, begin, window, accumulator, first);
}

template<int mode, int Q, class Load>
__device__ __forceinline__ void gaussian_grouped(const float* __restrict__ weights, int size,
    const Load& load, float (&accumulator)[Q]) {
  gaussian_step<3, mode >= 1>(weights, 0, load, accumulator, true);
  int begin = 3;
  for (const int end = size - 6; begin < end; begin += 8)
    gaussian_step<8, mode == 2>(weights, begin, load, accumulator, false);
  gaussian_step<4, mode == 2>(weights, begin, load, accumulator, false);
  gaussian_step<2, mode == 2>(weights, begin + 4, load, accumulator, false);
}

template<int size, int Q, class Load>
__device__ __forceinline__ void gaussian_small(const float* __restrict__ weights,
    const Load& load, float (&accumulator)[Q]) {
  float w[size], window[size + Q - 1];
#pragma unroll
  for (int k = 0; k < size; ++k) w[k] = weights[k];
#pragma unroll
  for (int i = 0; i < size + Q - 1; ++i) window[i] = load(i);
#pragma unroll
  for (int p = 0; p < Q; ++p) {
    float a = __fmul_rn(w[0], window[p]);
#pragma unroll
    for (int k = 1; k < size; ++k) a = fmaf(w[k], window[p + k], a);
    accumulator[p] = a;
  }
}

template<int fixed, int Q, class Load>
__device__ __forceinline__ void gaussian_outputs(const float* __restrict__ weights, int size,
    int mode, const Load& load, float (&accumulator)[Q]) {
  if constexpr (fixed != 0) gaussian_small<fixed>(weights, load, accumulator);
  else if (mode == 0) gaussian_grouped<0>(weights, size, load, accumulator);
  else if (mode == 1) gaussian_grouped<1>(weights, size, load, accumulator);
  else gaussian_grouped<2>(weights, size, load, accumulator);
}

// Vertical pass: a thread owns one column and Q consecutive rows; a warp's
// loads are consecutive columns. Out-of-image rows of the last tile only read
// clamped samples and are not stored.
template<int fixed>
__global__ void gaussian_columns_kernel(const float* __restrict__ source, float* __restrict__ target,
    int width, int height, const float* __restrict__ weights, int size) {
  constexpr int Q = kGaussianColumnOutputs;
  const int x = blockIdx.x * blockDim.x + threadIdx.x, y0 = blockIdx.y * Q;
  if (x >= width) return;
  const std::size_t plane = static_cast<std::size_t>(width) * height;
  source += blockIdx.z * plane + x;
  target += blockIdx.z * plane + x;
  const int first = y0 - size / 2;
  const auto load = [&](int i) {
    return source[static_cast<std::size_t>(bound(mirror(first + i, height), height)) * width];
  };
  const int strip = x & ~2047;
  float accumulator[Q];
  gaussian_outputs<fixed>(weights, size, gaussian_mode(x - strip, min(2048, width - strip)), load, accumulator);
#pragma unroll
  for (int p = 0; p < Q; ++p)
    if (y0 + p < height) target[static_cast<std::size_t>(y0 + p) * width] = accumulator[p];
}

// Horizontal pass: a block stages its mirrored row span in shared memory,
// padded one float per 32 against bank conflicts. Thread spans start at
// multiples of Q = 8 and the mode thresholds are multiples of 8, so a span
// never mixes modes.
template<int fixed>
__global__ void gaussian_rows_kernel(const float* __restrict__ source, float* __restrict__ target,
    int width, int height, const float* __restrict__ weights, int size) {
  constexpr int Q = kGaussianOutputs;
  static_assert(8 % Q == 0, "row spans must not straddle a rounding-mode threshold");
  extern __shared__ float row[];
  const int x0 = blockIdx.x * (kGaussianThreads * Q), first = x0 - size / 2;
  const int count = kGaussianThreads * Q + size - 1;
  const std::size_t offset = blockIdx.z * static_cast<std::size_t>(width) * height +
      static_cast<std::size_t>(blockIdx.y) * width;
  source += offset;
  target += offset;
  for (int i = threadIdx.x; i < count; i += kGaussianThreads)
    row[i + i / 32] = source[bound(mirror(first + i, width), width)];
  __syncthreads();
  const int base = threadIdx.x * Q, x = x0 + base;
  if (x >= width) return;
  const auto load = [&](int i) { const int k = base + i; return row[k + k / 32]; };
  float accumulator[Q];
  gaussian_outputs<fixed>(weights, size, gaussian_mode(x, width), load, accumulator);
#pragma unroll
  for (int p = 0; p < Q; ++p)
    if (x + p < width) target[x + p] = accumulator[p];
}

template<int fixed>
void gaussian_launch(const float* source, float* target, int width, int height, int channels,
    const float* weights, int size, bool vertical) {
  if (vertical) {
    constexpr int Q = kGaussianColumnOutputs;
    const dim3 grid((width + kGaussianThreads - 1) / kGaussianThreads, (height + Q - 1) / Q, channels);
    gaussian_columns_kernel<fixed><<<grid, kGaussianThreads>>>(source, target, width, height, weights, size);
  } else {
    constexpr int Q = kGaussianOutputs;
    const int count = kGaussianThreads * Q + size - 1;
    const dim3 grid((width + kGaussianThreads * Q - 1) / (kGaussianThreads * Q), height, channels);
    gaussian_rows_kernel<fixed><<<grid, kGaussianThreads, (count + count / 32 + 1) * sizeof(float)>>>(
        source, target, width, height, weights, size);
  }
}

void gaussian_pass(const float* source, float* target, int width, int height, int channels,
    const float* weights, int size, bool vertical) {
  if (height > 65535 || channels > 65535 || size < 3 || size >= width || size >= height) {
    gaussian_pass_kernel<<<blocks(std::size_t(width) * height * channels), 128>>>(
        source, target, width, height, channels, weights, size, vertical);
  } else if (size == 3) gaussian_launch<3>(source, target, width, height, channels, weights, size, vertical);
  else if (size == 5) gaussian_launch<5>(source, target, width, height, channels, weights, size, vertical);
  else if (size == 9) gaussian_launch<9>(source, target, width, height, channels, weights, size, vertical);
  else if (size > 9 && (size - 9) % 8 == 0)
    gaussian_launch<0>(source, target, width, height, channels, weights, size, vertical);
  else gaussian_pass_kernel<<<blocks(std::size_t(width) * height * channels), 128>>>(
      source, target, width, height, channels, weights, size, vertical);
}

// Exact tiled form of keys_kernel for upsampling (sw <= tw, sh <= th). An
// output's four horizontal sums depend only on (source row, output column),
// so a tile evaluates each once per source row it touches, with the same
// operands and operations, then applies the vertical sum per output.
constexpr int kKeysTileX = 32, kKeysTileY = 32, kKeysThreads = 256;
// Source rows one tile reads: within kKeysTileY, plus the four-tap support and
// one for the floating-point row coordinate.
constexpr int kKeysRows = kKeysTileY + 5;

__global__ void keys_tiled_kernel(const float* __restrict__ source, float* __restrict__ target,
    int sw, int sh, int tw, int th) {
  __shared__ double wx[kKeysTileX][4], wy[kKeysTileY][4], rows[kKeysRows][kKeysTileX];
  __shared__ int xs[kKeysTileX][4], iys[kKeysTileY];
  const int x0 = blockIdx.x * kKeysTileX, y0 = blockIdx.y * kKeysTileY, t = threadIdx.x;
  source += blockIdx.z * static_cast<std::size_t>(sw) * sh;
  target += blockIdx.z * static_cast<std::size_t>(tw) * th;
  if (t < kKeysTileX) {
    const double x = min(x0 + t, tw - 1) * (double(sw) / tw);
    const int ix = bound(static_cast<int>(x), sw);
    xs[t][0] = bound(ix - 1, sw); xs[t][1] = ix; xs[t][2] = bound(ix + 1, sw);
    // The final horizontal neighbor reflects at the last source column.
    xs[t][3] = ix == sw - 1 ? max(0, sw - 2) : bound(ix + 2, sw);
    keys_weights(x - ix, wx[t]);
  } else if (t < kKeysTileX + kKeysTileY) {
    const int r = t - kKeysTileX;
    const double y = min(y0 + r, th - 1) * (double(sh) / th);
    iys[r] = bound(static_cast<int>(y), sh);
    keys_weights(y - iys[r], wy[r]);
  }
  __syncthreads();
  const int first = bound(iys[0] - 1, sh), count = bound(iys[kKeysTileY - 1] + 2, sh) - first + 1;
  for (int k = t; k < count * kKeysTileX; k += kKeysThreads) {
    const int r = k / kKeysTileX, c = k % kKeysTileX;
    const float* line = source + static_cast<std::size_t>(first + r) * sw;
    double values[4];
    for (int j = 0; j < 4; ++j) values[j] = line[xs[c][j]];
    rows[r][c] = keys_sum(values, wx[c]);
  }
  __syncthreads();
  for (int k = t; k < kKeysTileX * kKeysTileY; k += kKeysThreads) {
    const int r = k / kKeysTileX, c = k % kKeysTileX;
    if (x0 + c >= tw || y0 + r >= th) continue;
    double values[4];
    for (int i = 0; i < 4; ++i) values[i] = rows[bound(iys[r] + i - 1, sh) - first][c];
    target[static_cast<std::size_t>(y0 + r) * tw + x0 + c] = unit_sample(keys_sum(values, wy[r]));
  }
}

template<class Real>
__global__ void keys_tiled_kernel_r(const float* __restrict__ source, float* __restrict__ target,
    int sw, int sh, int tw, int th) {
  __shared__ Real wx[kKeysTileX][4], wy[kKeysTileY][4], rows[kKeysRows][kKeysTileX];
  __shared__ int xs[kKeysTileX][4], iys[kKeysTileY];
  const int x0 = blockIdx.x * kKeysTileX, y0 = blockIdx.y * kKeysTileY, t = threadIdx.x;
  source += blockIdx.z * static_cast<std::size_t>(sw) * sh;
  target += blockIdx.z * static_cast<std::size_t>(tw) * th;
  if (t < kKeysTileX) {
    const Real x = min(x0 + t, tw - 1) * (Real(sw) / tw);
    const int ix = bound(glass_real::to_int(x), sw);
    xs[t][0] = bound(ix - 1, sw); xs[t][1] = ix; xs[t][2] = bound(ix + 1, sw);
    // The final horizontal neighbor reflects at the last source column.
    xs[t][3] = ix == sw - 1 ? max(0, sw - 2) : bound(ix + 2, sw);
    keys_weights_r(x - ix, wx[t]);
  } else if (t < kKeysTileX + kKeysTileY) {
    const int r = t - kKeysTileX;
    const Real y = min(y0 + r, th - 1) * (Real(sh) / th);
    iys[r] = bound(glass_real::to_int(y), sh);
    keys_weights_r(y - iys[r], wy[r]);
  }
  __syncthreads();
  const int first = bound(iys[0] - 1, sh), count = bound(iys[kKeysTileY - 1] + 2, sh) - first + 1;
  for (int k = t; k < count * kKeysTileX; k += kKeysThreads) {
    const int r = k / kKeysTileX, c = k % kKeysTileX;
    const float* line = source + static_cast<std::size_t>(first + r) * sw;
    Real values[4];
    for (int j = 0; j < 4; ++j) values[j] = line[xs[c][j]];
    rows[r][c] = keys_sum_r(values, wx[c]);
  }
  __syncthreads();
  for (int k = t; k < kKeysTileX * kKeysTileY; k += kKeysThreads) {
    const int r = k / kKeysTileX, c = k % kKeysTileX;
    if (x0 + c >= tw || y0 + r >= th) continue;
    Real values[4];
    for (int i = 0; i < 4; ++i) values[i] = rows[bound(iys[r] + i - 1, sh) - first][c];
    target[static_cast<std::size_t>(y0 + r) * tw + x0 + c] = unit_sample_r(keys_sum_r(values, wy[r]));
  }
}

void keys_resample(const float* source, float* target, int sw, int sh, int tw, int th, int channels) {
  if (sw <= tw && sh <= th && th <= 65535 * kKeysTileY && channels <= 65535) {
    const dim3 grid((tw + kKeysTileX - 1) / kKeysTileX, (th + kKeysTileY - 1) / kKeysTileY, channels);
    glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
    if constexpr(std::is_same<Real,double>::value)keys_tiled_kernel<<<grid, kKeysThreads>>>(source, target, sw, sh, tw, th);
    else keys_tiled_kernel_r<Real><<<grid, kKeysThreads>>>(source, target, sw, sh, tw, th);});
  } else glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
    if constexpr(std::is_same<Real,double>::value)keys_kernel<<<blocks(std::size_t(tw) * th * channels), 128>>>(source, target, sw, sh, tw, th, channels);
    else keys_kernel_r<Real><<<blocks(std::size_t(tw) * th * channels), 128>>>(source, target, sw, sh, tw, th, channels);});
}

// Exact tiled form of mitchell_kernel's row-first branch (rx >= ry). An
// output's term for window row i is (row(r, column) / inner_weight) * w(i)
// with r = mirror(cy + i): the row sum and its division depend only on the
// source row and the output column, and w(i) only on the output row. A block
// evaluates each once for its kMitchellTileX columns and the rows its tile
// rows touch, then accumulates every output in its original i order.
constexpr int kMitchellTileX = 16, kMitchellThreads = 128, kMitchellMaxRows = 32;
// Doubles of dynamic shared memory: column weights, tile row weights and the
// scaled row sums.
constexpr int kMitchellSharedDoubles = 5888;

struct MitchellPlan { int tile_rows, row_capacity; };

__device__ double mitchell_rows_first(const float* source, int sw, int sh, double x, double y,
    int rx, int ry) {
  const int cx = bound(__double2int_rn(x), sw), cy = bound(__double2int_rn(y), sh);
  const double dx = x - cx, dy = y - cy, fx = 2.0 / (rx + .5), fy = 2.0 / (ry + .5);
  double inner_weight = 0, result = 0, outer_weight = 0;
  for (int j = -rx; j <= rx; ++j) inner_weight += mitchell(fx * (j - dx));
  for (int i = -ry; i <= ry; ++i) {
    const double w = mitchell(fy * (i - dy));
    double row = 0;
    const float* line = source + static_cast<std::size_t>(mirror(cy + i, sh)) * sw;
    for (int j = -rx; j <= rx; ++j) row += double(line[mirror(cx + j, sw)]) * mitchell(fx * (j - dx));
    result += (row / inner_weight) * w;
    outer_weight += w;
  }
  return result / outer_weight;
}

template<class Real>
__device__ Real mitchell_rows_first_r(const float* source, int sw, int sh, Real x, Real y,
    int rx, int ry) {
  const int cx = bound(glass_real::to_int(glass_real::rint_(x)), sw), cy = bound(glass_real::to_int(glass_real::rint_(y)), sh);
  const Real dx = x - cx, dy = y - cy, fx = Real(2.0) / (rx + Real(.5)), fy = Real(2.0) / (ry + Real(.5));
  Real inner_weight = 0, result = 0, outer_weight = 0;
  for (int j = -rx; j <= rx; ++j) inner_weight += mitchell_r(fx * (j - dx));
  for (int i = -ry; i <= ry; ++i) {
    const Real w = mitchell_r(fy * (i - dy));
    Real row = 0;
    const float* line = source + static_cast<std::size_t>(mirror(cy + i, sh)) * sw;
    for (int j = -rx; j <= rx; ++j) row += Real(line[mirror(cx + j, sw)]) * mitchell_r(fx * (j - dx));
    result += (row / inner_weight) * w;
    outer_weight += w;
  }
  return result / outer_weight;
}

__global__ void mitchell_tiled_kernel(const float* __restrict__ source, float* __restrict__ target,
    int sw, int sh, int tw, int th, int radius, MitchellPlan plan) {
  extern __shared__ double mitchell_shared[];
  __shared__ int cxs[kMitchellTileX], cys[kMitchellMaxRows];
  __shared__ double dxs[kMitchellTileX], dys[kMitchellMaxRows], inner[kMitchellTileX];
  const int rx = min(radius, sw), ry = min(radius, sh), nx = 2 * rx + 1, ny = 2 * ry + 1;
  const int x0 = blockIdx.x * kMitchellTileX, y0 = blockIdx.y * plan.tile_rows, t = threadIdx.x;
  const double fx = 2.0 / (rx + .5), fy = 2.0 / (ry + .5);
  source += blockIdx.z * static_cast<std::size_t>(sw) * sh;
  target += blockIdx.z * static_cast<std::size_t>(tw) * th;
  double* wx = mitchell_shared;                        // [nx][kMitchellTileX]
  double* wy = wx + nx * kMitchellTileX;               // [tile_rows][ny]
  double* scaled = wy + plan.tile_rows * ny;           // [row_capacity][kMitchellTileX]
  if (t < kMitchellTileX) {
    const double x = min(x0 + t, tw - 1) * (double(sw) / tw);
    cxs[t] = bound(__double2int_rn(x), sw);
    dxs[t] = x - cxs[t];
  } else if (t < kMitchellTileX + plan.tile_rows) {
    const int r = t - kMitchellTileX;
    const double y = min(y0 + r, th - 1) * (double(sh) / th);
    cys[r] = bound(__double2int_rn(y), sh);
    dys[r] = y - cys[r];
  }
  __syncthreads();
  for (int k = t; k < nx * kMitchellTileX; k += kMitchellThreads) {
    const int j = k / kMitchellTileX, c = k % kMitchellTileX;
    wx[k] = mitchell(fx * ((j - rx) - dxs[c]));
  }
  for (int k = t; k < plan.tile_rows * ny; k += kMitchellThreads) {
    const int r = k / ny, i = k % ny;
    wy[k] = mitchell(fy * ((i - ry) - dys[r]));
  }
  __syncthreads();
  if (t < kMitchellTileX) {
    double sum = 0;
    for (int j = 0; j < nx; ++j) sum += wx[j * kMitchellTileX + t];
    inner[t] = sum;
  }
  const int first = max(0, cys[0] - ry), last = min(sh - 1, cys[plan.tile_rows - 1] + ry);
  const int count = last - first + 1;
  __syncthreads();
  if (count > plan.row_capacity) {
    // Not reached for a planned tile; kept as an exact fallback.
    for (int k = t; k < kMitchellTileX * plan.tile_rows; k += kMitchellThreads) {
      const int r = k / kMitchellTileX, c = k % kMitchellTileX;
      if (x0 + c >= tw || y0 + r >= th) continue;
      target[static_cast<std::size_t>(y0 + r) * tw + x0 + c] = unit_sample(mitchell_rows_first(source, sw, sh,
          (x0 + c) * (double(sw) / tw), (y0 + r) * (double(sh) / th), rx, ry));
    }
    return;
  }
  for (int k = t; k < count * kMitchellTileX; k += kMitchellThreads) {
    const int r = k / kMitchellTileX, c = k % kMitchellTileX;
    const float* line = source + static_cast<std::size_t>(first + r) * sw;
    double row = 0;
    for (int j = 0; j < nx; ++j) row += double(line[mirror(cxs[c] + j - rx, sw)]) * wx[j * kMitchellTileX + c];
    scaled[k] = row / inner[c];
  }
  __syncthreads();
  for (int k = t; k < kMitchellTileX * plan.tile_rows; k += kMitchellThreads) {
    const int r = k / kMitchellTileX, c = k % kMitchellTileX;
    if (x0 + c >= tw || y0 + r >= th) continue;
    double result = 0, outer_weight = 0;
    for (int i = 0; i < ny; ++i) {
      const double w = wy[r * ny + i];
      result += scaled[(mirror(cys[r] + i - ry, sh) - first) * kMitchellTileX + c] * w;
      outer_weight += w;
    }
    target[static_cast<std::size_t>(y0 + r) * tw + x0 + c] = unit_sample(result / outer_weight);
  }
}

template<class Real>
__global__ void mitchell_tiled_kernel_r(const float* __restrict__ source, float* __restrict__ target,
    int sw, int sh, int tw, int th, int radius, MitchellPlan plan) {
  extern __shared__ __align__(16) unsigned char mitchell_shared_bytes[];
  Real* mitchell_shared=reinterpret_cast<Real*>(mitchell_shared_bytes);
  __shared__ int cxs[kMitchellTileX], cys[kMitchellMaxRows];
  __shared__ Real dxs[kMitchellTileX], dys[kMitchellMaxRows], inner[kMitchellTileX];
  const int rx = min(radius, sw), ry = min(radius, sh), nx = 2 * rx + 1, ny = 2 * ry + 1;
  const int x0 = blockIdx.x * kMitchellTileX, y0 = blockIdx.y * plan.tile_rows, t = threadIdx.x;
  const Real fx = Real(2.0) / (rx + Real(.5)), fy = Real(2.0) / (ry + Real(.5));
  source += blockIdx.z * static_cast<std::size_t>(sw) * sh;
  target += blockIdx.z * static_cast<std::size_t>(tw) * th;
  Real* wx = mitchell_shared;                        // [nx][kMitchellTileX]
  Real* wy = wx + nx * kMitchellTileX;               // [tile_rows][ny]
  Real* scaled = wy + plan.tile_rows * ny;           // [row_capacity][kMitchellTileX]
  if (t < kMitchellTileX) {
    const Real x = min(x0 + t, tw - 1) * (Real(sw) / tw);
    cxs[t] = bound(glass_real::to_int(glass_real::rint_(x)), sw);
    dxs[t] = x - cxs[t];
  } else if (t < kMitchellTileX + plan.tile_rows) {
    const int r = t - kMitchellTileX;
    const Real y = min(y0 + r, th - 1) * (Real(sh) / th);
    cys[r] = bound(glass_real::to_int(glass_real::rint_(y)), sh);
    dys[r] = y - cys[r];
  }
  __syncthreads();
  for (int k = t; k < nx * kMitchellTileX; k += kMitchellThreads) {
    const int j = k / kMitchellTileX, c = k % kMitchellTileX;
    wx[k] = mitchell_r(fx * ((j - rx) - dxs[c]));
  }
  for (int k = t; k < plan.tile_rows * ny; k += kMitchellThreads) {
    const int r = k / ny, i = k % ny;
    wy[k] = mitchell_r(fy * ((i - ry) - dys[r]));
  }
  __syncthreads();
  if (t < kMitchellTileX) {
    Real sum = 0;
    for (int j = 0; j < nx; ++j) sum += wx[j * kMitchellTileX + t];
    inner[t] = sum;
  }
  const int first = max(0, cys[0] - ry), last = min(sh - 1, cys[plan.tile_rows - 1] + ry);
  const int count = last - first + 1;
  __syncthreads();
  if (count > plan.row_capacity) {
    // Not reached for a planned tile; kept as an exact fallback.
    for (int k = t; k < kMitchellTileX * plan.tile_rows; k += kMitchellThreads) {
      const int r = k / kMitchellTileX, c = k % kMitchellTileX;
      if (x0 + c >= tw || y0 + r >= th) continue;
      target[static_cast<std::size_t>(y0 + r) * tw + x0 + c] = unit_sample_r(mitchell_rows_first_r(source, sw, sh,
          (x0 + c) * (Real(sw) / tw), (y0 + r) * (Real(sh) / th), rx, ry));
    }
    return;
  }
  for (int k = t; k < count * kMitchellTileX; k += kMitchellThreads) {
    const int r = k / kMitchellTileX, c = k % kMitchellTileX;
    const float* line = source + static_cast<std::size_t>(first + r) * sw;
    Real row = 0;
    for (int j = 0; j < nx; ++j) row += Real(line[mirror(cxs[c] + j - rx, sw)]) * wx[j * kMitchellTileX + c];
    scaled[k] = row / inner[c];
  }
  __syncthreads();
  for (int k = t; k < kMitchellTileX * plan.tile_rows; k += kMitchellThreads) {
    const int r = k / kMitchellTileX, c = k % kMitchellTileX;
    if (x0 + c >= tw || y0 + r >= th) continue;
    Real result = 0, outer_weight = 0;
    for (int i = 0; i < ny; ++i) {
      const Real w = wy[r * ny + i];
      result += scaled[(mirror(cys[r] + i - ry, sh) - first) * kMitchellTileX + c] * w;
      outer_weight += w;
    }
    target[static_cast<std::size_t>(y0 + r) * tw + x0 + c] = unit_sample_r(result / outer_weight);
  }
}

// Largest tile height whose weights and scaled rows fit the shared budget.
// Window centres of tile rows y0..y0+n-1 span at most (n-1)*sh/th+1 rows.
MitchellPlan mitchell_plan(int sw, int sh, int tw, int th, int radius) {
  const int rx = std::min(radius, sw), ry = std::min(radius, sh);
  const double step = double(sh) / th;
  for (int rows = kMitchellMaxRows; rows >= 1; --rows) {
    const int capacity = int(std::ceil((rows - 1) * step)) + 2 * ry + 2;
    if ((2 * rx + 1) * kMitchellTileX + rows * (2 * ry + 1) + capacity * kMitchellTileX <= kMitchellSharedDoubles)
      return {rows, capacity};
  }
  return {0, 0};
}

void mitchell_resample(const float* source, float* target, int sw, int sh, int tw, int th, int channels,
    int radius) {
  const int rx = std::min(radius, sw), ry = std::min(radius, sh);
  const MitchellPlan plan = mitchell_plan(sw, sh, tw, th, radius);
  if (rx >= ry && ry < sh && rx < sw && plan.tile_rows > 0 && channels <= 65535 &&
      (th + plan.tile_rows - 1) / plan.tile_rows <= 65535) {
    const dim3 grid((tw + kMitchellTileX - 1) / kMitchellTileX, (th + plan.tile_rows - 1) / plan.tile_rows, channels);
    const std::size_t shared = std::size_t((2 * rx + 1) * kMitchellTileX + plan.tile_rows * (2 * ry + 1) +
                                           plan.row_capacity * kMitchellTileX) * sizeof(double);
    glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
    if constexpr(std::is_same<Real,double>::value)mitchell_tiled_kernel<<<grid, kMitchellThreads, shared>>>(source, target, sw, sh, tw, th, radius, plan);
    else mitchell_tiled_kernel_r<Real><<<grid, kMitchellThreads, shared / sizeof(double) * sizeof(Real)>>>(source, target, sw, sh, tw, th, radius, plan);});
  } else glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
    if constexpr(std::is_same<Real,double>::value)mitchell_kernel<<<blocks(std::size_t(tw) * th * channels), 128>>>(source, target, sw, sh, tw, th, channels, radius);
    else mitchell_kernel_r<Real><<<blocks(std::size_t(tw) * th * channels), 128>>>(source, target, sw, sh, tw, th, channels, radius);});
}

struct DeviceStorage {
  float* data = nullptr;
  explicit DeviceStorage(std::size_t count) {
    cuda_check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(float)), "LN background allocation");
  }
  ~DeviceStorage() { cudaFree(data); }
  DeviceStorage(const DeviceStorage&) = delete;
  DeviceStorage& operator=(const DeviceStorage&) = delete;
};


// Statistics retain Double storage and exact bit-rank selection. Float medians
// retain both central samples until the selected-precision mean.
template<class T> __device__ double sorted_mid(const T* v,std::size_t n){
 if(!n)return 0;
 return n%2?double(v[n/2]):(double(v[n/2-1])+double(v[n/2]))*.5;
}

template<class Real> __device__ double deviation_value(float value,double center){
 if constexpr(std::is_same<Real,double>::value)return fabs(double(value)-center);
 else return glass_real::to_double(glass_real::abs_(Real(value)-Real(center)));
}
template<class Real> __device__ double midpoint_value(double a,double b){
 if constexpr(std::is_same<Real,double>::value)return (a+b)*.5;
 else return glass_real::to_double((Real(a)+Real(b))*Real(.5));
}
template<class Real,class T> __device__ double sorted_mid_r(const T* v,std::size_t n){
 if constexpr(std::is_same<Real,double>::value)return sorted_mid(v,n);
 else {if(!n)return 0;return n%2?double(v[n/2]):midpoint_value<Real>(double(v[n/2-1]),double(v[n/2]));}
}

template<class Real> __global__ void set_median(const float* v,std::size_t n,double* s){if(!threadIdx.x&&!blockIdx.x)s[0]=sorted_mid_r<Real>(v,n);}
template<class Real> __global__ void set_mad(const double* v,std::size_t n,double* s){if(!threadIdx.x&&!blockIdx.x)s[1]=n<2?0:sorted_mid_r<Real>(v,n);}
template<class Real> __global__ void deviations(const float* v,double* d,std::size_t n,const double* s){
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)d[i]=deviation_value<Real>(v[i],s[0]);
}
struct StatisticsWorkspace {
 JobBuffer<float> sorted,sorted_alt;
 JobBuffer<double> absolute,absolute_alt;
 JobBuffer<unsigned char> temporary;
 explicit StatisticsWorkspace(std::shared_ptr<WbppDeviceTensor> anchor={}):sorted(anchor),sorted_alt(anchor),
  absolute(anchor),absolute_alt(anchor),temporary(anchor){}
 std::size_t bytes()const{return (sorted.capacity()+sorted_alt.capacity())*sizeof(float)+
  (absolute.capacity()+absolute_alt.capacity())*sizeof(double)+temporary.capacity();}
};
// Exact order statistics without sorting. CUB radix sort (thrust's too) ranks
// -0.0 and +0.0 as one key and is stable, so a sorted copy holds each nonzero
// value's unique bits at its ranks and the zeros in input order. Ranks are
// refined 8 bits per pass: Float samples through the same key transform with
// -0.0 folded into +0.0, Double deviations through their nonnegative bits. A
// zero median of data containing -0.0 takes its sign from the zero at that
// position in input order.
struct RankSelection { unsigned long long remaining[2],prefix[2];int count; };
constexpr std::size_t selection_histogram_bytes=2*256*sizeof(unsigned long long);
constexpr std::size_t selection_bytes=selection_histogram_bytes+64+3*sizeof(unsigned long long)+2*sizeof(unsigned);
constexpr unsigned long long zero_sample_key=0x80000000ull;
__device__ __forceinline__ unsigned long long sample_key(float v){
 unsigned bits=__float_as_uint(v);if(bits==0x80000000u)bits=0u;return (bits&0x80000000u)?~bits:(bits|0x80000000u);
}
__device__ __forceinline__ float sample_value(unsigned long long key){
 const unsigned k=static_cast<unsigned>(key);return __uint_as_float((k&0x80000000u)?(k&0x7fffffffu):~k);
}
// CUB ranks infinities and NaN payloads by transformed IEEE bits as well.
// Handle every Double key without an image-sized fallback sorting buffer.
__device__ __forceinline__ unsigned long long deviation_key(double v){
 unsigned long long bits=static_cast<unsigned long long>(__double_as_longlong(v));
 if(bits==0x8000000000000000ull)bits=0;
 return bits^(bits&0x8000000000000000ull?~0ull:0x8000000000000000ull);
}
__device__ __forceinline__ double deviation_value_from_key(unsigned long long key){
 return __longlong_as_double(static_cast<long long>(key^(key&0x8000000000000000ull?0x8000000000000000ull:~0ull)));
}
// counts: nonfinite samples, -0.0 samples, samples below zero.
__global__ void selection_screen(const float* v,std::size_t n,unsigned long long* counts){
 unsigned long long nonfinite=0,minus_zero=0,negative=0;
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
  nonfinite+=!isfinite(v[i]);minus_zero+=__float_as_uint(v[i])==0x80000000u;negative+=sample_key(v[i])<zero_sample_key;
 }
 for(int o=16;o;o/=2){nonfinite+=__shfl_down_sync(0xffffffffu,nonfinite,o);
  minus_zero+=__shfl_down_sync(0xffffffffu,minus_zero,o);negative+=__shfl_down_sync(0xffffffffu,negative,o);}
 if(!(threadIdx.x&31)){if(nonfinite)atomicAdd(counts,nonfinite);if(minus_zero)atomicAdd(counts+1,minus_zero);
  if(negative)atomicAdd(counts+2,negative);}
}
constexpr std::size_t zero_chunk=8192;
__global__ void zero_chunk_counts(const float* v,std::size_t n,unsigned* counts){
 const std::size_t first=std::size_t(blockIdx.x)*zero_chunk;unsigned local=0;
 for(std::size_t i=first+threadIdx.x;i<first+zero_chunk&&i<n;i+=blockDim.x)local+=v[i]==0.f;
 for(int o=16;o;o/=2)local+=__shfl_down_sync(0xffffffffu,local,o);
 __shared__ unsigned warps[32];if(!(threadIdx.x&31))warps[threadIdx.x/32]=local;__syncthreads();
 if(!threadIdx.x){unsigned total=0;for(int w=0;w<int(blockDim.x/32);++w)total+=warps[w];counts[blockIdx.x]=total;}
}
// Bits of the offset-th zero (0-based, input order) inside one chunk.
__global__ void zero_in_chunk(const float* v,std::size_t first,std::size_t last,unsigned offset,unsigned* bits){
 for(std::size_t i=first;i<last;++i)if(v[i]==0.f){if(!offset){*bits=__float_as_uint(v[i]);return;}--offset;}
}
// deviation=false: rank the samples; true: rank fabs(double(v)-s[0]) as deviations() does.
template<class Real,bool deviation>__global__ void selection_histogram(const float* v,std::size_t n,const RankSelection* sel,
  const double* s,int shift,unsigned long long* histogram){
 __shared__ unsigned local[2*256];
 const int ranks=sel->count;
 for(int i=threadIdx.x;i<ranks*256;i+=blockDim.x)local[i]=0;
 __syncthreads();
 constexpr int width=deviation?64:32;
 const unsigned long long high=shift+8>=width?0ull:(~0ull<<(shift+8))&(deviation?~0ull:0xffffffffull);
 const unsigned long long p0=sel->prefix[0],p1=sel->prefix[1];const double center=deviation?s[0]:0;
 for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x){
  const unsigned long long key=deviation?deviation_key(deviation_value<Real>(v[i],center)):sample_key(v[i]);
  const unsigned bin=unsigned(key>>shift)&255u;
  if((key&high)==p0)atomicAdd(local+bin,1u);
  if(ranks>1&&(key&high)==p1)atomicAdd(local+256+bin,1u);
 }
 __syncthreads();
 for(int i=threadIdx.x;i<ranks*256;i+=blockDim.x)if(local[i])atomicAdd(histogram+i,static_cast<unsigned long long>(local[i]));
}
__global__ void selection_choose(RankSelection* sel,unsigned long long* histogram,int shift){
 const int r=threadIdx.x;
 if(r<sel->count){unsigned long long below=0;
  for(int bin=0;bin<256;++bin){const unsigned long long next=below+histogram[r*256+bin];
   if(next>sel->remaining[r]){sel->remaining[r]-=below;sel->prefix[r]|=static_cast<unsigned long long>(bin)<<shift;break;}below=next;}}
 __syncthreads();
 for(int i=threadIdx.x;i<2*256;i+=blockDim.x)histogram[i]=0;
}
// sorted_mid() of the selected central value(s).
template<class Real,bool deviation>__global__ void selection_mid(const RankSelection* sel,double* s){
 auto value=[&](int r){return deviation?deviation_value_from_key(sel->prefix[r]):double(sample_value(sel->prefix[r]));};
 s[deviation?1:0]=sel->count==1?value(0):midpoint_value<Real>(value(0),value(1));
}
template<class Real> bool selected_statistics(const float* image,std::size_t n,double* result,StatisticsWorkspace& workspace,bool nonfinite_keys=false){
 // Selection state and per-chunk zero counts live in the statistics scratch
 // (job path: already sized for the radix sorts), never in a new allocation.
 const std::size_t chunks=(n+zero_chunk-1)/zero_chunk,needed=selection_bytes+chunks*sizeof(unsigned);
 auto& scratch=workspace.temporary;if(scratch.size()<needed)scratch.resize(needed);
 auto* histogram=reinterpret_cast<unsigned long long*>(ptr(scratch));
 auto* selection=reinterpret_cast<RankSelection*>(ptr(scratch)+selection_histogram_bytes);
 auto* counts=reinterpret_cast<unsigned long long*>(ptr(scratch)+selection_histogram_bytes+64);
 auto* zero_bits=reinterpret_cast<unsigned*>(ptr(scratch)+selection_histogram_bytes+64+3*sizeof(unsigned long long));
 auto* chunk_counts=reinterpret_cast<unsigned*>(ptr(scratch)+selection_bytes);
 cuda_check(cudaMemsetAsync(ptr(scratch),0,selection_bytes,nullptr),"clear LPS selection");
 int device=0,sms=0;cuda_check(cudaGetDevice(&device),"LPS selection device");
 cuda_check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device),"LPS selection SM count");
 const unsigned grid=unsigned(std::max(1,sms*8));
 selection_screen<<<grid,256>>>(image,n,counts);
 unsigned long long screen[3]={};cuda_check(cudaMemcpy(screen,counts,sizeof(screen),cudaMemcpyDeviceToHost),"LPS selection screen");
 if(screen[0]&&!nonfinite_keys)return false;
 RankSelection host{};host.count=n%2?1:2;
 if(n%2)host.remaining[0]=n/2;else{host.remaining[0]=n/2-1;host.remaining[1]=n/2;}
 cuda_check(cudaMemcpy(selection,&host,sizeof(host),cudaMemcpyHostToDevice),"LPS median ranks");
 for(int shift=24;shift>=0;shift-=8){
  selection_histogram<Real,false><<<grid,256>>>(image,n,selection,result,shift,histogram);
  selection_choose<<<1,256>>>(selection,histogram,shift);
 }
 if(screen[1]){
  // -0.0 present: a zero rank takes the bits of the zero at that position in
  // input order (rank minus the samples below zero), as the stable sort does.
  RankSelection chosen{};cuda_check(cudaMemcpy(&chosen,selection,sizeof(chosen),cudaMemcpyDeviceToHost),"LPS median keys");
  bool zero=false;for(int r=0;r<chosen.count;++r)zero|=chosen.prefix[r]==zero_sample_key;
  if(zero){
   zero_chunk_counts<<<unsigned(chunks),256>>>(image,n,chunk_counts);
   std::vector<unsigned> host_counts(chunks);
   cuda_check(cudaMemcpy(host_counts.data(),chunk_counts,chunks*sizeof(unsigned),cudaMemcpyDeviceToHost),"LPS zero chunks");
   for(int r=0;r<chosen.count;++r){
    if(chosen.prefix[r]!=zero_sample_key)continue;
    unsigned long long position=host.remaining[r]-screen[2];std::size_t chunk=0;
    while(position>=host_counts[chunk])position-=host_counts[chunk++];
    zero_in_chunk<<<1,1>>>(image,chunk*zero_chunk,std::min(n,(chunk+1)*zero_chunk),unsigned(position),zero_bits);
    unsigned bits=0;cuda_check(cudaMemcpy(&bits,zero_bits,sizeof(bits),cudaMemcpyDeviceToHost),"LPS zero sign");
    chosen.prefix[r]=bits?0x7fffffffull:zero_sample_key;
   }
   cuda_check(cudaMemcpy(selection,&chosen,sizeof(chosen),cudaMemcpyHostToDevice),"LPS signed zero median");
  }
 }
 selection_mid<Real,false><<<1,1>>>(selection,result);
 cuda_check(cudaMemcpy(selection,&host,sizeof(host),cudaMemcpyHostToDevice),"LPS MAD ranks");
 for(int shift=56;shift>=0;shift-=8){
  selection_histogram<Real,true><<<grid,256>>>(image,n,selection,result,shift,histogram);
  selection_choose<<<1,256>>>(selection,histogram,shift);
 }
 selection_mid<Real,true><<<1,1>>>(selection,result);
 cuda_check(cudaGetLastError(),"LPS exact selection");
 return true;
}
template<class Real> void statistics_impl(const float* image,std::size_t n,double* result,StatisticsWorkspace* reusable=nullptr){
 StatisticsWorkspace local;auto& workspace=reusable?*reusable:local;
 if(n>=2&&selected_statistics<Real>(image,n,result,workspace,workspace.temporary.job_owned()))return;
 // Nonfinite samples or fewer than two samples keep the sorted path.
 auto& sorted=workspace.sorted;auto& absolute=workspace.absolute;
 if(sorted.size()<n)sorted.resize(n);if(absolute.size()<n)absolute.resize(n);
 const bool job=sorted.job_owned();
 device_copy(ptr(sorted),image,n*sizeof(float),"LPS statistics copy",job,sorted.accounting());
 if(job){
  if(workspace.sorted_alt.size()<n)workspace.sorted_alt.resize(n);
  cub::DoubleBuffer<float> keys(ptr(sorted),ptr(workspace.sorted_alt));std::size_t available=workspace.temporary.size();
  cuda_check(cub::DeviceRadixSort::SortKeys(ptr(workspace.temporary),available,keys,std::int64_t(n),0,32,nullptr),"LPS float radix sort");
  set_median<Real><<<1,1>>>(keys.Current(),n,result);
 }else{thrust::sort(sorted.begin(),sorted.begin()+n);set_median<Real><<<1,1>>>(ptr(sorted),n,result);}
 deviations<Real><<<blocks(n),128>>>(image,ptr(absolute),n,result);
 if(job){
  if(workspace.absolute_alt.size()<n)workspace.absolute_alt.resize(n);
  cub::DoubleBuffer<double> keys(ptr(absolute),ptr(workspace.absolute_alt));std::size_t available=workspace.temporary.size();
  cuda_check(cub::DeviceRadixSort::SortKeys(ptr(workspace.temporary),available,keys,std::int64_t(n),0,64,nullptr),"LPS double radix sort");
  set_mad<Real><<<1,1>>>(keys.Current(),n,result);
 }else{thrust::sort(absolute.begin(),absolute.begin()+n);set_mad<Real><<<1,1>>>(ptr(absolute),n,result);}
}
void statistics(const float* image,std::size_t n,double* result,StatisticsWorkspace* reusable=nullptr){
 glass_real::dispatch(glass_real::Component::lps,[&](auto tag){statistics_impl<decltype(tag)>(image,n,result,reusable);});
}

__global__ void difference(const float* a,const float* b,float* out,std::size_t n){
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)out[i]=__fsub_rn(a[i],b[i]);
}
template<class Real>
__global__ void reject_wavelet(const float* original,const float* median,const float* residual,
 float* output,std::size_t n,const double* stats){
 if constexpr(std::is_same<Real,double>::value){
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(i<n)output[i]=fabs(double(residual[i]))>5.0*stats[1]/.6745?median[i]:original[i];

 }else{
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(i<n)output[i]=glass_real::abs_(Real(residual[i]))>Real(5.0)*Real(stats[1])/Real(.6745)?median[i]:original[i];

 }
}
// Gaussian(n) derives its Float32 sigma from the kernel radius and Float32
// epsilon; the native MWT explicitly requests separable convolution at ALL
// scales (unlike LocalNormalization's dynamic convolution selection).
__global__ void mwt_weights(float* row,float* column,int n){
 if(threadIdx.x||blockIdx.x)return;
 const float sigma=__fdiv_rn(float(n/2),sqrtf(__fmul_rn(-2.0f,logf(.01f))));
 const double denominator=2.0*double(sigma)*double(sigma);double weight=0;
 for(int i=0;i<n;++i){const double x=i-n/2;row[i]=float(exp(-(x*x)/denominator));weight+=row[i];}
 const double rs=1.0/weight,cs=1.0/(weight*weight*rs);
 for(int i=0;i<n;++i){column[i]=float(double(row[i])*cs);row[i]=float(double(row[i])*rs);}
}
void median_layer(const float* input,float* output,float* scratch,int w,int h,int size){
 const std::size_t n=std::size_t(w)*h;
 if(size<=9)multiway_median_kernel<<<blocks(n),128>>>(input,output,w,h,1,size);
 else {
  const double ratio=9.0/size;const int dw=int(std::nearbyint(w*ratio)),dh=int(std::nearbyint(h*ratio));
  if(dw<1||dh<1)throw std::invalid_argument("LPS median-wavelet geometry reduces to an empty image");
  const int radius=int(1.5*(double(size)/9));
  mitchell_resample(input,output,w,h,dw,dh,1,radius);
  multiway_median_kernel<<<blocks(std::size_t(dw)*dh),128>>>(output,scratch,dw,dh,1,9);
  keys_resample(scratch,output,dw,dh,w,h,1);
 }
}
struct WaveletWorkspace {
 JobBuffer<float> current,med,tmp,detail,selected,weights;
 JobBuffer<double> stats;
 explicit WaveletWorkspace(std::shared_ptr<WbppDeviceTensor> anchor={}):current(anchor),med(anchor),tmp(anchor),
  detail(anchor),selected(anchor),weights(anchor),stats(anchor){}
 void resize(std::size_t n,int layers){
  current.resize(n);med.resize(n);tmp.resize(n);detail.resize(n);selected.resize(n);
  weights.resize(2*(1+(1<<(layers-1))));stats.resize(2);
 }
 std::size_t bytes()const{return (current.capacity()+med.capacity()+tmp.capacity()+detail.capacity()+
   selected.capacity()+weights.capacity())*sizeof(float)+stats.capacity()*sizeof(double);}
};
void wavelet(const float* input,float* output,int w,int h,int layers,
 std::vector<std::vector<float>>* diagnostic=nullptr,WaveletWorkspace* reusable=nullptr,
 StatisticsWorkspace* statistics_workspace=nullptr){
 const std::size_t n=std::size_t(w)*h;
 WaveletWorkspace local;auto& workspace=reusable?*reusable:local;workspace.resize(n,layers);
 auto& current=workspace.current;auto& med=workspace.med;auto& tmp=workspace.tmp;
 auto& detail=workspace.detail;auto& selected=workspace.selected;auto& weights=workspace.weights;
 auto& stats=workspace.stats;
 device_copy(ptr(current),input,n*sizeof(float),"LPS MWT copy",current.job_owned(),current.accounting());
 for(int j=0;j<layers-1;++j){
  const int size=1+(2<<j);
  if(size>=w||size>=h)throw std::invalid_argument("LPS median-wavelet requires filter support smaller than image dimensions");
  median_layer(ptr(current),ptr(med),ptr(tmp),w,h,size);
  difference<<<blocks(n),128>>>(ptr(current),ptr(med),ptr(detail),n);statistics(ptr(detail),n,ptr(stats),statistics_workspace);
  glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  reject_wavelet<Real><<<blocks(n),128>>>(ptr(current),ptr(med),ptr(detail),ptr(selected),n,ptr(stats));});
  mwt_weights<<<1,1>>>(ptr(weights),ptr(weights)+size,size);
  gaussian_pass(ptr(selected),ptr(tmp),w,h,1,ptr(weights),size,false);
  gaussian_pass(ptr(tmp),ptr(med),w,h,1,ptr(weights)+size,size,true);
  if(diagnostic){difference<<<blocks(n),128>>>(ptr(current),ptr(med),ptr(detail),n);diagnostic->emplace_back(n);cuda_check(cudaMemcpy(diagnostic->back().data(),ptr(detail),n*sizeof(float),cudaMemcpyDeviceToHost),"LPS layer result");}
  current.swap(med);
 }
 device_copy(output,ptr(current),n*sizeof(float),"LPS MWT result",current.job_owned(),current.accounting());
 if(diagnostic){diagnostic->emplace_back(n);cuda_check(cudaMemcpy(diagnostic->back().data(),output,n*sizeof(float),cudaMemcpyDeviceToHost),"LPS residual result");}
}
// MWT is independently evaluated per nominal channel. This is only the
// decomposition: downstream LDD/LPS statistics deliberately pool all RGB
// channels, as the WBPP script's default Image selections do.
void wavelet_channels(const float* input,float* output,int w,int h,int layers,int channels,
 std::vector<std::vector<float>>* diagnostics=nullptr,WaveletWorkspace* reusable=nullptr,
 StatisticsWorkspace* statistics_workspace=nullptr){
 const std::size_t plane=std::size_t(w)*h;
 if(diagnostics)diagnostics->assign(layers,std::vector<float>(plane*channels));
 for(int c=0;c<channels;++c){
  std::vector<std::vector<float>> channel_layers;
  wavelet(input+c*plane,output+c*plane,w,h,layers,diagnostics?&channel_layers:nullptr,reusable,statistics_workspace);
  if(diagnostics)for(int j=0;j<layers;++j)std::copy(channel_layers[j].begin(),channel_layers[j].end(),(*diagnostics)[j].begin()+c*plane);
 }
}
__device__ double select_k(double* v,int n,int k){
 int left=0,right=n-1;while(left<right){double p=v[left+(right-left)/2];int a=left,b=right;
 while(a<=b){while(v[a]<p)++a;while(v[b]>p)--b;if(a<=b){double t=v[a];v[a++]=v[b];v[b--]=t;}}
 if(k<=b)right=b;else if(k>=a)left=a;else break;}return v[k];
}
__device__ double middle(double* v,int n){if(!n)return 0;double a=select_k(v,n,n/2);return n%2?a:(a+select_k(v,n,n/2-1))*.5;}
template<class Real> __device__ double middle_r(double* v,int n){
 if constexpr(std::is_same<Real,double>::value)return middle(v,n);
 else {if(!n)return 0;double a=select_k(v,n,n/2);return n%2?a:midpoint_value<Real>(a,select_k(v,n,n/2-1));}
}

#include "wbpp_lps_line_cooperative.cuh"
template<class Real>
__global__ void line_statistics(const float* image,float* model,const int* lines,int count,
 int w,int h,bool columns,int rejection,double* workspace,double* output,int channels){
 if constexpr(std::is_same<Real,double>::value){
 const int line=blockIdx.x*blockDim.x+threadIdx.x;if(line>=count)return;
 const int coordinate=lines[3*line],start=lines[3*line+1],end=lines[3*line+2];
 const std::size_t plane=std::size_t(w)*h;
 double* work=workspace+std::size_t(line)*max(w,h)*channels;double high=.99,former=1000,median=0,mad=0;int iter=0;
 // WBPP's process/LinearEngineBase.js uses signed convergence AND a ten-pass
 // cap. Its Image range bound is Float32; the obsolete .jsh used different
 // convergence and an ImageStatistics Double bound.
 while(former/high>1.001&&iter<10){
  int n=0;for(int c=0;c<channels;++c)for(int p=start;p<=end;++p){float v=image[c*plane+(columns?std::size_t(p)*w+coordinate:std::size_t(coordinate)*w+p)];if(v<float(high))work[n++]=v;}
  median=middle(work,n);for(int p=0;p<n;++p)work[p]=fabs(work[p]-median);mad=n<2?0:middle(work,n);
  former=high;high=median+mad*1.4826*double(rejection);++iter;
  if(iter>100000){output[3*line+2]=-1;return;}
 }
 for(int c=0;c<channels;++c)for(int p=start;p<=end;++p)model[c*plane+(columns?std::size_t(p)*w+coordinate:std::size_t(coordinate)*w+p)]=float(median);
 output[3*line]=median;output[3*line+1]=mad;output[3*line+2]=iter;

 }else{
 const int line=blockIdx.x*blockDim.x+threadIdx.x;if(line>=count)return;
 const int coordinate=lines[3*line],start=lines[3*line+1],end=lines[3*line+2];
 const std::size_t plane=std::size_t(w)*h;
 double* work=workspace+std::size_t(line)*max(w,h)*channels;Real high(.99),former(1000),median(0),mad(0);int iter=0;
 // WBPP's process/LinearEngineBase.js uses signed convergence AND a ten-pass
 // cap. Its Image range bound is Float32; the obsolete .jsh used different
 // convergence and an ImageStatistics Double bound.
 while(glass_real::to_double(former/high)>1.001&&iter<10){
  int n=0;for(int c=0;c<channels;++c)for(int p=start;p<=end;++p){float v=image[c*plane+(columns?std::size_t(p)*w+coordinate:std::size_t(coordinate)*w+p)];if(v<glass_real::to_float(high))work[n++]=v;}
  median=Real(middle_r<Real>(work,n));for(int p=0;p<n;++p)work[p]=glass_real::to_double(glass_real::abs_(Real(work[p])-median));mad=n<2?Real(0):Real(middle_r<Real>(work,n));
  former=high;high=median+mad*Real(1.4826)*Real(rejection);++iter;
  if(iter>100000){output[3*line+2]=-1;return;}
 }
 for(int c=0;c<channels;++c)for(int p=start;p<=end;++p)model[c*plane+(columns?std::size_t(p)*w+coordinate:std::size_t(coordinate)*w+p)]=glass_real::to_float(median);
 output[3*line]=glass_real::to_double(median);output[3*line+1]=glass_real::to_double(mad);output[3*line+2]=iter;

 }
}
template<class Real>
__global__ void binarize(const float* source,float* result,std::size_t n,const double* stats,double factor,bool center){
 if constexpr(std::is_same<Real,double>::value){
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 const float threshold=float((center?stats[0]:0)+stats[1]*factor);if(i<n)result[i]=source[i]<threshold?0:1;

 }else{
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 const float threshold=glass_real::to_float((center?Real(stats[0]):Real(0))+Real(stats[1])*Real(factor));if(i<n)result[i]=source[i]<threshold?0:1;

 }
}
__global__ void morphology_line(const float* source,float* target,int w,int h,bool columns,int op,int channels){
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x,plane=std::size_t(w)*h;if(i>=plane*channels)return;
 source+=(i/plane)*plane;const int x=int(i%w),y=int((i%plane)/w);float values[25];
 for(int k=-12;k<=12;++k)values[k+12]=source[std::size_t(columns?mirror(y+k,h):y)*w+(columns?x:mirror(x+k,w))];
 float out=values[0];if(op==4)out=rank_middle(values,25);
 else for(int k=1;k<25;++k)out=op==0?fminf(out,values[k]):fmaxf(out,values[k]);target[i]=out;
}
__global__ void shifted_difference(const float* image,float* target,int w,int h,bool columns,int channels){
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x,plane=std::size_t(w)*h;if(i>=plane*channels)return;
 image+=(i/plane)*plane;const int x=int(i%w),y=int((i%plane)/w);float shifted=0;
 if(columns){if(y+50<h)shifted=image[std::size_t(y+50)*w+x];}
 else if(x>=50)shifted=image[std::size_t(y)*w+x-50];target[i]=__fsub_rn(image[i%plane],shifted);
}
__global__ void mask_difference(float* a,const float* b,std::size_t n){const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n)a[i]=fmaxf(0,__fsub_rn(a[i],b[i]));}
__global__ void partial_segments(const float* mask,int* starts,int w,int h,bool columns,int channels){
 const int row=blockIdx.x*blockDim.x+threadIdx.x;if(row>=(columns?w:h))return;
 const int length=columns?h:w;const std::size_t plane=std::size_t(w)*h;int whites=0,last=-1;
 for(int c=0;c<channels;++c){int channel_last=-1;
  for(int p=0;p<length;++p)if(mask[c*plane+(columns?std::size_t(p)*w+row:std::size_t(row)*w+p)]>0){++whites;channel_last=p;}
  if(last<0&&channel_last>=0)last=channel_last;
 }
 starts[row]=double(whites)/(double(length)*channels)>50.0/((length-100)*2.0)?last:-1;
}
void partial_detection(const float* input,float* result,int w,int h,bool columns,int channels){
 const std::size_t n=std::size_t(w)*h*channels;thrust::device_vector<float> a(n),b(n),large(n),mask(n);thrust::device_vector<double> stats(2);
 wavelet_channels(input,ptr(large),w,h,6,channels);difference<<<blocks(n),128>>>(input,ptr(large),ptr(a),n);
 statistics(ptr(a),n,ptr(stats));glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  binarize<Real><<<blocks(n),128>>>(ptr(a),ptr(mask),n,ptr(stats),5,false);});
 for(int j=0;j<5;++j){morphology_line<<<blocks(n),128>>>(ptr(a),ptr(b),w,h,columns,4,channels);a.swap(b);}
 shifted_difference<<<blocks(n),128>>>(ptr(a),ptr(b),w,h,columns,channels);a.swap(b);
 wavelet_channels(ptr(a),ptr(large),w,h,3,channels);difference<<<blocks(n),128>>>(ptr(a),ptr(large),ptr(b),n);a.swap(b);
 statistics(ptr(a),n,ptr(stats));glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  binarize<Real><<<blocks(n),128>>>(ptr(a),ptr(b),n,ptr(stats),5,true);});a.swap(b);
 mask_difference<<<blocks(n),128>>>(ptr(a),ptr(mask),n);
 morphology_line<<<blocks(n),128>>>(ptr(a),ptr(b),w,h,columns,0,channels);
 morphology_line<<<blocks(n),128>>>(ptr(b),result,w,h,columns,1,channels);
}
// Independent reconstruction of the baseline AVX reciprocal estimate followed
// by its Float32 square and FMA refinement. Image scalar division uses this for
// complete 16-sample blocks, restarting the scalar tail on each channel plane.
__device__ float reciprocal_model(float value){
 const unsigned int bits=__float_as_uint(value),ex=(bits>>23)&255,bin=(bits&0x7fffffU)>>12;
 const unsigned int divisor=4097U+2U*bin,q=(33554432U+divisor/2U)/divisor;
 const float seed=__uint_as_float(((253U-ex)<<23)|((q-4096U)<<11));
 return __fmaf_rn(-__fmul_rn(seed,seed),value,__fadd_rn(seed,seed));
}
template<class Real>
__global__ void prepare_small_scale(const float* original,const float* large,float* result,std::size_t n,const double* stats,int rejection,std::size_t plane){
 if constexpr(std::is_same<Real,double>::value){
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;
 // FloatPixelTraits converts scalar operands to Float32 before arithmetic.
 // Native scalar Div converts the denominator to Float32. The SIMD reciprocal
 // can differ by one ULP from a correctly rounded reciprocal; the last partial
 // vector instead uses scalar Float32 1/denominator before multiplication.
 float v=__fmul_rn(__fsub_rn(original[i],large[i]),large[i]);
 v=__fmul_rn(v,i%plane<(plane/16)*16?reciprocal_model(float(stats[0])):__fdiv_rn(1.0f,float(stats[0])));
 const float threshold=float(stats[0]+stats[1]*double(rejection>5?rejection:5));
 const float mask=original[i]<threshold?0.0f:1.0f;
 v=__fadd_rn(v,float(stats[0]));v=fmaxf(v,mask);result[i]=__fsub_rn(v,float(stats[0]));

 }else{
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;
 // FloatPixelTraits converts scalar operands to Float32 before arithmetic.
 // Native scalar Div converts the denominator to Float32. The SIMD reciprocal
 // can differ by one ULP from a correctly rounded reciprocal; the last partial
 // vector instead uses scalar Float32 1/denominator before multiplication.
 float v=__fmul_rn(__fsub_rn(original[i],large[i]),large[i]);
 v=__fmul_rn(v,i%plane<(plane/16)*16?reciprocal_model(float(stats[0])):__fdiv_rn(1.0f,float(stats[0])));
 const float threshold=glass_real::to_float(Real(stats[0])+Real(stats[1])*Real(rejection>5?rejection:5));
 const float mask=original[i]<threshold?0.0f:1.0f;
 v=__fadd_rn(v,float(stats[0]));v=fmaxf(v,mask);result[i]=__fsub_rn(v,float(stats[0]));

 }
}
template<class Real>
__global__ void classify_lines(const double* values,const double* model_stats,unsigned char* selected,int count,int threshold){
 if constexpr(std::is_same<Real,double>::value){
 const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count){const double sigma=fabs(values[3*i]-model_stats[0])/(model_stats[1]*1.4826);selected[i]=sigma>=threshold;}

 }else{
 const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count){const Real sigma=glass_real::abs_(Real(values[3*i])-Real(model_stats[0]))/(Real(model_stats[1])*Real(1.4826));selected[i]=sigma>=threshold;}

 }
}
void download(const thrust::device_vector<float>& v,std::vector<float>& out){out.resize(v.size());cuda_check(cudaMemcpy(out.data(),thrust::raw_pointer_cast(v.data()),v.size()*sizeof(float),cudaMemcpyDeviceToHost),"LPS download");}
struct LineWorkspace {
 JobBuffer<int> table;
 JobBuffer<double> work,values;
 explicit LineWorkspace(std::shared_ptr<WbppDeviceTensor> anchor={}):table(anchor),work(anchor),values(anchor){}
 std::size_t bytes()const{return table.capacity()*sizeof(int)+(work.capacity()+values.capacity())*sizeof(double);}
};
constexpr std::size_t job_line_batch=256;
void run_lines(const float* image,float* model,const std::vector<std::array<int,3>>& lines,int w,int h,bool columns,int rejection,std::vector<std::array<double,3>>& output,int channels,LineWorkspace* reusable=nullptr,const int* resident_table=nullptr){
 if(lines.empty())return;
 LineWorkspace local;auto& workspace=reusable?*reusable:local;
 auto& table=workspace.table;auto& work=workspace.work;auto& values=workspace.values;
 const std::size_t batch=work.job_owned()?std::min(lines.size(),job_line_batch):lines.size();
 work.resize(batch*std::max(w,h)*channels);values.resize(lines.size()*3);
 if(!resident_table){table.resize(lines.size()*3);
  cuda_check(table.job_owned()?cudaMemcpyAsync(ptr(table),lines.data(),lines.size()*3*sizeof(int),cudaMemcpyHostToDevice,nullptr):
    cudaMemcpy(ptr(table),lines.data(),lines.size()*3*sizeof(int),cudaMemcpyHostToDevice),"LPS line table");
  if(table.job_owned())table.accounting()->record_transfer_bytes(lines.size()*3*sizeof(int),0,0);
  resident_table=ptr(table);
 }
 if(work.job_owned())glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  // Segments are disjoint. Each block executes the unchanged per-line kernel;
  // only independent lines are split between launches on the same stream.
  for(std::size_t first=0;first<lines.size();first+=batch){const auto count=std::min(batch,lines.size()-first);
   line_statistics_cooperative<Real><<<static_cast<unsigned>(count),128>>>(image,model,resident_table+3*first,int(count),w,h,columns,rejection,ptr(work),ptr(values)+3*first,channels);}
 });
 else glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  line_statistics<Real><<<blocks(lines.size()),128>>>(image,model,resident_table,int(lines.size()),w,h,columns,rejection,ptr(work),ptr(values),channels);});
 output.resize(lines.size());scalar_read(output.data(),ptr(values),values.size()*sizeof(double),"LPS line values",work.job_owned(),values.accounting());
 for(const auto& s:output)if(s[2]<0)throw std::runtime_error("LPS line rejection failed to converge");
}
__global__ void find_nonfinite(const float* image,std::size_t n,unsigned int* invalid){
 const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(i<n&&!isfinite(image[i]))atomicExch(invalid,1U);
}
} // namespace lps_detail

LinearPatternResult linear_pattern_wavelet_cuda(const float* input,int w,int h,int layers,bool diagnostics,int channels){
 using namespace lps_detail;const std::size_t n=std::size_t(w)*h*channels;thrust::device_vector<float> source(n),large(n),fine(n);
 cuda_check(cudaMemcpy(ptr(source),input,n*sizeof(float),cudaMemcpyHostToDevice),"LPS source");LinearPatternResult result;
 wavelet_channels(ptr(source),ptr(large),w,h,layers,channels,diagnostics?&result.layers:nullptr);difference<<<blocks(n),128>>>(ptr(source),ptr(large),ptr(fine),n);
 download(large,result.large_scale);download(fine,result.small_scale);return result;
}
LinearPatternResult linear_pattern_detect_cuda(const float* input,int w,int h,bool columns,int rejection,bool diagnostics,int channels){
 using namespace lps_detail;const std::size_t n=std::size_t(w)*h*channels;const int count=columns?w:h,length=columns?h:w;
 thrust::device_vector<float> source(n),large(n),fine(n),partial(n),model(n);thrust::device_vector<double> stats(2);thrust::device_vector<int> starts(count);
 cuda_check(cudaMemcpy(ptr(source),input,n*sizeof(float),cudaMemcpyHostToDevice),"LDD source");
 wavelet_channels(ptr(source),ptr(large),w,h,9,channels);difference<<<blocks(n),128>>>(ptr(source),ptr(large),ptr(fine),n);
 partial_detection(ptr(source),ptr(partial),w,h,columns,channels);partial_segments<<<blocks(count),128>>>(ptr(partial),ptr(starts),w,h,columns,channels);
 std::vector<int> splits(count);cuda_check(cudaMemcpy(splits.data(),ptr(starts),count*sizeof(int),cudaMemcpyDeviceToHost),"LDD partial segments");
 std::vector<std::array<int,3>> lines;for(int i=0;i<count;++i){if(splits[i]>=0){lines.push_back({i,splits[i],length-1});if(splits[i]>0)lines.push_back({i,0,splits[i]-1});}else lines.push_back({i,0,length-1});}
 LinearPatternResult result;run_lines(ptr(fine),ptr(model),lines,w,h,columns,3,result.statistics,channels);statistics(ptr(model),n,ptr(stats));
 double s[2];cuda_check(cudaMemcpy(s,ptr(stats),sizeof(s),cudaMemcpyDeviceToHost),"LDD model statistics");result.model_median=s[0];result.model_mad=s[1];
 thrust::device_vector<double> line_values(lines.size()*3);thrust::device_vector<unsigned char> selected(lines.size());
 cuda_check(cudaMemcpy(ptr(line_values),result.statistics.data(),lines.size()*3*sizeof(double),cudaMemcpyHostToDevice),"LDD line statistic upload");
 glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  classify_lines<Real><<<blocks(lines.size()),128>>>(ptr(line_values),ptr(stats),ptr(selected),int(lines.size()),rejection);});
 std::vector<unsigned char> chosen(lines.size());cuda_check(cudaMemcpy(chosen.data(),ptr(selected),chosen.size(),cudaMemcpyDeviceToHost),"LDD selected rows");
 for(std::size_t j=0;j<lines.size();++j)if(chosen[j])result.lines.push_back(lines[j]);
 if(diagnostics){download(fine,result.small_scale);download(large,result.large_scale);download(model,result.pattern);download(partial,result.partial);}
 return result;
}
LinearPatternResult linear_pattern_apply_cuda(const float* input,int w,int h,bool columns,int rejection,const std::vector<std::array<int,3>>& lines,bool diagnostics,int channels){
 using namespace lps_detail;const std::size_t n=std::size_t(w)*h*channels;thrust::device_vector<float> source(n),large(n),fine(n),model(n),output(n);thrust::device_vector<double> stats(2);
 cuda_check(cudaMemcpy(ptr(source),input,n*sizeof(float),cudaMemcpyHostToDevice),"LPS source");statistics(ptr(source),n,ptr(stats));
 LinearPatternResult result;double s[2];cuda_check(cudaMemcpy(s,ptr(stats),sizeof(s),cudaMemcpyDeviceToHost),"LPS background statistics");result.background_median=s[0];result.background_mad=s[1];if(s[0]<1e-7)throw std::invalid_argument("LPS background level is zero");
 wavelet_channels(ptr(source),ptr(large),w,h,9,channels);glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  prepare_small_scale<Real><<<blocks(n),128>>>(ptr(source),ptr(large),ptr(fine),n,ptr(stats),rejection,std::size_t(w)*h);});
 run_lines(ptr(fine),ptr(model),lines,w,h,columns,rejection,result.statistics,channels);difference<<<blocks(n),128>>>(ptr(source),ptr(model),ptr(output),n);download(output,result.pixels);result.lines=lines;
 if(diagnostics){download(large,result.large_scale);download(fine,result.small_scale);download(model,result.pattern);}return result;
}
LinearPatternSequenceResult linear_pattern_apply_sequence_cuda(const float* input,int w,int h,int rejection,
 const std::vector<std::array<int,3>>& column_lines,const std::vector<std::array<int,3>>& row_lines,
 bool diagnostics,int channels){
 using namespace lps_detail;
 const std::size_t plane=std::size_t(w)*h,n=plane*channels;
 thrust::device_vector<float> source(n),large(n),fine(n),model(n),output(n);
 thrust::device_vector<double> stats(2);thrust::device_vector<unsigned int> invalid(1);
 StatisticsWorkspace statistics_workspace;WaveletWorkspace wavelet_workspace;LineWorkspace line_workspace;
 // Keep the largest scratch allocation for the whole two-direction call.
 // RGB wavelets work a plane at a time, while background/line statistics pool
 // all nominal channels. No global cache or cross-job/device lifetime exists.
 statistics_workspace.sorted.resize(n);statistics_workspace.absolute.resize(n);
 wavelet_workspace.resize(plane,9);
 const std::size_t maximum_lines=std::max(column_lines.size(),row_lines.size());
 line_workspace.table.reserve(maximum_lines*3);
 line_workspace.values.reserve(maximum_lines*3);
 line_workspace.work.reserve(maximum_lines*std::max(w,h)*channels);
 cuda_check(cudaMemcpy(ptr(source),input,n*sizeof(float),cudaMemcpyHostToDevice),"LPS sequence source");
 LinearPatternSequenceResult result;
 for(int direction=0;direction<2;++direction){
  const bool columns=direction==0;const auto& lines=columns?column_lines:row_lines;
  auto& stage=result.stages[direction];
  if(direction!=0){
   // The legacy second binding validates the downloaded column result. Keep
   // that failure behavior on device without a full-frame host round trip.
   cuda_check(cudaMemset(ptr(invalid),0,sizeof(unsigned int)),"LPS sequence validation reset");
   find_nonfinite<<<blocks(n),128>>>(ptr(source),n,ptr(invalid));
   unsigned int bad=0;cuda_check(cudaMemcpy(&bad,ptr(invalid),sizeof(bad),cudaMemcpyDeviceToHost),"LPS sequence validation");
   if(bad)throw std::invalid_argument("LPS samples must be finite");
  }
  statistics(ptr(source),n,ptr(stats),&statistics_workspace);
  double s[2];cuda_check(cudaMemcpy(s,ptr(stats),sizeof(s),cudaMemcpyDeviceToHost),"LPS background statistics");
  stage.background_median=s[0];stage.background_mad=s[1];
  if(s[0]<1e-7)throw std::invalid_argument("LPS background level is zero");
  wavelet_channels(ptr(source),ptr(large),w,h,9,channels,nullptr,&wavelet_workspace,&statistics_workspace);
  glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  prepare_small_scale<Real><<<blocks(n),128>>>(ptr(source),ptr(large),ptr(fine),n,ptr(stats),rejection,plane);});
  // Sparse row segments must not inherit the preceding column model.
  cuda_check(cudaMemset(ptr(model),0,n*sizeof(float)),"LPS sequence model reset");
  run_lines(ptr(fine),ptr(model),lines,w,h,columns,rejection,stage.statistics,channels,&line_workspace);
  difference<<<blocks(n),128>>>(ptr(source),ptr(model),ptr(output),n);
  stage.lines=lines;
  if(diagnostics){download(large,stage.large_scale);download(fine,stage.small_scale);download(model,stage.pattern);}
  source.swap(output); // Rows see precisely the just-corrected column image.
 }
 download(source,result.pixels);
 result.image_upload_bytes=n*sizeof(float);
 result.image_download_bytes=n*sizeof(float)*(diagnostics?7:1);
 result.workspace_bytes=(source.capacity()+large.capacity()+fine.capacity()+model.capacity()+output.capacity())*sizeof(float)
   +stats.capacity()*sizeof(double)+invalid.capacity()*sizeof(unsigned int)
   +statistics_workspace.bytes()+wavelet_workspace.bytes()+line_workspace.bytes();
 return result;
}

namespace lps_detail {
struct TensorGeometry{int w,h,channels;std::size_t plane,n;};
TensorGeometry tensor_geometry(const WbppDeviceTensor& tensor){
 const auto& s=tensor.spec();
 if(s.dtype!=WbppDeviceDType::F32||(s.shape.size()!=2&&(s.shape.size()!=3||s.shape[0]!=3)))
  throw std::invalid_argument("LPS device input requires Float32 mono or planar RGB");
 const auto h=s.shape[s.shape.size()-2],w=s.shape.back();
 if(h<=257||w<=257||h>std::numeric_limits<int>::max()||w>std::numeric_limits<int>::max())
  throw std::invalid_argument("LPS device spatial dimensions must be greater than 257 and fit Int32");
 if(!tensor.published())throw std::invalid_argument("LPS device input must be published");
 return {int(w),int(h),s.shape.size()==3?3:1,std::size_t(w)*std::size_t(h),s.elements};
}
void device_controls(int mode,int rejection){
 if(mode<0||mode>2||rejection<0||rejection>15)throw std::invalid_argument("LPS device controls out of range");
}
std::size_t product_bytes(std::size_t a,std::size_t b){
 if(a&&b>std::numeric_limits<std::size_t>::max()/a)throw std::overflow_error("LPS device budget overflow");return a*b;
}
std::size_t sum_bytes(std::size_t a,std::size_t b){
 if(b>std::numeric_limits<std::size_t>::max()-a)throw std::overflow_error("LPS device budget overflow");return a+b;
}
std::size_t sort_scratch_size(std::size_t count){
 cub::DoubleBuffer<float> floats(nullptr,nullptr);cub::DoubleBuffer<double> doubles(nullptr,nullptr);
 std::size_t f=0,d=0;
 cuda_check(cub::DeviceRadixSort::SortKeys(nullptr,f,floats,std::int64_t(count),0,32,nullptr),"query LPS float sort scratch");
 cuda_check(cub::DeviceRadixSort::SortKeys(nullptr,d,doubles,std::int64_t(count),0,64,nullptr),"query LPS double sort scratch");
 return std::max(f,d);
}
struct DeviceApplyWorkspace {
 JobBuffer<float> large,fine,model,pingpong;
 JobBuffer<double> background;
 JobBuffer<unsigned int> invalid;
 StatisticsWorkspace statistics;
 WaveletWorkspace wavelet;
 LineWorkspace lines;
 DeviceApplyWorkspace(std::shared_ptr<WbppDeviceTensor> anchor,const TensorGeometry& g,int mode,std::size_t sort_bytes):
  large(anchor),fine(anchor),model(anchor),pingpong(anchor),background(anchor),invalid(anchor),
  statistics(anchor),wavelet(anchor),lines(anchor){
  large.resize(g.n);fine.resize(g.n);model.resize(g.n);if(mode==2)pingpong.resize(g.n);
  background.resize(2);invalid.resize(1);
  // The exact rank selector handles the full IEEE key domain; no full-image
  // Float/Double sort buffers are allocated for job-owned image statistics.
  statistics.temporary.resize(sort_bytes);
  wavelet.resize(g.plane,9);
 }
 std::size_t bytes()const{return (large.capacity()+fine.capacity()+model.capacity()+pingpong.capacity())*sizeof(float)
  +background.capacity()*sizeof(double)+invalid.capacity()*sizeof(unsigned int)+statistics.bytes()+wavelet.bytes()+lines.bytes();}
};
struct DeviceDetectionWorkspace {
 JobBuffer<float> a,b,mask;
 JobBuffer<int> starts;
 JobBuffer<unsigned char> chosen;
 LineWorkspace lines;
 DeviceDetectionWorkspace(std::shared_ptr<WbppDeviceTensor> anchor,const TensorGeometry& g):
  a(anchor),b(anchor),mask(anchor),starts(anchor),chosen(anchor),lines(anchor){
  const std::size_t side=std::max(g.w,g.h),maximum_lines=2*side;
  a.resize(g.n);b.resize(g.n);mask.resize(g.n);starts.resize(side);chosen.resize(maximum_lines);
  lines.table.reserve(maximum_lines*3);lines.values.reserve(maximum_lines*3);
  lines.work.reserve(product_bytes(product_bytes(std::min(maximum_lines,job_line_batch),side),std::size_t(g.channels)));
 }
};
void validate_device_samples(const float* source,std::size_t n,JobBuffer<unsigned int>& invalid){
 cuda_check(cudaMemsetAsync(ptr(invalid),0,sizeof(unsigned int),nullptr),"LPS finite reset");
 find_nonfinite<<<blocks(n),128>>>(source,n,ptr(invalid));
 unsigned int bad=0;scalar_read(&bad,ptr(invalid),sizeof(bad),"LPS finite audit",true,invalid.accounting());
 if(bad)throw std::invalid_argument("LPS samples must be finite");
}
void partial_detection_job(const float* source,const TensorGeometry& g,bool columns,
                           DeviceApplyWorkspace& common,DeviceDetectionWorkspace& temporary){
 auto& a=temporary.a;auto& b=temporary.b;auto& mask=temporary.mask;
 const auto n=g.n;const int w=g.w,h=g.h,c=g.channels;
 wavelet_channels(source,ptr(common.large),w,h,6,c,nullptr,&common.wavelet,&common.statistics);
 difference<<<blocks(n),128>>>(source,ptr(common.large),ptr(a),n);
 statistics(ptr(a),n,ptr(common.background),&common.statistics);
 glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  binarize<Real><<<blocks(n),128>>>(ptr(a),ptr(mask),n,ptr(common.background),5,false);});
 for(int j=0;j<5;++j){morphology_line<<<blocks(n),128>>>(ptr(a),ptr(b),w,h,columns,4,c);a.swap(b);}
 shifted_difference<<<blocks(n),128>>>(ptr(a),ptr(b),w,h,columns,c);a.swap(b);
 wavelet_channels(ptr(a),ptr(common.large),w,h,3,c,nullptr,&common.wavelet,&common.statistics);
 difference<<<blocks(n),128>>>(ptr(a),ptr(common.large),ptr(b),n);a.swap(b);
 statistics(ptr(a),n,ptr(common.background),&common.statistics);
 glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  binarize<Real><<<blocks(n),128>>>(ptr(a),ptr(b),n,ptr(common.background),5,true);});a.swap(b);
 mask_difference<<<blocks(n),128>>>(ptr(a),ptr(mask),n);
 morphology_line<<<blocks(n),128>>>(ptr(a),ptr(b),w,h,columns,0,c);
 morphology_line<<<blocks(n),128>>>(ptr(b),ptr(common.model),w,h,columns,1,c);
}
LinearPatternResult detect_job(const float* source,const TensorGeometry& g,bool columns,int rejection,
                              DeviceApplyWorkspace& work,DeviceDetectionWorkspace& temporary){
 const int count=columns?g.w:g.h,length=columns?g.h:g.w;
 wavelet_channels(source,ptr(work.large),g.w,g.h,9,g.channels,nullptr,&work.wavelet,&work.statistics);
 difference<<<blocks(g.n),128>>>(source,ptr(work.large),ptr(work.fine),g.n);
 partial_detection_job(source,g,columns,work,temporary);
 partial_segments<<<blocks(count),128>>>(ptr(work.model),ptr(temporary.starts),g.w,g.h,columns,g.channels);
 std::vector<int> splits(count);scalar_read(splits.data(),ptr(temporary.starts),count*sizeof(int),"LDD partial segments",true,temporary.starts.accounting());
 std::vector<std::array<int,3>> lines;
 for(int i=0;i<count;++i){if(splits[i]>=0){lines.push_back({i,splits[i],length-1});if(splits[i]>0)lines.push_back({i,0,splits[i]-1});}
  else lines.push_back({i,0,length-1});}
 LinearPatternResult result;
 // Every segment of every line is present here, so this overwrites the entire
 // partial mask with the same dense LDD line model as the host API.
 run_lines(ptr(work.fine),ptr(work.model),lines,g.w,g.h,columns,3,result.statistics,g.channels,&temporary.lines);
 statistics(ptr(work.model),g.n,ptr(work.background),&work.statistics);
 double s[2];scalar_read(s,ptr(work.background),sizeof(s),"LDD model statistics",true,work.background.accounting());
 result.model_median=s[0];result.model_mad=s[1];
 glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  classify_lines<Real><<<blocks(lines.size()),128>>>(ptr(temporary.lines.values),ptr(work.background),ptr(temporary.chosen),int(lines.size()),rejection);});
 std::vector<unsigned char> chosen(lines.size());scalar_read(chosen.data(),ptr(temporary.chosen),chosen.size(),"LDD selected lines",true,temporary.chosen.accounting());
 for(std::size_t j=0;j<lines.size();++j)if(chosen[j])result.lines.push_back(lines[j]);
 return result;
}
LinearPatternDeviceMemory memory_budget(const TensorGeometry& g,int mode){
 LinearPatternDeviceMemory result;
 result.output_bytes=product_bytes(g.n,sizeof(float));
 result.sort_scratch_bytes=selection_bytes+((g.n+zero_chunk-1)/zero_chunk)*sizeof(unsigned);
 const std::size_t side=std::max(g.w,g.h),maximum_lines=2*side;
 std::size_t fixed=1; // One-byte allocation anchor retains only job accounting, never a reference frame.
 fixed=sum_bytes(fixed,product_bytes(g.n,mode==2?16:12));
 fixed=sum_bytes(fixed,product_bytes(g.plane,20));
 fixed=sum_bytes(fixed,2*(1+(1<<8))*sizeof(float)+4*sizeof(double)+sizeof(unsigned int));
 fixed=sum_bytes(fixed,result.sort_scratch_bytes);
 const auto line_work=product_bytes(product_bytes(product_bytes(std::min(maximum_lines,job_line_batch),side),std::size_t(g.channels)),sizeof(double));
 const auto line_values=product_bytes(maximum_lines,3*sizeof(double));
 const auto table_lines=mode==2?2*(std::size_t(g.w)+g.h):2*std::size_t(mode==0?g.w:g.h);
 result.persistent_upper_bound_bytes=sum_bytes(sum_bytes(sum_bytes(fixed,line_work),line_values),product_bytes(table_lines,3*sizeof(int)));
 std::size_t detection=sum_bytes(fixed,product_bytes(g.n,3*sizeof(float)));
 detection=sum_bytes(detection,product_bytes(side,sizeof(int)));
 detection=sum_bytes(detection,maximum_lines);
 detection=sum_bytes(detection,sum_bytes(line_work,line_values));
 detection=sum_bytes(detection,product_bytes(maximum_lines,3*sizeof(int)));
 result.initialization_peak_bytes=std::max(result.persistent_upper_bound_bytes,detection);
 return result;
}
} // namespace lps_detail

struct LinearPatternDeviceContext::Impl {
 mutable std::mutex mutex;
 LinearPatternDeviceInfo information;
 lps_detail::TensorGeometry geometry;
 WbppTensorSpec spec;
 std::shared_ptr<WbppDeviceTensor> anchor;
 std::unique_ptr<lps_detail::DeviceApplyWorkspace> workspace;
 std::vector<LinearPatternResult> reference;
 std::vector<std::shared_ptr<WbppDeviceTensor>> tables;
};
LinearPatternDeviceMemory linear_pattern_device_memory(const WbppDeviceTensor& source,int mode,int rejection){
 lps_detail::device_controls(mode,rejection);const auto g=lps_detail::tensor_geometry(source);
 lps_detail::DeviceGuard guard(source.device_id());return lps_detail::memory_budget(g,mode);
}
LinearPatternDeviceContext::LinearPatternDeviceContext(std::unique_ptr<Impl> implementation):impl_(std::move(implementation)){}
std::shared_ptr<LinearPatternDeviceContext> LinearPatternDeviceContext::prepare(const WbppDeviceTensor& source,int mode,int rejection){
 using namespace lps_detail;device_controls(mode,rejection);const auto g=tensor_geometry(source);DeviceGuard guard(source.device_id());
 auto p=std::make_unique<Impl>();p->geometry=g;p->spec=source.spec();
 p->information={g.w,g.h,g.channels,source.device_id(),mode,rejection,false,0,0,0,memory_budget(g,mode)};
 p->anchor=source.allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,{1}),nullptr);
 p->workspace=std::make_unique<DeviceApplyWorkspace>(p->anchor,g,mode,p->information.budget.sort_scratch_bytes);
 const auto orientations=mode==2?std::vector<bool>{true,false}:std::vector<bool>{mode==0};
 {
  auto lease=source.read(nullptr);const auto* image=static_cast<const float*>(lease.data());
  validate_device_samples(image,g.n,p->workspace->invalid);
  DeviceDetectionWorkspace temporary(p->anchor,g);
  for(bool columns:orientations)p->reference.push_back(detect_job(image,g,columns,rejection,*p->workspace,temporary));
 }
 std::size_t maximum_lines=0;
 for(const auto& direction:p->reference){
  const auto bytes=direction.lines.size()*3*sizeof(int);maximum_lines=std::max(maximum_lines,direction.lines.size());
  if(bytes){auto table=p->anchor->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,{std::int64_t(bytes)}),nullptr);
   cuda_check(cudaMemcpyAsync(table->mutable_data(nullptr),direction.lines.data(),bytes,cudaMemcpyHostToDevice,nullptr),"upload persistent LPS lines");
   table->record_transfer_bytes(bytes,0,0);
   table->publish(nullptr);p->tables.push_back(std::move(table));p->information.template_device_bytes+=bytes;
  }else p->tables.push_back({});
 }
 p->workspace->lines.work.reserve(std::min(maximum_lines,job_line_batch)*std::max(g.w,g.h)*g.channels);
 p->workspace->lines.values.reserve(maximum_lines*3);
 p->information.workspace_bytes=1+p->workspace->bytes();
 p->information.persistent_device_bytes=p->information.workspace_bytes+p->information.template_device_bytes;
 for(const auto& direction:p->reference)p->information.host_control_payload_bytes+=
  direction.lines.capacity()*sizeof(std::array<int,3>)+direction.statistics.capacity()*sizeof(std::array<double,3>);
 return std::shared_ptr<LinearPatternDeviceContext>(new LinearPatternDeviceContext(std::move(p)));
}
LinearPatternDeviceResult LinearPatternDeviceContext::apply_device(const WbppDeviceTensor& image){
 using namespace lps_detail;auto& p=*impl_;std::lock_guard<std::mutex> lock(p.mutex);
 if(p.information.closed)throw std::runtime_error("LPS device context is closed");
 const auto g=tensor_geometry(image);
 if(image.device_id()!=p.information.device_id||image.spec().shape!=p.spec.shape)
  throw std::invalid_argument("LPS device context requires matching image shape and device");
 if(!p.anchor->shares_accounting_domain(image))throw std::invalid_argument("LPS device context requires the same job accounting domain");
 DeviceGuard guard(p.information.device_id);auto input=image.read(nullptr);
 auto output=image.allocate_like(image.spec(),nullptr);auto* destination=static_cast<float*>(output->mutable_data(nullptr));
 const float* source=static_cast<const float*>(input.data());auto& work=*p.workspace;
 LinearPatternDeviceResult result;
 for(std::size_t index=0;index<p.reference.size();++index){
  const bool columns=p.information.mode==2?index==0:p.information.mode==0;
  const auto& lines=p.reference[index].lines;const int rejection=p.information.rejection_limit;
  validate_device_samples(source,g.n,work.invalid);result.scalar_download_bytes+=sizeof(unsigned int);
  statistics(source,g.n,ptr(work.background),&work.statistics);
  double s[2];scalar_read(s,ptr(work.background),sizeof(s),"LPS background statistics",true,work.background.accounting());result.scalar_download_bytes+=sizeof(s);
  if(s[0]<1e-7)throw std::invalid_argument("LPS background level is zero");
  LinearPatternResult stage;stage.background_median=s[0];stage.background_mad=s[1];stage.lines=lines;
  wavelet_channels(source,ptr(work.large),g.w,g.h,9,g.channels,nullptr,&work.wavelet,&work.statistics);
  glass_real::dispatch(glass_real::Component::lps,[&](auto tag){using Real=decltype(tag);
  prepare_small_scale<Real><<<blocks(g.n),128>>>(source,ptr(work.large),ptr(work.fine),g.n,ptr(work.background),rejection,g.plane);});
  cuda_check(cudaMemsetAsync(ptr(work.model),0,g.n*sizeof(float),nullptr),"reset LPS device model");
  if(p.tables[index]){auto table=p.tables[index]->read(nullptr);
   run_lines(ptr(work.fine),ptr(work.model),lines,g.w,g.h,columns,rejection,stage.statistics,g.channels,&work.lines,static_cast<const int*>(table.data()));}
  result.scalar_download_bytes+=lines.size()*3*sizeof(double);
  float* target=index+1==p.reference.size()?destination:ptr(work.pingpong);
  difference<<<blocks(g.n),128>>>(source,ptr(work.model),target,g.n);
  // Native WBPP saves columns and reopens that XISF before the row pass.
  // Repair nonfinite/-0 and truncate to [0,1] only at this consumer boundary.
  // pingpong is private job-accounted scratch; the published final stays raw.
  if(index+1<p.reference.size())
   glass_wbpp_measurement_normalize_xisf_device(target,g.n,target);
  source=target;result.stages.push_back(std::move(stage));
 }
 cuda_check(cudaGetLastError(),"LPS device correction");output->publish(nullptr);result.pixels=std::move(output);return result;
}
LinearPatternDeviceInfo LinearPatternDeviceContext::info()const{
 std::lock_guard<std::mutex> lock(impl_->mutex);return impl_->information;
}
std::vector<LinearPatternResult> LinearPatternDeviceContext::detections()const{
 std::lock_guard<std::mutex> lock(impl_->mutex);return impl_->reference;
}
void LinearPatternDeviceContext::close(){
 auto& p=*impl_;std::lock_guard<std::mutex> lock(p.mutex);if(p.information.closed)return;
 lps_detail::DeviceGuard guard(p.information.device_id);
 lps_detail::cuda_check(cudaStreamSynchronize(nullptr),"drain LPS compute context");
 p.tables.clear();p.workspace.reset();p.anchor.reset();
 p.information.closed=true;p.information.persistent_device_bytes=p.information.template_device_bytes=p.information.workspace_bytes=0;
}
LinearPatternDeviceContext::~LinearPatternDeviceContext(){try{close();}catch(...) {}}
} // namespace glass_wbpp
