#include "wbpp_masters.hpp"
#include "wbpp_real.cuh"
#include "wbpp_parity.hpp"
#include "wbpp_calibration_extensions.hpp"
#include "wbpp_cuda_device_guard.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/functional.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <thrust/system/cuda/execution_policy.h>

namespace {
constexpr int capacity = 64;

void checked(cudaError_t status, const char* context) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
}

struct InvalidSample {
  __host__ __device__ std::uint64_t operator()(float x) const {
    return !isfinite(x) || x < 0.0f || x > 1.0f;
  }
};

struct LocationSample {
  __host__ __device__ bool operator()(float x) const {
    return static_cast<double>(x) > 1.0 / 65535.0 &&
           static_cast<double>(x) < 1.0 - 1.0 / 65535.0;
  }
};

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

template<class Real>
__device__ Real median(const double* sorted, int n) {
  using namespace glass_real;
  return n & 1 ? Real(sorted[n / 2]) : (Real(sorted[n / 2 - 1]) + Real(sorted[n / 2])) * Real(0.5);
}

template<class Real>
__device__ Real sn(const double* values, int n) {
  using namespace glass_real;
  if (n < 2) return Real(0.0);
  double inner[capacity], distances[capacity];
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) distances[j] = to_double(abs_(Real(values[i]) - Real(values[j])));
    sort(distances, n);
    inner[i] = distances[n / 2];
  }
  sort(inner, n);
  const Real corrections[10] = {0, 0, Real(.743), Real(1.851), Real(.954), Real(1.351), Real(.993), Real(1.198), Real(1.005), Real(1.131)};
  const Real correction = n < 10 ? corrections[n] : (n & 1 ? n / (n - Real(.9)) : Real(1.0));
  return Real(1.1926) * correction * Real(inner[(n - 1) / 2]);
}

template<class Real>
__device__ Real deviation(const double* data, int n, Real mean) {
  using namespace glass_real;
  Real sum = Real(0.0), residual = Real(0.0);
  for (int i = 0; i < n; ++i) {
    const Real d = Real(data[i]) - mean;
    sum += d * d;
    residual += d;
  }
  return sqrt_(max_(Real(0.0), (sum - residual * residual / n) / (n - 1)));
}

template<class Real>
__device__ bool winsorized(
    const double* samples, std::uint8_t* flags, int n,
    float sigma_low, float sigma_high, float cutoff) {
  using namespace glass_real;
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
    Real center = count & 1 ? retained[count / 2] :
        static_cast<Real>(__fmul_rn(__fadd_rn(static_cast<float>(retained[count / 2 - 1]),
                                              static_cast<float>(retained[count / 2])), .5f));
    Real scale = sn<Real>(retained, count);
    for (int i = 0; i < count; ++i) work[i] = to_double(retained[i]);
    bool converged = false;
    for (int iteration = 0; iteration < kWbppWinsorizationIterationLimit; ++iteration) {
      if (1.0 + to_double(scale) == 1.0) { converged = true; break; }
      const Real lower = center - Real(1.5) * scale, upper = center + Real(1.5) * scale;
      for (int i = 0; i < count; ++i) {
        if (Real(work[i]) < lower)
          work[i] = to_double(pass == 0 && Real(work[i]) <= center - cutoff * scale ? center : lower);
        else if (Real(work[i]) > upper)
          work[i] = to_double(pass == 0 && Real(work[i]) >= center + cutoff * scale ? center : upper);
      }
      Real sum = Real(0.0);
      for (int i = 0; i < count; ++i) sum += Real(work[i]);
      center = sum / count;
      const Real previous = scale;
      scale = Real(1.134) * deviation<Real>(work, count, center);
      if (iteration >= 1 && to_double(abs_(previous - scale) / previous) < .0005) {
        converged = true;
        break;
      }
    }
    if (!converged) return false;
    if (1.0 + to_double(scale) == 1.0) return true;
    bool changed = false;
    for (int i = 0; i < n; ++i) {
      if (flags[i]) continue;
      if ((center - Real(samples[i])) / scale > sigma_low) { flags[i] = 1; changed = true; }
      else if ((Real(samples[i]) - center) / scale > sigma_high) { flags[i] = 2; changed = true; }
    }
    if (!changed) return true;
  }
  return false;
}

template<class Real>
__device__ void esd(
    const double* samples, std::uint8_t* flags, int n,
    const double* thresholds, int iterations) {
  using namespace glass_real;
  double ordered[capacity];
  int indices[capacity];
  for (int i = 0; i < n; ++i) {
    int j = i;
    while (j > 0 && ordered[j - 1] > samples[i]) {
      ordered[j] = ordered[j - 1]; indices[j] = indices[j - 1]; --j;
    }
    ordered[j] = samples[i]; indices[j] = i;
  }
  const Real middle = median<Real>(ordered, n);
  for (int step = 0; step < iterations; ++step) {
    const int remaining = n - step;
    Real sum = Real(0.0);
    for (int i = 0; i < n; ++i) if (indices[i] >= 0) sum += Real(ordered[i]);
    const Real mean = sum / remaining;
    Real squared = Real(0.0), residual = Real(0.0);
    for (int i = 0; i < n; ++i) if (indices[i] >= 0) {
      const Real d = Real(ordered[i]) - mean; squared += d * d; residual += d;
    }
    const Real sigma = sqrt_(max_(Real(0.0),
        (squared - residual * residual / remaining) / (remaining - 1)));
    if (1.0 + to_double(sigma) == 1.0) break;
    int selected = -1;
    Real statistic = -Real(1.0);
    for (int i = 0; i < n; ++i) if (indices[i] >= 0) {
      const Real d = abs_(Real(ordered[i]) - mean) / sigma;
      if (d > statistic) { selected = i; statistic = d; }
    }
    if (to_double(statistic) > thresholds[step]) flags[indices[selected]] = ordered[selected] <= to_double(middle) ? 1 : 2;
    indices[selected] = -1;
  }
}

template<class Real>
__global__ void set_location(
    const float* sorted, std::size_t n, double* locations,
    std::uint64_t* counts, int frame) {
  using namespace glass_real;
  locations[frame] = to_double(n & 1 ? static_cast<Real>(Real(sorted[n / 2])) :
      (static_cast<Real>(Real(sorted[n / 2 - 1])) + Real(sorted[n / 2])) * Real(0.5));
  counts[frame] = n;
}

template<class Real>
__global__ void set_scales(double* scales, const double* locations, int count, bool flat) {
  using namespace glass_real;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) scales[i] = to_double(flat ? Real(locations[0]) / Real(locations[i]) : Real(1.0));
}
__global__ void location_calibration(const float* input,const float* bias,const float* dark,
                                    float* output,std::size_t count){
  const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
  float value=input[i];
  if(bias&&dark)value=__fsub_rn(value,__fadd_rn(bias[i],dark[i]));
  else if(bias)value=__fsub_rn(value,bias[i]);else if(dark)value=__fsub_rn(value,dark[i]);
  output[i]=fminf(1.f,fmaxf(0.f,__fadd_rn(value,0.f)));
}

template<class Real>
__global__ void combine(
    const float* frames, float* output, std::uint32_t* low, std::uint32_t* high,
    std::uint32_t* coverage, const double* scales, const double* thresholds,
    int iterations, int count, std::size_t pixels, WbppMasterOptions options,
    unsigned int* failures) {
  using namespace glass_real;
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= pixels) return;
  double samples[capacity];
  std::uint8_t flags[capacity];
  for (int i = 0; i < count; ++i) {
    // II uses separate output/rejection buffers with the same ratio for these
    // two normalization modes; both are rounded to Float32 before rejection.
    samples[i] = to_double(static_cast<float>(static_cast<Real>(frames[static_cast<std::size_t>(i) * pixels + p]) * Real(scales[i])));
    flags[i] = 0;
  }
  if (options.rejection == 1 && !winsorized<Real>(samples, flags, count,
      options.sigma_low, options.sigma_high, options.winsorization_cutoff)) atomicAdd(failures, 1U);
  if (options.rejection == 2) esd<Real>(samples, flags, count, thresholds, iterations);
  Real sum = Real(0.0);
  std::uint32_t lo = 0, hi = 0, accepted = 0;
  for (int i = 0; i < count; ++i) {
    lo += flags[i] == 1; hi += flags[i] == 2;
    if (!flags[i]) { sum += samples[i]; ++accepted; }
  }
  if (accepted) sum /= accepted;
  else { sort(samples, count); sum = median<Real>(samples, count); }
  output[p] = fminf(1.0f, fmaxf(0.0f, static_cast<float>(sum)));
  low[p] = lo; high[p] = hi; coverage[p] = accepted;
}

template<class Real>
__global__ void prepare_streamed(const float* frames, const float* bias, const float* dark,
    double* samples, const double* scales, int count, std::size_t pixels, bool calibrate,
    bool round_samples) {
  using namespace glass_real;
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
  const Real normalized = static_cast<Real>(value) * Real(scales[i / pixels]);
  // ImageIntegration's second MapIntegrationEngine pass (large-scale
  // rejection enabled) retains its normalized samples in double precision.
  samples[i] = to_double(round_samples ? static_cast<Real>(static_cast<float>(normalized)) : normalized);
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

template<class Real>
__device__ Real combination_median(const double* scratch, std::size_t pixels,
                                    std::size_t p, int n, bool float_median) {
  using namespace glass_real;
  if (n & 1) return Real(scratch[static_cast<std::size_t>(n / 2) * pixels + p]);
  if (!float_median) return (Real(scratch[static_cast<std::size_t>(n / 2 - 1) * pixels + p]) +
                            Real(scratch[static_cast<std::size_t>(n / 2) * pixels + p])) * Real(.5);
  // II's accepted-sample buffer is Float32, including the addition before
  // multiplication by the double literal 0.5. Preserve the rounding boundary.
  return static_cast<Real>(__fadd_rn(
      static_cast<float>(Real(scratch[static_cast<std::size_t>(n / 2 - 1) * pixels + p])),
      static_cast<float>(Real(scratch[static_cast<std::size_t>(n / 2) * pixels + p])))) * Real(.5);
}

template<class Real>
__global__ void combine_streamed(const double* samples, const std::uint8_t* flags,
    double* scratch, float* output, std::uint32_t* low, std::uint32_t* high,
    std::uint32_t* coverage, int count, std::size_t pixels, int combination, bool float_median) {
  using namespace glass_real;
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= pixels) return;
  std::uint32_t lo = 0, hi = 0, n = 0;
  Real value = combination == 2 ? INFINITY : combination == 3 ? -INFINITY : Real(0.0);
  for (int i = 0; i < count; ++i) {
    const std::size_t j = static_cast<std::size_t>(i) * pixels + p;
    const unsigned int flag = flags[j];
    lo += (flag & 1) != 0; hi += (flag & 2) != 0;
    if (!flag) {
      const Real sample = samples[j];
      if (combination == 0) value += sample;
      else if (combination == 1) insert_strided(scratch, pixels, p, n, samples[j]);
      else if (combination == 2) value = min_(value, sample);
      else value = max_(value, sample);
      ++n;
    }
  }
  if (!n) {
    for (int i = 0; i < count; ++i)
      insert_strided(scratch, pixels, p, i, samples[static_cast<std::size_t>(i) * pixels + p]);
    value = combination_median<Real>(scratch, pixels, p, count, float_median);
  } else if (combination == 0) value /= n;
  else if (combination == 1) value = combination_median<Real>(scratch, pixels, p, n, float_median);
  output[p] = fminf(1.f, fmaxf(0.f, static_cast<float>(value)));
  low[p] = lo; high[p] = hi; coverage[p] = n;
}

__global__ void high_mask(const std::uint8_t* flags, std::uint8_t* mask, std::size_t pixels) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p < pixels) mask[p] = (flags[p] & 2) != 0;
}
__global__ void expand_high(std::uint8_t* flags, const std::uint8_t* expansion, std::size_t pixels) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p < pixels && expansion[p]) flags[p] |= 2;
}
}  // namespace

void glass_wbpp_master_validate(const float* image, std::size_t pixels) {
  if (image && thrust::transform_reduce(thrust::device_pointer_cast(image),
      thrust::device_pointer_cast(image) + pixels, InvalidSample{}, std::uint64_t{0},
      thrust::plus<std::uint64_t>()) != 0)
    throw std::invalid_argument("master inputs must be finite normalized Float32 samples in [0,1]");
}

void glass_wbpp_master_validate_device(const float* image,std::size_t pixels,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace){
  if(!image)return;auto lock=workspace->acquire();WbppCudaDeviceGuard guard(workspace->device_id());
  WbppCalibrationAllocator allocator{workspace};auto policy=thrust::cuda::par(allocator).on(nullptr);
  auto start=thrust::device_pointer_cast(image);
  if(thrust::transform_reduce(policy,start,start+pixels,InvalidSample{},std::uint64_t{0},thrust::plus<std::uint64_t>())!=0)
    throw std::invalid_argument("master inputs must be finite normalized Float32 samples in [0,1]");
}
void glass_wbpp_master_location_device(const float* image,const float* bias,const float* dark,
    std::size_t pixels,bool calibrate,double* locations,std::uint64_t* counts,int frame,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace){
  glass_wbpp_master_validate_device(image,pixels,workspace);
  auto lock=workspace->acquire();WbppCudaDeviceGuard guard(workspace->device_id());
  WbppCalibrationAllocator allocator{workspace};auto policy=thrust::cuda::par(allocator).on(nullptr);
  struct Memory{std::shared_ptr<WbppCalibrationWorkspace> w;char* p;std::size_t n;
    Memory(std::shared_ptr<WbppCalibrationWorkspace> a,std::size_t b):w(std::move(a)),p(w->allocate(b)),n(b){}
    ~Memory(){w->deallocate(p,n);}float* data(){return reinterpret_cast<float*>(p);}};
  Memory calibrated(workspace,calibrate?pixels*sizeof(float):0),ordered(workspace,pixels*sizeof(float));
  if(calibrate){location_calibration<<<static_cast<unsigned>((pixels+255)/256),256>>>(image,bias,dark,calibrated.data(),pixels);}
  auto begin=thrust::device_pointer_cast(calibrate?calibrated.data():image);
  auto out=thrust::device_pointer_cast(ordered.data());
  const auto end=thrust::copy_if(policy,begin,begin+pixels,out,LocationSample{});const auto n=end-out;
  if(!n)throw std::invalid_argument("flat has no samples inside location-estimation range");
  thrust::sort(policy,out,end);glass_real::dispatch(glass_real::Component::masters, [&](auto tag) {
    using Real = decltype(tag);
    set_location<Real><<<1,1>>>(ordered.data(),static_cast<std::size_t>(n),locations,counts,frame);
  });
  checked(cudaGetLastError(),"device master location");
}

void glass_wbpp_master_location(float* image, float* bias, float* dark, std::size_t pixels,
    bool calibrate, double* locations, std::uint64_t* counts, int frame) {
  glass_wbpp_master_validate(image, pixels);
  if (calibrate) {
    WbppCalibrationOptions options{0, 0, 0, 0, .05, .0001, 0, false, false};
    const auto stats = glass_wbpp_calibrate(image, bias, dark, nullptr, pixels, options);
    if (stats.invalid_inputs || stats.invalid_calibrated)
      throw std::invalid_argument("nonfinite calibrated flat");
  }
  thrust::device_vector<float> scratch(pixels);
  const auto start = thrust::device_pointer_cast(image);
  const auto end = thrust::copy_if(start, start + pixels, scratch.begin(), LocationSample{});
  const std::size_t n = end - scratch.begin();
  if (!n) throw std::invalid_argument("flat has no samples inside location-estimation range");
  thrust::sort(scratch.begin(), end);
  glass_real::dispatch(glass_real::Component::masters, [&](auto tag) {
    using Real = decltype(tag);
    set_location<Real><<<1, 1>>>(thrust::raw_pointer_cast(scratch.data()), n, locations, counts, frame);
  });
  checked(cudaGetLastError(), "streamed master location");
}

void glass_wbpp_master_scales(double* scales, const double* locations, int count, bool flat) {
  glass_real::dispatch(glass_real::Component::masters, [&](auto tag) {
    using Real = decltype(tag);
    set_scales<Real><<<(count + 127) / 128, 128>>>(scales, locations, count, flat);
  });
  checked(cudaGetLastError(), "streamed master scales");
}
void glass_wbpp_master_prepare(const float* frames, const float* bias, const float* dark,
    double* samples, const double* scales, int count, std::size_t pixels, bool calibrate,
    bool round_samples) {
  glass_real::dispatch(glass_real::Component::masters, [&](auto tag) {
    using Real = decltype(tag);
    prepare_streamed<Real><<<static_cast<unsigned int>((pixels * count + 255) / 256), 256>>>(
      frames, bias, dark, samples, scales, count, pixels, calibrate, round_samples);
  });
  checked(cudaGetLastError(), "streamed master normalize");
}
void glass_wbpp_master_combine(const double* samples, const std::uint8_t* flags,
    double* scratch, float* output, std::uint32_t* low, std::uint32_t* high,
    std::uint32_t* coverage, int count, std::size_t pixels, int combination, bool float_median) {
  glass_real::dispatch(glass_real::Component::masters, [&](auto tag) {
    using Real = decltype(tag);
    combine_streamed<Real><<<static_cast<unsigned int>((pixels + 127) / 128), 128>>>(
      samples, flags, scratch, output, low, high, coverage, count, pixels, combination, float_median);
  });
  checked(cudaGetLastError(), "streamed master combination");
}
void glass_wbpp_master_high_mask(const std::uint8_t* flags, std::uint8_t* mask, std::size_t pixels) {
  high_mask<<<static_cast<unsigned int>((pixels + 255) / 256), 256>>>(flags, mask, pixels);
  checked(cudaGetLastError(), "master high mask");
}
void glass_wbpp_master_expand_high(std::uint8_t* flags, const std::uint8_t* expansion, std::size_t pixels) {
  expand_high<<<static_cast<unsigned int>((pixels + 255) / 256), 256>>>(flags, expansion, pixels);
  checked(cudaGetLastError(), "master expanded high mask");
}

void glass_wbpp_build_master(
    float* frames, float* bias, float* flat_dark, float* output,
    std::uint32_t* low, std::uint32_t* high, std::uint32_t* coverage,
    double* locations, double* scales, std::uint64_t* location_counts,
    const double* esd_thresholds, int esd_iterations,
    int count, std::size_t pixels, const WbppMasterOptions& options) {
  if (count < 1 || count > capacity || !pixels) throw std::invalid_argument("unsupported master geometry");
  auto validate = [](float* data, std::size_t n) {
    if (data && thrust::transform_reduce(thrust::device_pointer_cast(data),
        thrust::device_pointer_cast(data) + n, InvalidSample{}, std::uint64_t{0},
        thrust::plus<std::uint64_t>()) != 0)
      throw std::invalid_argument("master inputs must be finite normalized Float32 samples in [0,1]");
  };
  validate(frames, pixels * count); validate(bias, pixels); validate(flat_dark, pixels);
  checked(cudaMemset(locations, 0, count * sizeof(double)), "clear locations");
  checked(cudaMemset(location_counts, 0, count * sizeof(std::uint64_t)), "clear location counts");
  if (options.flat) {
    thrust::device_vector<float> scratch(pixels);
    for (int frame = 0; frame < count; ++frame) {
      float* current = frames + static_cast<std::size_t>(frame) * pixels;
      WbppCalibrationOptions calibration{0, 0, 0, 0, .05, .0001, 0, false, false};
      const auto stats = glass_wbpp_calibrate(current, bias, flat_dark, nullptr, pixels, calibration);
      if (stats.invalid_inputs || stats.invalid_calibrated)
        throw std::invalid_argument("nonfinite calibrated flat");
      auto start = thrust::device_pointer_cast(current);
      auto end = thrust::copy_if(start, start + pixels, scratch.begin(), LocationSample{});
      const std::size_t n = end - scratch.begin();
      if (!n) throw std::invalid_argument("flat has no samples inside location-estimation range");
      thrust::sort(scratch.begin(), end);
      glass_real::dispatch(glass_real::Component::masters, [&](auto tag) {
    using Real = decltype(tag);
    set_location<Real><<<1, 1>>>(thrust::raw_pointer_cast(scratch.data()), n, locations, location_counts, frame);
  });
    }
  }
  glass_real::dispatch(glass_real::Component::masters, [&](auto tag) {
    using Real = decltype(tag);
    set_scales<Real><<<1, capacity>>>(scales, locations, count, options.flat);
  });
  thrust::device_vector<unsigned int> failures(1, 0);
  glass_real::dispatch(glass_real::Component::masters, [&](auto tag) {
    using Real = decltype(tag);
    combine<Real><<<static_cast<unsigned int>((pixels + 127) / 128), 128>>>(
      frames, output, low, high, coverage, scales, esd_thresholds, esd_iterations,
      count, pixels, options, thrust::raw_pointer_cast(failures.data()));
  });
  checked(cudaGetLastError(), "master combination kernel");
  if (static_cast<unsigned int>(failures[0]) != 0)
    throw std::runtime_error("Winsorized master rejection did not converge");
}
