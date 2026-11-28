#include "wbpp_masters.hpp"
#include "wbpp_final_integration.hpp"
#include "wbpp_large_scale_rejection.hpp"
#include "wbpp_final_input_cache.hpp"
#include "wbpp_cuda_device_guard.hpp"
#include "wbpp_calibration_extensions.hpp"

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>

namespace py = pybind11;
namespace {
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
void checked(cudaError_t status, const char* context) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
}
template <typename T> class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::overflow_error("master allocation size overflow");
    bytes_ = count * sizeof(T);
    if (bytes_) checked(cudaMalloc(reinterpret_cast<void**>(&pointer_), bytes_), "master cudaMalloc");
  }
  ~DeviceBuffer() { if (pointer_) cudaFree(pointer_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* get() const { return pointer_; }
  void upload(const T* source) {
    if (bytes_) checked(cudaMemcpy(pointer_, source, bytes_, cudaMemcpyHostToDevice), "master upload");
  }
  void download(T* target) {
    if (bytes_) checked(cudaMemcpy(target, pointer_, bytes_, cudaMemcpyDeviceToHost), "master download");
  }
 private:
  T* pointer_ = nullptr;
  std::size_t bytes_ = 0;
};

std::size_t resident_tile_pixels(int count, int width, int height) {
  const auto rows = std::max<std::size_t>(1, (128ULL * 1024 * 1024) /
      (static_cast<std::size_t>(count) * 42 * width));
  return std::min<std::size_t>(height, rows) * width;
}

// This workspace owns only one current master group. The common input-cache
// implementation owns the transfer stream/pinned slots and immutable pixels;
// master-specific flat locations remain CUDA scalars, not II statistics.
class MasterResidentInput {
 public:
  MasterResidentInput(int count, int width, int height, bool flat, bool precalibrated,
      const float* bias, const float* dark, std::size_t budget)
      : count_(count), width_(width), height_(height), flat_(flat), precalibrated_(precalibrated),
        has_bias_(bias != nullptr), has_dark_(dark != nullptr) {
    const auto pixels = static_cast<std::size_t>(width) * height;
    if (pixels > std::numeric_limits<std::size_t>::max() / 64)
      throw std::overflow_error("resident master statistics capacity overflow");
    const auto tile = resident_tile_pixels(count, width, height);
    const auto workspace = tile * (static_cast<std::size_t>(count) * 42 + 16) + count * 64;
    // Includes full-frame location sorting, immutable prepared masters, and
    // transient extended-flat calibration while the next frame is produced.
    cache_ = std::make_shared<WbppFinalInputCache>(count, width, height, workspace,
        pixels * (flat ? 64 : 32), budget, std::size_t(8) << 30, 16 * 1024 * 1024);
    device_id_ = cache_->info().device_id;
    if (!cache_->info().enabled) return;
    WbppCudaDeviceGuard guard(device_id_);
    try {
      locations_ = std::make_unique<DeviceBuffer<double>>(count);
      counts_ = std::make_unique<DeviceBuffer<std::uint64_t>>(count);
      checked(cudaMemset(locations_->get(), 0, count * sizeof(double)), "clear cached flat locations");
      checked(cudaMemset(counts_->get(), 0, count * sizeof(std::uint64_t)), "clear cached flat counts");
      if (bias) { bias_ = std::make_unique<DeviceBuffer<float>>(pixels); bias_->upload(bias); }
      if (dark) { dark_ = std::make_unique<DeviceBuffer<float>>(pixels); dark_->upload(dark); }
      glass_wbpp_master_validate(bias_pointer(), pixels);
      glass_wbpp_master_validate(dark_pointer(), pixels);
      if (flat) frame_ = std::make_unique<DeviceBuffer<float>>(pixels);
    } catch (...) { close_unlocked(); throw; }
  }
  ~MasterResidentInput() { close(); }
  std::unique_lock<std::mutex> lease() { return std::unique_lock<std::mutex>(mutex_); }
  void enqueue(int index, const float* image, int width, int height) {
    auto lock = lease(); WbppCudaDeviceGuard guard(device_id_);
    if (closed_ || !cache_->info().enabled || index != next_ || width != width_ || height != height_)
      throw std::invalid_argument("master cache requires each frame once in original group order");
    try {
      if (flat_) {
        frame_->upload(image);
        glass_wbpp_master_location(frame_->get(), bias_pointer(), dark_pointer(),
            static_cast<std::size_t>(width_) * height_, !precalibrated_, locations_->get(), counts_->get(), index);
      }
      cache_->enqueue_frame(index, image, width, height); ++next_;
    } catch (...) { close_unlocked(); throw; }
  }
  void seal() {
    auto lock = lease(); WbppCudaDeviceGuard guard(device_id_);
    if (closed_) throw std::runtime_error("master input workspace is closed");
    cache_->seal(); frame_.reset();
  }
  void require_ready(bool flat, bool precalibrated) const {
    const auto status = cache_->info();
    if (closed_ || !status.enabled || !status.sealed || status.uploaded_frames != count_)
      throw std::runtime_error("master input workspace is incomplete or closed");
    if (flat != flat_ || precalibrated != precalibrated_)
      throw std::invalid_argument("master input workspace calibration mode differs");
  }
  void copy_statistics(double* locations, std::uint64_t* counts) const {
    checked(cudaMemcpy(locations, locations_->get(), count_ * sizeof(double), cudaMemcpyDeviceToDevice), "cached master locations");
    checked(cudaMemcpy(counts, counts_->get(), count_ * sizeof(std::uint64_t), cudaMemcpyDeviceToDevice), "cached master location counts");
  }
  void copy_tile(float* output, std::size_t start, std::size_t size) {
    if (start % width_ || size % width_) throw std::invalid_argument("cached master tiles require complete rows");
    cache_->copy_tile(output, count_, width_, height_, static_cast<int>(start / width_), static_cast<int>(size / width_));
  }
  WbppFinalInputCacheInfo info() const { std::lock_guard<std::mutex> lock(mutex_); return cache_->info(); }
  void close() noexcept { std::lock_guard<std::mutex> lock(mutex_); close_unlocked(); }
  int count() const { return count_; } int width() const { return width_; } int height() const { return height_; }
  int device_id() const { return device_id_; }
  bool has_bias() const { return has_bias_; } bool has_dark() const { return has_dark_; }
  float* bias_pointer() const { return bias_ ? bias_->get() : nullptr; }
  float* dark_pointer() const { return dark_ ? dark_->get() : nullptr; }
 private:
  void close_unlocked() noexcept {
    if (closed_) return;
    WbppCudaDeviceGuardNoThrow guard(device_id_);
    if (guard.ready()) {
      // Default-stream location/tile consumers must finish before their
      // master-specific scalar and calibration buffers can be released.
      cudaStreamSynchronize(nullptr);
      frame_.reset(); bias_.reset(); dark_.reset(); locations_.reset(); counts_.reset();
    } else {
      frame_.release(); bias_.release(); dark_.release(); locations_.release(); counts_.release();
    }
    if (cache_) cache_->close(); closed_ = true;
  }
  int count_, width_, height_, device_id_ = -1, next_ = 0;
  bool flat_, precalibrated_, has_bias_, has_dark_, closed_ = false;
  mutable std::mutex mutex_;
  std::shared_ptr<WbppFinalInputCache> cache_;
  std::unique_ptr<DeviceBuffer<float>> bias_, dark_, frame_;
  std::unique_ptr<DeviceBuffer<double>> locations_;
  std::unique_ptr<DeviceBuffer<std::uint64_t>> counts_;
};

py::dict build(
    Floats frames, bool flat, py::object bias_object, py::object dark_object,
    int rejection, double sigma_low, double sigma_high, double cutoff, Doubles thresholds) {
  if (frames.ndim() != 3 || frames.shape(0) < 1 || frames.shape(0) > 64 ||
      frames.shape(1) < 1 || frames.shape(2) < 1)
    throw py::value_error("masters require 1..64 nonempty monochrome frames");
  for (double x : {sigma_low, sigma_high, cutoff})
    if (!std::isfinite(x) || x < 0 || x > 100)
      throw py::value_error("master rejection controls must be finite within [0,100]");
  if (cutoff < 1 || rejection < 0 || rejection > 2)
    throw py::value_error("unsupported master rejection settings");
  const int count = static_cast<int>(frames.shape(0));
  if (rejection && count < 3) throw py::value_error("statistical rejection requires at least three frames");
  if (thresholds.ndim() != 1 ||
      (rejection == 2 && (thresholds.size() < 1 || thresholds.size() > count - 2)) ||
      (rejection != 2 && thresholds.size() != 0))
    throw py::value_error("invalid master ESD threshold vector");
  for (py::ssize_t i = 0; i < thresholds.size(); ++i)
    if (!std::isfinite(thresholds.data()[i]) || thresholds.data()[i] < 0)
      throw py::value_error("invalid master ESD critical value");
  auto master = [&](py::object value) {
    if (value.is_none()) return Floats(0);
    if (!flat) throw py::value_error("calibration masters apply only to flat inputs");
    Floats data = value.cast<Floats>();
    if (data.ndim() != 2 || data.shape(0) != frames.shape(1) || data.shape(1) != frames.shape(2))
      throw py::value_error("flat calibration master geometry mismatch");
    return data;
  };
  Floats bias = master(bias_object), dark = master(dark_object);
  Floats output({frames.shape(1), frames.shape(2)});
  py::array_t<std::uint32_t> low({frames.shape(1), frames.shape(2)});
  py::array_t<std::uint32_t> high({frames.shape(1), frames.shape(2)});
  py::array_t<std::uint32_t> coverage({frames.shape(1), frames.shape(2)});
  Doubles locations(count), scales(count);
  py::array_t<std::uint64_t> location_counts(count);
  const auto pixels = static_cast<std::size_t>(output.size());
  {
    py::gil_scoped_release release;
    DeviceBuffer<float> frames_gpu(static_cast<std::size_t>(frames.size()));
    DeviceBuffer<float> bias_gpu(static_cast<std::size_t>(bias.size()));
    DeviceBuffer<float> dark_gpu(static_cast<std::size_t>(dark.size()));
    DeviceBuffer<float> output_gpu(pixels);
    DeviceBuffer<std::uint32_t> low_gpu(pixels), high_gpu(pixels), coverage_gpu(pixels);
    DeviceBuffer<double> locations_gpu(count), scales_gpu(count), thresholds_gpu(thresholds.size());
    DeviceBuffer<std::uint64_t> counts_gpu(count);
    frames_gpu.upload(frames.data()); bias_gpu.upload(bias.data()); dark_gpu.upload(dark.data());
    thresholds_gpu.upload(thresholds.data());
    WbppMasterOptions options{flat, rejection, static_cast<float>(sigma_low),
                             static_cast<float>(sigma_high), static_cast<float>(cutoff)};
    glass_wbpp_build_master(frames_gpu.get(), bias_gpu.get(), dark_gpu.get(), output_gpu.get(),
        low_gpu.get(), high_gpu.get(), coverage_gpu.get(), locations_gpu.get(), scales_gpu.get(),
        counts_gpu.get(), thresholds_gpu.get(), static_cast<int>(thresholds.size()), count, pixels, options);
    output_gpu.download(output.mutable_data()); low_gpu.download(low.mutable_data());
    high_gpu.download(high.mutable_data()); coverage_gpu.download(coverage.mutable_data());
    locations_gpu.download(locations.mutable_data()); scales_gpu.download(scales.mutable_data());
    counts_gpu.download(location_counts.mutable_data());
  }
  py::dict result;
  result["image"] = output;
  result["rejection_low"] = low; result["rejection_high"] = high; result["coverage"] = coverage;
  result["frame_locations"] = locations; result["normalization_scales"] = scales;
  result["location_sample_counts"] = location_counts;
  return result;
}

py::dict build_streamed(py::sequence input, bool flat, bool precalibrated,
    py::object bias_object, py::object dark_object, int combination,
    py::dict controls, Doubles thresholds, py::object flag_storage,
    std::shared_ptr<MasterResidentInput> resident = nullptr) {
  const auto count = resident ? resident->count() : static_cast<int>(py::len(input));
  if (count < 1 || count > 4096) throw py::value_error("masters require 1..4096 frames");
  if (combination < 0 || combination > 3) throw py::value_error("invalid master combination");
  if (precalibrated && (!flat || !bias_object.is_none() || !dark_object.is_none()))
    throw py::value_error("precalibrated requires flats without additional calibration masters");
  if (resident && (py::len(input) || !bias_object.is_none() || !dark_object.is_none()))
    throw py::value_error("resident master workspace already owns its inputs and calibration masters");
  std::vector<Floats> frames;
  frames.reserve(count);
  for (const auto item : input) {
    const auto a = py::cast<py::array>(item);
    if (!a.dtype().is(py::dtype::of<float>()) || !(a.flags() & py::array::c_style))
      throw py::value_error("streamed frames must be contiguous Float32 arrays");
    frames.push_back(py::cast<Floats>(item));
    const auto& frame = frames.back();
    if (frame.ndim() != 2 || frame.shape(0) < 1 || frame.shape(1) < 1 ||
        frame.shape(0) != frames.front().shape(0) || frame.shape(1) != frames.front().shape(1))
      throw py::value_error("streamed frame geometry mismatch");
  }
  const py::ssize_t height = resident ? resident->height() : frames[0].shape(0);
  const py::ssize_t width = resident ? resident->width() : frames[0].shape(1);
  const auto pixels = static_cast<std::size_t>(height) * width;
  auto master = [&](py::object object) {
    if (object.is_none()) return Floats(0);
    if (!flat) throw py::value_error("calibration masters apply only to flat inputs");
    auto image = object.cast<Floats>();
    if (image.ndim() != 2 || image.shape(0) != height || image.shape(1) != width)
      throw py::value_error("flat calibration master geometry mismatch");
    return image;
  };
  const auto bias = master(bias_object), dark = master(dark_object);
  WbppRejectionOptions options;
  const int method = py::cast<int>(controls["rejection"]);
  if (method < 0 || method > 6 || (method && count < 3))
    throw py::value_error("invalid master rejection/count");
  if (method == 5 && count < 5) throw py::value_error("native linear-fit rejection requires at least five frames");
  options.method = static_cast<WbppRejectionMethod>(method);
  auto number = [&](const char* key, double lower, double upper) {
    const double value = py::cast<double>(controls[key]);
    if (!std::isfinite(value) || value < lower || value > upper)
      throw py::value_error(std::string("invalid master parameter ") + key);
    return static_cast<float>(value);
  };
  options.percentile_low = number("percentile_low", 0, 1);
  options.percentile_high = number("percentile_high", 0, 1);
  options.sigma_low = number("sigma_low", 0, 10);
  options.sigma_high = number("sigma_high", 0, 10);
  options.winsorization_cutoff = number("winsorization_cutoff", 1, 100);
  options.linear_fit_low = number("linear_fit_low", 0, 10);
  options.linear_fit_high = number("linear_fit_high", 0, 10);
  options.rcr_limit = number("rcr_limit", 0, 1);
  const bool large_scale = py::cast<bool>(controls["large_scale_rejection"]) && method != 0;
  const int layers = py::cast<int>(controls["large_scale_layers"]);
  const int growth = py::cast<int>(controls["large_scale_growth"]);
  if ((large_scale && !flat) || layers < 1 || layers > 6 || growth < 1 || growth > 20)
    throw py::value_error("invalid flat large-scale settings");
  if (thresholds.ndim() != 1 || thresholds.size() > std::max(0, count - 2) ||
      (method != 1 && thresholds.size())) throw py::value_error("invalid ESD thresholds");
  for (py::ssize_t i = 0; i < thresholds.size(); ++i)
    if (!std::isfinite(thresholds.data()[i]) || thresholds.data()[i] < 0)
      throw py::value_error("invalid ESD threshold value");
  py::array_t<std::uint8_t, py::array::c_style> storage;
  if (large_scale) {
    if (flag_storage.is_none()) throw py::value_error("large-scale masters require mask storage");
    storage = flag_storage.cast<decltype(storage)>();
    if (storage.ndim() != 3 || storage.shape(0) != count || storage.shape(1) != height ||
        storage.shape(2) != width || !storage.writeable())
      throw py::value_error("invalid writable master mask storage");
  }
  Floats output({height, width});
  py::array_t<std::uint32_t> low({height, width}), high({height, width}), coverage({height, width});
  Doubles locations(count), scales(count);
  py::array_t<std::uint64_t> counts(count);
  // Bounded tile allocations: no full host or device stack is constructed.
  const std::size_t tile_size = resident ? resident_tile_pixels(count, static_cast<int>(width), static_cast<int>(height)) :
      std::min(pixels, std::max<std::size_t>(1, (128ULL * 1024 * 1024) / (static_cast<std::size_t>(count) * 42)));
  std::uint64_t large_added = 0;
  {
    py::gil_scoped_release release;
    std::unique_lock<std::mutex> resident_lock;
    std::unique_ptr<WbppCudaDeviceGuard> resident_device;
    if (resident) {
      resident_lock = resident->lease(); resident_device = std::make_unique<WbppCudaDeviceGuard>(resident->device_id());
      resident->require_ready(flat, precalibrated);
    }
    DeviceBuffer<float> bias_gpu(bias.size()), dark_gpu(dark.size());
    bias_gpu.upload(bias.data()); dark_gpu.upload(dark.data());
    glass_wbpp_master_validate(bias_gpu.get(), pixels);
    glass_wbpp_master_validate(dark_gpu.get(), pixels);
    float* bias_pixels = resident ? resident->bias_pointer() : bias_gpu.get();
    float* dark_pixels = resident ? resident->dark_pointer() : dark_gpu.get();
    DeviceBuffer<double> locations_gpu(count), scales_gpu(count), critical_gpu(thresholds.size());
    DeviceBuffer<std::uint64_t> counts_gpu(count);
    checked(cudaMemset(locations_gpu.get(), 0, count * sizeof(double)), "clear master locations");
    checked(cudaMemset(counts_gpu.get(), 0, count * sizeof(std::uint64_t)), "clear master counts");
    if (resident) resident->copy_statistics(locations_gpu.get(), counts_gpu.get());
    else {
      DeviceBuffer<float> frame_gpu(pixels);
      for (int f = 0; f < count; ++f) {
        frame_gpu.upload(frames[f].data());
        if (flat) glass_wbpp_master_location(frame_gpu.get(), bias_gpu.get(), dark_gpu.get(), pixels,
            !precalibrated, locations_gpu.get(), counts_gpu.get(), f);
        else glass_wbpp_master_validate(frame_gpu.get(), pixels);
      }
    }
    glass_wbpp_master_scales(scales_gpu.get(), locations_gpu.get(), count, flat);
    critical_gpu.upload(thresholds.data());
    std::vector<int> iteration_counts(count + 1, 0);
    iteration_counts[count] = static_cast<int>(thresholds.size());
    DeviceBuffer<int> iterations_gpu(count + 1);
    iterations_gpu.upload(iteration_counts.data());
    options.esd_critical_values = critical_gpu.get(); options.esd_iterations = iterations_gpu.get();
    options.esd_table_stride = 0;
    const auto tile_elements = tile_size * count;
    DeviceBuffer<float> tile_gpu(tile_elements), output_gpu(tile_size);
    DeviceBuffer<double> samples_gpu(tile_elements), sorted_gpu(tile_elements), scratch0_gpu(tile_elements), scratch1_gpu(tile_elements);
    DeviceBuffer<int> indices_gpu(tile_elements);
    DeviceBuffer<std::uint8_t> flags_gpu(tile_elements), valid_gpu(tile_elements);
    DeviceBuffer<std::uint32_t> low_gpu(tile_size), high_gpu(tile_size), coverage_gpu(tile_size);
    DeviceBuffer<std::uint64_t> failures_gpu(1);
    checked(cudaMemset(valid_gpu.get(), 1, tile_elements), "initialize master validity");
    WbppRejectionWorkspace workspace{sorted_gpu.get(), indices_gpu.get(), scratch0_gpu.get(),
                                     scratch1_gpu.get(), nullptr, failures_gpu.get()};
    std::vector<float> packed(resident ? 0 : tile_elements);
    std::vector<std::uint8_t> packed_flags(large_scale ? tile_elements : 0);
    auto tile = [&](std::size_t start, bool calculate_rejection, bool combine_output) {
      const auto size = std::min(tile_size, pixels - start);
      if (resident) {
        resident->copy_tile(tile_gpu.get(), start, size);
        if (!flat && calculate_rejection) glass_wbpp_master_validate(tile_gpu.get(), count * size);
      } else {
        for (int f = 0; f < count; ++f)
          std::memcpy(packed.data() + f * size, frames[f].data() + start, size * sizeof(float));
        checked(cudaMemcpy(tile_gpu.get(), packed.data(), count * size * sizeof(float), cudaMemcpyHostToDevice), "upload master tile");
      }
      glass_wbpp_master_prepare(tile_gpu.get(), bias_pixels ? bias_pixels + start : nullptr,
          dark_pixels ? dark_pixels + start : nullptr, samples_gpu.get(), scales_gpu.get(),
          count, size, flat && !precalibrated, calculate_rejection);
      if (calculate_rejection) {
        checked(cudaMemset(failures_gpu.get(), 0, sizeof(std::uint64_t)), "clear master failures");
        if (method == 0) checked(cudaMemset(flags_gpu.get(), 0, count * size), "clear no-rejection master flags");
        else glass_wbpp_reject_launch(samples_gpu.get(), valid_gpu.get(), flags_gpu.get(), count, size, options, workspace);
        std::uint64_t failed = 0; failures_gpu.download(&failed);
        if (failed) throw std::runtime_error("master rejection failed to converge or encountered invalid data");
        if (large_scale) {
          checked(cudaMemcpy(packed_flags.data(), flags_gpu.get(), count * size, cudaMemcpyDeviceToHost), "download master masks");
          for (int f = 0; f < count; ++f)
            std::memcpy(storage.mutable_data() + f * pixels + start, packed_flags.data() + f * size, size);
        }
      } else {
        for (int f = 0; f < count; ++f)
          std::memcpy(packed_flags.data() + f * size, storage.data() + f * pixels + start, size);
        checked(cudaMemcpy(flags_gpu.get(), packed_flags.data(), count * size, cudaMemcpyHostToDevice), "upload expanded masks");
      }
      if (combine_output) {
        glass_wbpp_master_combine(samples_gpu.get(), flags_gpu.get(), scratch0_gpu.get(), output_gpu.get(),
            low_gpu.get(), high_gpu.get(), coverage_gpu.get(), count, size, combination, !large_scale);
        checked(cudaMemcpy(output.mutable_data() + start, output_gpu.get(), size * sizeof(float), cudaMemcpyDeviceToHost), "download master output tile");
        checked(cudaMemcpy(low.mutable_data() + start, low_gpu.get(), size * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "download master low tile");
        checked(cudaMemcpy(high.mutable_data() + start, high_gpu.get(), size * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "download master high tile");
        checked(cudaMemcpy(coverage.mutable_data() + start, coverage_gpu.get(), size * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "download master coverage tile");
      }
    };
    for (std::size_t start = 0; start < pixels; start += tile_size) tile(start, true, !large_scale);
    if (large_scale) {
      DeviceBuffer<std::uint8_t> original(pixels), mask(pixels), expansion(pixels), merged(pixels);
      DeviceBuffer<std::uint64_t> expansion_counts(2);
      for (int f = 0; f < count; ++f) {
        original.upload(storage.data() + f * pixels);
        glass_wbpp_master_high_mask(original.get(), mask.get(), pixels);
        glass_wbpp_large_scale_rejection(mask.get(), expansion.get(), static_cast<int>(width),
            static_cast<int>(height), layers, growth);
        // Count on CUDA; host reads bookkeeping only. Union helper uses two
        // counters (initial population and expanded union population).
        checked(cudaMemset(expansion_counts.get(), 0, 2 * sizeof(std::uint64_t)), "clear expansion counts");
        glass_wbpp_large_scale_union(mask.get(), expansion.get(), merged.get(), pixels, expansion_counts.get());
        std::uint64_t added[2] = {0, 0}; expansion_counts.download(added); large_added += added[1] - added[0];
        glass_wbpp_master_expand_high(original.get(), expansion.get(), pixels);
        original.download(storage.mutable_data() + f * pixels);
      }
      for (std::size_t start = 0; start < pixels; start += tile_size) tile(start, false, true);
    }
    locations_gpu.download(locations.mutable_data()); scales_gpu.download(scales.mutable_data());
    counts_gpu.download(counts.mutable_data());
  }
  py::dict result;
  result["image"] = output; result["rejection_low"] = low; result["rejection_high"] = high;
  result["coverage"] = coverage; result["frame_locations"] = locations;
  result["normalization_scales"] = scales; result["location_sample_counts"] = counts;
  result["tile_pixels"] = tile_size; result["large_scale_added"] = large_added;
  result["resident_input"] = bool(resident);
  return result;
}

template<class T>class AccountedMasterBuffer {
  std::shared_ptr<WbppCalibrationWorkspace> workspace_;T* data_;std::size_t bytes_;
public:
  AccountedMasterBuffer(std::shared_ptr<WbppCalibrationWorkspace> w,std::size_t count)
      :workspace_(std::move(w)),bytes_(count*sizeof(T)){
    auto lock=workspace_->acquire();data_=reinterpret_cast<T*>(workspace_->allocate(bytes_));
  }
  ~AccountedMasterBuffer(){try{auto lock=workspace_->acquire();workspace_->deallocate(reinterpret_cast<char*>(data_),bytes_);}catch(...){}}
  T* get()const{return data_;}
};
using DeviceTensor=std::shared_ptr<WbppDeviceTensor>;
py::dict build_device(py::function provider,int count,int width,int height,bool flat,bool precalibrated,
    DeviceTensor bias,DeviceTensor dark,int combination,py::dict controls,Doubles thresholds,
    DeviceTensor anchor,std::shared_ptr<WbppCalibrationWorkspace> workspace,int requested_rows){
  if(!anchor||count<1||count>4096||width<1||height<1||combination<0||combination>3||requested_rows<1)
    throw py::value_error("invalid device master geometry/combination");
  if(precalibrated&&(!flat||bias||dark))throw py::value_error("precalibrated masters require flats without bias/dark");
  auto validate_master=[&](const DeviceTensor& tensor){if(!tensor)return;
    if(!flat||tensor->spec().dtype!=WbppDeviceDType::F32||tensor->spec().shape!=std::vector<std::int64_t>{height,width}||
        tensor->device_id()!=anchor->device_id()||!anchor->shares_accounting_domain(*tensor))
      throw py::value_error("master device geometry/dtype/job differs");};
  validate_master(bias);validate_master(dark);
  WbppRejectionOptions options;
  const int method=py::cast<int>(controls["rejection"]);
  if(method<0||method>6||(method&&count<3)||(method==5&&count<5))throw py::value_error("invalid device master rejection/count");
  options.method=static_cast<WbppRejectionMethod>(method);
  auto number=[&](const char* key,double lo,double hi){const double x=py::cast<double>(controls[key]);
    if(!std::isfinite(x)||x<lo||x>hi)throw py::value_error(std::string("invalid master parameter ")+key);return static_cast<float>(x);};
  options.percentile_low=number("percentile_low",0,1);options.percentile_high=number("percentile_high",0,1);
  options.sigma_low=number("sigma_low",0,10);options.sigma_high=number("sigma_high",0,10);
  options.winsorization_cutoff=number("winsorization_cutoff",1,100);
  options.linear_fit_low=number("linear_fit_low",0,10);options.linear_fit_high=number("linear_fit_high",0,10);
  options.rcr_limit=number("rcr_limit",0,1);
  const bool large=py::cast<bool>(controls["large_scale_rejection"])&&method!=0;
  const int layers=py::cast<int>(controls["large_scale_layers"]),growth=py::cast<int>(controls["large_scale_growth"]);
  if((large&&!flat)||layers<1||layers>6||growth<1||growth>20)throw py::value_error("invalid device master large-scale controls");
  if(thresholds.ndim()!=1||(method==1&&(thresholds.size()<1||thresholds.size()>count-2))||
      (method!=1&&thresholds.size()))throw py::value_error("invalid device master ESD threshold vector");
  for(py::ssize_t i=0;i<thresholds.size();++i)if(!std::isfinite(thresholds.data()[i])||thresholds.data()[i]<0)
    throw py::value_error("invalid device master ESD critical value");
  const std::size_t pixels=std::size_t(width)*height;
  if(pixels>std::numeric_limits<std::size_t>::max()/std::max<std::size_t>(64,count))throw std::overflow_error("device master capacity overflow");
  const int rows=std::min({height,requested_rows,static_cast<int>(std::max<std::size_t>(1,
      (128ULL*1024*1024)/(std::size_t(count)*42*width)))});
  const std::size_t tile_pixels=std::size_t(rows)*width,elements=tile_pixels*count;
  DeviceTensor output,low,high,coverage;
  Doubles locations(count),scales(count);py::array_t<std::uint64_t> sample_counts(count);
  std::uint64_t large_added=0;std::size_t source_requests=0,large_workspace=0;
  {
    py::gil_scoped_release release;WbppCudaDeviceGuard guard(anchor->device_id());
    if(!workspace)workspace=std::make_shared<WbppCalibrationWorkspace>(anchor);
    if(workspace->device_id()!=anchor->device_id()||!workspace->shares_domain(*anchor))throw std::invalid_argument("master workspace device/job differs");
    auto float_spec=glass_wbpp_tensor_spec(WbppDeviceDType::F32,{height,width});
    auto count_spec=glass_wbpp_tensor_spec(WbppDeviceDType::U32,{height,width});
    output=anchor->allocate_like(float_spec,nullptr);low=anchor->allocate_like(count_spec,nullptr);
    high=anchor->allocate_like(count_spec,nullptr);coverage=anchor->allocate_like(count_spec,nullptr);
    auto* out=static_cast<float*>(output->mutable_data(nullptr));
    auto* lo=static_cast<std::uint32_t*>(low->mutable_data(nullptr));auto* hi=static_cast<std::uint32_t*>(high->mutable_data(nullptr));
    auto* cov=static_cast<std::uint32_t*>(coverage->mutable_data(nullptr));
    WbppDeviceReadLease bias_lease,dark_lease;if(bias)bias_lease=bias->read(nullptr);if(dark)dark_lease=dark->read(nullptr);
    auto* b=static_cast<const float*>(bias_lease.data());auto* d=static_cast<const float*>(dark_lease.data());
    glass_wbpp_master_validate_device(b,pixels,workspace);glass_wbpp_master_validate_device(d,pixels,workspace);
    AccountedMasterBuffer<double> locations_gpu(workspace,count),scales_gpu(workspace,count),critical(workspace,thresholds.size());
    AccountedMasterBuffer<std::uint64_t> counts_gpu(workspace,count),failures(workspace,1);
    AccountedMasterBuffer<int> steps(workspace,count+1);
    checked(cudaMemset(locations_gpu.get(),0,count*sizeof(double)),"clear device master locations");
    checked(cudaMemset(counts_gpu.get(),0,count*sizeof(std::uint64_t)),"clear device master sample counts");
    auto fetch=[&](int frame,int y,int h){
      DeviceTensor source;
      {py::gil_scoped_acquire acquire;source=provider(frame,y,h).cast<DeviceTensor>();}
      checked(cudaSetDevice(anchor->device_id()),"restore master compute device after provider");
      ++source_requests;
      if(!source||source->spec().dtype!=WbppDeviceDType::F32||source->spec().shape.size()!=2||
          source->spec().shape[1]!=width||(source->spec().shape[0]!=height&&source->spec().shape[0]!=h)||
          source->device_id()!=anchor->device_id()||!anchor->shares_accounting_domain(*source))
        throw std::invalid_argument("master provider must return same-job Float32 full plane or requested stripe");
      return source;
    };
    if(flat)for(int frame=0;frame<count;++frame){auto source=fetch(frame,0,height);auto lease=source->read(nullptr);
      glass_wbpp_master_location_device(static_cast<const float*>(lease.data()),b,d,pixels,!precalibrated,
          locations_gpu.get(),counts_gpu.get(),frame,workspace);}
    glass_wbpp_master_scales(scales_gpu.get(),locations_gpu.get(),count,flat);
    if(thresholds.size()){
      checked(cudaMemcpyAsync(critical.get(),thresholds.data(),thresholds.size()*sizeof(double),cudaMemcpyHostToDevice,nullptr),"device master ESD constants");
      anchor->record_transfer_bytes(thresholds.size()*sizeof(double),0,0);
    }
    std::vector<int> iterations(count+1,0);iterations[count]=static_cast<int>(thresholds.size());
    checked(cudaMemcpyAsync(steps.get(),iterations.data(),iterations.size()*sizeof(int),cudaMemcpyHostToDevice,nullptr),"device master ESD populations");
    anchor->record_transfer_bytes(iterations.size()*sizeof(int),0,0);
    options.esd_critical_values=critical.get();options.esd_iterations=steps.get();options.esd_table_stride=0;
    AccountedMasterBuffer<float> raw(workspace,elements);
    AccountedMasterBuffer<double> samples(workspace,elements),ordered(workspace,elements),scratch0(workspace,elements),scratch1(workspace,elements);
    AccountedMasterBuffer<int> indices(workspace,elements);
    AccountedMasterBuffer<std::uint8_t> flags(workspace,elements),valid(workspace,elements),masks(workspace,large?pixels*count:0);
    checked(cudaMemset(valid.get(),1,elements),"initialize device master validity");
    WbppRejectionWorkspace rejection_workspace{ordered.get(),indices.get(),scratch0.get(),scratch1.get(),nullptr,failures.get()};
    auto scalar_read=[&](void* dest,const void* source,std::size_t bytes,const char* label){
      checked(cudaMemcpyAsync(dest,source,bytes,cudaMemcpyDeviceToHost,nullptr),label);anchor->record_transfer_bytes(0,bytes,0);
      checked(cudaStreamSynchronize(nullptr),label);};
    // These group scalars are already complete. Download before the final
    // tile pipeline, so publishing its output need not wait on a late audit.
    scalar_read(locations.mutable_data(),locations_gpu.get(),count*sizeof(double),"device master locations");
    scalar_read(scales.mutable_data(),scales_gpu.get(),count*sizeof(double),"device master scales");
    scalar_read(sample_counts.mutable_data(),counts_gpu.get(),count*sizeof(std::uint64_t),"device master counts");
    auto tile=[&](int y,bool reject,bool combine){
      const int h=std::min(rows,height-y);const std::size_t n=std::size_t(h)*width,start=std::size_t(y)*width;
      for(int frame=0;frame<count;++frame){auto source=fetch(frame,y,h);
        const int origin=source->spec().shape[0]==height?y:0;
        glass_wbpp_tensor_copy_rows(*source,raw.get()+std::size_t(frame)*n,origin,h,nullptr);}
      if(!flat&&reject)glass_wbpp_master_validate_device(raw.get(),count*n,workspace);
      glass_wbpp_master_prepare(raw.get(),b?b+start:nullptr,d?d+start:nullptr,samples.get(),scales_gpu.get(),
          count,n,flat&&!precalibrated,reject);
      if(reject){
        checked(cudaMemset(failures.get(),0,sizeof(std::uint64_t)),"clear device master failures");
        if(method==0)checked(cudaMemset(flags.get(),0,count*n),"clear device master no-rejection flags");
        else glass_wbpp_reject_launch(samples.get(),valid.get(),flags.get(),count,n,options,rejection_workspace);
        std::uint64_t failed=0;scalar_read(&failed,failures.get(),sizeof(failed),"device master rejection status");
        if(failed)throw std::runtime_error("master rejection failed to converge or encountered invalid data");
        if(large){checked(cudaMemcpy2DAsync(masks.get()+start,pixels,flags.get(),n,n,count,cudaMemcpyDeviceToDevice,nullptr),"store device master masks");
          anchor->record_transfer_bytes(0,0,count*n);}
      }else{checked(cudaMemcpy2DAsync(flags.get(),n,masks.get()+start,pixels,n,count,cudaMemcpyDeviceToDevice,nullptr),"gather device master masks");
        anchor->record_transfer_bytes(0,0,count*n);}
      if(combine)glass_wbpp_master_combine(samples.get(),flags.get(),scratch0.get(),out+start,lo+start,hi+start,cov+start,count,n,combination,!large);
    };
    for(int y=0;y<height;y+=rows)tile(y,true,!large);
    if(large){
      AccountedMasterBuffer<std::uint8_t> mask(workspace,pixels),expansion(workspace,pixels),merged(workspace,pixels);
      AccountedMasterBuffer<std::uint64_t> expanded_counts(workspace,2);
      large_workspace=glass_wbpp_large_scale_workspace_bytes(width,height,layers);
      for(int frame=0;frame<count;++frame){auto* original=masks.get()+std::size_t(frame)*pixels;
        glass_wbpp_master_high_mask(original,mask.get(),pixels);
        glass_wbpp_large_scale_rejection_device_workspace(mask.get(),expansion.get(),width,height,layers,growth,*anchor);
        checked(cudaMemset(expanded_counts.get(),0,2*sizeof(std::uint64_t)),"clear device master expansion counts");
        glass_wbpp_large_scale_union(mask.get(),expansion.get(),merged.get(),pixels,expanded_counts.get());
        std::uint64_t counts[2]={};scalar_read(counts,expanded_counts.get(),sizeof(counts),"device master expansion counts");
        large_added+=counts[1]-counts[0];glass_wbpp_master_expand_high(original,expansion.get(),pixels);
      }
      for(int y=0;y<height;y+=rows)tile(y,false,true);
    }
    output->publish(nullptr);low->publish(nullptr);high->publish(nullptr);coverage->publish(nullptr);
  }
  py::dict result;result["image"]=output;result["rejection_low"]=low;result["rejection_high"]=high;result["coverage"]=coverage;
  result["frame_locations"]=locations;result["normalization_scales"]=scales;result["location_sample_counts"]=sample_counts;
  result["tile_pixels"]=tile_pixels;result["provider_calls"]=source_requests;result["large_scale_added"]=large_added;
  result["large_scale_workspace_bound_bytes"]=large_workspace;
  result["workspace_reserved_bytes"]=workspace->reserved_bytes();result["workspace_peak_used_bytes"]=workspace->peak_used_bytes();
  result["output_bytes"]=pixels*16;result["whole_image_h2d_bytes"]=0;result["whole_image_d2h_bytes"]=0;
  result["workspace"]=workspace;
  return result;
}
}  // namespace

void glass_wbpp_register_masters(py::module_& module) {
  module.def("masters_build", &build, py::arg("frames"), py::arg("flat"),
      py::arg("master_bias"), py::arg("master_dark"), py::arg("rejection"),
      py::arg("sigma_low"), py::arg("sigma_high"), py::arg("winsorization_cutoff"),
      py::arg("esd_thresholds"));
  module.attr("cuda_masters") = true;
  module.attr("cuda_masters_extended") = true;
  py::class_<MasterResidentInput, std::shared_ptr<MasterResidentInput>>(module, "MasterResidentInput")
      .def("enqueue_frame", [](MasterResidentInput& workspace, int frame, Floats image) {
        if (image.ndim() != 2 || image.shape(0) != workspace.height() || image.shape(1) != workspace.width())
          throw py::value_error("master cached frame geometry mismatch");
        py::gil_scoped_release release;
        workspace.enqueue(frame, image.data(), static_cast<int>(image.shape(1)), static_cast<int>(image.shape(0)));
      })
      .def("seal", &MasterResidentInput::seal, py::call_guard<py::gil_scoped_release>())
      .def("close", &MasterResidentInput::close, py::call_guard<py::gil_scoped_release>())
      .def("info", [](const MasterResidentInput& workspace) {
        WbppFinalInputCacheInfo info;
        { py::gil_scoped_release release; info = workspace.info(); }
        py::dict out;
        out["enabled"] = info.enabled; out["closed"] = info.closed; out["sealed"] = info.sealed;
        out["frames"] = info.frames; out["width"] = info.width; out["height"] = info.height;
        out["device_bytes"] = info.device_bytes; out["pinned_bytes"] = info.pinned_bytes;
        out["uploaded_frames"] = info.uploaded_frames; out["requested_bytes"] = info.requested_bytes;
        out["workspace_reserve_bytes"] = info.workspace_reserve_bytes;
        out["statistics_reserve_bytes"] = info.statistics_reserve_bytes;
        out["safety_reserve_bytes"] = info.safety_reserve_bytes; out["budget_bytes"] = info.budget_bytes;
        out["fallback_reason"] = info.fallback_reason;
        out["flat_location_estimator"] = "original_master_cuda_location";
        out["master_bias"] = workspace.has_bias(); out["master_dark"] = workspace.has_dark();
        return out;
      });
  module.def("create_master_input_workspace", [](int frames, int width, int height, bool flat,
      bool precalibrated, py::object bias_object, py::object dark_object, py::object budget) {
    if (frames < 3 || frames > 4096 || width < 1 || height < 1)
      throw py::value_error("resident master workspace requires 3..4096 nonempty frames");
    if (precalibrated && (!flat || !bias_object.is_none() || !dark_object.is_none()))
      throw py::value_error("precalibrated workspace requires flat inputs without calibration masters");
    auto master = [&](py::object object) {
      if (object.is_none()) return Floats(0);
      if (!flat) throw py::value_error("calibration masters apply only to flats");
      auto value = object.cast<Floats>();
      if (value.ndim() != 2 || value.shape(0) != height || value.shape(1) != width)
        throw py::value_error("resident master calibration geometry mismatch");
      return value;
    };
    auto bias = master(bias_object), dark = master(dark_object);
    const auto limit = budget.is_none() ? std::numeric_limits<std::size_t>::max() : budget.cast<std::size_t>();
    py::gil_scoped_release release;
    return std::make_shared<MasterResidentInput>(frames, width, height, flat, precalibrated,
        bias.size() ? bias.data() : nullptr, dark.size() ? dark.data() : nullptr, limit);
  }, py::arg("frames"), py::arg("width"), py::arg("height"), py::arg("flat"), py::arg("precalibrated"),
     py::arg("master_bias") = py::none(), py::arg("master_dark") = py::none(), py::arg("budget_bytes") = py::none());
  module.def("masters_build_streamed", &build_streamed, py::arg("frames"), py::arg("flat"),
      py::arg("precalibrated"), py::arg("master_bias"), py::arg("master_dark"),
      py::arg("combination"), py::arg("controls"), py::arg("esd_thresholds"),
      py::arg("flag_storage") = py::none(), py::arg("resident_workspace") = py::none());
  module.attr("cuda_masters_resident_input") = true;
  module.def("masters_build_device",&build_device,py::arg("provider"),py::arg("frames"),py::arg("width"),py::arg("height"),
      py::arg("flat"),py::arg("precalibrated"),py::arg("master_bias"),py::arg("master_dark"),py::arg("combination"),
      py::arg("controls"),py::arg("esd_thresholds"),py::arg("anchor"),py::arg("workspace")=nullptr,py::arg("tile_rows")=64);
  module.attr("cuda_masters_device")=true;
}
