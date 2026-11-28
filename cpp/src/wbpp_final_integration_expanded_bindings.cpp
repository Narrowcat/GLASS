#include "wbpp_measurement_workspace.hpp"
#include <memory>
#include "wbpp_final_integration_expanded.hpp"
#include "wbpp_final_input_cache.hpp"
#include "wbpp_cuda_device_guard.hpp"
#include "wbpp_device_tensor.hpp"
#include "wbpp_large_scale_rejection.hpp"
#include "wbpp_parity.hpp"

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {
using F32 = py::array_t<float, py::array::c_style | py::array::forcecast>;
using F64 = py::array_t<double, py::array::c_style | py::array::forcecast>;
using I32 = py::array_t<int, py::array::c_style | py::array::forcecast>;
using U8 = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
void check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
template<class T> struct Device {
  T* p = nullptr;
  std::shared_ptr<WbppDeviceTensor> tensor;
  std::size_t count = 0;
  Device() = default;
  explicit Device(std::size_t n, WbppJobTransferContext* context = nullptr) { allocate(n, context); }
  void allocate(std::size_t n, WbppJobTransferContext* context = nullptr) {
    if (p) throw std::logic_error("device buffer is already allocated");
    if (!n || n > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::overflow_error("invalid device allocation count");
    if (context) {
      tensor = context->allocate(glass_wbpp_tensor_spec(WbppDeviceDType::U8,
          {static_cast<std::int64_t>(n * sizeof(T))}), nullptr);
      p = static_cast<T*>(tensor->mutable_data(nullptr));
    } else check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
    count = n;
  }
  void release() noexcept { if (tensor) tensor.reset(); else if (p) cudaFree(p); p = nullptr; count = 0; }
  ~Device() { release(); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  Device(Device&& other) noexcept : p(std::exchange(other.p, nullptr)), tensor(std::move(other.tensor)), count(std::exchange(other.count, 0)) {}
  void upload(const T* source, std::size_t n) {
    if (n > count) throw std::out_of_range("device upload exceeds workspace capacity");
    check(cudaMemcpy(p, source, n * sizeof(T), cudaMemcpyHostToDevice));
    if (tensor) tensor->record_transfer_bytes(n * sizeof(T), 0, 0);
  }
  void upload(const T* source) { upload(source, count); }
  void download(T* target, std::size_t n) const {
    if (n > count) throw std::out_of_range("device download exceeds workspace capacity");
    check(cudaMemcpy(target, p, n * sizeof(T), cudaMemcpyDeviceToHost));
    if (tensor) tensor->record_transfer_bytes(0, n * sizeof(T), 0);
  }
  void download(T* target) const { download(target, count); }
  void zero(std::size_t n) {
    if (n > count) throw std::out_of_range("device reset exceeds workspace capacity");
    check(cudaMemset(p, 0, n * sizeof(T)));
  }
  void zero() { zero(count); }
};
template<class T> T get(const py::dict& options, const char* key, T fallback) {
  return options.contains(key) ? py::cast<T>(options[key]) : fallback;
}
int dimension(py::ssize_t value) {
  if (value < 1 || value > std::numeric_limits<int>::max()) throw py::value_error("invalid image dimension");
  return static_cast<int>(value);
}
void copy(const double* source, double* target, std::size_t count, const WbppDeviceTensor* accounting = nullptr) {
  check(cudaMemcpy(target, source, count * sizeof(double), cudaMemcpyDeviceToDevice));
  if (accounting) accounting->record_transfer_bytes(0, 0, count * sizeof(double));
}

struct Model {
  F64 scaling, offset;
  std::shared_ptr<WbppDeviceTensor> scaling_device, offset_device;
  int width = 0, height = 0;
  double bias = 0, scale = 1, target = 0, reference = 0;
  bool identity = true;
};
void parse_grid(py::handle value, F64& host, std::shared_ptr<WbppDeviceTensor>& device, int& width, int& height) {
  if (py::isinstance<WbppDeviceTensor>(value)) {
    device = py::cast<std::shared_ptr<WbppDeviceTensor>>(value);
    const auto& s = device->spec();
    if (!device->published() || (s.dtype != WbppDeviceDType::F32 && s.dtype != WbppDeviceDType::F64) ||
        (s.shape.size() != 2 && (s.shape.size() != 3 || s.shape[0] != 1)))
      throw py::value_error("LN device grid must be published mono Float32/Float64");
    height = dimension(s.shape[s.shape.size() - 2]); width = dimension(s.shape.back());
  } else {
    host = py::cast<F64>(value);
    if (host.ndim() != 2) throw py::value_error("LN grid geometry mismatch");
    height = dimension(host.shape(0)); width = dimension(host.shape(1));
    for (py::ssize_t i = 0; i < host.size(); ++i)
      if (!std::isfinite(host.data()[i])) throw py::value_error("nonfinite LN coefficients");
  }
}
struct Configuration {
  int frames, width, reference_height, maximum_rows;
  int combination, output_normalization, rejection_normalization, method;
  bool weighted, return_masks, pedestal_dn16, uses_statistics, has_pedestals, async_staging;
  std::size_t capacity_pixels, capacity_samples;
  WbppRejectionOptions rejection;
  F64 weights, thresholds, statistics, pedestals;
  I32 iterations;
  std::vector<Model> coefficients;
};
std::size_t product(std::size_t a, std::size_t b) {
  if (a && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::overflow_error("integration workspace capacity overflow");
  return a * b;
}

Configuration configuration(py::list models, F64 weights, F64 thresholds, I32 iterations,
                            int width, int reference_height, int maximum_rows, py::dict options,
                            py::object statistics_object, py::object pedestals_object) {
  if (weights.ndim() != 1 || thresholds.ndim() != 2 || iterations.ndim() != 1)
    throw py::value_error("expanded integration requires frame-major samples and metadata tables");
  Configuration result;
  const int frames = dimension(weights.size());
  result.frames = frames;
  result.width = dimension(width); result.reference_height = dimension(reference_height);
  result.maximum_rows = dimension(maximum_rows);
  if (maximum_rows > reference_height) throw py::value_error("workspace tile exceeds reference geometry");
  result.capacity_pixels = product(static_cast<std::size_t>(width), maximum_rows);
  result.capacity_samples = product(static_cast<std::size_t>(frames), result.capacity_pixels);
  if (frames < 3 || frames > 4096 || weights.size() != frames || py::len(models) != frames ||
      thresholds.shape(0) != frames + 1 || iterations.size() != frames + 1)
    throw py::value_error("expanded integration requires 3..4096 matching frame records");
  const int combination = result.combination = get(options, "combination", 0);
  const int output_normalization = result.output_normalization = get(options, "output_normalization", 0);
  const int rejection_normalization = result.rejection_normalization = get(options, "rejection_normalization", 0);
  const int method = result.method = get(options, "rejection", 1);
  if (combination < 0 || combination > 3 || output_normalization < 0 || output_normalization > 2 ||
      rejection_normalization < 0 || rejection_normalization > 2 || method < 0 || method > 6)
    throw py::value_error("unsupported expanded integration enum");
  result.weighted = get(options, "weighted", true);
  result.return_masks = get(options, "return_rejection_masks", false);
  result.async_staging = get(options, "async_staging", false);
  result.pedestal_dn16 = get(options, "pedestal_dn16", false);
  WbppRejectionOptions& rejection = result.rejection;
  rejection.method = static_cast<WbppRejectionMethod>(method);
  rejection.clip_low = get(options, "clip_low", true); rejection.clip_high = get(options, "clip_high", true);
  rejection.percentile_low = get(options, "percentile_low", .2f); rejection.percentile_high = get(options, "percentile_high", .1f);
  rejection.sigma_low = get(options, "sigma_low", 4.f); rejection.sigma_high = get(options, "sigma_high", 3.f);
  rejection.linear_fit_low = get(options, "linear_fit_low", 5.f); rejection.linear_fit_high = get(options, "linear_fit_high", 4.f);
  rejection.rcr_limit = get(options, "rcr_limit", .1f);
  rejection.esd_table_stride = dimension(thresholds.shape(1));
  for (float value : {rejection.percentile_low, rejection.percentile_high, rejection.sigma_low,
                     rejection.sigma_high, rejection.linear_fit_low, rejection.linear_fit_high, rejection.rcr_limit})
    if (!std::isfinite(value) || value < 0) throw py::value_error("invalid expanded rejection threshold");
  for (int i = 0; i < frames; ++i)
    if (!std::isfinite(weights.data()[i]) || weights.data()[i] <= 0) throw py::value_error("invalid selected integration weight");
  for (int n = 0; n <= frames; ++n) {
    const int k = iterations.data()[n];
    if (k < 0 || k > rejection.esd_table_stride || k > (n < 3 ? 0 : n - 2)) throw py::value_error("invalid ESD iteration table");
    for (int j = 0; j < k; ++j) {
      const double v = thresholds.data()[static_cast<std::size_t>(n) * rejection.esd_table_stride + j];
      if (!std::isfinite(v) || v < 0) throw py::value_error("invalid ESD critical value");
    }
  }
  const bool uses_statistics = result.uses_statistics = output_normalization == 1 || rejection_normalization == 1;
  F64& statistics = result.statistics;
  if (uses_statistics) {
    if (statistics_object.is_none()) throw py::value_error("global normalization requires image statistics");
    statistics = statistics_object.cast<F64>();
    if (statistics.ndim() != 2 || statistics.shape(0) != frames || statistics.shape(1) != 6)
      throw py::value_error("normalization statistics require [frames,6]");
    for (int i = 0; i < frames; ++i) {
      const double* s = statistics.data() + i * 6;
      for (int j = 0; j < 6; ++j) if (!std::isfinite(s[j])) throw py::value_error("nonfinite global normalization statistics");
      if (!(s[3] > 0 && s[4] > 0)) throw py::value_error("global normalization requires positive BWMV scales");
    }
  }
  F64& pedestals = result.pedestals;
  result.has_pedestals = !pedestals_object.is_none();
  if (result.has_pedestals) {
    pedestals = pedestals_object.cast<F64>();
    if (pedestals.ndim() != 1 || pedestals.size() != frames) throw py::value_error("pedestal count mismatch");
    for (int i = 0; i < frames; ++i)
      if (!std::isfinite(pedestals.data()[i]) || pedestals.data()[i] < 0) throw py::value_error("invalid normalized pedestal");
  }
  if (output_normalization == 0 || rejection_normalization == 0) for (const auto& item : models) {
    Model m;
    if (!item.is_none()) {
      const py::dict d = py::cast<py::dict>(item);
      int offset_width, offset_height;
      parse_grid(d["scaling"], m.scaling, m.scaling_device, m.width, m.height);
      parse_grid(d["offset"], m.offset, m.offset_device, offset_width, offset_height);
      if (m.width != offset_width || m.height != offset_height) throw py::value_error("LN grid geometry mismatch");
      m.bias = py::cast<double>(d["bias"]); m.scale = py::cast<double>(d["global_scale"]);
      m.target = py::cast<double>(d["global_target"]); m.reference = py::cast<double>(d["global_reference"]);
      for (double value : {m.bias, m.scale, m.target, m.reference})
        if (!std::isfinite(value)) throw py::value_error("nonfinite LN scalar");
      m.identity = false;
    }
    result.coefficients.push_back(std::move(m));
  }
  result.weights = std::move(weights); result.thresholds = std::move(thresholds);
  result.iterations = std::move(iterations);
  return result;
}

struct DeviceModel { Device<double> scaling, offset; };
struct Buffers {
  WbppJobTransferContext* context;
  Device<float> raw, raw_next, out, lo, hi, slopes;
  Device<double> clipped, normalized, reject_values, sorted, work0, work1;
  Device<double> weights, thresholds, statistics, pedestals;
  Device<std::uint8_t> valid, rejected, masks;
  Device<int> indices, iterations;
  Device<std::uint32_t> coverage;
  Device<WbppFinalCounts> counts;
  std::vector<DeviceModel> models;
  std::size_t allocated_bytes = 0, allocation_count = 0, coefficient_uploads = 0;

  template<class T> void allocate(Device<T>& buffer, std::size_t count) {
    if (!count) return;
    buffer.allocate(count, context);
    allocated_bytes += count * sizeof(T); ++allocation_count;
  }
  explicit Buffers(const Configuration& c, WbppJobTransferContext* transfer = nullptr) : context(transfer) {
    const auto n = c.capacity_samples, p = c.capacity_pixels;
    allocate(raw, n); allocate(out, p); allocate(lo, p); allocate(hi, p); allocate(slopes, p);
    if (c.async_staging) allocate(raw_next, n);
    allocate(clipped, n); allocate(normalized, n); allocate(reject_values, n); allocate(sorted, n);
    // ESD, percentile, sigma and no-rejection do not use these work matrices.
    if (c.method == 3 || c.method == 5 || c.method == 6) { allocate(work0, n); allocate(work1, n); }
    allocate(weights, c.frames); allocate(thresholds, c.thresholds.size()); allocate(iterations, c.iterations.size());
    if (c.uses_statistics) allocate(statistics, static_cast<std::size_t>(c.frames) * 6);
    if (c.has_pedestals) allocate(pedestals, c.frames);
    allocate(valid, n); allocate(rejected, n);
    // Overrides also need this buffer, so reserve it even without output maps.
    allocate(masks, n); allocate(indices, n); allocate(coverage, p); allocate(counts, 1);
    weights.upload(c.weights.data()); thresholds.upload(c.thresholds.data()); iterations.upload(c.iterations.data());
    if (c.uses_statistics) statistics.upload(c.statistics.data());
    if (c.has_pedestals) pedestals.upload(c.pedestals.data());
    models.reserve(c.coefficients.size());
    counts.zero();
    for (const auto& coefficient : c.coefficients) {
      models.emplace_back();
      if (coefficient.identity) continue;
      auto& model = models.back();
      const auto size = static_cast<std::size_t>(coefficient.width) * coefficient.height;
      allocate(model.scaling, size); allocate(model.offset, size);
      auto load = [&](Device<double>& target, const F64& host, const std::shared_ptr<WbppDeviceTensor>& source) {
        if (source) {
          int current; check(cudaGetDevice(&current));
          if (source->device_id() != current) throw std::invalid_argument("LN grid belongs to a different CUDA device");
          if (context && !context->owns(*source)) throw std::invalid_argument("LN grid belongs to a different job accounting domain");
          auto lease = source->read(nullptr);
          glass_wbpp_final_copy_coefficients(lease.data(), target.p, size,
              source->spec().dtype == WbppDeviceDType::F32, &counts.p->invalid_input);
        } else { target.upload(host.data()); ++coefficient_uploads; }
      };
      load(model.scaling, coefficient.scaling, coefficient.scaling_device);
      load(model.offset, coefficient.offset, coefficient.offset_device);
    }
    WbppFinalCounts validation{};
    counts.download(&validation);
    if (validation.invalid_input) throw std::invalid_argument("nonfinite LN coefficients");
  }
};

class IntegrationWorkspace {
  Configuration config_;
  std::unique_ptr<Buffers> buffers_;
  std::mutex mutex_;
  int device_id_ = -1;
  std::size_t tile_calls_ = 0;
  std::shared_ptr<WbppJobTransferContext> transfer_context_;
  bool staging_ = false, staging_override_ = false, masks_ready_ = false;
  int staging_y_ = 0, staging_rows_ = 0, completed_rows_ = 0;
  std::vector<bool> staged_frames_, staged_masks_;
  // Back-buffer staging: feeder threads fill raw_next while a tile runs on raw.
  // next_mutex_ guards the next_* state. buffer_use_ is held shared by a stage
  // in flight and exclusively to release buffers, so a failed tile waits for it.
  std::mutex next_mutex_;
  std::shared_mutex buffer_use_;
  bool next_open_ = false;
  int next_y_ = 0, next_rows_ = 0;
  std::vector<char> next_frames_;
  std::size_t next_remaining_ = 0;
  void release_buffers() noexcept {
    std::unique_lock<std::shared_mutex> use(buffer_use_);
    if (!buffers_) return;
    WbppCudaDeviceGuardNoThrow device_guard(device_id_);
    if (device_guard.ready()) buffers_.reset();
    else (void)buffers_.release(); // No safe wrong-device destruction on a failed CUDA runtime.
  }
  std::unique_lock<std::mutex> lock() {
    std::unique_lock<std::mutex> guard(mutex_, std::defer_lock);
    // Waiting while holding the GIL would deadlock an executing tile when it
    // needs to reacquire the GIL to return. This also serializes public callers.
    { py::gil_scoped_release release; guard.lock(); }
    return guard;
  }
public:
  IntegrationWorkspace(py::list models, F64 weights, F64 thresholds, I32 iterations,
                       int width, int reference_height, int maximum_rows, py::dict options,
                       py::object statistics, py::object pedestals,
                       std::shared_ptr<WbppJobTransferContext> context = nullptr)
      : config_(configuration(models, weights, thresholds, iterations, width, reference_height,
                              maximum_rows, options, statistics, pedestals)), transfer_context_(context) {
    py::gil_scoped_release release;
    if (context) device_id_ = context->info().device_id;
    else check(cudaGetDevice(&device_id_));
    WbppCudaDeviceGuard device_guard(device_id_);
    buffers_ = std::make_unique<Buffers>(config_, context.get());
    for (auto& model : config_.coefficients) {
      model.scaling_device.reset(); model.offset_device.reset();
    }
  }
  ~IntegrationWorkspace() { release_buffers(); }
  void close() {
    auto guard = lock();
    py::gil_scoped_release release;
    release_buffers();
  }
  py::dict info() {
    auto guard = lock();
    py::dict result;
    result["closed"] = !buffers_; result["tile_calls"] = tile_calls_;
    result["device_id"] = device_id_;
    result["frames"] = config_.frames; result["width"] = config_.width;
    result["maximum_tile_rows"] = config_.maximum_rows;
    result["allocated_bytes"] = buffers_ ? buffers_->allocated_bytes : 0;
    result["allocation_count"] = buffers_ ? buffers_->allocation_count : 0;
    result["coefficient_uploads"] = buffers_ ? buffers_->coefficient_uploads : 0;
    result["rejection_scratch_buffers"] = buffers_ && buffers_->work0.p ? 2 : 0;
    result["async_staging"] = config_.async_staging;
    return result;
  }
  py::dict tile_impl(py::object samples_object, py::object origin_object, py::object override_object,
                    const std::shared_ptr<WbppFinalInputCache>& cache, py::object cached_height,
                    bool staged = false, py::dict destinations = py::dict(), py::list mask_destinations = py::list()) {
    auto guard = lock();
    try {
      if (!buffers_) throw std::runtime_error("integration workspace is closed or invalid");
      if (staged != staging_) throw std::runtime_error("integration tile staging protocol mismatch");
      if (staged && (std::find(staged_frames_.begin(), staged_frames_.end(), false) != staged_frames_.end() ||
          std::find(staged_masks_.begin(), staged_masks_.end(), false) != staged_masks_.end()))
        throw std::runtime_error("integration staged population is incomplete");
      const int origin_y = staged ? staging_y_ : py::cast<int>(origin_object);
      const auto& c = config_;
      F32 samples;
      int height;
      if (staged) height = staging_rows_;
      else if (cache) height = dimension(py::cast<int>(cached_height));
      else {
        samples = samples_object.cast<F32>();
        if (samples.ndim() != 3 || samples.shape(0) != c.frames || samples.shape(2) != c.width)
          throw py::value_error("integration tile does not match workspace frame/width geometry");
        height = dimension(samples.shape(1));
      }
      if (height > c.maximum_rows || origin_y < 0 || origin_y > c.reference_height - height)
        throw py::value_error("integration tile lies outside workspace capacity or reference geometry");
      const auto pixels = static_cast<std::size_t>(height) * c.width;
      const auto count = static_cast<std::size_t>(c.frames) * pixels;
      U8 override;
      const bool double_output = staged ? staging_override_ : !override_object.is_none();
      if (double_output && !staged) {
        override = override_object.cast<U8>();
        if (override.ndim() != 3 || override.shape(0) != c.frames ||
            override.shape(1) != height || override.shape(2) != c.width)
          throw py::value_error("rejection override geometry mismatch");
      }
      const auto host_shape = staged ? std::vector<py::ssize_t>{0} : std::vector<py::ssize_t>{height, c.width};
      F32 output(host_shape), low(host_shape), high(host_shape), slope(host_shape);
      py::array_t<std::uint32_t> coverage(host_shape);
      U8 masks(c.return_masks && !staged ? std::vector<py::ssize_t>{c.frames, height, c.width} : std::vector<py::ssize_t>{0});
      std::vector<std::pair<std::string, std::shared_ptr<WbppDeviceTensor>>> targets;
      std::vector<std::shared_ptr<WbppDeviceTensor>> mask_targets;
      auto validate_target = [&](const std::shared_ptr<WbppDeviceTensor>& tensor, WbppDeviceDType dtype) {
        if (tensor->published() || tensor->device_id() != device_id_ || tensor->spec().dtype != dtype ||
            tensor->spec().shape != std::vector<std::int64_t>{c.reference_height, c.width})
          throw py::value_error("integration destination must be an unpublished same-device full plane");
        if (transfer_context_ && !transfer_context_->owns(*tensor)) throw py::value_error("integration destination belongs to a different job");
      };
      for (auto item : destinations) {
        auto name = py::cast<std::string>(item.first);
        if (name != "pixels" && name != "coverage" && name != "rejection_low" && name != "rejection_high" && name != "slope")
          throw py::value_error("unknown integration output destination");
        auto tensor = py::cast<std::shared_ptr<WbppDeviceTensor>>(item.second);
        validate_target(tensor, name == "coverage" ? WbppDeviceDType::U32 : WbppDeviceDType::F32);
        targets.emplace_back(name, std::move(tensor));
      }
      if (py::len(mask_destinations) && py::len(mask_destinations) != c.frames)
        throw py::value_error("integration mask destinations must match active frames");
      for (auto item : mask_destinations) {
        auto tensor = item.is_none() ? nullptr : py::cast<std::shared_ptr<WbppDeviceTensor>>(item);
        if (tensor) validate_target(tensor, WbppDeviceDType::U8);
        mask_targets.push_back(std::move(tensor));
      }
      if (!mask_targets.empty() && !c.return_masks) throw py::value_error("mask destinations require rejection-mask output");
      WbppFinalCounts counts{};
      float minimum, maximum;
      {
        py::gil_scoped_release release;
        WbppCudaDeviceGuard device_guard(device_id_);
        if (cache && cache->info().device_id != device_id_)
          throw std::invalid_argument("input cache and integration workspace belong to different CUDA devices");
        auto& b = *buffers_;
        // Every index below is based on ACTIVE pixels, never buffer capacity.
        // Kernels overwrite valid and the full active normalized population.
        // Reset flags explicitly so overrides/empty populations and partial
        // tiles cannot inherit a rejection or counter from an earlier tile.
        b.counts.zero(); b.slopes.zero(pixels); b.rejected.zero(count);
        if (cache) cache->copy_tile(b.raw.p, c.frames, c.width, c.reference_height, origin_y, height);
        else if (!staged) b.raw.upload(samples.data(), count);
        glass_wbpp_final_prepare_expanded(b.raw.p, b.clipped.p, b.valid.p,
            c.has_pedestals ? b.pedestals.p : nullptr, c.frames, pixels, b.counts.p, c.pedestal_dn16);
        auto local = [&](double* destination, bool keep_double) {
          for (int frame = 0; frame < c.frames; ++frame) {
            const auto& model = c.coefficients[frame];
            const double* source = b.clipped.p + static_cast<std::size_t>(frame) * pixels;
            double* target = destination + static_cast<std::size_t>(frame) * pixels;
            if (model.identity) copy(source, target, pixels, b.raw.tensor.get());
            else {
              const auto& device = b.models[frame];
              glass_wbpp_ln_launch(source, target, device.scaling.p, device.offset.p,
                  c.width, height, model.width, model.height, c.width, c.reference_height,
                  0, origin_y, model.bias, model.scale, model.target, model.reference, true);
              check(cudaGetLastError());
            }
          }
          glass_wbpp_final_normalization_finish(b.clipped.p, destination, count, keep_double, b.counts.p);
        };
        if (c.output_normalization == 0) local(b.normalized.p, double_output);
        else if (c.output_normalization == 1)
          glass_wbpp_final_global_normalize(b.clipped.p, b.normalized.p, b.statistics.p, c.frames, pixels, false, double_output);
        else copy(b.clipped.p, b.normalized.p, count, b.raw.tensor.get());
        if (double_output) {
          if (!staged) b.masks.upload(override.data(), count);
          glass_wbpp_final_mask_import(b.masks.p, b.rejected.p, count);
        } else if (c.method != 0 && (c.rejection.clip_low || c.rejection.clip_high)) {
          if (c.rejection_normalization == 0) {
            if (c.output_normalization == 0) copy(b.normalized.p, b.reject_values.p, count, b.raw.tensor.get());
            else local(b.reject_values.p, false);
          } else if (c.rejection_normalization == 1)
            glass_wbpp_final_global_normalize(b.clipped.p, b.reject_values.p, b.statistics.p, c.frames, pixels, true);
          else copy(b.clipped.p, b.reject_values.p, count, b.raw.tensor.get());
          if (c.rejection_normalization != 2)
            glass_wbpp_final_shift_rows(b.reject_values.p, b.valid.p, c.frames, c.width, pixels);
          auto rejection = c.rejection;
          rejection.esd_critical_values = b.thresholds.p; rejection.esd_iterations = b.iterations.p;
          WbppRejectionWorkspace workspace{b.sorted.p, b.indices.p, b.work0.p, b.work1.p,
                                          b.slopes.p, &b.counts.p->rejection_failures};
          glass_wbpp_reject_launch(b.reject_values.p, b.valid.p, b.rejected.p, c.frames, pixels, rejection, workspace);
        }
        glass_wbpp_final_combine_expanded(b.normalized.p, b.weights.p, b.valid.p, b.rejected.p, b.sorted.p,
            b.out.p, b.coverage.p, b.lo.p, b.hi.p, c.frames, pixels, c.combination, c.weighted, double_output, b.counts.p);
        b.counts.download(&counts);
        if (counts.invalid_input) throw std::invalid_argument("nonfinite integration input samples");
        if (counts.invalid_normalized) throw std::invalid_argument("nonfinite normalized integration samples");
        if (counts.invalid_output) throw std::invalid_argument("nonfinite integrated output samples");
        if (counts.rejection_failures) throw std::runtime_error("small-population rejection failed to converge");
        glass_wbpp_final_range(b.out.p, pixels, minimum, maximum);
        if (b.raw.tensor) b.raw.tensor->record_transfer_bytes(0, 2*sizeof(float), 0);
        if (!staged) {
          b.out.download(output.mutable_data(), pixels); b.coverage.download(coverage.mutable_data(), pixels);
          b.lo.download(low.mutable_data(), pixels); b.hi.download(high.mutable_data(), pixels);
          b.slopes.download(slope.mutable_data(), pixels);
        }
        for (const auto& target : targets) {
          const void* source = target.first == "pixels" ? static_cast<void*>(b.out.p) :
              target.first == "coverage" ? static_cast<void*>(b.coverage.p) :
              target.first == "rejection_low" ? static_cast<void*>(b.lo.p) :
              target.first == "rejection_high" ? static_cast<void*>(b.hi.p) : static_cast<void*>(b.slopes.p);
          auto* destination = static_cast<unsigned char*>(target.second->mutable_data(nullptr)) +
                              static_cast<std::size_t>(origin_y) * c.width * 4;
          check(cudaMemcpyAsync(destination, source, pixels * 4, cudaMemcpyDeviceToDevice, nullptr));
          target.second->record_transfer_bytes(0, 0, pixels * 4);
        }
        if (c.return_masks) {
          glass_wbpp_final_mask_export(b.valid.p, b.rejected.p, b.masks.p, count);
          if (!staged) b.masks.download(masks.mutable_data(), count);
          for (std::size_t frame = 0; frame < mask_targets.size(); ++frame) if (mask_targets[frame]) {
            auto* destination = static_cast<unsigned char*>(mask_targets[frame]->mutable_data(nullptr)) +
                                static_cast<std::size_t>(origin_y) * c.width;
            check(cudaMemcpyAsync(destination, b.masks.p + frame * pixels, pixels, cudaMemcpyDeviceToDevice, nullptr));
            mask_targets[frame]->record_transfer_bytes(0, 0, pixels);
          }
        }
      }
      py::dict counters;
      counters["clipped_low_samples"] = counts.clipped_low; counters["clipped_high_samples"] = counts.clipped_high;
      counters["range_low_samples"] = counts.range_low; counters["statistical_low_samples"] = counts.statistical_low;
      counters["statistical_high_samples"] = counts.statistical_high; counters["normalized_zero_weight_samples"] = counts.normalized_zero;
      counters["negative_eligible_ln_samples"] = counts.negative_normalized; counters["fallback_pixels"] = counts.fallback;
      py::dict result;
      if (!staged) {
        result["pixels"] = output; result["coverage"] = coverage; result["rejection_low"] = low; result["rejection_high"] = high;
        result["slope"] = slope;
        if (c.return_masks) result["rejection_masks"] = masks;
      }
      result["counts"] = counters; result["minimum"] = minimum; result["maximum"] = maximum;
      staging_ = false; masks_ready_ = c.return_masks; completed_rows_ = height;
      ++tile_calls_;
      return result;
    } catch (...) {
      // Unwinding the kernel scope reacquires the GIL before reaching here.
      // A failed context can never be reused, even for a host validation error.
      py::gil_scoped_release release;
      release_buffers();
      throw;
    }
  }
  py::dict tile(py::object samples, py::object origin, py::object override) {
    return tile_impl(samples, origin, override, nullptr, py::none());
  }
  py::dict cached_tile(std::shared_ptr<WbppFinalInputCache> cache, py::object origin,
                       py::object height, py::object override) {
    return tile_impl(py::none(), origin, override, cache, height);
  }
  void begin_tile(int origin, int rows, bool rejection_override) {
    auto guard = lock();
    try {
      if (!buffers_ || staging_ || rows < 1 || rows > config_.maximum_rows || origin < 0 || origin > config_.reference_height - rows)
        throw std::invalid_argument("invalid staged tile geometry or state");
      staging_ = true; staging_y_ = origin; staging_rows_ = rows; staging_override_ = rejection_override; masks_ready_ = false;
      staged_frames_.assign(config_.frames, false); staged_masks_.assign(config_.frames, !rejection_override);
    } catch (...) { py::gil_scoped_release release; release_buffers(); throw; }
  }
  void stage_frame(int index, py::object source, bool mask) {
    auto guard = lock();
    try {
      auto& ready = mask ? staged_masks_ : staged_frames_;
      if (!buffers_ || !staging_ || index < 0 || index >= config_.frames || ready[index] || (mask && !staging_override_))
        throw std::invalid_argument("invalid or duplicate staged frame");
      std::shared_ptr<WbppDeviceTensor> tensor;
      F32 host; U8 host_mask;
      if (py::isinstance<WbppDeviceTensor>(source)) {
        tensor = source.cast<std::shared_ptr<WbppDeviceTensor>>();
        if (tensor->device_id() != device_id_ || tensor->spec().dtype != (mask ? WbppDeviceDType::U8 : WbppDeviceDType::F32) ||
            tensor->spec().shape != std::vector<std::int64_t>{config_.reference_height, config_.width})
          throw py::value_error("staged device plane dtype, geometry or device differs");
        if (transfer_context_ && !transfer_context_->owns(*tensor)) throw py::value_error("staged plane belongs to a different job");
      } else if (mask) {
        host_mask = source.cast<U8>();
        if (host_mask.ndim() != 2 || host_mask.shape(0) != staging_rows_ || host_mask.shape(1) != config_.width)
          throw py::value_error("staged mask stripe geometry differs");
      } else {
        host = source.cast<F32>();
        if (host.ndim() != 2 || host.shape(0) != staging_rows_ || host.shape(1) != config_.width)
          throw py::value_error("staged image stripe geometry differs");
      }
      {
        py::gil_scoped_release release;
        WbppCudaDeviceGuard device_guard(device_id_);
        const auto pixels = static_cast<std::size_t>(staging_rows_) * config_.width;
        void* target = mask ? static_cast<void*>(buffers_->masks.p + index * pixels) : static_cast<void*>(buffers_->raw.p + index * pixels);
        if (tensor) glass_wbpp_tensor_copy_rows(*tensor, target, staging_y_, staging_rows_, nullptr);
        else {
          check(cudaMemcpy(target, mask ? static_cast<const void*>(host_mask.data()) : static_cast<const void*>(host.data()),
                           pixels * (mask ? 1 : 4), cudaMemcpyHostToDevice));
          if (buffers_->raw.tensor) buffers_->raw.tensor->record_transfer_bytes(pixels * (mask ? 1 : 4), 0, 0);
        }
      }
      ready[index] = true;
    } catch (...) { py::gil_scoped_release release; release_buffers(); throw; }
  }
  void begin_next(int origin, int rows) {
    std::shared_lock<std::shared_mutex> use(buffer_use_);
    std::lock_guard<std::mutex> state(next_mutex_);
    if (!buffers_ || !buffers_->raw_next.p) throw std::runtime_error("integration workspace has no staging area");
    if (next_open_ || rows < 1 || rows > config_.maximum_rows || origin < 0 || origin > config_.reference_height - rows)
      throw std::invalid_argument("invalid next tile geometry or state");
    next_open_ = true; next_y_ = origin; next_rows_ = rows;
    next_frames_.assign(config_.frames, 0); next_remaining_ = config_.frames;
  }
  void stage_next(int index, py::object source) {
    int origin, rows;
    {
      std::lock_guard<std::mutex> state(next_mutex_);
      if (!next_open_ || index < 0 || index >= config_.frames || next_frames_[index])
        throw std::invalid_argument("invalid or duplicate next-tile frame");
      origin = next_y_; rows = next_rows_;
    }
    std::shared_ptr<WbppDeviceTensor> tensor;
    F32 host;
    if (py::isinstance<WbppDeviceTensor>(source)) {
      tensor = source.cast<std::shared_ptr<WbppDeviceTensor>>();
      if (tensor->device_id() != device_id_ || tensor->spec().dtype != WbppDeviceDType::F32 ||
          tensor->spec().shape != std::vector<std::int64_t>{config_.reference_height, config_.width})
        throw py::value_error("staged device plane dtype, geometry or device differs");
      if (transfer_context_ && !transfer_context_->owns(*tensor)) throw py::value_error("staged plane belongs to a different job");
    } else {
      host = source.cast<F32>();
      if (host.ndim() != 2 || host.shape(0) != rows || host.shape(1) != config_.width)
        throw py::value_error("staged image stripe geometry differs");
    }
    {
      py::gil_scoped_release release;
      std::shared_lock<std::shared_mutex> use(buffer_use_);
      if (!buffers_ || !buffers_->raw_next.p) throw std::runtime_error("integration workspace is closed or invalid");
      WbppCudaDeviceGuard device_guard(device_id_);
      const auto pixels = static_cast<std::size_t>(rows) * config_.width;
      void* target = buffers_->raw_next.p + index * pixels;
      // Each feeder thread has its own default stream. Compute reads this buffer
      // from another stream, so the copy must finish before the frame counts.
      if (tensor) {
        glass_wbpp_tensor_copy_rows(*tensor, target, origin, rows, nullptr);
        check(cudaStreamSynchronize(cudaStreamPerThread));
      } else {
        check(cudaMemcpy(target, host.data(), pixels * 4, cudaMemcpyHostToDevice));
        if (buffers_->raw.tensor) buffers_->raw.tensor->record_transfer_bytes(pixels * 4, 0, 0);
      }
    }
    std::lock_guard<std::mutex> state(next_mutex_);
    if (!next_open_ || next_frames_[index]) throw std::runtime_error("next tile changed while staging a frame");
    next_frames_[index] = 1; --next_remaining_;
  }
  // Swap the filled staging area in. Returns at once, so feeders can start the
  // following tile while finish_tile computes this one.
  void promote_next() {
    auto guard = lock();
    std::lock_guard<std::mutex> state(next_mutex_);
    if (!buffers_ || staging_ || !next_open_ || next_remaining_)
      throw std::runtime_error("next integration tile is not ready");
    auto& b = *buffers_;
    std::swap(b.raw.p, b.raw_next.p);
    b.raw.tensor.swap(b.raw_next.tensor);
    staging_ = true; staging_y_ = next_y_; staging_rows_ = next_rows_; staging_override_ = false; masks_ready_ = false;
    staged_frames_.assign(config_.frames, true); staged_masks_.assign(config_.frames, true);
    next_open_ = false;
  }
  void read_mask_block(py::array_t<std::uint8_t> target) {
    auto guard = lock();
    if (!buffers_ || !masks_ready_) throw py::value_error("no completed mask block");
    const auto count = static_cast<std::size_t>(config_.frames) * completed_rows_ * config_.width;
    if (static_cast<std::size_t>(target.size()) < count || !(target.flags() & py::array::c_style) || !target.writeable())
      throw py::value_error("mask block target must be writable, contiguous and large enough");
    auto* destination = target.mutable_data();
    py::gil_scoped_release release;
    WbppCudaDeviceGuard device_guard(device_id_);
    check(cudaMemcpy(destination, buffers_->masks.p, count, cudaMemcpyDeviceToHost));
    if (buffers_->raw.tensor) buffers_->raw.tensor->record_transfer_bytes(0, count, 0);
  }
  py::dict finish_tile(py::dict destinations, py::list mask_destinations) {
    return tile_impl(py::none(), py::none(), py::none(), nullptr, py::none(), true, destinations, mask_destinations);
  }
  U8 mask_rows(int frame) {
    auto guard = lock();
    if (!buffers_ || !masks_ready_ || frame < 0 || frame >= config_.frames) throw py::value_error("no completed mask stripe for frame");
    U8 result({completed_rows_, config_.width});
    {
      py::gil_scoped_release release;
      WbppCudaDeviceGuard device_guard(device_id_);
      const auto count = static_cast<std::size_t>(completed_rows_) * config_.width;
      check(cudaMemcpy(result.mutable_data(), buffers_->masks.p + frame * count, count, cudaMemcpyDeviceToHost));
      if (buffers_->raw.tensor) buffers_->raw.tensor->record_transfer_bytes(0, count, 0);
    }
    return result;
  }
};

py::dict integrate(F32 samples, py::list models, F64 weights, F64 thresholds, I32 iterations,
                   int reference_height, int origin_y, py::dict options, py::object statistics_object,
                   py::object pedestals_object, py::object override_object,
                   int ignored_mode, float ignored_low, float ignored_high, float ignored_sigma_low, float ignored_sigma_high) {
  if (samples.ndim() != 3)
    throw py::value_error("expanded integration requires frame-major samples and metadata tables");
  IntegrationWorkspace workspace(models, weights, thresholds, iterations, dimension(samples.shape(2)),
                                 reference_height, dimension(samples.shape(1)), options, statistics_object, pedestals_object);
  return workspace.tile(samples, py::int_(origin_y), override_object);
}

U8 expand(U8 flags, bool low, bool high, int low_layers, int high_layers, int low_growth, int high_growth) {
  if (flags.ndim() != 2) throw py::value_error("large-scale flag expansion requires a plane");
  const int height = dimension(flags.shape(0)), width = dimension(flags.shape(1));
  for (int value : {low_layers, high_layers}) if (value < 1 || value > 6) throw py::value_error("invalid protected layers");
  for (int value : {low_growth, high_growth}) if (value < 1 || value > 20) throw py::value_error("invalid rejection growth");
  U8 result({height, width});
  {
    py::gil_scoped_release release;
    Device<std::uint8_t> data(flags.size()), side(flags.size()), support(flags.size());
    data.upload(flags.data());
    for (unsigned bit : {1U, 2U}) if (bit == 1 ? low : high) {
      glass_wbpp_final_mask_side(data.p, side.p, flags.size(), bit);
      glass_wbpp_large_scale_rejection(side.p, support.p, width, height,
                                      bit == 1 ? low_layers : high_layers, bit == 1 ? low_growth : high_growth);
      glass_wbpp_final_mask_union(data.p, support.p, flags.size(), bit);
    }
    data.download(result.mutable_data());
  }
  return result;
}
F64 diagnostic_statistics(F32 image) {
  if (image.ndim() != 2) throw py::value_error("diagnostic statistics require a plane");
  const int width = dimension(image.shape(1)), height = dimension(image.shape(0));
  F64 result(6);
  {
    py::gil_scoped_release release;
    glass_wbpp_final_reference_statistics(image.data(), width, height, result.mutable_data(), false);
  }
  return result;
}
py::dict metadata(F64 statistics, F64 weights, py::object pedestal_object, bool pedestal_dn16,
                  std::shared_ptr<WbppJobTransferContext> context) {
  if (statistics.ndim() != 2 || statistics.shape(1) != 6 ||
      weights.ndim() != 1 || weights.size() != statistics.shape(0))
    throw py::value_error("integration metadata requires [frames,6] statistics and matching weights");
  const int frames = dimension(statistics.shape(0));
  for (py::ssize_t i = 0; i < statistics.size(); ++i)
    if (!std::isfinite(statistics.data()[i])) throw py::value_error("nonfinite normalization metadata");
  for (int i = 0; i < frames; ++i)
    if (!(weights.data()[i] > 0) || !std::isfinite(weights.data()[i]) ||
        !(statistics.data()[i * 6 + 3] > 0 && statistics.data()[i * 6 + 4] > 0))
      throw py::value_error("integration metadata requires positive weights and BWMV scales");
  F64 pedestals;
  if (!pedestal_object.is_none()) {
    pedestals = pedestal_object.cast<F64>();
    if (pedestals.ndim() != 1 || pedestals.size() != frames) throw py::value_error("pedestal metadata count mismatch");
    for (int i = 0; i < frames; ++i)
      if (!std::isfinite(pedestals.data()[i]) || pedestals.data()[i] < 0)
        throw py::value_error("invalid integration pedestal metadata");
  }
  F64 corrected({frames, 6}), table({frames, 5});
  {
    py::gil_scoped_release release;
    int owner; if(context)owner=context->info().device_id;else check(cudaGetDevice(&owner));
    WbppCudaDeviceGuard guard(owner);
    Device<double> stats_gpu(statistics.size(),context.get()), weights_gpu(frames,context.get()),
                   pedestals_gpu(frames,context.get()), table_gpu(table.size(),context.get());
    stats_gpu.upload(statistics.data()); weights_gpu.upload(weights.data());
    if (!pedestal_object.is_none()) pedestals_gpu.upload(pedestals.data());
    glass_wbpp_final_metadata(stats_gpu.p, weights_gpu.p,
        pedestal_object.is_none() ? nullptr : pedestals_gpu.p, table_gpu.p, frames, pedestal_dn16);
    stats_gpu.download(corrected.mutable_data()); table_gpu.download(table.mutable_data());
  }
  py::dict result;
  result["statistics"] = corrected; result["drizzle_table"] = table;
  return result;
}
py::dict normalize_weights(F64 raw, double min_weight, F64 pedestals, bool pedestal_dn16,
                           std::shared_ptr<WbppJobTransferContext> context) {
  if (raw.ndim() != 1 || pedestals.ndim() != 1 || raw.size() != pedestals.size())
    throw py::value_error("integration weights and pedestals must be matching vectors");
  const int frames = dimension(raw.size());
  if (frames > 4096 || !std::isfinite(min_weight) || min_weight < 0 || min_weight > 1)
    throw py::value_error("invalid integration weight population or minimum");
  for (int i = 0; i < frames; ++i)
    if (!std::isfinite(raw.data()[i]) || raw.data()[i] < 0 ||
        !std::isfinite(pedestals.data()[i]) || pedestals.data()[i] < 0)
      throw py::value_error("invalid integration weight or pedestal");
  F64 normalized(frames), normalized_pedestals(frames);
  U8 selected(frames);
  {
    py::gil_scoped_release release;
    int owner; if(context)owner=context->info().device_id;else check(cudaGetDevice(&owner));
    WbppCudaDeviceGuard guard(owner);
    Device<double> raw_gpu(frames,context.get()), normalized_gpu(frames,context.get()),
                   pedestals_gpu(frames,context.get()), normalized_pedestals_gpu(frames,context.get());
    Device<std::uint8_t> selected_gpu(frames,context.get());
    raw_gpu.upload(raw.data()); pedestals_gpu.upload(pedestals.data());
    glass_wbpp_final_weights(raw_gpu.p, normalized_gpu.p, selected_gpu.p, pedestals_gpu.p,
                            normalized_pedestals_gpu.p, frames, min_weight, pedestal_dn16);
    normalized_gpu.download(normalized.mutable_data()); selected_gpu.download(selected.mutable_data());
    normalized_pedestals_gpu.download(normalized_pedestals.mutable_data());
  }
  py::dict result;
  result["normalized_weights"] = normalized; result["selected"] = selected;
  result["normalized_pedestals"] = normalized_pedestals;
  return result;
}
F64 diagnostic_scalars(F64 statistics, double low, double high,std::shared_ptr<WbppJobTransferContext> context) {
  if (statistics.ndim() != 1 || statistics.size() != 6)
    throw py::value_error("diagnostic statistics require six values");
  for (py::ssize_t i = 0; i < statistics.size(); ++i)
    if (!std::isfinite(statistics.data()[i])) throw py::value_error("nonfinite diagnostic statistics");
  if (!std::isfinite(low) || !std::isfinite(high) || low < 0 || high < 0)
    throw py::value_error("invalid diagnostic noise scale");
  F64 result(2);
  {
    py::gil_scoped_release release;
    int owner; if(context)owner=context->info().device_id;else check(cudaGetDevice(&owner));
    WbppCudaDeviceGuard guard(owner);
    Device<double> stats_gpu(6,context.get()), values_gpu(2,context.get());
    stats_gpu.upload(statistics.data());
    glass_wbpp_final_diagnostic_scalars(stats_gpu.p, low, high, values_gpu.p);
    values_gpu.download(result.mutable_data());
  }
  return result;
}

py::dict memory_info(int device) {
  std::size_t free=0,total=0;
  {
    py::gil_scoped_release release;
    if (device < 0) check(cudaGetDevice(&device));
    WbppCudaDeviceGuard guard(device);
    check(cudaMemGetInfo(&free,&total));
  }
  py::dict result; result["device_id"]=device; result["free_bytes"]=free; result["total_bytes"]=total;
  return result;
}
py::dict requirements(py::list models,F64 weights,F64 thresholds,I32 iterations,
    int width,int height,int rows,py::dict options,py::object statistics,py::object pedestals) {
  const auto c=configuration(models,weights,thresholds,iterations,width,height,rows,options,statistics,pedestals);
  const std::size_t per_sample=43+((c.method==3||c.method==5||c.method==6)?16:0)+(c.async_staging?4:0);
  std::size_t fixed=std::size_t(c.frames)*8+c.thresholds.size()*8+c.iterations.size()*4+sizeof(WbppFinalCounts);
  if(c.uses_statistics)fixed+=std::size_t(c.frames)*48;
  if(c.has_pedestals)fixed+=std::size_t(c.frames)*8;
  for(const auto& model:c.coefficients)if(!model.identity)fixed+=std::size_t(model.width)*model.height*16;
  const auto allocated=fixed+c.capacity_samples*per_sample+c.capacity_pixels*20;
  py::dict result;result["allocated_bytes"]=allocated;
  result["reserve_bytes"]=allocated+c.capacity_pixels*32+4*1024*1024;
  result["fixed_bytes"]=fixed;result["sample_bytes"]=per_sample;
  result["reduction_temporary_bound_bytes"]=c.capacity_pixels*32+4*1024*1024;
  return result;
}
std::shared_ptr<WbppDeviceTensor> allocate_plane(std::shared_ptr<WbppJobTransferContext> context,
    int width,int height,const std::string& dtype) {
  dimension(width);dimension(height);
  WbppDeviceDType type;
  if(dtype=="float32")type=WbppDeviceDType::F32;
  else if(dtype=="uint32")type=WbppDeviceDType::U32;
  else if(dtype=="uint8")type=WbppDeviceDType::U8;
  else throw py::value_error("unsupported integration plane dtype");
  py::gil_scoped_release release;
  return context->allocate(glass_wbpp_tensor_spec(type,{height,width}),nullptr);
}
F64 tensor_statistics(std::shared_ptr<WbppDeviceTensor> image,bool usable,std::size_t workspace_limit_bytes) {
  if(image->spec().dtype!=WbppDeviceDType::F32||image->spec().shape.size()!=2)
    throw py::value_error("integration statistics require a Float32 device plane");
  const int h=dimension(image->spec().shape[0]),w=dimension(image->spec().shape[1]);
  F64 result(6);double* output=result.mutable_data();
  {
    py::gil_scoped_release release;WbppCudaDeviceGuard guard(image->device_id());
    auto lease=image->read(nullptr);
    // A positive limit keeps sort/copy arrays and Thrust scratch inside the image's fixed job arena, so
    // exhaustion is a reclaimable fixed-arena error instead of a raw cudaMalloc failure outside it.
    std::unique_ptr<WbppMeasurementWorkspace> workspace;
    if(workspace_limit_bytes) workspace=std::make_unique<WbppMeasurementWorkspace>(*image,workspace_limit_bytes);
    WbppMeasurementWorkspaceScope scope(workspace.get());
    glass_wbpp_final_reference_statistics_device(static_cast<const float*>(lease.data()),w,h,output,usable);
    image->record_transfer_bytes(0,6*sizeof(double),0);
  }
  return result;
}
void publish_plane(std::shared_ptr<WbppDeviceTensor> image,double minimum,double maximum,bool normalize) {
  if(normalize && (image->spec().dtype!=WbppDeviceDType::F32||!std::isfinite(minimum)||!std::isfinite(maximum)))
    throw py::value_error("invalid final range normalization metadata");
  py::gil_scoped_release release;WbppCudaDeviceGuard guard(image->device_id());
  if(normalize && (minimum<0||maximum>1))
    glass_wbpp_final_rescale(static_cast<float*>(image->mutable_data(nullptr)),image->spec().elements,float(minimum),float(maximum));
  image->publish(nullptr);
}
std::shared_ptr<WbppDeviceTensor> expand_tensor(std::shared_ptr<WbppDeviceTensor> source,
    bool low,bool high,int low_layers,int high_layers,int low_growth,int high_growth) {
  if(source->spec().dtype!=WbppDeviceDType::U8||source->spec().shape.size()!=2)
    throw py::value_error("large-scale rejection requires a UInt8 device plane");
  const int h=dimension(source->spec().shape[0]),w=dimension(source->spec().shape[1]);
  for(int value:{low_layers,high_layers})if(value<1||value>6)throw py::value_error("invalid protected layers");
  for(int value:{low_growth,high_growth})if(value<1||value>20)throw py::value_error("invalid rejection growth");
  py::gil_scoped_release release;WbppCudaDeviceGuard guard(source->device_id());
  auto output=source->allocate_like(source->spec(),nullptr);
  auto side=source->allocate_like(source->spec(),nullptr),support=source->allocate_like(source->spec(),nullptr);
  auto lease=source->read(nullptr);
  auto* data=static_cast<std::uint8_t*>(output->mutable_data(nullptr));
  auto* mask=static_cast<std::uint8_t*>(side->mutable_data(nullptr));
  auto* grown=static_cast<std::uint8_t*>(support->mutable_data(nullptr));
  const auto n=source->spec().elements;
  check(cudaMemcpyAsync(data,lease.data(),n,cudaMemcpyDeviceToDevice,nullptr));
  source->record_transfer_bytes(0,0,n);
  for(unsigned bit:{1U,2U})if(bit==1?low:high) {
    glass_wbpp_final_mask_side(data,mask,n,bit);
    glass_wbpp_large_scale_rejection_device_workspace(mask,grown,w,h,bit==1?low_layers:high_layers,
                                                      bit==1?low_growth:high_growth,*source);
    glass_wbpp_final_mask_union(data,grown,n,bit);
  }
  output->publish(nullptr);
  return output;
}
}

void glass_wbpp_register_final_integration_expanded(pybind11::module_& module) {
  module.attr("cuda_expanded_integration") = true;
  module.attr("cuda_final_integration_workspace") = true;
  module.attr("cuda_final_integration_block_streaming") = true;
  auto workspace_class=py::class_<IntegrationWorkspace>(module, "FinalIntegrationWorkspace");
  workspace_class
      .def("integrate_tile", &IntegrationWorkspace::tile, py::arg("samples"), py::arg("origin_y"),
           py::arg("rejection_override") = py::none())
      .def("integrate_cached_tile", &IntegrationWorkspace::cached_tile, py::arg("cache"),
           py::arg("origin_y"), py::arg("tile_height"), py::arg("rejection_override") = py::none())
      .def("close", &IntegrationWorkspace::close)
      .def("info", &IntegrationWorkspace::info);
  // Global provider protocol: each source is leased independently. Completion
  // copies output stripes into unpublished tensors instead of downloading them.
  workspace_class.def("begin_tile",&IntegrationWorkspace::begin_tile,py::arg("origin_y"),py::arg("rows"),py::arg("rejection_override")=false)
      .def("stage_frame",&IntegrationWorkspace::stage_frame,py::arg("index"),py::arg("source"),py::arg("rejection")=false)
      .def("finish_tile",&IntegrationWorkspace::finish_tile,py::arg("destinations"),py::arg("mask_destinations")=py::list())
      .def("mask_rows",&IntegrationWorkspace::mask_rows,py::arg("frame"))
      .def("begin_next",&IntegrationWorkspace::begin_next,py::arg("origin_y"),py::arg("rows"))
      .def("stage_next",&IntegrationWorkspace::stage_next,py::arg("index"),py::arg("source"))
      .def("promote_next",&IntegrationWorkspace::promote_next)
      .def("read_mask_block",&IntegrationWorkspace::read_mask_block,py::arg("target"));
  module.def("create_final_integration_workspace",
      [](py::list models, F64 weights, F64 thresholds, I32 iterations,
         int width, int reference_height, int maximum_tile_rows, py::dict options,
         py::object statistics, py::object pedestals,std::shared_ptr<WbppJobTransferContext> context) {
        return std::make_unique<IntegrationWorkspace>(models, weights, thresholds, iterations,
            width, reference_height, maximum_tile_rows, options, statistics, pedestals,context);
      }, py::arg("models"), py::arg("weights"), py::arg("thresholds"), py::arg("iterations"),
      py::arg("width"), py::arg("reference_height"), py::arg("maximum_tile_rows"), py::arg("options"),
      py::arg("reference_statistics") = py::none(), py::arg("pedestals") = py::none(),py::arg("transfer_context")=nullptr);
  module.def("final_integration_memory_info",&memory_info,py::arg("device_id")=-1);
  module.def("final_integration_workspace_requirements",&requirements,py::arg("models"),py::arg("weights"),
      py::arg("thresholds"),py::arg("iterations"),py::arg("width"),py::arg("reference_height"),py::arg("rows"),
      py::arg("options"),py::arg("reference_statistics")=py::none(),py::arg("pedestals")=py::none());
  module.def("final_integration_allocate_plane",&allocate_plane,py::arg("context"),py::arg("width"),py::arg("height"),py::arg("dtype"));
  module.def("final_integration_tensor_statistics",&tensor_statistics,py::arg("image"),py::arg("require_usable_scale")=true,
      py::arg("workspace_limit_bytes")=std::size_t(0));
  module.attr("final_integration_tensor_statistics_workspace")=true;
  module.def("final_integration_publish_plane",&publish_plane,py::arg("image"),py::arg("minimum")=0.,py::arg("maximum")=1.,py::arg("normalize")=false);
  module.def("final_expand_rejection_tensor",&expand_tensor,py::arg("source"),py::arg("low"),py::arg("high"),
      py::arg("low_layers"),py::arg("high_layers"),py::arg("low_growth"),py::arg("high_growth"));
  module.def("final_large_scale_workspace_bytes",[](int w,int h,int layers){
    return glass_wbpp_large_scale_workspace_bytes(w,h,layers)+std::size_t(w)*h*2;
  },py::arg("width"),py::arg("height"),py::arg("layers"));
  module.def("final_integration_expanded_tile", &integrate, py::arg("samples"), py::arg("models"),
             py::arg("weights"), py::arg("thresholds"), py::arg("iterations"), py::arg("reference_height"), py::arg("origin_y"),
             py::arg("options"), py::arg("reference_statistics") = py::none(), py::arg("pedestals") = py::none(),
             py::arg("rejection_override") = py::none(), py::arg("rejection_mode") = 0,
             py::arg("percentile_low") = .2f, py::arg("percentile_high") = .1f,
             py::arg("sigma_low") = 4.f, py::arg("sigma_high") = 3.f);
  module.def("final_expand_rejection_flags", &expand, py::arg("flags"), py::arg("low"), py::arg("high"),
             py::arg("low_layers"), py::arg("high_layers"), py::arg("low_growth"), py::arg("high_growth"));
  module.def("final_integration_diagnostic_statistics", &diagnostic_statistics, py::arg("image"));
  module.def("final_integration_metadata", &metadata, py::arg("statistics"), py::arg("weights"),
             py::arg("pedestals") = py::none(), py::arg("pedestal_dn16") = false,py::arg("transfer_context")=nullptr);
  module.def("final_integration_weights", &normalize_weights, py::arg("raw_weights"), py::arg("min_weight"),
             py::arg("pedestals"), py::arg("pedestal_dn16") = false,py::arg("transfer_context")=nullptr);
  module.def("final_integration_diagnostic_scalars", &diagnostic_scalars, py::arg("statistics"),
             py::arg("noise_scale_low"), py::arg("noise_scale_high"),py::arg("transfer_context")=nullptr);
}
