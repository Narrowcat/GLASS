#include "wbpp_final_integration.hpp"
#include "wbpp_parity.hpp"

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
namespace {
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Integers = py::array_t<int, py::array::c_style | py::array::forcecast>;
using Bytes = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
void checked(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> class Buffer {
 public:
  explicit Buffer(std::size_t n) : bytes_(n * sizeof(T)) {
    if (!n || n > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::overflow_error("invalid CUDA allocation size");
    checked(cudaMalloc(reinterpret_cast<void**>(&data_), bytes_));
  }
  ~Buffer() { if (data_) cudaFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  T* get() const { return data_; }
  void upload(const T* source) { checked(cudaMemcpy(data_, source, bytes_, cudaMemcpyHostToDevice)); }
  void download(T* target) const { checked(cudaMemcpy(target, data_, bytes_, cudaMemcpyDeviceToHost)); }
  void zero() { checked(cudaMemset(data_, 0, bytes_)); }
 private:
  T* data_ = nullptr;
  std::size_t bytes_;
};
int dimension(py::ssize_t value) {
  if (value < 1 || value > std::numeric_limits<int>::max())
    throw py::value_error("dimensions require positive int32 values");
  return static_cast<int>(value);
}
struct Model {
  Doubles scaling, offset;
  double bias = 0, global_scale = 1, global_target = 0, global_reference = 0;
  bool identity = true;
};

WbppRejectionOptions rejection_options(int mode, const py::dict& controls) {
  if (mode < 0 || mode > 6) throw py::value_error("unsupported generic rejection method");
  WbppRejectionOptions o;
  o.method = static_cast<WbppRejectionMethod>(mode);
  for (const auto& item : controls) {
    const std::string key = py::cast<std::string>(item.first);
    if (key == "clip_low") o.clip_low = py::cast<bool>(item.second);
    else if (key == "clip_high") o.clip_high = py::cast<bool>(item.second);
    else {
      const float value = py::cast<float>(item.second);
      if (!std::isfinite(value) || value < 0) throw py::value_error("invalid generic rejection scalar");
      if (key == "percentile_low") o.percentile_low = value;
      else if (key == "percentile_high") o.percentile_high = value;
      else if (key == "sigma_low") o.sigma_low = value;
      else if (key == "sigma_high") o.sigma_high = value;
      else if (key == "winsorization_cutoff") o.winsorization_cutoff = value;
      else if (key == "linear_fit_low") o.linear_fit_low = value;
      else if (key == "linear_fit_high") o.linear_fit_high = value;
      else if (key == "rcr_limit") o.rcr_limit = value;
      else throw py::value_error("unknown generic rejection control: " + key);
    }
  }
  return o;
}

py::dict rejection_mask(Floats samples, Bytes valid, int mode, py::dict controls,
                        py::object threshold_object, py::object iteration_object) {
  if (samples.ndim() != 3 || valid.ndim() != 3 ||
      samples.shape(0) != valid.shape(0) || samples.shape(1) != valid.shape(1) || samples.shape(2) != valid.shape(2))
    throw py::value_error("generic rejection expects matching frame-major planes");
  const int frames = dimension(samples.shape(0)), height = dimension(samples.shape(1)), width = dimension(samples.shape(2));
  if (frames > 4096) throw py::value_error("generic rejection supports at most 4096 frames");
  WbppRejectionOptions o = rejection_options(mode, controls);
  Doubles thresholds; Integers iterations;
  if (mode == 1) {
    if (threshold_object.is_none() || iteration_object.is_none()) throw py::value_error("ESD requires threshold tables");
    thresholds = threshold_object.cast<Doubles>(); iterations = iteration_object.cast<Integers>();
    if (thresholds.ndim() != 2 || thresholds.shape(0) != frames + 1 || iterations.ndim() != 1 || iterations.size() != frames + 1)
      throw py::value_error("invalid generic ESD tables");
    o.esd_table_stride = dimension(thresholds.shape(1));
  }
  Bytes flags({frames, height, width}); Floats slope({height, width});
  std::uint64_t failures = 0;
  {
    py::gil_scoped_release release;
    const std::size_t count = samples.size(), pixels = static_cast<std::size_t>(height) * width;
    Buffer<float> source(count), slope_gpu(pixels);
    Buffer<double> values(count), sorted(count), scratch0(count), scratch1(count);
    Buffer<int> indices(count);
    Buffer<std::uint8_t> valid_gpu(count), flags_gpu(count);
    Buffer<std::uint64_t> failures_gpu(1);
    Buffer<WbppFinalCounts> counts_gpu(1);
    source.upload(samples.data()); valid_gpu.upload(valid.data()); failures_gpu.zero(); counts_gpu.zero();
    // prepare bounds are intentionally omitted: this primitive accepts already
    // normalized rejection-buffer values, including shifted values above one.
    glass_wbpp_final_promote(source.get(), values.get(), count, counts_gpu.get());
    WbppRejectionWorkspace w{sorted.get(), indices.get(), scratch0.get(), scratch1.get(), slope_gpu.get(), failures_gpu.get()};
    Buffer<double> critical(mode == 1 ? thresholds.size() : 1);
    Buffer<int> steps(mode == 1 ? iterations.size() : 1);
    if (mode == 1) {
      critical.upload(thresholds.data()); steps.upload(iterations.data());
      o.esd_critical_values = critical.get(); o.esd_iterations = steps.get();
    }
    glass_wbpp_reject_launch(values.get(), valid_gpu.get(), flags_gpu.get(), frames, pixels, o, w);
    flags_gpu.download(flags.mutable_data()); slope_gpu.download(slope.mutable_data()); failures_gpu.download(&failures);
    WbppFinalCounts count_report{}; counts_gpu.download(&count_report);
    if (count_report.invalid_input) throw std::invalid_argument("nonfinite integration input samples");
  }
  py::dict result; result["flags"] = flags; result["slope"] = slope; result["failures"] = failures;
  return result;
}

py::dict final_tile(Floats samples, py::list models, Doubles weights,
                    Doubles thresholds, Integers iterations,
                    int reference_height, int origin_y, py::object reference_statistics,
                    int rejection_mode, float percentile_low, float percentile_high,
                    float sigma_low, float sigma_high) {
  if (samples.ndim() != 3 || weights.ndim() != 1 || thresholds.ndim() != 2 || iterations.ndim() != 1)
    throw py::value_error("final integration expects frames x rows x columns and weight/threshold tables");
  const int frames = dimension(samples.shape(0));
  const int height = dimension(samples.shape(1)), width = dimension(samples.shape(2));
  if (rejection_mode != 0 && rejection_mode != 2 && rejection_mode != 3)
    throw py::value_error("unsupported final rejection mode");
  if (rejection_mode && frames > 64)
    throw py::value_error("percentile/winsorized rejection supports at most 64 frames");
  for (float value : {percentile_low, percentile_high, sigma_low, sigma_high})
    if (!std::isfinite(value) || value < 0) throw py::value_error("invalid rejection scalar");
  if (frames < 3 || frames > 4096 || weights.size() != frames || py::len(models) != frames)
    throw py::value_error("final integration requires 3..4096 matching models and weights");
  if (origin_y < 0 || reference_height < height || origin_y > reference_height - height)
    throw py::value_error("tile lies outside reference image");
  if (thresholds.shape(0) != frames + 1 || iterations.size() != frames + 1)
    throw py::value_error("threshold table must cover every eligible population size");
  const int stride = dimension(thresholds.shape(1));
  const bool reference_mode = !reference_statistics.is_none();
  Doubles statistics;
  if (reference_mode) {
    statistics = reference_statistics.cast<Doubles>();
    if (statistics.ndim() != 2 || statistics.shape(0) != frames || statistics.shape(1) != 6)
      throw py::value_error("reference statistics require one six-component row per frame");
    for (int frame = 0; frame < frames; ++frame) {
      const double* s = statistics.data() + frame * 6;
      for (int j = 0; j < 6; ++j)
        if (!std::isfinite(s[j])) throw py::value_error("reference statistics must be finite");
      if (s[3] <= 0 || s[4] <= 0) throw py::value_error("reference BWMV scales must be positive");
    }
  }
  double weight_sum = 0;
  for (int i = 0; i < frames; ++i) {
    if (!std::isfinite(weights.data()[i]) || weights.data()[i] <= 0)
      throw py::value_error("selected frame weights must be finite and positive");
    weight_sum += weights.data()[i];
  }
  if (!std::isfinite(weight_sum)) throw py::value_error("weight sum overflow");
  for (int n = 0; n <= frames; ++n) {
    const int steps = iterations.data()[n];
    if (steps < 0 || steps > stride || steps > (n < 3 ? 0 : n - 2))
      throw py::value_error("invalid ESD iteration table");
    for (int step = 0; step < steps; ++step) {
      const double value = thresholds.data()[static_cast<std::size_t>(n) * stride + step];
      if (!std::isfinite(value) || value < 0) throw py::value_error("invalid ESD threshold");
    }
  }
  std::vector<Model> coefficients;
  coefficients.reserve(frames);
  for (const auto& item : models) {
    Model model;
    if (!item.is_none()) {
      const py::dict values = py::cast<py::dict>(item);
      model.scaling = py::cast<Doubles>(values["scaling"]);
      model.offset = py::cast<Doubles>(values["offset"]);
      if (model.scaling.ndim() != 2 || model.offset.ndim() != 2 ||
          model.scaling.shape(0) != model.offset.shape(0) ||
          model.scaling.shape(1) != model.offset.shape(1))
        throw py::value_error("LN grids must be matching nonempty planes");
      dimension(model.scaling.shape(0));
      dimension(model.scaling.shape(1));
      // Coefficients are metadata, not source-image samples. This validation
      // does not estimate image statistics or alter independently fitted grids.
      for (py::ssize_t i = 0; i < model.scaling.size(); ++i)
        if (!std::isfinite(model.scaling.data()[i]) || !std::isfinite(model.offset.data()[i]))
          throw py::value_error("LN coefficients must be finite");
      model.bias = py::cast<double>(values["bias"]);
      model.global_scale = py::cast<double>(values["global_scale"]);
      model.global_target = py::cast<double>(values["global_target"]);
      model.global_reference = py::cast<double>(values["global_reference"]);
      for (const double scalar : {model.bias, model.global_scale, model.global_target, model.global_reference})
        if (!std::isfinite(scalar)) throw py::value_error("LN scalars must be finite");
      model.identity = false;
    }
    coefficients.push_back(std::move(model));
  }
  Floats pixels({height, width}), low({height, width}), high({height, width});
  py::array_t<std::uint32_t> coverage({height, width});
  WbppFinalCounts counts{};
  float minimum = 0, maximum = 0;
  {
    py::gil_scoped_release release;
    const std::size_t count = static_cast<std::size_t>(samples.size());
    const std::size_t plane = static_cast<std::size_t>(height) * width;
    Buffer<float> raw(count), output(plane), low_gpu(plane), high_gpu(plane);
    Buffer<double> clipped(count), normalized(count), rejection_values(count), sorted(count);
    Buffer<double> weights_gpu(frames), thresholds_gpu(thresholds.size()), average(plane), sums(plane);
    Buffer<std::uint8_t> valid(count), rejected(count), accepted(count);
    Buffer<int> indices(count), iterations_gpu(iterations.size());
    Buffer<std::uint32_t> coverage_gpu(plane);
    Buffer<WbppFinalCounts> counts_gpu(1);
    Buffer<double> stats_gpu(static_cast<std::size_t>(frames) * 6);
    counts_gpu.zero();
    raw.upload(samples.data());
    weights_gpu.upload(weights.data());
    thresholds_gpu.upload(thresholds.data());
    iterations_gpu.upload(iterations.data());
    if (reference_mode) stats_gpu.upload(statistics.data());
    glass_wbpp_final_prepare(raw.get(), clipped.get(), valid.get(), count, counts_gpu.get());
    for (int frame = 0; frame < frames; ++frame) {
      const auto& model = coefficients[frame];
      double* destination = normalized.get() + static_cast<std::size_t>(frame) * plane;
      const double* source = clipped.get() + static_cast<std::size_t>(frame) * plane;
      if (model.identity) checked(cudaMemcpy(destination, source, plane * sizeof(double), cudaMemcpyDeviceToDevice));
      else {
        Buffer<double> scaling(model.scaling.size()), offset(model.offset.size());
        scaling.upload(model.scaling.data());
        offset.upload(model.offset.data());
        glass_wbpp_ln_launch(source, destination, scaling.get(), offset.get(), width, height,
                             static_cast<int>(model.scaling.shape(1)), static_cast<int>(model.scaling.shape(0)),
                             width, reference_height, 0, origin_y, model.bias, model.global_scale,
                             model.global_target, model.global_reference, true);
        checked(cudaGetLastError());
      }
    }
    glass_wbpp_final_normalized(clipped.get(), normalized.get(), count, counts_gpu.get());
    counts_gpu.download(&counts);
    if (counts.invalid_input) throw std::invalid_argument("nonfinite integration input samples");
    if (counts.invalid_normalized) throw std::invalid_argument("nonfinite normalized integration samples");
    checked(cudaMemcpy(rejection_values.get(), normalized.get(), count * sizeof(double), cudaMemcpyDeviceToDevice));
    glass_wbpp_esd_launch(rejection_values.get(), valid.get(), rejected.get(), sorted.get(), indices.get(),
                          thresholds_gpu.get(), iterations_gpu.get(), frames, plane, stride, true, width);
    checked(cudaGetLastError());
    if (rejection_mode)
      glass_wbpp_final_reject(rejection_values.get(), valid.get(), rejected.get(), frames, plane,
                              rejection_mode, percentile_low, percentile_high, sigma_low, sigma_high,
                              counts_gpu.get());
    if (reference_mode)
      glass_wbpp_final_reference_normalize(clipped.get(), normalized.get(), stats_gpu.get(), frames, plane);
    glass_wbpp_final_accept(normalized.get(), valid.get(), rejected.get(), accepted.get(),
                            low_gpu.get(), high_gpu.get(), frames, plane, counts_gpu.get());
    glass_wbpp_average_launch(normalized.get(), weights_gpu.get(), accepted.get(), average.get(),
                              coverage_gpu.get(), sums.get(), frames, plane);
    checked(cudaGetLastError());
    glass_wbpp_final_output(average.get(), coverage_gpu.get(), normalized.get(), valid.get(), rejected.get(),
                            sorted.get(), frames, output.get(), plane, counts_gpu.get());
    counts_gpu.download(&counts);
    if (counts.rejection_failures) throw std::runtime_error("small-population rejection failed to converge");
    if (counts.invalid_output) throw std::invalid_argument("nonfinite integrated output samples");
    glass_wbpp_final_range(output.get(), plane, minimum, maximum);
    output.download(pixels.mutable_data());
    coverage_gpu.download(coverage.mutable_data());
    low_gpu.download(low.mutable_data());
    high_gpu.download(high.mutable_data());
  }
  py::dict count_report;
  count_report["clipped_low_samples"] = counts.clipped_low;
  count_report["clipped_high_samples"] = counts.clipped_high;
  count_report["range_low_samples"] = counts.range_low;
  count_report["statistical_low_samples"] = counts.statistical_low;
  count_report["statistical_high_samples"] = counts.statistical_high;
  count_report["normalized_zero_weight_samples"] = counts.normalized_zero;
  count_report["negative_eligible_ln_samples"] = counts.negative_normalized;
  count_report["fallback_pixels"] = counts.fallback;
  py::dict result;
  result["pixels"] = pixels; result["coverage"] = coverage;
  result["rejection_low"] = low; result["rejection_high"] = high;
  result["minimum"] = minimum; result["maximum"] = maximum; result["counts"] = count_report;
  return result;
}

Doubles reference_statistics(Floats image) {
  if (image.ndim() != 2) throw py::value_error("reference statistics require a nonempty plane");
  const int width = dimension(image.shape(1)), height = dimension(image.shape(0));
  Doubles statistics(6);
  {
    py::gil_scoped_release release;
    glass_wbpp_final_reference_statistics(image.data(), width, height, statistics.mutable_data());
  }
  return statistics;
}

Floats rescale_output(Floats image, double minimum, double maximum) {
  if (image.ndim() != 2 || image.size() < 1 || !std::isfinite(minimum) || !std::isfinite(maximum) ||
      minimum > maximum || !std::isfinite(static_cast<float>(minimum)) || !std::isfinite(static_cast<float>(maximum)))
    throw py::value_error("output rescale requires a plane and finite ordered Float32 extrema");
  Floats output({image.shape(0), image.shape(1)});
  {
    py::gil_scoped_release release;
    Buffer<float> pixels(image.size());
    pixels.upload(image.data());
    glass_wbpp_final_rescale(pixels.get(), image.size(), static_cast<float>(minimum), static_cast<float>(maximum));
    pixels.download(output.mutable_data());
  }
  return output;
}
}

void glass_wbpp_register_final_integration(pybind11::module_& module) {
  module.attr("cuda_final_integration") = true;
  module.attr("cuda_light_rejection") = true;
  module.attr("cuda_generic_rejection") = true;
  module.def("rejection_mask", &rejection_mask, py::arg("samples"), py::arg("valid"), py::arg("mode"),
             py::arg("controls") = py::dict(), py::arg("thresholds") = py::none(), py::arg("iterations") = py::none());
  module.def("final_integration_tile", &final_tile, py::arg("samples"), py::arg("models"),
             py::arg("weights"), py::arg("thresholds"), py::arg("iterations"),
             py::arg("reference_height"), py::arg("origin_y"), py::arg("reference_statistics") = py::none(),
             py::arg("rejection_mode") = 0, py::arg("percentile_low") = .2f,
             py::arg("percentile_high") = .1f, py::arg("sigma_low") = 4.0f, py::arg("sigma_high") = 3.0f);
  module.def("final_integration_reference_statistics", &reference_statistics, py::arg("image"));
  module.def("final_integration_rescale", &rescale_output, py::arg("image"),
             py::arg("minimum"), py::arg("maximum"));
}
