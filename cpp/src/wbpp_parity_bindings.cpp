#include "wbpp_parity.hpp"

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace py = pybind11;
namespace {

using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Bytes = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
using Integers = py::array_t<int, py::array::c_style | py::array::forcecast>;
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;

void checked(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template <typename T> class DeviceBuffer {
 public:
  explicit DeviceBuffer(std::size_t count) : bytes_(count * sizeof(T)) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::overflow_error("CUDA allocation size overflow");
    checked(cudaMalloc(reinterpret_cast<void**>(&pointer_), bytes_), "cudaMalloc");
  }
  ~DeviceBuffer() { if (pointer_) cudaFree(pointer_); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  T* get() const { return pointer_; }
  void upload(const T* source) {
    checked(cudaMemcpy(pointer_, source, bytes_, cudaMemcpyHostToDevice), "CUDA upload");
  }
  void download(T* destination) {
    checked(cudaMemcpy(destination, pointer_, bytes_, cudaMemcpyDeviceToHost), "CUDA download");
  }
 private:
  T* pointer_ = nullptr;
  std::size_t bytes_;
};

int dimension(py::ssize_t value) {
  if (value < 1 || value > std::numeric_limits<int>::max())
    throw py::value_error("dimensions must be positive int32 values");
  return static_cast<int>(value);
}

Doubles apply_ln(
    Doubles image, Doubles scales, Doubles offsets,
    int reference_width, int reference_height, int origin_x, int origin_y,
    double bias, double global_scale, double global_target, double global_reference,
    bool imageintegration_arithmetic) {
  if (image.ndim() != 2 || scales.ndim() != 2 || offsets.ndim() != 2)
    throw py::value_error("LN images and coefficient grids must be two-dimensional");
  const int width = dimension(image.shape(1));
  const int height = dimension(image.shape(0));
  const int grid_width = dimension(scales.shape(1));
  const int grid_height = dimension(scales.shape(0));
  if (offsets.shape(0) != grid_height || offsets.shape(1) != grid_width)
    throw py::value_error("LN coefficient shapes must match");
  if (reference_width < width || reference_height < height || origin_x < 0 || origin_y < 0 ||
      origin_x > reference_width - width || origin_y > reference_height - height)
    throw py::value_error("LN image lies outside the reference dimensions");
  for (double value : {bias, global_scale, global_target, global_reference})
    if (!std::isfinite(value)) throw py::value_error("LN scalars must be finite");
  for (py::ssize_t i = 0; i < scales.size(); ++i)
    if (!std::isfinite(scales.data()[i]) || !std::isfinite(offsets.data()[i]))
      throw py::value_error("LN coefficients must be finite");
  Doubles output({image.shape(0), image.shape(1)});
  {
    py::gil_scoped_release release;
    DeviceBuffer<double> input_gpu(static_cast<std::size_t>(image.size()));
    DeviceBuffer<double> output_gpu(static_cast<std::size_t>(image.size()));
    DeviceBuffer<double> scales_gpu(static_cast<std::size_t>(scales.size()));
    DeviceBuffer<double> offsets_gpu(static_cast<std::size_t>(offsets.size()));
    input_gpu.upload(image.data());
    scales_gpu.upload(scales.data());
    offsets_gpu.upload(offsets.data());
    glass_wbpp_ln_launch(
        input_gpu.get(), output_gpu.get(), scales_gpu.get(), offsets_gpu.get(),
        width, height, grid_width, grid_height, reference_width, reference_height,
        origin_x, origin_y, bias, global_scale, global_target, global_reference,
        imageintegration_arithmetic);
    checked(cudaGetLastError(), "LN kernel launch");
    output_gpu.download(output.mutable_data());
  }
  return output;
}

Bytes esd_mask(
    Doubles samples, Bytes valid, Doubles thresholds, Integers iterations,
    bool individual_candidates, int local_normalization_row_width) {
  if (samples.ndim() != 2 || valid.ndim() != 2 || thresholds.ndim() != 2 || iterations.ndim() != 1)
    throw py::value_error("ESD expects sample/valid matrices and a threshold table");
  const int frames = dimension(samples.shape(0));
  dimension(samples.shape(1));
  if (local_normalization_row_width < 0 ||
      (local_normalization_row_width > 0 && samples.shape(1) % local_normalization_row_width != 0))
    throw py::value_error("local normalization row width must divide the pixel count");
  if (valid.shape(0) != samples.shape(0) || valid.shape(1) != samples.shape(1))
    throw py::value_error("ESD validity mask must match the sample shape");
  if (thresholds.shape(0) != static_cast<py::ssize_t>(frames) + 1 ||
      iterations.size() != static_cast<py::ssize_t>(frames) + 1)
    throw py::value_error("ESD threshold table must cover each population size");
  const int stride = dimension(thresholds.shape(1));
  for (int n = 0; n <= frames; ++n) {
    const int count = iterations.data()[n];
    if (count < 0 || count > stride || count > (n < 3 ? 0 : n - 2))
      throw py::value_error("invalid ESD iteration count");
    for (int step = 0; step < count; ++step) {
      const double value = thresholds.data()[static_cast<std::size_t>(n) * stride + step];
      if (!std::isfinite(value) || value < 0)
        throw py::value_error("ESD critical values must be finite and nonnegative");
    }
  }
  for (py::ssize_t i = 0; i < samples.size(); ++i)
    if (valid.data()[i] && !std::isfinite(samples.data()[i]))
      throw py::value_error("ESD valid samples must be finite");
  Bytes output({samples.shape(0), samples.shape(1)});
  {
    py::gil_scoped_release release;
    const auto size = static_cast<std::size_t>(samples.size());
    DeviceBuffer<double> samples_gpu(size);
    DeviceBuffer<std::uint8_t> valid_gpu(size);
    DeviceBuffer<std::uint8_t> rejected_gpu(size);
    DeviceBuffer<double> sorted_gpu(size);
    DeviceBuffer<int> indices_gpu(size);
    DeviceBuffer<double> thresholds_gpu(static_cast<std::size_t>(thresholds.size()));
    DeviceBuffer<int> iterations_gpu(static_cast<std::size_t>(iterations.size()));
    samples_gpu.upload(samples.data());
    valid_gpu.upload(valid.data());
    thresholds_gpu.upload(thresholds.data());
    iterations_gpu.upload(iterations.data());
    glass_wbpp_esd_launch(
        samples_gpu.get(), valid_gpu.get(), rejected_gpu.get(), sorted_gpu.get(),
        indices_gpu.get(), thresholds_gpu.get(), iterations_gpu.get(), frames,
        static_cast<std::size_t>(samples.shape(1)), stride, individual_candidates,
        local_normalization_row_width);
    checked(cudaGetLastError(), "ESD kernel launch");
    rejected_gpu.download(output.mutable_data());
  }
  return output;
}

py::dict weighted_average(Doubles samples, Doubles weights, Bytes accepted) {
  if (samples.ndim() != 2 || accepted.ndim() != 2 || weights.ndim() != 1)
    throw py::value_error("weighted average expects sample/mask matrices and a weight vector");
  const int frames = dimension(samples.shape(0));
  dimension(samples.shape(1));
  if (weights.size() != frames || accepted.shape(0) != frames ||
      accepted.shape(1) != samples.shape(1))
    throw py::value_error("weighted average shapes do not match");
  for (int frame = 0; frame < frames; ++frame)
    if (!std::isfinite(weights.data()[frame]) || weights.data()[frame] < 0)
      throw py::value_error("weights must be finite and nonnegative");
  for (py::ssize_t i = 0; i < samples.size(); ++i)
    if (accepted.data()[i] && weights.data()[i / samples.shape(1)] > 0 &&
        !std::isfinite(samples.data()[i]))
      throw py::value_error("accepted positive-weight samples must be finite");
  Doubles output(samples.shape(1));
  Doubles weight_sum(samples.shape(1));
  py::array_t<std::uint32_t> coverage(samples.shape(1));
  {
    py::gil_scoped_release release;
    const auto size = static_cast<std::size_t>(samples.size());
    const auto pixels = static_cast<std::size_t>(samples.shape(1));
    DeviceBuffer<double> samples_gpu(size);
    DeviceBuffer<double> weights_gpu(static_cast<std::size_t>(weights.size()));
    DeviceBuffer<std::uint8_t> accepted_gpu(size);
    DeviceBuffer<double> output_gpu(pixels);
    DeviceBuffer<double> weight_sum_gpu(pixels);
    DeviceBuffer<std::uint32_t> coverage_gpu(pixels);
    samples_gpu.upload(samples.data());
    weights_gpu.upload(weights.data());
    accepted_gpu.upload(accepted.data());
    glass_wbpp_average_launch(
        samples_gpu.get(), weights_gpu.get(), accepted_gpu.get(), output_gpu.get(),
        coverage_gpu.get(), weight_sum_gpu.get(), frames, pixels);
    checked(cudaGetLastError(), "weighted average kernel launch");
    output_gpu.download(output.mutable_data());
    coverage_gpu.download(coverage.mutable_data());
    weight_sum_gpu.download(weight_sum.mutable_data());
  }
  py::dict result;
  result["image"] = output;
  result["coverage"] = coverage;
  result["weight_sum"] = weight_sum;
  return result;
}

py::dict calibrate(
    Floats target, py::object bias_object, py::object dark_object, py::object flat_object,
    bool calibrate_dark, double input_pedestal_dn, double bias_pedestal_dn,
    double dark_pedestal_dn, double flat_pedestal_dn, double clipping_fraction,
    bool automatic_pedestal, int literal_pedestal_dn, double auto_limit) {
  if (target.ndim() != 2 || target.size() < 1)
    throw py::value_error("calibration requires a nonempty monochrome image");
  dimension(target.shape(0));
  dimension(target.shape(1));
  auto master = [&](py::object object) {
    if (object.is_none()) return Floats(0);
    Floats value = object.cast<Floats>();
    if (value.ndim() != 2 || value.shape(0) != target.shape(0) || value.shape(1) != target.shape(1))
      throw py::value_error("master shape does not match target");
    return value;
  };
  Floats bias = master(bias_object), dark = master(dark_object), flat = master(flat_object);
  for (double scalar : {input_pedestal_dn, bias_pedestal_dn, dark_pedestal_dn, flat_pedestal_dn,
                        clipping_fraction, auto_limit})
    if (!std::isfinite(scalar)) throw py::value_error("calibration scalar must be finite");
  if (clipping_fraction < 0 || clipping_fraction > 0.25 || auto_limit <= 0 || auto_limit > 0.01 ||
      literal_pedestal_dn < 0 || literal_pedestal_dn > 65535)
    throw py::value_error("calibration scalar outside supported range");
  WbppCalibrationOptions options{input_pedestal_dn, bias_pedestal_dn, dark_pedestal_dn,
                                 flat_pedestal_dn, clipping_fraction, auto_limit,
                                 literal_pedestal_dn, calibrate_dark, automatic_pedestal};
  Floats output({target.shape(0), target.shape(1)});
  WbppCalibrationStatistics statistics{};
  {
    py::gil_scoped_release release;
    DeviceBuffer<float> target_gpu(static_cast<std::size_t>(target.size()));
    target_gpu.upload(target.data());
    auto upload = [](const Floats& values) -> std::unique_ptr<DeviceBuffer<float>> {
      if (!values.size()) return nullptr;
      auto buffer = std::make_unique<DeviceBuffer<float>>(static_cast<std::size_t>(values.size()));
      buffer->upload(values.data());
      return buffer;
    };
    auto bias_gpu = upload(bias), dark_gpu = upload(dark), flat_gpu = upload(flat);
    statistics = glass_wbpp_calibrate(
        target_gpu.get(), bias_gpu ? bias_gpu->get() : nullptr,
        dark_gpu ? dark_gpu->get() : nullptr, flat_gpu ? flat_gpu->get() : nullptr,
        static_cast<std::size_t>(target.size()), options);
    target_gpu.download(output.mutable_data());
  }
  py::dict result;
  result["pixels"] = output;
  result["flat_scale"] = flat.size() ? py::cast(statistics.flat_scale) : py::none();
  result["flat_reciprocal"] = flat.size() ? py::cast(statistics.flat_reciprocal) : py::none();
  result["flat_scalar_reciprocal"] = flat.size() ? py::cast(statistics.flat_scalar_reciprocal) : py::none();
  result["flat_divisor_guarded_pixels"] = statistics.flat_guarded;
  result["output_pedestal_dn"] = statistics.output_pedestal_dn;
  result["clipped_low_count"] = statistics.clipped_low;
  result["clipped_high_count"] = statistics.clipped_high;
  result["auto_tail_count"] = statistics.auto_tail_count;
  return result;
}

}  // namespace

void glass_wbpp_register_psf(py::module_& module);
void glass_wbpp_register_cosmetic(py::module_& module);
void glass_wbpp_register_calibration_extensions(py::module_& module);
void glass_wbpp_register_dark_optimization(py::module_& module);
void glass_wbpp_register_cosmetic_template(py::module_& module);
void glass_wbpp_register_linear_pattern(py::module_& module);
void glass_wbpp_register_large_scale_rejection(py::module_& module);
void register_wbpp_drizzle_integration(py::module_& module);
void register_wbpp_fast_integration(py::module_& module);
void glass_wbpp_register_fast_registration(py::module_& module);
void glass_wbpp_register_ln_estimator(py::module_& module);
void glass_wbpp_register_star_detector(py::module_& module);
void glass_wbpp_register_masters(py::module_& module);
void glass_wbpp_register_registration(py::module_& module);
void glass_wbpp_register_warp(py::module_& module);
void glass_wbpp_register_warp_grid(py::module_& module);
void glass_wbpp_register_final_integration(py::module_& module);
void glass_wbpp_register_final_integration_expanded(py::module_& module);
void glass_wbpp_register_final_input_cache(py::module_& module);
void glass_wbpp_register_device_tensor(py::module_& module);
void glass_wbpp_register_measurement(py::module_& module);

std::string glass_wbpp_precision_summary();

PYBIND11_MODULE(_glass_wbpp_native, module) {
  module.def("precision_summary", &glass_wbpp_precision_summary);
  module.attr("precision_components")=py::make_tuple("lps","di","dark","ic_moments",
      "psf_fixed","psf_sa","rcr","registration","ln","integration","detection","masters","warp","tps");
  module.attr("precision_scope")="Experimental component kernel arithmetic; public buffers, integer/rank operations and original control parameters retained; documented FP64 islands remain";
  glass_wbpp_register_device_tensor(module);
  glass_wbpp_register_psf(module);
  glass_wbpp_register_cosmetic(module);
  glass_wbpp_register_calibration_extensions(module);
  glass_wbpp_register_dark_optimization(module);
  glass_wbpp_register_cosmetic_template(module);
  glass_wbpp_register_linear_pattern(module);
  glass_wbpp_register_large_scale_rejection(module);
  register_wbpp_drizzle_integration(module);
  register_wbpp_fast_integration(module);
  glass_wbpp_register_fast_registration(module);
  glass_wbpp_register_ln_estimator(module);
  glass_wbpp_register_star_detector(module);
  glass_wbpp_register_masters(module);
  glass_wbpp_register_registration(module);
  glass_wbpp_register_warp(module);
  glass_wbpp_register_warp_grid(module);
  glass_wbpp_register_final_integration(module);
  glass_wbpp_register_final_input_cache(module);
  glass_wbpp_register_final_integration_expanded(module);
  glass_wbpp_register_measurement(module);
  module.doc() = "Independent CUDA WBPP interoperability primitives; no CPU fallback.";
  module.attr("implementation") = "glass-wbpp-cuda-primitives-v1";
  module.attr("esd_mask_encoding") = "low=1,high=2";
  module.attr("local_rejection_row_shift") = true;
  module.attr("arithmetic") = "selectable per-component fp64/df64/fp32; fp64 default; original explicit FMAs and no contraction";
  module.attr("imageintegration_ln_arithmetic") = true;
  module.attr("cuda_calibration") = true;
  module.def("cuda_available", []() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
  });
  module.def("device_info", []() {
    int device = 0;
    checked(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    checked(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    py::dict result;
    result["device"] = device;
    result["name"] = properties.name;
    result["compute_capability"] = std::to_string(properties.major) + "." +
                                   std::to_string(properties.minor);
    return result;
  });
  module.def("apply_ln", &apply_ln,
             py::arg("image"), py::arg("scales"), py::arg("offsets"),
             py::arg("reference_width"), py::arg("reference_height"),
             py::arg("origin_x") = 0, py::arg("origin_y") = 0,
             py::arg("bias") = 0.0, py::arg("global_scale") = 1.0,
             py::arg("global_target") = 0.0, py::arg("global_reference") = 0.0,
             py::arg("imageintegration_arithmetic") = false);
  module.def("generalized_esd_mask", &esd_mask, py::arg("samples"), py::arg("valid"),
             py::arg("thresholds"), py::arg("iterations"), py::arg("individual_candidates"),
             py::arg("local_normalization_row_width") = 0);
  module.def("weighted_average", &weighted_average, py::arg("samples"),
             py::arg("weights"), py::arg("accepted"));
  module.def("calibrate", &calibrate,
             py::arg("target"), py::arg("master_bias") = py::none(),
             py::arg("master_dark") = py::none(), py::arg("master_flat") = py::none(),
             py::arg("calibrate_dark") = false, py::arg("input_pedestal_dn") = 0.0,
             py::arg("bias_pedestal_dn") = 0.0, py::arg("dark_pedestal_dn") = 0.0,
             py::arg("flat_pedestal_dn") = 0.0, py::arg("flat_clipping_fraction") = 0.05,
             py::arg("automatic_pedestal") = false, py::arg("literal_pedestal_dn") = 0,
             py::arg("auto_limit") = 0.0001);
}
