#include "wbpp_warp.hpp"
#include "wbpp_device_tensor.hpp"
#include "wbpp_cuda_device_guard.hpp"

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <memory>

namespace py = pybind11;
namespace {

void checked(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class Buffer {
 public:
  explicit Buffer(std::size_t bytes, const WbppDeviceTensor* owner = nullptr) : bytes_(bytes) {
    if (owner) {
      tensor_ = owner->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,{static_cast<std::int64_t>(bytes)}),nullptr);
      pointer_ = tensor_->mutable_data(nullptr);
    } else checked(cudaMalloc(&pointer_, bytes), "warp cudaMalloc");
  }
  ~Buffer() {
    if (tensor_) { try { tensor_->publish(nullptr); } catch (...) {} }
    else if (pointer_) cudaFree(pointer_);
  }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void* get() const { return pointer_; }
  void upload(const void* source) {
    if (tensor_) {
      checked(cudaMemcpyAsync(pointer_,source,bytes_,cudaMemcpyHostToDevice,nullptr),"warp scratch upload");
      tensor_->record_transfer_bytes(bytes_,0,0);
    }
    else checked(cudaMemcpy(pointer_, source, bytes_, cudaMemcpyHostToDevice), "warp upload");
  }
  void download(void* target) const {
    if (tensor_) {
      checked(cudaMemcpyAsync(target,pointer_,bytes_,cudaMemcpyDeviceToHost,nullptr),"warp scalar download");
      tensor_->record_transfer_bytes(0,bytes_,0);
      checked(cudaStreamSynchronize(nullptr),"warp scalar completion");
    } else checked(cudaMemcpy(target, pointer_, bytes_, cudaMemcpyDeviceToHost), "warp download");
  }
 private:
  void* pointer_ = nullptr;
  std::size_t bytes_;
  std::shared_ptr<WbppDeviceTensor> tensor_;
};

int extent(py::ssize_t value) {
  // Reflection uses 2*extent, and the public shape contract uses int32 indices.
  if (value < 1 || value > std::numeric_limits<int>::max() / 2)
    throw py::value_error("warp dimensions must be positive and below 2^30");
  return static_cast<int>(value);
}

const std::vector<double>& constant_lut(int order) {
  // Image-independent filter constants. Each node is the nearest affine
  // adjustment of a six-tap Lanczos window satisfying its two moment equations.
  static const auto tables = [] {
    std::array<std::vector<double>, 3> tables;
    constexpr double pi = 3.141592653589793238462643383279502884;
    for (int order = 3; order <= 5; ++order) {
    auto& result = tables[order - 3];
    result.resize(2 * order * 4097);
    for (int node = 0; node <= 4096; ++node) {
      const double phase = node / 4096.0;
      double distance[10], base[10];
      double sum_d = 0, sum_dd = 0, sum_w = 0, sum_wd = 0;
      for (int tap = 0; tap < 2 * order; ++tap) {
        const double d = (tap - order + 1) - phase;
        distance[tap] = d;
        const double radius = std::abs(d);
        const double angle = radius * pi, window = (radius / order) * pi;
        base[tap] = radius >= order ? 0.0
            : (angle > 1.0e-7 ? std::sin(angle) / angle : 1.0) *
              (window > 1.0e-7 ? std::sin(window) / window : 1.0);
        sum_d += d;
        sum_dd += d * d;
        sum_w += base[tap];
        sum_wd += base[tap] * d;
      }
      const double determinant = 2.0 * order * sum_dd - sum_d * sum_d;
      const double intercept = ((1.0 - sum_w) * sum_dd + sum_wd * sum_d) / determinant;
      const double slope = (-2.0 * order * sum_wd - (1.0 - sum_w) * sum_d) / determinant;
      for (int tap = 0; tap < 2 * order; ++tap)
        result[tap * 4097 + node] = base[tap] + intercept + slope * distance[tap];
    }
    }
    return tables;
  }();
  return tables[order - 3];
}

const std::vector<float>& integer_constant_lut(int order) {
  // PCL_InitializeLanczosIntLUT: image-independent Float32 radial samples.
  // In particular i+j/65535 is not replaced with (i*65535+j)/65535.
  static const auto tables = [] {
    std::array<std::vector<float>, 3> result;
    constexpr double pi = 3.141592653589793238462643383279502884;
    for (int n = 3; n <= 5; ++n) {
      auto& table = result[n - 3];
      table.resize(n * 65535 + 1);
      for (int i = 0; i < n; ++i)
        for (int j = 0; j < 65535; ++j) {
          const double distance = i + j / 65535.0;
          const double angle = distance * pi, window = (distance / n) * pi;
          table[i * 65535 + j] = static_cast<float>(
              (angle > 1.0e-7 ? std::sin(angle) / angle : 1.0) *
              (window > 1.0e-7 ? std::sin(window) / window : 1.0));
        }
      table[n * 65535] = 0.0f;
    }
    return result;
  }();
  return tables[order - 3];
}

int registration_filter_radius(const double* h) {
  const double inv1 = 1.0 / std::fma(h[6], 1.0, std::fma(h[7], 1.0, h[8]));
  const double inv0 = 1.0 / h[8];
  const double dx = std::fma(inv1, std::fma(h[0], 1.0, std::fma(h[1], 1.0, h[2])), -(inv0 * h[2]));
  const double dy = std::fma(inv1, std::fma(h[3], 1.0, std::fma(h[4], 1.0, h[5])), -(inv0 * h[5]));
  const double radius = std::nearbyint(std::sqrt(std::fma(dx, dx, dy * dy)) * 0.8485281374238569);
  if (!std::isfinite(radius) || radius > std::numeric_limits<int>::max())
    throw py::value_error("homography has no finite representable interpolation filter radius");
  return std::max(2, static_cast<int>(radius));
}

py::dict warp_impl(
    py::object image_object, py::array_t<double, py::array::c_style | py::array::forcecast> matrix,
    int output_height, int output_width, int origin_x, int origin_y, int reference_width,
    double threshold, double fill, bool clip, bool use_lut, bool output_double,
    int interpolation, int radius_override, py::object coordinate_object, bool source_uint16,
    py::object workspace_budget = py::none()) {
  const bool device_mode = py::isinstance<WbppDeviceTensor>(image_object);
  std::shared_ptr<WbppDeviceTensor> device_image;
  py::array image;
  if (device_mode) device_image = image_object.cast<std::shared_ptr<WbppDeviceTensor>>();
  else image = image_object.cast<py::array>();
  if (device_mode ? device_image->spec().shape.size() != 2 :
      image.ndim() != 2 || !(image.flags() & py::array::c_style))
    throw py::value_error("warp image must be a C-contiguous two-dimensional array");
  const bool source_double = device_mode ? device_image->spec().dtype == WbppDeviceDType::F64 : image.dtype().is(py::dtype::of<double>());
  const bool is_u16 = device_mode ? device_image->spec().dtype == WbppDeviceDType::U16 : image.dtype().is(py::dtype::of<std::uint16_t>());
  const bool is_f32 = device_mode ? device_image->spec().dtype == WbppDeviceDType::F32 : image.dtype().is(py::dtype::of<float>());
  if (source_uint16 && !is_u16)
    throw py::value_error("integer warp image must contain native UInt16 samples");
  if (!source_uint16 && !source_double && !is_f32)
    throw py::value_error("warp image must contain native Float32 or Float64 samples");
  WbppWarpOptions options{};
  options.source_width = extent(device_mode ? device_image->spec().shape[1] : image.shape(1));
  options.source_height = extent(device_mode ? device_image->spec().shape[0] : image.shape(0));
  options.output_width = extent(output_width);
  options.output_height = extent(output_height);
  options.reference_width = extent(reference_width);
  if (origin_x < 0 || origin_y < 0 ||
      origin_x > std::numeric_limits<int>::max() - output_width ||
      origin_y > std::numeric_limits<int>::max() - output_height)
    throw py::value_error("warp origin must define a nonnegative int32 rectangle");
  if (origin_x > reference_width - output_width)
    throw py::value_error("warp output crop exceeds reference width");
  if (matrix.ndim() != 2 || matrix.shape(0) != 3 || matrix.shape(1) != 3)
    throw py::value_error("warp homography must be a 3 by 3 matrix");
  for (int i = 0; i < 9; ++i) {
    if (!std::isfinite(matrix.data()[i])) throw py::value_error("warp matrix must be finite");
    options.matrix[i] = matrix.data()[i];
  }
  if (!std::isfinite(threshold) || threshold > 1.0 || threshold < -1.0)
    throw py::value_error("warp clamping threshold must be in [-1,1]");
  if (!std::isfinite(fill) || (!output_double && std::abs(fill) > std::numeric_limits<float>::max()))
    throw py::value_error("warp fill must be finite and representable in the output dtype");
  options.origin_x = origin_x;
  options.origin_y = origin_y;
  options.clamping_threshold = static_cast<float>(threshold);
  options.fill_value = fill;
  options.clip_output = clip;
  options.use_lut = use_lut;
  if (interpolation < 0 || interpolation > 10)
    throw py::value_error("pixel interpolation must be a StarAlignment enum in [0,10]");
  if (radius_override < 0)
    throw py::value_error("filter radius override must be zero (automatic) or positive");
  options.filter_radius = interpolation >= 7
      ? (radius_override ? radius_override : registration_filter_radius(options.matrix)) : 2;
  options.interpolation = interpolation == 10
      ? (options.filter_radius > 4 ? 9 : options.filter_radius > 2 ? 7 : 4) : interpolation;
  const bool lanczos = options.interpolation >= 4 && options.interpolation <= 6;
  if (lanczos && options.clamping_threshold >= 1.0) options.clamping_threshold = -1.0;
  if (options.interpolation == 2) options.clamping_threshold = std::max(0.0, options.clamping_threshold);
  const double b = options.interpolation == 7 ? 1.0 / 3.0 : options.interpolation == 8 ? 0.0 : 1.0;
  const double c = options.interpolation == 7 ? 1.0 / 3.0 : options.interpolation == 8 ? 0.5 : 0.0;
  const double sixth = 1.0 / 6.0;
  const std::array<double, 7> coefficients = {
      (12 - 9*b - 6*c)*sixth, (-18 + 12*b + 6*c)*sixth, (6 - 2*b)*sixth,
      (-b - 6*c)*sixth, b + 5*c, (-12*b - 48*c)*sixth, (8*b + 24*c)*sixth};
  std::copy(coefficients.begin(), coefficients.end(), options.filter_coefficients);
  py::array coordinate_array;
  std::shared_ptr<WbppDeviceTensor> coordinate_tensor;
  const bool has_coordinates = !coordinate_object.is_none();
  if (has_coordinates) {
    if (device_mode) {
      if (!py::isinstance<WbppDeviceTensor>(coordinate_object))
        throw py::value_error("device warp requires a DeviceTensor coordinate map");
      coordinate_tensor = coordinate_object.cast<std::shared_ptr<WbppDeviceTensor>>();
      if (coordinate_tensor->spec().dtype != WbppDeviceDType::F64 ||
          coordinate_tensor->spec().shape != std::vector<std::int64_t>{output_height, reference_width, 2})
        throw py::value_error("coordinate map must be contiguous Float64[output_rows,reference_width,2]");
      if (coordinate_tensor->device_id() != device_image->device_id())
        throw py::value_error("warp coordinate map belongs to another GPU");
      if (!coordinate_tensor->shares_accounting_domain(*device_image))
        throw py::value_error("warp coordinate map belongs to another job");
    } else {
      coordinate_array = py::cast<py::array>(coordinate_object);
      if (!coordinate_array.dtype().is(py::dtype::of<double>()) ||
        !(coordinate_array.flags() & py::array::c_style) || coordinate_array.ndim() != 3 ||
        coordinate_array.shape(0) != output_height || coordinate_array.shape(1) != reference_width ||
        coordinate_array.shape(2) != 2)
      throw py::value_error("coordinate map must be contiguous Float64[output_rows,reference_width,2]");
    }
  }
  const std::size_t count = static_cast<std::size_t>(output_height) * output_width;
  const auto dtype = output_double ? py::dtype::of<double>() : py::dtype::of<float>();
  py::array pixels;
  py::array_t<std::uint8_t> valid;
  std::shared_ptr<WbppDeviceTensor> device_pixels, device_valid;
  if (!device_mode) {
    pixels = py::array(dtype, {output_height, output_width});
    valid = py::array_t<std::uint8_t>({output_height, output_width});
  }
  const std::size_t row_pair_bytes = !source_uint16 && use_lut && lanczos
      ? static_cast<std::size_t>(reference_width) * output_height : 1;
  const std::size_t table_bytes = source_uint16
      ? (lanczos ? integer_constant_lut(options.interpolation - 1).size() * sizeof(float) : 0)
      : constant_lut(lanczos ? options.interpolation - 1 : 3).size() * sizeof(double);
  const std::size_t workspace_bytes = row_pair_bytes + table_bytes + sizeof(WbppWarpStatistics);
  if (device_mode && !workspace_budget.is_none() && workspace_bytes > workspace_budget.cast<std::size_t>())
    throw py::value_error("device warp workspace exceeds its admitted budget");
  WbppWarpStatistics statistics{};
  {
    py::gil_scoped_release release;
    std::unique_ptr<WbppCudaDeviceGuard> device_guard;
    WbppDeviceReadLease image_lease, coordinate_lease;
    std::unique_ptr<Buffer> source, output, mask;
    const void* source_pointer = nullptr;
    void* output_pointer = nullptr;
    std::uint8_t* mask_pointer = nullptr;
    if (device_mode) {
      device_guard = std::make_unique<WbppCudaDeviceGuard>(device_image->device_id());
      image_lease = device_image->read(nullptr);
      source_pointer = image_lease.data();
      device_pixels = device_image->allocate_like(glass_wbpp_tensor_spec(
          output_double ? WbppDeviceDType::F64 : WbppDeviceDType::F32, {output_height, output_width}), nullptr);
      device_valid = device_image->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,
          {output_height, output_width}), nullptr);
      output_pointer = device_pixels->mutable_data(nullptr);
      mask_pointer = static_cast<std::uint8_t*>(device_valid->mutable_data(nullptr));
    } else {
      source = std::make_unique<Buffer>(static_cast<std::size_t>(image.nbytes()));
      source->upload(image.data()); source_pointer = source->get();
      output = std::make_unique<Buffer>(count * (output_double ? sizeof(double) : sizeof(float)));
      mask = std::make_unique<Buffer>(count); output_pointer = output->get();
      mask_pointer = static_cast<std::uint8_t*>(mask->get());
    }
    Buffer stats(sizeof(statistics),device_image.get()), row_pairs(row_pair_bytes,device_image.get());
    std::unique_ptr<Buffer> coordinates;
    const double* coordinate_pointer = nullptr;
    if (has_coordinates) {
      if (device_mode) {
        coordinate_lease = coordinate_tensor->read(nullptr);
        coordinate_pointer = static_cast<const double*>(coordinate_lease.data());
      } else {
        coordinates = std::make_unique<Buffer>(static_cast<std::size_t>(coordinate_array.nbytes()));
        coordinates->upload(coordinate_array.data());
        coordinate_pointer = static_cast<const double*>(coordinates->get());
      }
    }
    stats.upload(&statistics);
    auto* stats_device = static_cast<WbppWarpStatistics*>(stats.get());
    std::unique_ptr<Buffer> table;
    if (source_uint16) {
      if (lanczos) {
        const auto& lut = integer_constant_lut(options.interpolation - 1);
        table = std::make_unique<Buffer>(lut.size() * sizeof(float),device_image.get());
        table->upload(lut.data());
      }
      glass_wbpp_warp_uint16_launch(static_cast<const std::uint16_t*>(source_pointer),
          static_cast<float*>(output_pointer), mask_pointer, coordinate_pointer,
          table ? static_cast<const float*>(table->get()) : nullptr, options, stats_device);
    } else {
      const auto& lut = constant_lut(lanczos ? options.interpolation - 1 : 3);
      table = std::make_unique<Buffer>(lut.size() * sizeof(double),device_image.get());
      if (use_lut) table->upload(lut.data());
      glass_wbpp_warp_validate(source_pointer, source_double,
          device_mode ? device_image->spec().elements : static_cast<std::size_t>(image.size()), stats_device);
      checked(cudaGetLastError(), "warp source validation");
      stats.download(&statistics);
      if (statistics.invalid_source)
        throw std::invalid_argument("warp source contains nonfinite samples");
      glass_wbpp_warp_launch(source_pointer, source_double, output_pointer, output_double,
                            mask_pointer,
                            static_cast<std::uint8_t*>(row_pairs.get()),
                            coordinate_pointer,
                            static_cast<const double*>(table->get()), options, stats_device);
    }
    checked(cudaGetLastError(), "warp kernel launch");
    stats.download(&statistics);
    if (statistics.invalid_output)
      throw std::invalid_argument("warp interpolation produced nonfinite samples");
    if (device_mode) { device_pixels->publish(nullptr); device_valid->publish(nullptr); }
    else { output->download(pixels.mutable_data()); mask->download(valid.mutable_data()); }
  }
  py::dict audit;
  audit["inside"] = statistics.inside;
  audit["outside"] = statistics.outside;
  audit["clipped_low"] = statistics.clipped_low;
  audit["clipped_high"] = statistics.clipped_high;
  audit["invalid_source"] = statistics.invalid_source;
  audit["invalid_output"] = statistics.invalid_output;
  audit["resolved_interpolation"] = options.interpolation;
  audit["filter_radius"] = options.filter_radius;
  audit["effective_clamping_threshold"] = options.clamping_threshold;
  py::dict result;
  result["pixels"] = device_mode ? py::cast(device_pixels) : py::object(pixels);
  result["valid"] = device_mode ? py::cast(device_valid) : py::object(valid);
  result["workspace_bytes"] = workspace_bytes;
  result["statistics"] = audit;
  return result;
}

py::dict warp_homography(
    py::array image, py::array_t<double, py::array::c_style | py::array::forcecast> matrix,
    int output_height, int output_width, int origin_x, int origin_y, int reference_width,
    double threshold, double fill, bool clip, bool use_lut, bool output_double,
    int interpolation, int radius_override, py::object coordinate_object) {
  return warp_impl(image, matrix, output_height, output_width, origin_x, origin_y,
                   reference_width, threshold, fill, clip, use_lut, output_double,
                   interpolation, radius_override, coordinate_object, false);
}

py::dict warp_homography_uint16(
    py::array image, py::array_t<double, py::array::c_style | py::array::forcecast> matrix,
    int output_height, int output_width, int origin_x, int origin_y, int reference_width,
    double threshold, double fill, int interpolation, int radius_override,
    py::object coordinate_object) {
  return warp_impl(image, matrix, output_height, output_width, origin_x, origin_y,
                   reference_width, threshold, fill, true, true, false,
                   interpolation, radius_override, coordinate_object, true);
}

}  // namespace

void glass_wbpp_register_warp(pybind11::module_& module) {
  module.attr("cuda_warp_device_inputs") = true;
  module.attr("cuda_homography_warp") = true;
  module.attr("cuda_warp_interpolation_modes") = true;
  module.attr("cuda_warp_coordinate_maps") = true;
  module.attr("cuda_warp_uint16") = true;
  module.attr("warp_uint16_arithmetic") = "integer_lut65535_f32_weights_u16_rne_f32_reciprocal_v1";
  module.attr("warp_arithmetic") = "lanczos3_moment_lut4096_fma_row_v1";
  module.def("warp_homography", &warp_homography,
             py::arg("image"), py::arg("matrix"), py::arg("output_height"), py::arg("output_width"),
             py::arg("origin_x"), py::arg("origin_y"), py::arg("reference_width"), py::arg("clamping_threshold"),
             py::arg("fill_value"), py::arg("clip_output"), py::arg("use_lut"), py::arg("output_double"),
             py::arg("pixel_interpolation") = 4, py::arg("filter_radius") = 0,
             py::arg("coordinate_map") = py::none());
  module.def("warp_homography_uint16", &warp_homography_uint16,
             py::arg("image"), py::arg("matrix"), py::arg("output_height"), py::arg("output_width"),
             py::arg("origin_x"), py::arg("origin_y"), py::arg("reference_width"),
             py::arg("clamping_threshold"), py::arg("fill_value"),
             py::arg("pixel_interpolation") = 4, py::arg("filter_radius") = 0,
             py::arg("coordinate_map") = py::none());
  module.def("warp_homography_device", [](std::shared_ptr<WbppDeviceTensor> image,
      py::array_t<double, py::array::c_style | py::array::forcecast> matrix,
      int h,int w,int x,int y,int rw,double threshold,double fill,bool clip,bool lut,bool out_double,
      int interpolation,int radius,py::object coordinates,py::object budget) {
    return warp_impl(py::cast(image),matrix,h,w,x,y,rw,threshold,fill,clip,lut,out_double,
                     interpolation,radius,coordinates,false,budget);
  }, py::arg("image"),py::arg("matrix"),py::arg("output_height"),py::arg("output_width"),
     py::arg("origin_x"),py::arg("origin_y"),py::arg("reference_width"),py::arg("clamping_threshold"),
     py::arg("fill_value"),py::arg("clip_output"),py::arg("use_lut"),py::arg("output_double"),
     py::arg("pixel_interpolation")=4,py::arg("filter_radius")=0,py::arg("coordinate_map")=py::none(),
     py::arg("workspace_bytes")=py::none());
  module.def("warp_homography_uint16_device", [](std::shared_ptr<WbppDeviceTensor> image,
      py::array_t<double, py::array::c_style | py::array::forcecast> matrix,
      int h,int w,int x,int y,int rw,double threshold,double fill,
      int interpolation,int radius,py::object coordinates,py::object budget) {
    return warp_impl(py::cast(image),matrix,h,w,x,y,rw,threshold,fill,true,true,false,
                     interpolation,radius,coordinates,true,budget);
  }, py::arg("image"),py::arg("matrix"),py::arg("output_height"),py::arg("output_width"),
     py::arg("origin_x"),py::arg("origin_y"),py::arg("reference_width"),py::arg("clamping_threshold"),
     py::arg("fill_value"),py::arg("pixel_interpolation")=4,py::arg("filter_radius")=0,
     py::arg("coordinate_map")=py::none(),py::arg("workspace_bytes")=py::none());
}
