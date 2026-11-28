#include "wbpp_warp_grid.hpp"
#include "wbpp_device_tensor.hpp"
#include "wbpp_cuda_device_guard.hpp"
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <memory>
namespace py = pybind11;
namespace {
void checked(cudaError_t error, const char* label) {
  if (error != cudaSuccess) throw std::runtime_error(std::string(label) + ": " + cudaGetErrorString(error));
}
struct Buffer {
  void* value = nullptr;
  std::shared_ptr<WbppDeviceTensor> tensor;
  explicit Buffer(std::size_t bytes,const WbppDeviceTensor* owner=nullptr) {
    if(owner) {
      tensor=owner->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,{static_cast<std::int64_t>(bytes)}),nullptr);
      value=tensor->mutable_data(nullptr);
    } else checked(cudaMalloc(&value, bytes), "grid allocation");
  }
  ~Buffer() {
    if(tensor) { try {tensor->publish(nullptr);}catch(...){} }
    else if (value) cudaFree(value);
  }
  Buffer(const Buffer&) = delete;
};
py::array_t<double> grid_coordinates(py::array_t<double, py::array::c_style> nodes,
    int reference_width, int reference_height, int grid_x, int grid_y,
    int output_x, int output_y, int output_width, int output_height, double delta) {
  if (nodes.ndim() != 3 || nodes.shape(2) != 2 || nodes.shape(0) < 2 || nodes.shape(1) < 2)
    throw py::value_error("coordinate grid needs Float64[rows>=2,columns>=2,2]");
  if (reference_width < 1 || reference_height < 1 || output_width < 1 || output_height < 1 ||
      !std::isfinite(delta) || delta <= 0.0 || 1.0 + delta == 1.0)
    throw py::value_error("grid dimensions and delta must be positive");
  if (output_x < grid_x || output_y < grid_y ||
      static_cast<std::int64_t>(output_x) + output_width > static_cast<std::int64_t>(grid_x) + reference_width ||
      static_cast<std::int64_t>(output_y) + output_height > static_cast<std::int64_t>(grid_y) + reference_height)
    throw py::value_error("coordinate grid output rectangle must lie inside its reference rectangle");
  if (nodes.shape(1) != 1.0 + std::ceil(reference_width / delta) ||
      nodes.shape(0) != 1.0 + std::ceil(reference_height / delta) ||
      nodes.shape(0) >= std::numeric_limits<int>::max() - 4 ||
      nodes.shape(1) >= std::numeric_limits<int>::max() - 4)
    throw py::value_error("coordinate node geometry must equal 1+ceil(reference/delta)");
  WbppCoordinateGrid o{static_cast<int>(nodes.shape(1)), static_cast<int>(nodes.shape(0)),
    output_width, output_height, grid_x, grid_y, output_x, output_y, delta};
  py::array_t<double> result({output_height, output_width, 2});
  {
    py::gil_scoped_release release;
    Buffer input(static_cast<std::size_t>(nodes.nbytes()));
    Buffer padded(static_cast<std::size_t>(o.columns + 4) * (o.rows + 4) * 2 * sizeof(double));
    Buffer output(static_cast<std::size_t>(result.nbytes())), invalid(sizeof(std::uint32_t));
    checked(cudaMemcpy(input.value, nodes.data(), nodes.nbytes(), cudaMemcpyHostToDevice), "grid upload");
    checked(cudaMemset(invalid.value, 0, sizeof(std::uint32_t)), "grid validation reset");
    glass_wbpp_coordinate_grid_launch(static_cast<const double*>(input.value), static_cast<double*>(padded.value),
      static_cast<double*>(output.value), static_cast<std::uint32_t*>(invalid.value), o);
    checked(cudaGetLastError(), "coordinate grid launch");
    std::uint32_t flags = 0;
    checked(cudaMemcpy(&flags, invalid.value, sizeof(flags), cudaMemcpyDeviceToHost), "grid validation download");
    if (flags) throw std::invalid_argument("coordinate grid contains or produced nonfinite values");
    checked(cudaMemcpy(result.mutable_data(), output.value, result.nbytes(), cudaMemcpyDeviceToHost), "coordinate grid download");
  }
  return result;
}
py::array_t<double> grid_points(py::array_t<double, py::array::c_style> nodes,
    py::array_t<double, py::array::c_style> points, int grid_x, int grid_y, double delta) {
  if (nodes.ndim() != 3 || nodes.shape(2) != 2 || nodes.shape(0) < 2 || nodes.shape(1) < 2 ||
      nodes.shape(0) >= std::numeric_limits<int>::max() - 4 ||
      nodes.shape(1) >= std::numeric_limits<int>::max() - 4)
    throw py::value_error("coordinate grid needs Float64[rows>=2,columns>=2,2]");
  if (points.ndim() != 2 || points.shape(1) != 2 ||
      points.shape(0) >= std::numeric_limits<int>::max())
    throw py::value_error("coordinate query points must be Float64[N,2]");
  if (!std::isfinite(delta) || delta <= 0.0 || 1.0 + delta == 1.0)
    throw py::value_error("grid delta must be positive and numerically significant");
  WbppCoordinateGrid o{static_cast<int>(nodes.shape(1)), static_cast<int>(nodes.shape(0)),
    0, 0, grid_x, grid_y, 0, 0, delta};
  py::array_t<double> result({points.shape(0), static_cast<py::ssize_t>(2)});
  {
    py::gil_scoped_release release;
    Buffer input(static_cast<std::size_t>(nodes.nbytes()));
    Buffer padded(static_cast<std::size_t>(o.columns + 4) * (o.rows + 4) * 2 * sizeof(double));
    Buffer query(points.size() ? static_cast<std::size_t>(points.nbytes()) : sizeof(double));
    Buffer output(result.size() ? static_cast<std::size_t>(result.nbytes()) : sizeof(double));
    Buffer invalid(sizeof(std::uint32_t));
    checked(cudaMemcpy(input.value, nodes.data(), nodes.nbytes(), cudaMemcpyHostToDevice), "grid upload");
    if (points.size()) checked(cudaMemcpy(query.value, points.data(), points.nbytes(), cudaMemcpyHostToDevice), "grid points upload");
    checked(cudaMemset(invalid.value, 0, sizeof(std::uint32_t)), "grid validation reset");
    glass_wbpp_coordinate_grid_points_launch(static_cast<const double*>(input.value),
      static_cast<double*>(padded.value), static_cast<const double*>(query.value),
      static_cast<double*>(output.value), static_cast<std::size_t>(points.shape(0)),
      static_cast<std::uint32_t*>(invalid.value), o);
    checked(cudaGetLastError(), "coordinate grid points launch");
    std::uint32_t flags = 0;
    checked(cudaMemcpy(&flags, invalid.value, sizeof(flags), cudaMemcpyDeviceToHost), "grid validation download");
    if (flags & 4U) throw std::invalid_argument("grid query is nonfinite or outside complete padded interpolation support");
    if (flags) throw std::invalid_argument("coordinate grid contains or produced nonfinite values");
    if (result.size()) checked(cudaMemcpy(result.mutable_data(), output.value, result.nbytes(), cudaMemcpyDeviceToHost), "coordinate points download");
  }
  return result;
}
std::shared_ptr<WbppDeviceTensor> grid_coordinates_device(
    const WbppDeviceTensor& nodes, int rw, int rh, int gx, int gy,
    int ox, int oy, int ow, int oh, double delta, py::object budget) {
  const auto& spec = nodes.spec();
  if (spec.dtype != WbppDeviceDType::F64 || spec.shape.size()!=3 || spec.shape[2]!=2 ||
      spec.shape[0]<2 || spec.shape[1]<2 || spec.shape[0]>=std::numeric_limits<int>::max()-4 ||
      spec.shape[1]>=std::numeric_limits<int>::max()-4)
    throw py::value_error("coordinate grid needs Float64[rows>=2,columns>=2,2]");
  if (rw<1 || rh<1 || ow<1 || oh<1 || !std::isfinite(delta) || delta<=0 || 1.+delta==1.)
    throw py::value_error("grid dimensions and delta must be positive");
  if (ox<gx || oy<gy || std::int64_t(ox)+ow>std::int64_t(gx)+rw || std::int64_t(oy)+oh>std::int64_t(gy)+rh)
    throw py::value_error("coordinate grid output rectangle must lie inside its reference rectangle");
  if (spec.shape[1]!=1.+std::ceil(rw/delta) || spec.shape[0]!=1.+std::ceil(rh/delta))
    throw py::value_error("coordinate node geometry must equal 1+ceil(reference/delta)");
  WbppCoordinateGrid options{int(spec.shape[1]),int(spec.shape[0]),ow,oh,gx,gy,ox,oy,delta};
  const auto padded_spec = glass_wbpp_tensor_spec(WbppDeviceDType::F64,
      {spec.shape[0]+4,spec.shape[1]+4,2});
  const auto required = padded_spec.nbytes + sizeof(std::uint32_t);
  if (!budget.is_none() && required>budget.cast<std::size_t>())
    throw py::value_error("device coordinate grid workspace exceeds its admitted budget");
  std::shared_ptr<WbppDeviceTensor> output;
  {
    py::gil_scoped_release release;
    WbppCudaDeviceGuard guard(nodes.device_id());
    auto input = nodes.read(nullptr);
    output = nodes.allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::F64,{oh,ow,2}),nullptr);
    Buffer padded(padded_spec.nbytes,&nodes), invalid(sizeof(std::uint32_t),&nodes);
    checked(cudaMemsetAsync(invalid.value,0,sizeof(std::uint32_t),nullptr),"grid validation reset");
    glass_wbpp_coordinate_grid_launch(static_cast<const double*>(input.data()),
        static_cast<double*>(padded.value),static_cast<double*>(output->mutable_data(nullptr)),
        static_cast<std::uint32_t*>(invalid.value),options);
    checked(cudaGetLastError(),"device coordinate grid launch");
    std::uint32_t flags=0;
    checked(cudaMemcpyAsync(&flags,invalid.value,sizeof(flags),cudaMemcpyDeviceToHost,nullptr),"grid validation download");
    nodes.record_transfer_bytes(0,sizeof(flags),0);
    checked(cudaStreamSynchronize(nullptr),"grid validation completion");
    if (flags) throw std::invalid_argument("coordinate grid contains or produced nonfinite values");
    output->publish(nullptr);
  }
  return output;
}
}
void glass_wbpp_register_warp_grid(py::module_& module) {
  module.attr("cuda_warp_coordinate_grid") = true;
  module.attr("cuda_warp_coordinate_grid_points") = true;
  module.attr("cuda_warp_coordinate_grid_device") = true;
  module.def("interpolate_coordinate_grid_device", &grid_coordinates_device,
    py::arg("nodes"), py::arg("reference_width"), py::arg("reference_height"),
    py::arg("grid_x"), py::arg("grid_y"), py::arg("output_x"), py::arg("output_y"),
    py::arg("output_width"), py::arg("output_height"), py::arg("delta"),
    py::arg("workspace_bytes")=py::none());
  module.def("interpolate_coordinate_grid", &grid_coordinates,
    py::arg("nodes"), py::arg("reference_width"), py::arg("reference_height"),
    py::arg("grid_x"), py::arg("grid_y"), py::arg("output_x"), py::arg("output_y"),
    py::arg("output_width"), py::arg("output_height"), py::arg("delta"));
  module.def("interpolate_grid_points", &grid_points, py::arg("nodes"), py::arg("points"),
    py::arg("grid_x"), py::arg("grid_y"), py::arg("delta"));
}
