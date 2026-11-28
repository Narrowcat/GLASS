#include "wbpp_cosmetic.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <cstring>

namespace py = pybind11;
namespace {
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Bytes = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
void validate(Floats image) {
  if (image.ndim() != 2 || image.shape(0) < 1 || image.shape(1) < 1 ||
      image.shape(0) > std::numeric_limits<int>::max() ||
      image.shape(1) > std::numeric_limits<int>::max())
    throw py::value_error("cosmetic correction requires a nonempty 2-D float image");
  for (py::ssize_t i = 0; i < image.size(); ++i)
    if (!std::isfinite(image.data()[i])) throw py::value_error("nonfinite cosmetic input");
}
py::dict device_statistics(const glass_wbpp::CosmeticDeviceStatistics& s) {
  py::dict out;
  out["center"]=s.center;out["mad_low"]=s.mad_low;out["mad_high"]=s.mad_high;
  out["sigma_low"]=s.sigma_low;out["sigma_high"]=s.sigma_high;
  out["threshold_low"]=s.threshold_low;out["threshold_high"]=s.threshold_high;
  out["low_count"]=s.low_count;out["high_count"]=s.high_count;
  return out;
}
py::dict device_info(const glass_wbpp::CosmeticDeviceContext& context) {
  const auto s=context.info();py::dict out=device_statistics(s.statistics);
  out["width"]=s.width;out["height"]=s.height;out["device_id"]=s.device_id;
  out["closed"]=s.closed;out["low_enabled"]=s.low;out["high_enabled"]=s.high;
  out["low_sigma_parameter"]=s.low_sigma;out["high_sigma_parameter"]=s.high_sigma;
  out["defect_count"]=s.defect_count;out["persistent_bytes"]=s.persistent_bytes;
  out["prepare_workspace_bytes"]=s.prepare_workspace_bytes;out["apply_count"]=s.apply_count;
  out["prepare_peak_extra_bytes"]=s.prepare_peak_extra_bytes;
  out["device_copy_bytes"]=s.device_copy_bytes;out["scalar_download_bytes"]=s.scalar_download_bytes;
  out["whole_image_h2d_bytes"]=0;out["whole_image_d2h_bytes"]=0;
  out["workspace_accounting"]="job_device_tensor_allocate_like";
  out["transfer_counter_scope"]="completed_context_stages";
  out["compute_stream"]="legacy_default_nullptr";
  return out;
}
py::dict device_estimate(int width,int height) {
  const auto e=glass_wbpp::cosmetic_device_estimate(width,height);py::dict out;
  out["pixels"]=e.pixels;out["algorithm_scratch_bound_bytes"]=e.algorithm_scratch_bound_bytes;
  out["map_workspace_bytes"]=e.map_workspace_bytes;out["prepare_peak_extra_bytes"]=e.prepare_peak_extra_bytes;
  out["persistent_max_bytes"]=e.persistent_max_bytes;out["apply_extra_bytes"]=e.apply_extra_bytes;
  return out;
}
py::dict build_map(Floats image, bool low, bool high, int low_sigma, int high_sigma) {
  validate(image);
  if (image.shape(0) < 7 || image.shape(1) < 7)
    throw py::value_error("cosmetic map requires both dimensions >= 7");
  if (low_sigma < 1 || low_sigma > 100 || high_sigma < 1 || high_sigma > 100)
    throw py::value_error("cosmetic sigma must be an integer in [1,100]");
  glass_wbpp::CosmeticMapResult result;
  {
    py::gil_scoped_release release;
    result = glass_wbpp::cosmetic_map_cuda(image.data(), static_cast<int>(image.shape(1)),
        static_cast<int>(image.shape(0)), low, high, low_sigma, high_sigma);
  }
  Bytes mask({image.shape(0), image.shape(1)});
  std::memcpy(mask.mutable_data(), result.mask.data(), result.mask.size());
  py::dict out;
  out["mask"] = mask;
  out["center"] = result.center;
  out["mad_low"] = result.mad_low;
  out["mad_high"] = result.mad_high;
  out["sigma_low"] = result.sigma_low;
  out["sigma_high"] = result.sigma_high;
  out["threshold_low"] = result.threshold_low;
  out["threshold_high"] = result.threshold_high;
  return out;
}
Floats apply(Floats image, Bytes mask, int radius, int step) {
  validate(image);
  if (mask.ndim() != 2 || mask.shape(0) != image.shape(0) || mask.shape(1) != image.shape(1))
    throw py::value_error("cosmetic mask dimensions must match the image");
  if (radius < 1 || radius > 10) throw py::value_error("cosmetic radius must be in [1,10]");
  if (step < 1 || step > 3) throw py::value_error("cosmetic sampling step must be in [1,3]");
  if (image.size() < 2) throw py::value_error("cosmetic image must contain a neighbor");
  for (py::ssize_t i = 0; i < mask.size(); ++i)
    if (mask.data()[i] > 2) throw py::value_error("cosmetic mask codes must be 0,1,2");
  Floats out({image.shape(0), image.shape(1)});
  {
    py::gil_scoped_release release;
    glass_wbpp::cosmetic_apply_cuda(image.data(), mask.data(), out.mutable_data(),
        static_cast<int>(image.shape(1)), static_cast<int>(image.shape(0)), radius, step);
  }
  return out;
}
py::dict calibrate(Floats target, py::object bias_object, Floats dark, py::object flat_object,
                   bool calibrate_dark, double input_pedestal, double bias_pedestal,
                   double dark_pedestal, double flat_pedestal, double flat_clipping,
                   bool automatic, int literal_pedestal, double auto_limit,
                   bool low, bool high, int low_sigma, int high_sigma, int radius) {
  validate(target); validate(dark);
  if (target.shape(0)<7 || target.shape(1)<7 || low_sigma<1 || low_sigma>100 ||
      high_sigma<1 || high_sigma>100 || radius<1 || radius>10)
    throw py::value_error("unsupported cosmetic calibration geometry or controls");
  auto master=[&](py::object object) {
    if(object.is_none())return Floats(0);
    auto value=object.cast<Floats>();validate(value);
    if(value.shape(0)!=target.shape(0) || value.shape(1)!=target.shape(1))
      throw py::value_error("master dimensions differ from target");
    return value;
  };
  auto bias=master(bias_object),flat=master(flat_object);
  if(dark.shape(0)!=target.shape(0) || dark.shape(1)!=target.shape(1))
    throw py::value_error("dark dimensions differ from target");
  for(double s:{input_pedestal,bias_pedestal,dark_pedestal,flat_pedestal,flat_clipping,auto_limit})
    if(!std::isfinite(s))throw py::value_error("calibration scalar must be finite");
  if(flat_clipping<0 || flat_clipping>0.25 || auto_limit<=0 || auto_limit>0.01 ||
      literal_pedestal<0 || literal_pedestal>65535)
    throw py::value_error("calibration controls out of range");
  WbppCalibrationOptions options{input_pedestal,bias_pedestal,dark_pedestal,flat_pedestal,
      flat_clipping,auto_limit,literal_pedestal,calibrate_dark,automatic};
  Floats pixels({target.shape(0),target.shape(1)});
  glass_wbpp::CosmeticCalibrationResult result;
  {
    py::gil_scoped_release release;
    result=glass_wbpp::calibrate_cosmetic_cuda(target.data(),bias.size()?bias.data():nullptr,
        dark.data(),flat.size()?flat.data():nullptr,pixels.mutable_data(),
        static_cast<int>(target.shape(1)),static_cast<int>(target.shape(0)),options,
        low,high,low_sigma,high_sigma,radius);
  }
  const auto& s=result.calibration;const auto& c=result.cosmetic;
  std::size_t nl=0,nh=0;
  for(auto value:c.mask) {nl+=value==1;nh+=value==2;}
  py::dict out;
  out["pixels"]=pixels;
  out["flat_scale"]=flat.size()?py::cast(s.flat_scale):py::none();
  out["flat_reciprocal"]=flat.size()?py::cast(s.flat_reciprocal):py::none();
  out["flat_scalar_reciprocal"]=flat.size()?py::cast(s.flat_scalar_reciprocal):py::none();
  out["flat_divisor_guarded_pixels"]=s.flat_guarded;
  out["output_pedestal_dn"]=s.output_pedestal_dn;
  out["clipped_low_count"]=s.clipped_low;
  out["clipped_high_count"]=s.clipped_high;
  out["auto_tail_count"]=s.auto_tail_count;
  out["cosmetic_low_count"]=nl;out["cosmetic_high_count"]=nh;
  out["cosmetic_threshold_low"]=c.threshold_low;out["cosmetic_threshold_high"]=c.threshold_high;
  return out;
}
}
void glass_wbpp_register_cosmetic(py::module_& module) {
  module.attr("cuda_cosmetic") = true;
  module.attr("cuda_cosmetic_device") = true;
  using DeviceContext=glass_wbpp::CosmeticDeviceContext;
  py::class_<DeviceContext,std::shared_ptr<DeviceContext>>(module,"CosmeticDeviceContext")
      .def(py::init([](std::shared_ptr<WbppDeviceTensor> dark,bool low,bool high,int ls,int hs) {
        if(!dark)throw py::value_error("prepared dark DeviceTensor is required");
        py::gil_scoped_release release;
        return std::make_shared<DeviceContext>(*dark,low,high,ls,hs);
      }),py::arg("prepared_dark"),py::arg("low")=false,py::arg("high")=true,
         py::arg("low_sigma")=5,py::arg("high_sigma")=10)
      .def("apply_device",[](DeviceContext& context,std::shared_ptr<WbppDeviceTensor> input,int radius,int step) {
        if(!input)throw py::value_error("calibrated DeviceTensor is required");
        std::shared_ptr<WbppDeviceTensor> result;
        {py::gil_scoped_release release;result=context.apply(*input,radius,step);}
        py::dict out;out["pixels"]=result;out["audit"]=device_info(context);return out;
      },py::arg("calibrated"),py::arg("radius")=1,py::arg("sampling_step")=1)
      .def("mask_tensor",&DeviceContext::mask)
      .def("info",&device_info)
      .def("close",&DeviceContext::close,py::call_guard<py::gil_scoped_release>());
  module.def("cosmetic_device_estimate",&device_estimate,py::arg("width"),py::arg("height"));
  module.def("cosmetic_map", &build_map, py::arg("master_dark"), py::arg("low") = false,
             py::arg("high") = true, py::arg("low_sigma") = 5, py::arg("high_sigma") = 10);
  module.def("cosmetic_apply", &apply, py::arg("image"), py::arg("mask"), py::arg("radius") = 1,
             py::arg("sampling_step") = 1);
  module.def("calibrate_cosmetic", &calibrate,
      py::arg("image"),py::arg("bias"),py::arg("dark"),py::arg("flat"),
      py::arg("calibrate_dark"),py::arg("input_pedestal_dn"),py::arg("bias_pedestal_dn"),
      py::arg("dark_pedestal_dn"),py::arg("flat_pedestal_dn"),py::arg("flat_clipping"),
      py::arg("automatic_pedestal"),py::arg("literal_pedestal_dn"),py::arg("auto_limit"),
      py::arg("low"),py::arg("high"),py::arg("low_sigma"),py::arg("high_sigma"),py::arg("radius"));
}
