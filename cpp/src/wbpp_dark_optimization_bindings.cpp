#include "wbpp_dark_optimization.hpp"
#include "wbpp_calibration_extensions.hpp"
#include "wbpp_cuda_device_guard.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <algorithm>
#include <limits>

namespace py = pybind11;
namespace {
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
void add_scheduling(py::dict& out,const WbppDarkOptimizationResult& result) {
  out["row_combination"]=result.row_combination;out["host_row_buffer_bytes"]=result.host_row_buffer_bytes;
  out["readback_bytes"]=result.readback_bytes;out["host_value_argument_bytes"]=result.host_value_argument_bytes;
  out["synchronizations"]=result.synchronizations;
}
py::dict optimize_impl(Floats target, Floats dark, float low, float threshold, int window, int bin,
                       bool parallel) {
  if ((target.ndim()!=2 && target.ndim()!=3) || (dark.ndim()!=2 && dark.ndim()!=3))
    throw py::value_error("dark optimization expects HW or CHW arrays");
  int td=int(target.ndim()),dd=int(dark.ndim());
  auto h=target.shape(td-2),w=target.shape(td-1);
  auto tc=td==3?target.shape(0):1,dc=dd==3?dark.shape(0):1;
  if(h<1 || w<1 || h>65535 || w>65535 || tc<1 || tc>3 || dc<1 || dc>tc ||
      h!=dark.shape(dd-2) || w!=dark.shape(dd-1))
    throw py::value_error("incompatible dark optimization geometry/channels");
  if(!std::isfinite(low)||low<0||low>10 || !std::isfinite(threshold)||threshold<0||threshold>1 ||
      window<0 || window>65535 || bin<1 || bin>3 || h/bin<2 || w/bin<2 || (bin>1 && (tc!=1 || dc!=1)))
    throw py::value_error("invalid dark optimization controls");
  for(py::ssize_t i=0;i<target.size();++i)if(!std::isfinite(target.data()[i]))throw py::value_error("nonfinite target");
  for(py::ssize_t i=0;i<dark.size();++i)if(!std::isfinite(dark.data()[i]))throw py::value_error("nonfinite dark");
  WbppDarkOptimizationResult result;
  { py::gil_scoped_release release;
    result=glass_wbpp_dark_optimization(target.data(),dark.data(),int(w),int(h),int(tc),int(dc),low,threshold,window,bin,parallel);
  }
  py::dict out;
  Floats factors(result.factors.size());
  std::copy(result.factors.begin(),result.factors.end(),factors.mutable_data());
  out["factors"]=factors;out["medians"]=result.medians;out["mads"]=result.mads;
  out["thresholds"]=result.thresholds;out["retained"]=result.retained;
  out["evaluations"]=result.evaluations;out["disabled"]=result.disabled;
  out["rectangle_xywh"]=py::make_tuple(result.x,result.y,result.width,result.height);
  add_scheduling(out,result);
  return out;
}
py::dict optimize(Floats target,Floats dark,float low,float threshold,int window,int bin) {
  return optimize_impl(target,dark,low,threshold,window,bin,false);
}
py::dict optimize_parallel(Floats target,Floats dark,float low,float threshold,int window,int bin) {
  return optimize_impl(target,dark,low,threshold,window,bin,true);
}
py::dict optimize_device(std::shared_ptr<WbppDeviceTensor> target,std::shared_ptr<WbppDeviceTensor> dark,
    float low,float threshold,int window,int bin,std::shared_ptr<WbppCalibrationWorkspace> workspace) {
  auto geometry=[](const std::shared_ptr<WbppDeviceTensor>& image){
    if(!image||image->spec().dtype!=WbppDeviceDType::F32)throw py::value_error("dark device input requires Float32");
    const auto& s=image->spec().shape;if(s.size()!=2&&s.size()!=3)throw py::value_error("dark device input requires HW or CHW");
    return std::vector<std::int64_t>{s.size()==2?1:s[0],s[s.size()-2],s.back()};
  };
  const auto t=geometry(target),d=geometry(dark);
  const auto tc=t[0],h=t[1],w=t[2],dc=d[0];
  if(tc<1||tc>3||dc<1||dc>tc||h!=d[1]||w!=d[2]||h>65535||w>65535||target->device_id()!=dark->device_id()||!target->shares_accounting_domain(*dark))
    throw py::value_error("incompatible dark optimization device geometry/channels");
  if(!std::isfinite(low)||low<0||low>10||!std::isfinite(threshold)||threshold<0||threshold>1||
      window<0||window>65535||bin<1||bin>3||h/bin<2||w/bin<2||(bin>1&&(tc!=1||dc!=1)))
    throw py::value_error("invalid device dark optimization controls");
  WbppDarkOptimizationResult result;
  {py::gil_scoped_release release;WbppCudaDeviceGuard guard(target->device_id());
    if(!workspace)workspace=std::make_shared<WbppCalibrationWorkspace>(target);
    if(workspace->device_id()!=target->device_id()||!workspace->shares_domain(*target))throw std::invalid_argument("dark workspace device/job differs");
    auto a=target->read(nullptr),b=dark->read(nullptr);
    result=glass_wbpp_dark_optimization_device(static_cast<const float*>(a.data()),static_cast<const float*>(b.data()),
        int(w),int(h),int(tc),int(dc),low,threshold,window,bin,workspace);
  }
  Floats factors(result.factors.size());std::copy(result.factors.begin(),result.factors.end(),factors.mutable_data());
  py::dict out;out["factors"]=factors;out["medians"]=result.medians;out["mads"]=result.mads;
  out["thresholds"]=result.thresholds;out["retained"]=result.retained;out["evaluations"]=result.evaluations;
  out["disabled"]=result.disabled;out["rectangle_xywh"]=py::make_tuple(result.x,result.y,result.width,result.height);
  add_scheduling(out,result);
  return out;
}
}
void glass_wbpp_register_dark_optimization(py::module_& module) {
  module.attr("cuda_dark_optimization")=true;
  module.def("dark_optimization",&optimize,py::arg("target"),py::arg("prepared_dark"),
    py::arg("low")=3.0F,py::arg("threshold")=0.0F,py::arg("window")=1024,py::arg("cfa_bin")=1);
  module.attr("cuda_dark_optimization_parallel")=true;
  module.def("dark_optimization_parallel",&optimize_parallel,py::arg("target"),py::arg("prepared_dark"),
    py::arg("low")=3.0F,py::arg("threshold")=0.0F,py::arg("window")=1024,py::arg("cfa_bin")=1);
  module.def("dark_optimization_device",&optimize_device,py::arg("target"),py::arg("prepared_dark"),
      py::arg("low")=3.0F,py::arg("threshold")=0.0F,py::arg("window")=1024,py::arg("cfa_bin")=1,py::arg("workspace")=nullptr);
  module.attr("cuda_dark_optimization_device")=true;
}
