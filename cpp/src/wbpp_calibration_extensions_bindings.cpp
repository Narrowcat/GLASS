#include "wbpp_calibration_extensions.hpp"
#include "wbpp_cuda_device_guard.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <cstring>
#include <limits>
namespace py=pybind11;
namespace {
using Floats=py::array_t<float,py::array::c_style|py::array::forcecast>;
using Ints=py::array_t<int,py::array::c_style|py::array::forcecast>;
void validate_planes(const Floats& input){
  if(input.ndim()!=3||input.shape(0)<1||input.shape(0)>16||input.shape(1)<1||input.shape(2)<1||
     input.shape(1)>2147483647||input.shape(2)>2147483647)throw py::value_error("image must be channels by height by width");
}
bool inside(glass_wbpp::CalibrationRect r,int w,int h) {
  return r.x0>=0&&r.y0>=0&&r.x1>r.x0&&r.y1>r.y0&&r.x1<=w&&r.y1<=h;
}
py::dict overscan(Floats input,Ints regions,Ints crop,double pedestal) {
  if(input.ndim()!=3 || input.shape(0)<1 || input.shape(0)>16 ||
     input.shape(1)<1 || input.shape(2)<1 || input.shape(1)>2147483647 || input.shape(2)>2147483647)
    throw py::value_error("overscan input must be channels by height by width");
  const int c=static_cast<int>(input.shape(0)),h=static_cast<int>(input.shape(1)),w=static_cast<int>(input.shape(2));
  if(regions.ndim()!=2||regions.shape(1)!=8||regions.shape(0)>4||crop.ndim()!=1||crop.size()!=4||!std::isfinite(pedestal))
    throw py::value_error("invalid overscan rectangles or pedestal");
  const auto cv=crop.unchecked<1>();glass_wbpp::CalibrationRect cr{cv(0),cv(1),cv(2),cv(3)};
  if(!inside(cr,w,h))throw py::value_error("crop outside input");
  std::vector<glass_wbpp::OverscanRegion> rs;const auto rv=regions.unchecked<2>();
  for(py::ssize_t i=0;i<regions.shape(0);++i){
    glass_wbpp::OverscanRegion r{{rv(i,0),rv(i,1),rv(i,2),rv(i,3)},{rv(i,4),rv(i,5),rv(i,6),rv(i,7)}};
    if(!inside(r.source,w,h)||!inside(r.target,w,h))throw py::value_error("overscan rectangle outside input");
    rs.push_back(r);
  }
  glass_wbpp::OverscanResult result;
  {py::gil_scoped_release release;result=glass_wbpp::overscan_cuda(input.data(),w,h,c,rs,cr,pedestal);}
  Floats pixels({c,result.height,result.width});std::memcpy(pixels.mutable_data(),result.pixels.data(),result.pixels.size()*sizeof(float));
  Floats levels({static_cast<py::ssize_t>(result.levels.size()/c),static_cast<py::ssize_t>(c)});
  std::memcpy(levels.mutable_data(),result.levels.data(),result.levels.size()*sizeof(float));
  py::dict out;out["pixels"]=pixels;out["group_levels"]=levels;return out;
}
py::dict normalize_flat(Floats input,double clipping,Ints pattern){
  validate_planes(input);
  if(!std::isfinite(clipping)||clipping<0||clipping>0.25||pattern.ndim()!=1||
     (pattern.size()!=0&&pattern.size()!=4&&pattern.size()!=36)||(pattern.size()&&input.shape(0)!=1))
    throw py::value_error("invalid flat normalization controls");
  std::vector<int> cfa(pattern.data(),pattern.data()+pattern.size());bool seen[3]={};
  for(int v:cfa){if(v<0||v>2)throw py::value_error("CFA components must be RGB codes");seen[v]=true;}
  if(!cfa.empty()&&!(seen[0]&&seen[1]&&seen[2]))throw py::value_error("CFA pattern must contain R, G and B");
  glass_wbpp::FlatNormalizationResult result;
  {py::gil_scoped_release release;result=glass_wbpp::normalize_flat_cuda(input.data(),static_cast<int>(input.shape(2)),
      static_cast<int>(input.shape(1)),static_cast<int>(input.shape(0)),clipping,cfa);}
  Floats pixels({input.shape(0),input.shape(1),input.shape(2)});std::memcpy(pixels.mutable_data(),result.pixels.data(),result.pixels.size()*sizeof(float));
  py::array_t<double> scales(result.scales.size());std::memcpy(scales.mutable_data(),result.scales.data(),result.scales.size()*sizeof(double));
  py::dict out;out["pixels"]=pixels;out["scales"]=scales;return out;
}
Floats prepared(Floats target,py::object bias_object,py::object dark_object,py::object flat_object,Floats factors){
  validate_planes(target);auto master=[&](py::object object){if(object.is_none())return Floats(0);auto value=object.cast<Floats>();
    validate_planes(value);if(value.shape(1)!=target.shape(1)||value.shape(2)!=target.shape(2))throw py::value_error("master shape differs from target");return value;};
  auto bias=master(bias_object),dark=master(dark_object),flat=master(flat_object);
  if(factors.ndim()!=1||factors.size()!=target.shape(0))throw py::value_error("dark factors must match target channels");
  std::vector<float> k(factors.data(),factors.data()+factors.size());for(float v:k)if(!std::isfinite(v)||v<0)throw py::value_error("dark factor must be finite and nonnegative");
  std::vector<float> result;
  {py::gil_scoped_release release;result=glass_wbpp::calibrate_prepared_cuda(target.data(),static_cast<int>(target.shape(2)),static_cast<int>(target.shape(1)),
      static_cast<int>(target.shape(0)),bias.size()?bias.data():nullptr,bias.size()?static_cast<int>(bias.shape(0)):0,
      dark.size()?dark.data():nullptr,dark.size()?static_cast<int>(dark.shape(0)):0,flat.size()?flat.data():nullptr,
      flat.size()?static_cast<int>(flat.shape(0)):0,k);}
  Floats pixels({target.shape(0),target.shape(1),target.shape(2)});std::memcpy(pixels.mutable_data(),result.data(),result.size()*sizeof(float));return pixels;
}
py::dict finalize(Floats input,bool automatic,int literal,double limit){
  validate_planes(input);if(literal<0||literal>65535||!std::isfinite(limit)||limit<=0||limit>0.01)throw py::value_error("invalid output pedestal controls");
  glass_wbpp::FinalizedCalibration result;
  {py::gil_scoped_release release;result=glass_wbpp::finish_calibration_cuda(input.data(),static_cast<int>(input.shape(2)),static_cast<int>(input.shape(1)),
      static_cast<int>(input.shape(0)),automatic,literal,limit);}
  Floats pixels({input.shape(0),input.shape(1),input.shape(2)});std::memcpy(pixels.mutable_data(),result.pixels.data(),result.pixels.size()*sizeof(float));
  py::dict out;out["pixels"]=pixels;out["output_pedestal_dn"]=result.pedestal;out["clipped_low_count"]=result.low;out["clipped_high_count"]=result.high;out["auto_tail_count"]=result.tail;return out;
}

using Tensor=std::shared_ptr<WbppDeviceTensor>;
using Workspace=std::shared_ptr<WbppCalibrationWorkspace>;
struct Geometry {int c,h,w;};
Geometry tensor_geometry(const Tensor& image,WbppDeviceDType dtype=WbppDeviceDType::F32){
  if(!image || image->spec().dtype!=dtype)throw py::value_error("calibration device image has incorrect sample dtype");
  const auto& shape=image->spec().shape;
  if((shape.size()!=2&&shape.size()!=3)||shape[shape.size()-2]>2147483647||shape.back()>2147483647)
    throw py::value_error("calibration device image requires HW or planar CHW geometry");
  const int c=shape.size()==2?1:static_cast<int>(shape[0]);
  if(c<1||c>16)throw py::value_error("unsupported calibration device channel count");
  return {c,static_cast<int>(shape[shape.size()-2]),static_cast<int>(shape.back())};
}
Workspace get_workspace(const Tensor& anchor,Workspace workspace){
  if(!workspace)workspace=std::make_shared<WbppCalibrationWorkspace>(anchor);
  if(workspace->device_id()!=anchor->device_id()||!workspace->shares_domain(*anchor))throw py::value_error("calibration workspace belongs to another device/job");
  return workspace;
}
py::dict overscan_tensor(Tensor input,Ints regions,Ints crop,double pedestal,Workspace workspace){
  const auto g=tensor_geometry(input);
  if(regions.ndim()!=2||regions.shape(1)!=8||regions.shape(0)>4||crop.ndim()!=1||crop.size()!=4||!std::isfinite(pedestal))
    throw py::value_error("invalid device overscan controls");
  const auto cv=crop.unchecked<1>();glass_wbpp::CalibrationRect cr{cv(0),cv(1),cv(2),cv(3)};
  if(!inside(cr,g.w,g.h))throw py::value_error("crop outside device input");
  std::vector<glass_wbpp::OverscanRegion> rs;const auto rv=regions.unchecked<2>();
  for(py::ssize_t i=0;i<regions.shape(0);++i){
    glass_wbpp::OverscanRegion r{{rv(i,0),rv(i,1),rv(i,2),rv(i,3)},{rv(i,4),rv(i,5),rv(i,6),rv(i,7)}};
    if(!inside(r.source,g.w,g.h)||!inside(r.target,g.w,g.h))throw py::value_error("overscan rectangle outside device image");
    rs.push_back(r);
  }
  auto shape=input->spec().shape;shape[shape.size()-2]=cr.y1-cr.y0;shape.back()=cr.x1-cr.x0;
  Tensor output;std::vector<float> levels;
  {py::gil_scoped_release release;WbppCudaDeviceGuard guard(input->device_id());
    workspace=get_workspace(input,workspace);auto source=input->read(nullptr);
    output=input->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::F32,shape),nullptr);
    levels=glass_wbpp::overscan_device(static_cast<const float*>(source.data()),static_cast<float*>(output->mutable_data(nullptr)),
        g.w,g.h,g.c,rs,cr,pedestal,workspace);output->publish(nullptr);
  }
  Floats values({static_cast<py::ssize_t>(levels.size()/g.c),static_cast<py::ssize_t>(g.c)});
  if(!levels.empty())std::memcpy(values.mutable_data(),levels.data(),levels.size()*sizeof(float));
  py::dict result;result["pixels"]=output;result["group_levels"]=values;return result;
}
py::dict normalize_flat_tensor(Tensor input,double clipping,Ints pattern,Workspace workspace){
  const auto g=tensor_geometry(input);
  if(!std::isfinite(clipping)||clipping<0||clipping>.25||pattern.ndim()!=1||
      (pattern.size()!=0&&pattern.size()!=4&&pattern.size()!=36)||(pattern.size()&&g.c!=1))throw py::value_error("invalid device flat normalization controls");
  std::vector<int> cfa(pattern.data(),pattern.data()+pattern.size());bool seen[3]={};
  for(int v:cfa){if(v<0||v>2)throw py::value_error("CFA components must be RGB codes");seen[v]=true;}
  if(!cfa.empty()&&!(seen[0]&&seen[1]&&seen[2]))throw py::value_error("CFA pattern must contain R, G and B");
  Tensor output;std::vector<double> scales;
  {py::gil_scoped_release release;WbppCudaDeviceGuard guard(input->device_id());workspace=get_workspace(input,workspace);
    auto source=input->read(nullptr);output=input->allocate_like(input->spec(),nullptr);
    scales=glass_wbpp::normalize_flat_device(static_cast<const float*>(source.data()),static_cast<float*>(output->mutable_data(nullptr)),
        g.w,g.h,g.c,clipping,cfa,workspace);output->publish(nullptr);
  }
  py::dict result;result["pixels"]=output;result["scales"]=scales;return result;
}
Tensor prepared_tensor(Tensor target,Tensor bias,Tensor dark,Tensor flat,Floats factors,Workspace workspace){
  const auto g=tensor_geometry(target);
  auto channels=[&](const Tensor& tensor){if(!tensor)return 0;const auto m=tensor_geometry(tensor);
    if(tensor->device_id()!=target->device_id()||!target->shares_accounting_domain(*tensor)||m.w!=g.w||m.h!=g.h)throw py::value_error("device calibration master geometry/device/job differs");return m.c;};
  const int nb=channels(bias),nd=channels(dark),nf=channels(flat);
  if(factors.ndim()!=1||factors.size()!=g.c)throw py::value_error("dark factors must match device target channels");
  std::vector<float> k(factors.data(),factors.data()+factors.size());
  for(float v:k)if(!std::isfinite(v)||v<0)throw py::value_error("dark factor must be finite and nonnegative");
  Tensor output;
  {py::gil_scoped_release release;WbppCudaDeviceGuard guard(target->device_id());workspace=get_workspace(target,workspace);
    auto source=target->read(nullptr);WbppDeviceReadLease br,dr,fr;
    if(bias)br=bias->read(nullptr);if(dark)dr=dark->read(nullptr);if(flat)fr=flat->read(nullptr);
    output=target->allocate_like(target->spec(),nullptr);
    glass_wbpp::calibrate_prepared_device(static_cast<const float*>(source.data()),static_cast<float*>(output->mutable_data(nullptr)),g.w,g.h,g.c,
        static_cast<const float*>(br.data()),nb,static_cast<const float*>(dr.data()),nd,static_cast<const float*>(fr.data()),nf,k,workspace);
    output->publish(nullptr);
  }return output;
}
py::dict finalize_tensor(Tensor input,bool automatic,int literal,double limit,Workspace workspace){
  const auto g=tensor_geometry(input);
  if(literal<0||literal>65535||!std::isfinite(limit)||limit<=0||limit>.01)throw py::value_error("invalid device output pedestal controls");
  Tensor output;glass_wbpp::FinalizedCalibration stats;
  {py::gil_scoped_release release;WbppCudaDeviceGuard guard(input->device_id());workspace=get_workspace(input,workspace);
    auto source=input->read(nullptr);output=input->allocate_like(input->spec(),nullptr);
    stats=glass_wbpp::finish_calibration_device(static_cast<const float*>(source.data()),static_cast<float*>(output->mutable_data(nullptr)),
        g.w,g.h,g.c,automatic,literal,limit,workspace);output->publish(nullptr);
  }
  py::dict result;result["pixels"]=output;result["output_pedestal_dn"]=stats.pedestal;
  result["clipped_low_count"]=stats.low;result["clipped_high_count"]=stats.high;result["auto_tail_count"]=stats.tail;return result;
}
Tensor channel_tensor(Tensor input,int channel){
  const auto g=tensor_geometry(input);if(channel<0||channel>=g.c)throw py::value_error("device channel out of range");
  py::gil_scoped_release release;WbppCudaDeviceGuard guard(input->device_id());auto source=input->read(nullptr);
  auto out=input->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::F32,{g.h,g.w}),nullptr);
  const auto n=std::size_t(g.w)*g.h;const auto status=cudaMemcpyAsync(out->mutable_data(nullptr),
      static_cast<const float*>(source.data())+channel*n,n*sizeof(float),cudaMemcpyDeviceToDevice,nullptr);
  if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));out->record_transfer_bytes(0,0,n*sizeof(float));out->publish(nullptr);return out;
}
Tensor join_channels(const std::vector<Tensor>& inputs){
  if(inputs.empty()||inputs.size()>16)throw py::value_error("device channel list requires 1..16 planes");
  const auto g=tensor_geometry(inputs[0]);for(const auto& input:inputs){const auto m=tensor_geometry(input);
    if(m.c!=1||m.h!=g.h||m.w!=g.w||input->device_id()!=inputs[0]->device_id()||!inputs[0]->shares_accounting_domain(*input))throw py::value_error("device channel geometry/job differs");}
  py::gil_scoped_release release;WbppCudaDeviceGuard guard(inputs[0]->device_id());
  auto output=inputs[0]->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::F32,
      {static_cast<std::int64_t>(inputs.size()),g.h,g.w}),nullptr);
  auto* dest=static_cast<float*>(output->mutable_data(nullptr));const auto n=std::size_t(g.w)*g.h;
  for(std::size_t c=0;c<inputs.size();++c){auto source=inputs[c]->read(nullptr);
    const auto status=cudaMemcpyAsync(dest+c*n,source.data(),n*sizeof(float),cudaMemcpyDeviceToDevice,nullptr);
    if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));output->record_transfer_bytes(0,0,n*sizeof(float));}
  output->publish(nullptr);return output;
}
Tensor decode_tensor(Tensor input){
  tensor_geometry(input,WbppDeviceDType::U16);
  py::gil_scoped_release release;WbppCudaDeviceGuard guard(input->device_id());auto source=input->read(nullptr);
  auto output=input->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::F32,input->spec().shape),nullptr);
  glass_wbpp::calibration_decode_u16_device(static_cast<const std::uint16_t*>(source.data()),
      static_cast<float*>(output->mutable_data(nullptr)),input->spec().elements);output->publish(nullptr);return output;
}
}
void glass_wbpp_register_calibration_extensions(py::module_& m) {
  m.attr("cuda_overscan")=true;
  m.def("overscan",&overscan,py::arg("input"),py::arg("regions"),py::arg("crop"),py::arg("input_pedestal_dn")=0.0);
  m.def("calibration_normalize_flat",&normalize_flat,py::arg("input"),py::arg("clipping"),py::arg("cfa_pattern"));
  m.def("calibration_prepared",&prepared,py::arg("target"),py::arg("bias"),py::arg("dark"),py::arg("normalized_flat"),py::arg("dark_factors"));
  m.def("calibration_finalize",&finalize,py::arg("input"),py::arg("automatic"),py::arg("literal"),py::arg("auto_limit"));
  py::class_<WbppCalibrationWorkspace,Workspace>(m,"CalibrationDeviceWorkspace")
      .def("info",[](const WbppCalibrationWorkspace& w){std::size_t reserved,peak;
        {py::gil_scoped_release release;reserved=w.reserved_bytes();peak=w.peak_used_bytes();}
        py::dict result;result["device_id"]=w.device_id();result["reserved_bytes"]=reserved;
        result["peak_used_bytes"]=peak;result["budget_bytes"]=w.budget_bytes();return result;})
      .def("trim",&WbppCalibrationWorkspace::trim,py::call_guard<py::gil_scoped_release>())
      .def("close",&WbppCalibrationWorkspace::close,py::call_guard<py::gil_scoped_release>());
  m.def("create_calibration_device_workspace",[](Tensor anchor,py::object budget){
    const auto limit=budget.is_none()?std::numeric_limits<std::size_t>::max():budget.cast<std::size_t>();
    py::gil_scoped_release release;return std::make_shared<WbppCalibrationWorkspace>(std::move(anchor),limit);
  },py::arg("anchor"),py::arg("budget_bytes")=py::none());
  m.def("overscan_device",&overscan_tensor,py::arg("input"),py::arg("regions"),py::arg("crop"),
        py::arg("input_pedestal_dn")=0.,py::arg("workspace")=nullptr);
  m.def("calibration_normalize_flat_device",&normalize_flat_tensor,py::arg("input"),py::arg("clipping"),py::arg("cfa_pattern"),py::arg("workspace")=nullptr);
  m.def("calibration_prepared_device",&prepared_tensor,py::arg("target"),py::arg("bias"),py::arg("dark"),py::arg("normalized_flat"),py::arg("dark_factors"),py::arg("workspace")=nullptr);
  m.def("calibration_finalize_device",&finalize_tensor,py::arg("input"),py::arg("automatic"),py::arg("literal"),py::arg("auto_limit"),py::arg("workspace")=nullptr);
  m.def("calibration_channel_device",&channel_tensor,py::arg("input"),py::arg("channel"));
  m.def("calibration_join_channels_device",&join_channels,py::arg("inputs"));
  m.def("calibration_decode_uint16_device",&decode_tensor,py::arg("input"));
  m.attr("cuda_calibration_device")=true;
}
