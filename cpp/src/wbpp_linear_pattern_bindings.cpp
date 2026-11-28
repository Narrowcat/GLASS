#include "wbpp_linear_pattern.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <cstring>
#include <limits>
namespace py=pybind11;
namespace {
using Image=py::array_t<float,py::array::c_style|py::array::forcecast>;
struct Geometry{int h,w,channels;bool stacked;};
Geometry valid(Image image,int layers=9){
 if(image.ndim()!=2&&(image.ndim()!=3||image.shape(0)!=3))throw py::value_error("LPS requires mono 2-D or planar RGB 3-D samples");
 const auto h=image.shape(image.ndim()-2),w=image.shape(image.ndim()-1);
 if(h<1||w<1||h>std::numeric_limits<int>::max()||w>std::numeric_limits<int>::max())throw py::value_error("LPS requires nonempty image dimensions within Int32");
 if(layers<2||layers>9)throw py::value_error("LPS diagnostic layers must be in [2,9]");
 if(h<=1+(1<<(layers-1))||w<=1+(1<<(layers-1)))throw py::value_error("LPS filter support must be smaller than image dimensions");
 for(py::ssize_t i=0;i<image.size();++i)if(!std::isfinite(image.data()[i]))throw py::value_error("LPS samples must be finite");
 return {int(h),int(w),image.ndim()==3?3:1,image.ndim()==3};
}
Image array(const std::vector<float>& v,const Geometry& g){Image a(g.stacked?std::vector<py::ssize_t>{g.channels,g.h,g.w}:std::vector<py::ssize_t>{g.h,g.w});std::memcpy(a.mutable_data(),v.data(),v.size()*sizeof(float));return a;}
py::dict convert(const glass_wbpp::LinearPatternResult& r,const Geometry& g){
 py::dict d;for(auto field:{std::pair<const char*,const std::vector<float>*>{"pixels",&r.pixels},{"small_scale",&r.small_scale},{"large_scale",&r.large_scale},{"pattern",&r.pattern},{"partial",&r.partial}})if(!field.second->empty())d[field.first]=array(*field.second,g);
 d["lines"]=r.lines;d["statistics"]=r.statistics;d["background_median"]=r.background_median;d["background_mad"]=r.background_mad;d["model_median"]=r.model_median;d["model_mad"]=r.model_mad;
 d["channels"]=g.channels;py::list layers;for(const auto& v:r.layers)layers.append(array(v,g));d["layers"]=layers;return d;
}
void rejection(int value){if(value<0||value>15)throw py::value_error("LPS rejection limit must be in [0,15]");}
void validate_lines(const std::vector<std::array<int,3>>& lines,const Geometry& g,bool columns){
 const int para=columns?g.h:g.w,perp=columns?g.w:g.h;
 for(std::size_t i=0;i<lines.size();++i){const auto& line=lines[i];
  if(line[0]<0||line[0]>=perp||line[1]<0||line[2]<line[1]||line[2]>=para)throw py::value_error("LPS defect segment out of bounds");
  for(std::size_t j=0;j<i;++j)if(lines[j][0]==line[0]&&lines[j][1]<=line[2]&&lines[j][2]>=line[1])throw py::value_error("LPS defect segments overlap");
 }
}
py::dict wavelet(Image im,int layers,bool diagnostics){const auto g=valid(im,layers);glass_wbpp::LinearPatternResult r;{py::gil_scoped_release release;r=glass_wbpp::linear_pattern_wavelet_cuda(im.data(),g.w,g.h,layers,diagnostics,g.channels);}return convert(r,g);}
py::dict detect(Image im,bool columns,int limit,bool diagnostics){const auto g=valid(im);rejection(limit);glass_wbpp::LinearPatternResult r;{py::gil_scoped_release release;r=glass_wbpp::linear_pattern_detect_cuda(im.data(),g.w,g.h,columns,limit,diagnostics,g.channels);}return convert(r,g);}
py::dict apply(Image im,bool columns,int limit,const std::vector<std::array<int,3>>& lines,bool diagnostics){
 const auto g=valid(im);rejection(limit);
 // The Python facade resolves overlapping user rows before this kernel; reject
 // them here as well instead of introducing write races in the public binding.
 validate_lines(lines,g,columns);
 glass_wbpp::LinearPatternResult r;{py::gil_scoped_release release;r=glass_wbpp::linear_pattern_apply_cuda(im.data(),g.w,g.h,columns,limit,lines,diagnostics,g.channels);}return convert(r,g);
}
py::dict apply_sequence(Image im,int limit,const std::vector<std::array<int,3>>& columns,
                       const std::vector<std::array<int,3>>& rows,bool diagnostics){
 const auto g=valid(im);rejection(limit);validate_lines(columns,g,true);validate_lines(rows,g,false);
 glass_wbpp::LinearPatternSequenceResult result;
 {py::gil_scoped_release release;result=glass_wbpp::linear_pattern_apply_sequence_cuda(
    im.data(),g.w,g.h,limit,columns,rows,diagnostics,g.channels);}
 py::dict out;out["pixels"]=array(result.pixels,g);
 py::list stages;for(const auto& stage:result.stages)stages.append(convert(stage,g));out["stages"]=stages;
 py::dict transfer;transfer["image_uploads"]=1;transfer["final_image_downloads"]=1;
 transfer["image_upload_bytes"]=result.image_upload_bytes;transfer["image_download_bytes"]=result.image_download_bytes;
 transfer["intermediate_image_round_trip"]=false;
 transfer["workspace_bytes_excluding_thrust_temporary"]=result.workspace_bytes;
 transfer["workspace_scope"]="single_call_two_directions";
 transfer["stream"]="default";transfer["synchronous_return"]=true;
 out["execution"]=transfer;return out;
}
py::dict budget_dict(const glass_wbpp::LinearPatternDeviceMemory& b){
 py::dict out;out["output_bytes"]=b.output_bytes;out["sort_scratch_bytes"]=b.sort_scratch_bytes;
 out["persistent_upper_bound_bytes"]=b.persistent_upper_bound_bytes;
 out["initialization_peak_workspace_bytes"]=b.initialization_peak_bytes;
 out["includes_input_tensor"]=false;out["includes_output_tensor"]=false;
 out["allocation_accounting"]="input_job_device_tensor";return out;
}
py::dict info_dict(const glass_wbpp::LinearPatternDeviceInfo& i){
 py::dict out;out["shape"]=i.channels==1?py::cast(std::vector<int>{i.height,i.width}):py::cast(std::vector<int>{3,i.height,i.width});
 out["device_id"]=i.device_id;out["mode"]=i.mode;out["rejection_limit"]=i.rejection_limit;
 out["channels"]=i.channels;out["closed"]=i.closed;
 out["persistent_device_bytes"]=i.persistent_device_bytes;out["template_device_bytes"]=i.template_device_bytes;
 out["workspace_bytes"]=i.workspace_bytes;out["memory_budget"]=budget_dict(i.budget);
 out["host_control_payload_bytes"]=i.host_control_payload_bytes;out["retained_host_image_bytes"]=0;
 out["stream"]="default_compute";out["retains_reference_image"]=false;
 out["image_upload_bytes_per_frame"]=0;out["image_download_bytes_per_frame"]=0;
 return out;
}
}
void glass_wbpp_register_linear_pattern(py::module_& m){
 m.attr("cuda_linear_pattern")=true;
 m.attr("cuda_linear_pattern_rgb")=true;
 m.attr("cuda_linear_pattern_resident_sequence")=true;
 m.attr("cuda_linear_pattern_device_context")=true;
 m.def("linear_pattern_wavelet",&wavelet,py::arg("image"),py::arg("layers")=9,py::arg("diagnostics")=false);
 m.def("linear_pattern_detect",&detect,py::arg("image"),py::arg("columns")=false,py::arg("rejection_limit")=5,py::arg("diagnostics")=false);
 m.def("linear_pattern_apply",&apply,py::arg("image"),py::arg("columns"),py::arg("rejection_limit"),py::arg("lines"),py::arg("diagnostics")=false);
 m.def("linear_pattern_apply_sequence",&apply_sequence,py::arg("image"),py::arg("rejection_limit"),
       py::arg("column_lines"),py::arg("row_lines"),py::arg("diagnostics")=false);
 using Context=glass_wbpp::LinearPatternDeviceContext;
 py::class_<Context,std::shared_ptr<Context>>(m,"LinearPatternDeviceContext")
  .def("info",[](const Context& context){return info_dict(context.info());})
  .def("detections",[](const Context& context){
   const auto i=context.info();const Geometry g{i.height,i.width,i.channels,i.channels==3};
   py::list result;for(const auto& detection:context.detections())result.append(convert(detection,g));return result;
  })
  .def("apply_device",[](Context& context,const WbppDeviceTensor& image){
   glass_wbpp::LinearPatternDeviceResult result;{py::gil_scoped_release release;result=context.apply_device(image);}
   const auto i=context.info();const Geometry g{i.height,i.width,i.channels,i.channels==3};
   py::dict out;out["pixels"]=result.pixels;py::list stages;
   for(const auto& stage:result.stages)stages.append(convert(stage,g));out["stages"]=stages;
   py::dict execution;execution["image_upload_bytes"]=0;execution["image_download_bytes"]=0;
   execution["scalar_download_bytes"]=result.scalar_download_bytes;
   execution["persistent_device_bytes"]=i.persistent_device_bytes;
   execution["output_bytes"]=image.spec().nbytes;execution["published_output"]=true;
   execution["input_mutated"]=false;execution["output_truncation"]=false;
   execution["compute_stream"]="default";execution["global_device_synchronize"]=false;
   out["execution"]=execution;return out;
  },py::arg("image"))
  .def("close",&Context::close,py::call_guard<py::gil_scoped_release>());
 m.def("linear_pattern_device_memory",[](const WbppDeviceTensor& image,int mode,int limit){
  glass_wbpp::LinearPatternDeviceMemory result;{py::gil_scoped_release release;result=glass_wbpp::linear_pattern_device_memory(image,mode,limit);}
  return budget_dict(result);
 },py::arg("reference"),py::arg("mode")=1,py::arg("rejection_limit")=5);
 m.def("prepare_linear_pattern_device_context",&Context::prepare,
       py::arg("reference"),py::arg("mode")=1,py::arg("rejection_limit")=5,
       py::call_guard<py::gil_scoped_release>());
}
