#include "wbpp_star_detector.hpp"
#include "wbpp_device_tensor.hpp"
#include "wbpp_measurement_workspace.hpp"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace py = pybind11;
namespace {
template<class T> py::array_t<T> array_copy(const std::vector<T>& a) {
  py::array_t<T> result(a.size());
  if(!a.empty())std::memcpy(result.mutable_data(),a.data(),a.size()*sizeof(T));
  return result;
}
using FloatImage=py::array_t<float,py::array::c_style|py::array::forcecast>;
py::dict detect_impl(py::object input,py::dict options,py::object mask,bool return_maps,
                     bool device_input,std::size_t workspace_bytes,std::size_t workspace_limit_bytes) {
  FloatImage image;std::shared_ptr<WbppDeviceTensor> tensor;
  int height=0,width=0;
  if(device_input){
    tensor=input.cast<std::shared_ptr<WbppDeviceTensor>>();const auto& spec=tensor->spec();
    if(spec.dtype!=WbppDeviceDType::F32||spec.shape.size()!=2||spec.shape[0]<3||spec.shape[1]<3||
       spec.elements>std::numeric_limits<int>::max())
      throw py::value_error("star detection requires a 2-D float32 device image of 3..2^31 pixels");
    int current=-1;auto status=cudaGetDevice(&current);
    if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
    if(current!=tensor->device_id())throw py::value_error("detector tensor must belong to the active CUDA device");
    height=int(spec.shape[0]);width=int(spec.shape[1]);
  }else{
    image=input.cast<FloatImage>();
    if(image.ndim()!=2||image.shape(0)<3||image.shape(1)<3||image.size()>std::numeric_limits<int>::max())
      throw py::value_error("star detection requires a 2-D image of 3..2^31 pixels");
    height=int(image.shape(0));width=int(image.shape(1));
  }
  if(height<3||width<3)
    throw py::value_error("star detection requires a 2-D image of 3..2^31 pixels");
  GlassStarDetectorOptions o;
#define OPT(name) if(options.contains(#name))o.name=options[#name].cast<decltype(o.name)>()
  OPT(structure_layers);OPT(noise_layers);OPT(hot_pixel_filter_radius);OPT(noise_reduction_filter_radius);
  OPT(min_structure_size);OPT(local_detection_filter_radius);OPT(sensitivity);OPT(peak_response);OPT(min_snr);
  OPT(bright_threshold);OPT(max_distortion);OPT(local_maxima_detection_limit);OPT(upper_limit);
  OPT(allow_clustered_sources);OPT(no_local_maxima_detection);OPT(invert);OPT(max_candidate_pixels);
  OPT(max_candidates);OPT(separable_filter_size);
  OPT(upper_limit_relative);
#undef OPT
  if(o.structure_layers<1||o.structure_layers>8||o.noise_layers<0||o.noise_layers>4||
      o.hot_pixel_filter_radius<0||o.hot_pixel_filter_radius>3||o.noise_reduction_filter_radius<0||
      o.noise_reduction_filter_radius>64||o.min_structure_size<0||o.local_detection_filter_radius<1||
      o.local_detection_filter_radius>5||o.max_candidate_pixels<256||o.max_candidate_pixels>4194304||
      o.max_candidates<1||o.max_candidates>1000000||o.separable_filter_size<3||o.separable_filter_size>257)
    throw py::value_error("star detector integer parameter out of range");
  for(float v:{o.sensitivity,o.peak_response,o.min_snr,o.bright_threshold,o.max_distortion,o.local_maxima_detection_limit,o.upper_limit})
    if(!std::isfinite(v))throw py::value_error("star detector parameters must be finite");
  if(o.sensitivity<0||o.sensitivity>1||o.peak_response<0||o.peak_response>1||o.min_snr<0||o.bright_threshold<1||
      o.bright_threshold>100||o.max_distortion<0||o.max_distortion>1||o.local_maxima_detection_limit<.1f||
      o.local_maxima_detection_limit>1||o.upper_limit<0||o.upper_limit>1)
    throw py::value_error("star detector real parameter out of range");
  py::array_t<std::uint8_t,py::array::c_style|py::array::forcecast> selected;
  std::shared_ptr<WbppDeviceTensor> mask_tensor;
  const std::uint8_t* mask_data=nullptr;
  if(!mask.is_none()) {
    if(device_input&&py::isinstance<WbppDeviceTensor>(mask)){
      mask_tensor=mask.cast<std::shared_ptr<WbppDeviceTensor>>();const auto& spec=mask_tensor->spec();
      if(spec.dtype!=WbppDeviceDType::U8||spec.shape!=tensor->spec().shape||mask_tensor->device_id()!=tensor->device_id()||
         !mask_tensor->shares_accounting_domain(*tensor))
        throw py::value_error("detector device mask must be matching uint8 in the same job/GPU");
    }else{
      selected=mask.cast<decltype(selected)>();
      if(selected.ndim()!=2||selected.shape(0)!=height||selected.shape(1)!=width)
        throw py::value_error("star detector mask shape must match image");
      mask_data=selected.data();
    }
  }
  GlassStarDetectorResult r;
  std::unique_ptr<WbppMeasurementWorkspace> workspace;
  if(tensor)workspace=std::make_unique<WbppMeasurementWorkspace>(*tensor,workspace_limit_bytes);
  {py::gil_scoped_release release;
   if(device_input){auto lease=tensor->read(nullptr);WbppDeviceReadLease mask_lease;
     if(mask_tensor){mask_lease=mask_tensor->read(nullptr);mask_data=static_cast<const std::uint8_t*>(mask_lease.data());}
     r=glass_wbpp_detect_stars_device(static_cast<const float*>(lease.data()),mask_data,width,height,o,return_maps,
                                    workspace_bytes,bool(mask_tensor),workspace.get());
   }else r=glass_wbpp_detect_stars(image.data(),mask_data,width,height,o,return_maps);}
  py::dict result;
  py::array_t<double> catalog({py::ssize_t(r.valid.size()),py::ssize_t(GLASS_STAR_COLUMNS)});
  if(!r.catalog.empty())std::memcpy(catalog.mutable_data(),r.catalog.data(),r.catalog.size()*sizeof(double));
  py::array_t<double> stars({py::ssize_t(r.sorted_indices.size()),py::ssize_t(GLASS_STAR_COLUMNS)});
  for(size_t i=0;i<r.sorted_indices.size();++i)
    std::memcpy(stars.mutable_data()+i*GLASS_STAR_COLUMNS,r.catalog.data()+size_t(r.sorted_indices[i])*GLASS_STAR_COLUMNS,GLASS_STAR_COLUMNS*sizeof(double));
  result["catalog"]=catalog;result["stars"]=stars;result["valid"]=array_copy(r.valid);
  result["status"]=array_copy(r.status);result["sorted_indices"]=array_copy(r.sorted_indices);
  result["threshold"]=r.threshold;result["structure_median"]=r.structure_median;result["noise"]=r.noise;
  result["min_star_size"]=r.min_star_size;
  result["effective_upper_limit"]=r.effective_upper_limit;
  result["candidate_batch_size"]=r.candidate_batch_size;
  result["candidate_batch_count"]=r.candidate_batch_count;
  result["candidate_workspace_bytes"]=r.candidate_workspace_bytes;
  if(workspace){py::dict audit;audit["limit_bytes"]=workspace->limit_bytes();audit["peak_bytes"]=workspace->peak_bytes();
    audit["allocations"]=workspace->allocations();audit["live_bytes_after_call"]=workspace->live_bytes();
    audit["accounting"]="job_owned_vectors_and_Thrust_temporaries";
    audit["h2d_bytes"]=workspace->h2d_bytes();audit["d2h_bytes"]=workspace->d2h_bytes();audit["d2d_bytes"]=workspace->d2d_bytes();
    audit["unclassified_default_copy_bytes"]=workspace->unclassified_default_bytes();result["device_workspace"]=audit;}
  if(return_maps) {
    for(const auto& item:{std::make_pair("structure_map",&r.structure_map),std::make_pair("local_maxima_map",&r.local_maxima_map),std::make_pair("highpass_map",&r.highpass_map),std::make_pair("detection_image",&r.detection_image),std::make_pair("filtered_structure_image",&r.filtered_structure_image),std::make_pair("smoothed_background",&r.smoothed_background)}) {
      py::array_t<float> a({py::ssize_t(height),py::ssize_t(width)});
      if(!item.second->empty())std::memcpy(a.mutable_data(),item.second->data(),item.second->size()*sizeof(float));
      result[item.first]=a;
    }
  }
  return result;
}
py::dict detect(FloatImage image,py::dict options,py::object mask,bool return_maps){
  return detect_impl(image,options,mask,return_maps,false,0,0);
}
py::dict detect_device(std::shared_ptr<WbppDeviceTensor> image,py::dict options,py::object mask,
                      bool return_maps,std::size_t workspace_bytes,std::size_t workspace_limit_bytes){
  return detect_impl(py::cast(image),options,mask,return_maps,true,workspace_bytes,workspace_limit_bytes);
}
}

void glass_wbpp_register_star_detector(py::module_& m) {
  m.def("detect_stars",&detect,py::arg("image"),py::arg("options")=py::dict(),py::arg("mask")=py::none(),py::arg("return_maps")=false);
  m.def("detect_stars_device",&detect_device,py::arg("image"),py::arg("options")=py::dict(),
        py::arg("mask")=py::none(),py::arg("return_maps")=false,py::arg("workspace_bytes")=0,py::arg("workspace_limit_bytes")=0);
  m.attr("cuda_star_detector")=true;
  m.attr("cuda_star_detector_device_inputs")=true;
}
