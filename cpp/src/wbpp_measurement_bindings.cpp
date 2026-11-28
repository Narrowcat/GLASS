#include "wbpp_measurement_rcr_context.hpp"
#include "wbpp_measurement.hpp"
#include "wbpp_device_tensor.hpp"
#include "wbpp_measurement_workspace.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <climits>
#include <cmath>
#include <stdexcept>

namespace py = pybind11;
namespace {
using FloatImage=py::array_t<float,py::array::c_style|py::array::forcecast>;
using DoubleArray=py::array_t<double,py::array::c_style|py::array::forcecast>;
void require_device_image(const WbppDeviceTensor& image){
  const auto& spec=image.spec();
  if(spec.dtype!=WbppDeviceDType::F32||spec.shape.size()!=2||spec.elements>INT_MAX||
     spec.shape[0]>INT_MAX||spec.shape[1]>INT_MAX)
    throw py::value_error("measurement device image must be a 2-D float32 tensor with <2^31 pixels");
  int current=-1;auto status=cudaGetDevice(&current);
  if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
  if(current!=image.device_id())throw py::value_error("measurement tensor must belong to the active CUDA device");
}
std::shared_ptr<WbppDeviceTensor> normalize_xisf_device(const WbppDeviceTensor& image){
  require_device_image(image);
  std::shared_ptr<WbppDeviceTensor> result;
  {py::gil_scoped_release release;
   auto input=image.read(nullptr);result=image.allocate_like(image.spec(),nullptr);
   glass_wbpp_measurement_normalize_xisf_device(static_cast<const float*>(input.data()),image.spec().elements,
       static_cast<float*>(result->mutable_data(nullptr)));
   result->publish(nullptr);}
  return result;
}
FloatImage normalize_xisf(FloatImage image){
  if(image.ndim()!=2||image.size()==0||image.size()>INT_MAX)
    throw py::value_error("XISF input must be a nonempty 2-D float image with <2^31 pixels");
  FloatImage result({image.shape(0),image.shape(1)});
  {py::gil_scoped_release release;
   glass_wbpp_measurement_normalize_xisf(image.data(),image.size(),result.mutable_data());}
  return result;
}
DoubleArray statistics(FloatImage image,int scale,int noise_algorithm,bool background,double trimming,int convolution,bool ic_arithmetic,bool integration_mrs) {
  if(image.ndim()!=2 || image.size()==0 || image.size()>INT_MAX ||
     image.shape(0)>INT_MAX || image.shape(1)>INT_MAX)
    throw py::value_error("measurement image must be a nonempty 2-D float image with <2^31 pixels");
  if(noise_algorithm<0||noise_algorithm>2)throw py::value_error("invalid noise algorithm");
  if(convolution<0||convolution>5)throw py::value_error("invalid convolution arithmetic");
  if(!std::isfinite(trimming)||trimming<0||trimming>1)throw py::value_error("trimming must be in [0,1]");
  DoubleArray result(GLASS_MEASUREMENT_STATS);
  { py::gil_scoped_release release;
    glass_wbpp_measurement_statistics(image.data(),int(image.shape(1)),int(image.shape(0)),
      scale,noise_algorithm,background,trimming,convolution,ic_arithmetic,integration_mrs,result.mutable_data()); }
  return result;
}
DoubleArray vector_statistics(DoubleArray values) {
  if(values.ndim()!=1 || values.size()>INT_MAX)
    throw py::value_error("measurement vector must be 1-D with <2^31 samples");
  DoubleArray result(GLASS_VECTOR_STATS);
  {py::gil_scoped_release release;
   glass_wbpp_measurement_vector_statistics(values.data(),values.size(),result.mutable_data());}
  return result;
}
py::dict statistics_device(const WbppDeviceTensor& image,int scale,int noise_algorithm,bool background,double trimming,int convolution,bool ic_arithmetic,bool integration_mrs,std::size_t workspace_limit_bytes){
  require_device_image(image);
  if(noise_algorithm<0||noise_algorithm>2)throw py::value_error("invalid noise algorithm");
  if(convolution<0||convolution>5)throw py::value_error("invalid convolution arithmetic");
  if(!std::isfinite(trimming)||trimming<0||trimming>1)throw py::value_error("trimming must be in [0,1]");
  DoubleArray result(GLASS_MEASUREMENT_STATS);
  WbppMeasurementWorkspace workspace(image,workspace_limit_bytes);
  {py::gil_scoped_release release;auto input=image.read(nullptr);
   glass_wbpp_measurement_statistics_device(static_cast<const float*>(input.data()),int(image.spec().shape[1]),
      int(image.spec().shape[0]),scale,noise_algorithm,background,trimming,convolution,ic_arithmetic,integration_mrs,result.mutable_data(),&workspace);}
  py::dict audit; audit["limit_bytes"]=workspace.limit_bytes();audit["peak_bytes"]=workspace.peak_bytes();
  audit["allocations"]=workspace.allocations();audit["live_bytes_after_call"]=workspace.live_bytes();
  audit["accounting"]="job_owned_vectors_and_Thrust_temporaries";
  audit["h2d_bytes"]=workspace.h2d_bytes();audit["d2h_bytes"]=workspace.d2h_bytes();audit["d2d_bytes"]=workspace.d2d_bytes();
  audit["unclassified_default_copy_bytes"]=workspace.unclassified_default_bytes();
  py::dict packet;packet["values"]=result;packet["workspace"]=audit;return packet;
}
py::dict subframe_statistics_device(const WbppDeviceTensor& image,double trimming,std::size_t workspace_limit_bytes){
  require_device_image(image);
  if(!std::isfinite(trimming)||trimming<0||trimming>1)throw py::value_error("trimming must be in [0,1]");
  DoubleArray result(4);
  WbppMeasurementWorkspace workspace(image,workspace_limit_bytes);
  {py::gil_scoped_release release;auto input=image.read(nullptr);
   glass_wbpp_measurement_subframe_statistics_device(static_cast<const float*>(input.data()),
      int(image.spec().shape[1]),int(image.spec().shape[0]),trimming,result.mutable_data(),&workspace);}
  py::dict audit; audit["limit_bytes"]=workspace.limit_bytes();audit["peak_bytes"]=workspace.peak_bytes();
  audit["allocations"]=workspace.allocations();audit["live_bytes_after_call"]=workspace.live_bytes();
  audit["accounting"]="job_owned_vectors_and_Thrust_temporaries";
  audit["h2d_bytes"]=workspace.h2d_bytes();audit["d2h_bytes"]=workspace.d2h_bytes();audit["d2d_bytes"]=workspace.d2d_bytes();
  audit["unclassified_default_copy_bytes"]=workspace.unclassified_default_bytes();
  py::dict packet;packet["values"]=result;packet["workspace"]=audit;return packet;
}
DoubleArray morphology(DoubleArray axes,double factor) {
  if(axes.ndim()!=2 || axes.shape(1)!=2 || axes.shape(0)>INT_MAX)
    throw py::value_error("morphology axes must have shape (N,2)");
  if(!std::isfinite(factor)||factor<=0)throw py::value_error("invalid FWHM factor");
  DoubleArray result({axes.shape(0),py::ssize_t(2)});
  {py::gil_scoped_release release;
   glass_wbpp_measurement_morphology(axes.data(),axes.shape(0),factor,result.mutable_data());}
  return result;
}
DoubleArray signal_metrics(DoubleArray psfs,float growth,double factor,double noise,double mstar,double nstar){
  if(psfs.ndim()!=2||psfs.shape(1)!=6||psfs.shape(0)>INT_MAX)
    throw py::value_error("PSF signal input must have shape (N,6)");
  if(!std::isfinite(growth)||growth<=0||!std::isfinite(factor)||factor<0)
    throw py::value_error("invalid PSF growth/FWTM factor");
  DoubleArray result(9);
  {py::gil_scoped_release release;glass_wbpp_measurement_signal(psfs.data(),psfs.shape(0),growth,factor,noise,mstar,nstar,result.mutable_data());}
  return result;
}
DoubleArray rcr_summary(DoubleArray values){
  if(values.ndim()!=1||values.size()>INT_MAX)throw py::value_error("RCR input must be a vector");
  DoubleArray result(4);
  {py::gil_scoped_release release;glass_wbpp_measurement_rcr_summary(values.data(),values.size(),result.mutable_data());}
  return result;
}
py::dict workspace_packet(DoubleArray values,const WbppMeasurementWorkspace& workspace){
  py::dict audit;audit["limit_bytes"]=workspace.limit_bytes();audit["peak_bytes"]=workspace.peak_bytes();
  audit["allocations"]=workspace.allocations();audit["live_bytes_after_call"]=workspace.live_bytes();
  audit["accounting"]="job_owned_vectors_and_Thrust_temporaries";
  audit["h2d_bytes"]=workspace.h2d_bytes();audit["d2h_bytes"]=workspace.d2h_bytes();audit["d2d_bytes"]=workspace.d2d_bytes();
  audit["unclassified_default_copy_bytes"]=workspace.unclassified_default_bytes();
  py::dict result;result["values"]=values;result["workspace"]=audit;return result;
}
py::dict morphology_device(const WbppDeviceTensor& anchor,DoubleArray axes,double factor,std::size_t limit){
  require_device_image(anchor);
  if(axes.ndim()!=2||axes.shape(1)!=2||axes.shape(0)>INT_MAX)throw py::value_error("morphology axes must have shape (N,2)");
  if(!std::isfinite(factor)||factor<=0)throw py::value_error("invalid FWHM factor");
  DoubleArray result({axes.shape(0),py::ssize_t(2)});WbppMeasurementWorkspace workspace(anchor,limit);
  {py::gil_scoped_release release;glass_wbpp_measurement_morphology(axes.data(),axes.shape(0),factor,result.mutable_data(),&workspace);}
  return workspace_packet(result,workspace);
}
py::dict signal_metrics_device(const WbppDeviceTensor& anchor,DoubleArray rows,float growth,double factor,
                              double noise,double mstar,double nstar,std::size_t limit){
  require_device_image(anchor);
  if(rows.ndim()!=2||rows.shape(1)!=6||rows.shape(0)>INT_MAX)throw py::value_error("PSF signal input must have shape (N,6)");
  if(!std::isfinite(growth)||growth<=0||!std::isfinite(factor)||factor<0)throw py::value_error("invalid PSF growth/FWTM factor");
  DoubleArray result(9);WbppMeasurementWorkspace workspace(anchor,limit);
  {py::gil_scoped_release release;glass_wbpp_measurement_signal(rows.data(),rows.shape(0),growth,factor,noise,mstar,nstar,result.mutable_data(),&workspace);}
  return workspace_packet(result,workspace);
}
py::dict rcr_summary_device(const WbppDeviceTensor& anchor,DoubleArray values,std::size_t limit,bool cooperative){
  require_device_image(anchor);
  if(values.ndim()!=1||values.size()>INT_MAX)throw py::value_error("RCR input must be a vector");
  DoubleArray result(4);WbppMeasurementWorkspace workspace(anchor,limit);
  {py::gil_scoped_release release;glass_wbpp_measurement_rcr_summary(values.data(),values.size(),result.mutable_data(),&workspace,cooperative);}
  return workspace_packet(result,workspace);
}
py::dict rcr_probe_device(const WbppDeviceTensor& anchor,DoubleArray values,std::size_t limit,bool cooperative){
  require_device_image(anchor);
  if(values.ndim()!=1||values.size()>INT_MAX)throw py::value_error("RCR input must be a vector");
  DoubleArray result(4);py::array_t<std::uint8_t> mask(values.size());
  WbppMeasurementWorkspace workspace(anchor,limit);GlassMeasurementRcrDiagnostics diagnostics;
  diagnostics.retained_mask=mask.mutable_data();
  {py::gil_scoped_release release;glass_wbpp_measurement_rcr_summary(values.data(),values.size(),result.mutable_data(),&workspace,cooperative,&diagnostics);}
  auto packet=workspace_packet(result,workspace);py::dict robust;
  robust["location"]=diagnostics.location;robust["scale"]=diagnostics.scale;robust["begin"]=diagnostics.begin;
  robust["end"]=diagnostics.end;robust["iterations"]=diagnostics.iterations;robust["status"]=diagnostics.status;
  packet["robust"]=robust;packet["retained_mask"]=mask;packet["cooperative_used"]=diagnostics.cooperative_used;
  packet["implementation"]=diagnostics.cooperative_used?"cooperative":!cooperative?"serial_requested":
    values.size()<64?"serial_small_vector":values.size()>8192?"serial_capacity":"serial_numeric_guard";
  return packet;
}
DoubleArray location_snr(double median,double pedestal,double low,double high,double noise,bool inherited){
  DoubleArray result(2);
  {py::gil_scoped_release release;glass_wbpp_measurement_location_snr(median,pedestal,low,high,noise,inherited,result.mutable_data());}
  return result;
}
DoubleArray integration_weights(double flux,double mean_flux,double noise,double mstar,double nstar,
    double low,double high,double relative_scale){
  DoubleArray result(4);
  {py::gil_scoped_release release;glass_wbpp_measurement_integration_weights(flux,mean_flux,noise,mstar,nstar,
    low,high,relative_scale,result.mutable_data());}
  return result;
}
py::dict location_snr_device(const WbppDeviceTensor& anchor,double median,double pedestal,double low,double high,double noise,bool inherited,std::size_t limit){
  require_device_image(anchor);DoubleArray result(2);WbppMeasurementWorkspace workspace(anchor,limit);
  {py::gil_scoped_release release;glass_wbpp_measurement_location_snr(median,pedestal,low,high,noise,inherited,result.mutable_data(),&workspace);}
  return workspace_packet(result,workspace);
}
py::dict integration_weights_device(const WbppDeviceTensor& anchor,double flux,double mean_flux,double noise,double mstar,double nstar,
                                   double low,double high,double relative_scale,std::size_t limit){
  require_device_image(anchor);DoubleArray result(4);WbppMeasurementWorkspace workspace(anchor,limit);
  {py::gil_scoped_release release;glass_wbpp_measurement_integration_weights(flux,mean_flux,noise,mstar,nstar,low,high,relative_scale,result.mutable_data(),&workspace);}
  return workspace_packet(result,workspace);
}

py::dict rcr_context_requirements(int max_count,std::size_t count,bool diagnostics){
  const auto offsets=glass_wbpp_measurement_rcr_offsets(max_count);
  const auto fixed=glass_wbpp_measurement_rcr_fixed_workspace_bytes(count);
  if(count>INT_MAX)throw py::value_error("RCR count must be <2^31");
  py::dict result;result["max_count"]=max_count;result["entries"]=offsets.back();
  result["quantile_bytes"]=offsets.back()*sizeof(double);result["offset_bytes"]=offsets.size()*sizeof(std::uint64_t);
  result["persistent_bytes"]=offsets.back()*sizeof(double)+offsets.size()*sizeof(std::uint64_t);
  result["setup_temp_device_bytes"]=0;result["setup_temp_host_bytes"]=offsets.size()*sizeof(std::uint64_t);
  result["setup_h2d_bytes"]=offsets.size()*sizeof(std::uint64_t);result["setup_d2h_bytes"]=0;
  result["triplet_fixed_workspace_bytes"]=fixed;
  // This is a reservation suggestion, never a claim about opaque CUB sizes.
  result["suggested_triplet_workspace_limit_bytes"]=std::max(std::size_t(4*1024*1024),fixed+64*count);
  result["workspace_policy"]="actual_Thrust_temporary_peak_enforced_by_explicit_cap";
  result["diagnostic_host_bytes"]=diagnostics?3*count*5:0;
  result["summary_host_output_bytes"]=12*sizeof(double);
  return result;
}
py::dict rcr_context_info(const WbppMeasurementRcrContext& context){
  auto result=rcr_context_requirements(context.max_count(),0,false);
  result["closed"]=context.closed();result["device_id"]=context.device_id();
  result["retains_anchor"]=false;result["compute_stream"]="default_nullptr";
  auto tensors=context.device_tensors();py::dict shapes;bool ready=true;
  if(!tensors.empty()){
    shapes["quantiles"]=py::make_tuple(tensors[0]->spec().elements);
    shapes["offsets"]=py::make_tuple(tensors[1]->spec().elements);
    for(const auto& tensor:tensors)ready=ready&&tensor->ready();
  }
  result["live_persistent_bytes"]=tensors.empty()?0:py::cast<std::size_t>(result["persistent_bytes"]);
  result["producer_ready"]=!tensors.empty()&&ready;result["tensor_shapes"]=shapes;
  return result;
}
using StrictTriplet=py::array_t<double,py::array::c_style>;
py::dict rcr_triplet(WbppMeasurementRcrContext& context,const WbppDeviceTensor& anchor,
                     StrictTriplet rows,std::size_t limit,bool diagnostics){
  if(rows.ndim()!=2||rows.shape(0)!=3||rows.shape(1)>INT_MAX)
    throw py::value_error("RCR triplet input must be contiguous float64 shape (3,N)");
  if(!limit)throw py::value_error("RCR triplet requires an explicit positive workspace cap");
  const auto count=std::size_t(rows.shape(1));
  const auto fixed=glass_wbpp_measurement_rcr_fixed_workspace_bytes(count);
  if(count&&limit<fixed)throw py::value_error("RCR workspace cap below fixed triplet buffers");
  DoubleArray result({py::ssize_t(3),py::ssize_t(4)});
  py::array_t<std::uint8_t> masks({py::ssize_t(diagnostics?3:0),py::ssize_t(diagnostics?count:0)});
  py::array_t<int> ids({py::ssize_t(diagnostics?3:0),py::ssize_t(diagnostics?count:0)});
  GlassMeasurementRcrDiagnostics details[3];
  if(diagnostics)for(int j=0;j<3;++j)details[j].retained_mask=masks.mutable_data()+j*count;
  WbppMeasurementWorkspace workspace(anchor,limit);
  {py::gil_scoped_release release;
   auto lock=context.lock(anchor); // Domain/closed checks occur BEFORE copies.
   auto quantiles=context.quantiles().read(nullptr),offsets=context.offsets().read(nullptr);
   WbppMeasurementRcrLutView view{static_cast<const double*>(quantiles.data()),
       static_cast<const std::uint64_t*>(offsets.data()),context.max_count()};
   // Always return route status, without extra diagnostic copies; the robust
   // structs are already required for exact summary finalization.
   glass_wbpp_measurement_rcr_summary_triplet(rows.data(),count,result.mutable_data(),view,&workspace,
       details,diagnostics?ids.mutable_data():nullptr);
   if(workspace.unclassified_default_bytes())throw std::runtime_error("RCR triplet has unclassified CUDA transfers");}
  auto packet=workspace_packet(result,workspace);
  packet["routing"]=count<64?"serial_small_vector":count>8192?"serial_capacity":
      count>std::size_t(context.max_count())?"old_cooperative_count_outside_lut":"triplet_count_lut_with_complete_serial_numeric_guard";
  py::list implementations;
  for(const auto& d:details)implementations.append(d.cooperative_used?
      (count>std::size_t(context.max_count())?"old_cooperative":"triplet_count_lut"):
      count<64?"serial_small_vector":count>8192?"serial_capacity":"serial_numeric_guard");
  packet["implementations"]=implementations;
  if(diagnostics){py::list robust;
    for(const auto& d:details){py::dict item;item["location"]=d.location;item["scale"]=d.scale;
      item["begin"]=d.begin;item["end"]=d.end;item["iterations"]=d.iterations;item["status"]=d.status;
      item["cooperative_used"]=d.cooperative_used;robust.append(item);}
    packet["robust"]=robust;packet["retained_mask"]=masks;packet["sorted_source_ids"]=ids;}
  return packet;
}
// Diagnostic-only GPU expression vs prepared table. Host memory is bounded by
py::dict rcr_batch(WbppMeasurementRcrContext& context,const WbppDeviceTensor& anchor,
    py::list inputs,std::size_t limit,bool diagnostics){
  if(!limit)throw py::value_error("RCR batch requires an explicit positive workspace cap");
  // Explicit descriptor bound; larger jobs can submit successive complete batches.
  if(inputs.size()>4096)throw py::value_error("RCR batch supports at most 4096 complete triplets");
  std::vector<StrictTriplet> owners;std::vector<const double*> values;std::vector<int> counts;
  std::size_t sum=0;
  for(auto item:inputs){
    if(!py::isinstance<StrictTriplet>(item))throw py::value_error("RCR batch inputs must be contiguous float64 arrays");
    auto rows=py::reinterpret_borrow<StrictTriplet>(item);
    if(!(rows.flags()&py::array::c_style)||rows.ndim()!=2||rows.shape(0)!=3||rows.shape(1)>INT_MAX)
      throw py::value_error("RCR batch input must be contiguous float64 shape (3,N)");
    const auto n=std::size_t(rows.shape(1));
    if(n>std::numeric_limits<std::size_t>::max()-sum)throw py::value_error("RCR batch count overflow");
    sum+=n;counts.push_back(int(n));values.push_back(rows.data());owners.push_back(std::move(rows));
  }
  const auto frames=counts.size(),rows=3*frames;
  // Conservative owned-buffer admission; the actual peak includes all opaque
  // Thrust allocations and is enforced by the shared job workspace allocator.
  const auto constant=48+rows*(sizeof(GlassLNRobustResult)+sizeof(WbppMeasurementRcrBatchTask));
  if(sum>(std::numeric_limits<std::size_t>::max()-constant)/143)throw py::value_error("RCR batch workspace overflow");
  const auto fixed=143*sum+constant;
  if(sum&&limit<fixed)throw py::value_error("RCR workspace cap below batch buffer reservation");
  DoubleArray result({py::ssize_t(frames),py::ssize_t(3),py::ssize_t(4)});
  std::vector<GlassMeasurementRcrDiagnostics> details(rows);
  py::array_t<int> ids(py::ssize_t(diagnostics?3*sum:0));
  py::list masks;std::vector<py::array_t<std::uint8_t>> mask_owners;
  if(diagnostics)for(std::size_t f=0;f<frames;++f){
    py::array_t<std::uint8_t> mask({py::ssize_t(3),py::ssize_t(counts[f])});
    for(int k=0;k<3;++k)details[3*f+k].retained_mask=mask.mutable_data()+std::size_t(k)*counts[f];
    masks.append(mask);mask_owners.push_back(std::move(mask));
  }
  WbppMeasurementWorkspace workspace(anchor,limit);
  {py::gil_scoped_release release;auto lock=context.lock(anchor);
    auto quantiles=context.quantiles().read(nullptr),offsets=context.offsets().read(nullptr);
    glass_wbpp_measurement_rcr_summary_batch(values,counts,result.mutable_data(),
        {static_cast<const double*>(quantiles.data()),static_cast<const std::uint64_t*>(offsets.data()),context.max_count()},
        &workspace,details.data(),diagnostics?ids.mutable_data():nullptr);
    if(workspace.unclassified_default_bytes())throw std::runtime_error("RCR batch has unclassified CUDA transfers");
  }
  auto packet=workspace_packet(result,workspace);packet["counts"]=counts;
  packet["buffer_reservation_bytes"]=fixed;py::list implementations,robust;
  for(std::size_t f=0;f<frames;++f){py::list routes,states;const auto n=counts[f];
    for(int k=0;k<3;++k){const auto& d=details[3*f+k];routes.append(d.cooperative_used?
        (n>context.max_count()?"old_cooperative":"triplet_count_lut"):
        n<64?"serial_small_vector":n>8192?"serial_capacity":"serial_numeric_guard");
      if(diagnostics){py::dict state;state["location"]=d.location;state["scale"]=d.scale;
        state["begin"]=d.begin;state["end"]=d.end;state["iterations"]=d.iterations;
        state["status"]=d.status;state["cooperative_used"]=d.cooperative_used;states.append(state);}}
    implementations.append(routes);if(diagnostics)robust.append(states);
  }
  packet["implementations"]=implementations;
  if(diagnostics){packet["robust"]=robust;packet["retained_mask"]=masks;packet["sorted_source_ids"]=ids;}
  return packet;
}

// Diagnostic-only GPU expression vs prepared table. Host memory is bounded by
// one <=8192-element row, never the complete LUT. Caller scans all counts.
py::dict rcr_quantile_probe(WbppMeasurementRcrContext& context,const WbppDeviceTensor& anchor,int count,std::size_t limit){
  if(count<12||count>context.max_count())throw py::value_error("quantile count outside LUT");
  const int fit=static_cast<int>(0.683*count+0.317);
  if(limit<std::size_t(2*fit)*sizeof(double))throw py::value_error("quantile probe cap too small");
  DoubleArray result({py::ssize_t(2),py::ssize_t(fit)});WbppMeasurementWorkspace workspace(anchor,limit);
  {py::gil_scoped_release release;auto lock=context.lock(anchor);
   auto quantiles=context.quantiles().read(nullptr),offsets=context.offsets().read(nullptr);
   auto* output=static_cast<double*>(workspace.allocate(2*fit*sizeof(double)));
   auto retire=[&workspace](void* pointer){workspace.deallocate(pointer);};
   std::unique_ptr<void,decltype(retire)> scratch(output,retire);
   glass_wbpp_measurement_rcr_quantile_probe({static_cast<const double*>(quantiles.data()),
       static_cast<const std::uint64_t*>(offsets.data()),context.max_count()},count,output,output+fit);
   auto status=cudaMemcpyAsync(result.mutable_data(),output,2*fit*sizeof(double),cudaMemcpyDeviceToHost,nullptr);
   if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
   workspace.record_transfer_bytes(0,2*fit*sizeof(double),0);
   status=cudaStreamSynchronize(nullptr);if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));}
  auto packet=workspace_packet(result,workspace);packet["count"]=count;return packet;
}
}
void glass_wbpp_register_measurement(py::module_& module) {
  module.attr("cuda_measurement_rcr_context_experimental")=true;
  module.def("measurement_rcr_context_requirements",&rcr_context_requirements,
      py::arg("max_count"),py::arg("count")=0,py::arg("diagnostics")=false);
  py::class_<WbppMeasurementRcrContext,std::shared_ptr<WbppMeasurementRcrContext>>(module,"MeasurementRcrContext")
      .def_property_readonly("max_count",&WbppMeasurementRcrContext::max_count)
      .def_property_readonly("device_id",&WbppMeasurementRcrContext::device_id)
      .def("info",&rcr_context_info)
      .def("device_tensors",[](const WbppMeasurementRcrContext& context){
        py::dict result;const auto tensors=context.device_tensors();
        if(!tensors.empty()){result["quantiles"]=tensors[0];result["offsets"]=tensors[1];}return result;})
      .def("close",[](WbppMeasurementRcrContext& context){py::gil_scoped_release release;context.close();})
      .def("synchronize",[](const WbppMeasurementRcrContext& context){py::gil_scoped_release release;context.synchronize();})
      .def("summarize_triplet",&rcr_triplet,py::arg("anchor"),py::arg("values").noconvert(),
          py::arg("workspace_limit_bytes"),py::arg("diagnostics")=false)
      .def("summarize_batch",&rcr_batch,py::arg("anchor"),py::arg("triplets"),
          py::arg("workspace_limit_bytes"),py::arg("diagnostics")=false)
      .def("quantile_probe",&rcr_quantile_probe,py::arg("anchor"),py::arg("count"),py::arg("workspace_limit_bytes"));
  module.def("measurement_prepare_rcr_context",[](const WbppDeviceTensor& anchor,int max_count){
      // The tensor supplies only job/device ownership, never image pixels.
      glass_wbpp_measurement_rcr_offsets(max_count);
      py::gil_scoped_release release;return std::make_shared<WbppMeasurementRcrContext>(anchor,max_count);
    },py::arg("anchor"),py::arg("max_count")=8192);

  module.attr("cuda_measurement_statistics")=true;
  module.attr("cuda_measurement_device_inputs")=true;
  module.attr("cuda_measurement_subframe_statistics")=true;
  module.attr("cuda_measurement_rcr_cooperative")=true;
  module.def("measurement_normalize_xisf",&normalize_xisf,py::arg("image"));
  module.def("measurement_normalize_xisf_device",&normalize_xisf_device,py::arg("image"));
  module.def("measurement_statistics",&statistics,py::arg("image"),py::arg("scale")=256,
    py::arg("noise_algorithm")=1,py::arg("background")=true,py::arg("trimming")=.1,
    py::arg("convolution")=1,py::arg("ic_arithmetic")=false,py::arg("integration_mrs")=false);
  module.def("measurement_statistics_device",&statistics_device,py::arg("image"),py::arg("scale")=256,
    py::arg("noise_algorithm")=1,py::arg("background")=true,py::arg("trimming")=.1,
    py::arg("convolution")=1,py::arg("ic_arithmetic")=false,py::arg("integration_mrs")=false,py::arg("workspace_limit_bytes")=0);
  module.def("measurement_subframe_statistics_device",&subframe_statistics_device,
    py::arg("image"),py::arg("trimming")=.1,py::arg("workspace_limit_bytes")=0);
  module.def("measurement_mrs_accept",[](std::size_t count,std::size_t pixels,bool integration_mrs){
    if(!pixels||pixels>INT_MAX||count>pixels)throw py::value_error("invalid MRS sample counts");
    py::gil_scoped_release release;
    return glass_wbpp_measurement_mrs_accept(count,pixels,integration_mrs);
  },py::arg("count"),py::arg("pixels"),py::arg("integration_mrs")=false);
  module.def("measurement_vector_statistics",&vector_statistics,py::arg("values"));
  module.def("measurement_morphology",&morphology,py::arg("axes"),py::arg("fwhm_factor"));
  module.def("measurement_signal_metrics",&signal_metrics,py::arg("psfs"),py::arg("growth"),
    py::arg("fwtm_factor"),py::arg("noise"),py::arg("mstar"),py::arg("nstar"));
  module.def("measurement_rcr_summary",&rcr_summary,py::arg("values"));
  module.def("measurement_morphology_device",&morphology_device,py::arg("anchor"),py::arg("axes"),py::arg("fwhm_factor"),py::arg("workspace_limit_bytes")=0);
  module.def("measurement_signal_metrics_device",&signal_metrics_device,py::arg("anchor"),py::arg("psfs"),py::arg("growth"),
    py::arg("fwtm_factor"),py::arg("noise"),py::arg("mstar"),py::arg("nstar"),py::arg("workspace_limit_bytes")=0);
  module.def("measurement_rcr_summary_device",&rcr_summary_device,py::arg("anchor"),py::arg("values"),py::arg("workspace_limit_bytes")=0,py::arg("cooperative")=false);
  module.def("measurement_rcr_probe_device",&rcr_probe_device,py::arg("anchor"),py::arg("values"),py::arg("workspace_limit_bytes")=0,py::arg("cooperative")=false);
  module.def("measurement_location_snr",&location_snr,py::arg("median"),py::arg("pedestal"),
    py::arg("scale_low"),py::arg("scale_high"),py::arg("noise"),py::arg("inherited"));
  module.def("measurement_integration_weights",&integration_weights,py::arg("flux"),py::arg("mean_flux"),
    py::arg("noise"),py::arg("mstar"),py::arg("nstar"),py::arg("low"),py::arg("high"),
    py::arg("relative_scale"));
  module.def("measurement_location_snr_device",&location_snr_device,py::arg("anchor"),py::arg("median"),py::arg("pedestal"),
    py::arg("scale_low"),py::arg("scale_high"),py::arg("noise"),py::arg("inherited"),py::arg("workspace_limit_bytes")=0);
  module.def("measurement_integration_weights_device",&integration_weights_device,py::arg("anchor"),py::arg("flux"),py::arg("mean_flux"),
    py::arg("noise"),py::arg("mstar"),py::arg("nstar"),py::arg("scale_low"),py::arg("scale_high"),
    py::arg("relative_scale"),py::arg("workspace_limit_bytes")=0);
}
