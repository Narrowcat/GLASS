#include "wbpp_psf.hpp"
#include "wbpp_device_tensor.hpp"
#include "wbpp_measurement_workspace.hpp"
#include "wbpp_star_detector.hpp"
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <limits>
#include <cstring>
#include <algorithm>

namespace py = pybind11;
namespace {
using FloatImage=py::array_t<float,py::array::c_style|py::array::forcecast>;
using DoubleArray=py::array_t<double,py::array::c_style|py::array::forcecast>;
using IntArray=py::array_t<int,py::array::c_style|py::array::forcecast>;
using ByteArray=py::array_t<std::uint8_t,py::array::c_style|py::array::forcecast>;
void check(cudaError_t code,const char* where) {
  if(code!=cudaSuccess)throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(code));
}
template<class T> struct Allocation {
  T* p=nullptr;
  std::shared_ptr<WbppDeviceTensor> owner;
  WbppMeasurementWorkspace* workspace=nullptr;
  explicit Allocation(size_t count,const WbppDeviceTensor* anchor=nullptr,WbppMeasurementWorkspace* admitted=nullptr) : workspace(admitted) {
    if(workspace){p=static_cast<T*>(workspace->allocate(count*sizeof(T)));}
    else if(anchor){
      if(count>std::size_t(std::numeric_limits<std::int64_t>::max())/sizeof(T))throw std::overflow_error("PSF workspace size overflow");
      owner=anchor->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,{std::int64_t(count*sizeof(T))}),nullptr);
      p=static_cast<T*>(owner->mutable_data(nullptr));
    }else check(cudaMalloc(reinterpret_cast<void**>(&p),count*sizeof(T)),"PSF allocation");
  }
  ~Allocation() {if(workspace)workspace->deallocate(p);else if(p&&!owner)cudaFree(p);}
  Allocation(const Allocation&)=delete;
};
struct SAStageTimer {
  cudaEvent_t started=nullptr,fit_done=nullptr,final_done=nullptr;
  explicit SAStageTimer(bool enabled){
    if(!enabled)return;
    try{check(cudaEventCreate(&started),"SA timer create");check(cudaEventCreate(&fit_done),"SA timer create");
      check(cudaEventCreate(&final_done),"SA timer create");}
    catch(...){if(started)cudaEventDestroy(started);if(fit_done)cudaEventDestroy(fit_done);if(final_done)cudaEventDestroy(final_done);throw;}
  }
  ~SAStageTimer(){if(started)cudaEventDestroy(started);if(fit_done)cudaEventDestroy(fit_done);if(final_done)cudaEventDestroy(final_done);}
  void begin(){if(started)check(cudaEventRecord(started,nullptr),"SA fit timer");}
  void end_fit(){if(fit_done)check(cudaEventRecord(fit_done,nullptr),"SA fit timer");}
  void end_final(){if(final_done)check(cudaEventRecord(final_done,nullptr),"SA final timer");}
  void elapsed(float& fit,float& final){if(started){check(cudaEventElapsedTime(&fit,started,fit_done),"SA fit elapsed");
    check(cudaEventElapsedTime(&final,fit_done,final_done),"SA final elapsed");}}
};
DoubleArray fit_psf_impl(FloatImage image,std::shared_ptr<WbppDeviceTensor> tensor,DoubleArray stars,int model,bool adaptive,
    double growth,double tolerance,double centroid_tolerance,double background_variation,
    int max_samples,bool reject_duplicates,double center_offset,bool centroid_filter,bool circular,
    bool cooperative,std::size_t workspace_bytes,WbppMeasurementWorkspace* workspace) {
  int width=0,height=0;
  if(tensor){const auto& spec=tensor->spec();
    if(spec.dtype!=WbppDeviceDType::F32||spec.shape.size()!=2||spec.elements>INT_MAX||spec.shape[0]>INT_MAX||spec.shape[1]>INT_MAX)
      throw py::value_error("PSF device image requires a 2-D float32 tensor with <2^31 pixels");
    int current=-1;check(cudaGetDevice(&current),"PSF active device");
    if(current!=tensor->device_id())throw py::value_error("PSF tensor must belong to the active CUDA device");
    height=int(spec.shape[0]);width=int(spec.shape[1]);
  }else{
    if(image.ndim()!=2 || image.size()==0 || image.shape(0)>INT_MAX || image.shape(1)>INT_MAX)
      throw py::value_error("PSF requires a nonempty 2-D image with int32 dimensions");
    height=int(image.shape(0));width=int(image.shape(1));
  }
  if(stars.ndim()!=2 || stars.shape(1)!=6 || stars.shape(0)>INT_MAX)
    throw py::value_error("PSF catalog must have shape (N,6)");
  if(model< -1 || model>8)throw py::value_error("unknown PSF model");
  if(circular && model!=0)throw py::value_error("circular PSF is supported only for Gaussian");
  if(cooperative && (model>7 || circular))
    throw py::value_error("cooperative PSF supports noncircular fixed models and Auto only");
  if(!std::isfinite(growth)||growth<.1||growth>10 || !std::isfinite(tolerance)||tolerance<1e-12||tolerance>1e-3 ||
     !std::isfinite(centroid_tolerance)||centroid_tolerance<0 ||
     !std::isfinite(background_variation)||background_variation<double(.005F)||background_variation>1 ||
     (center_offset!=0 && center_offset!=.5) || max_samples<16||max_samples>1048576)
    throw py::value_error("invalid PSF fitting limits");
  for(py::ssize_t i=0;i<stars.shape(0);++i) {
    const double* row=stars.data(i,0);
    for(int j=0;j<6;++j)if(!std::isfinite(row[j]) || std::abs(row[j])>INT_MAX/8)
      throw py::value_error("PSF catalog coordinates must be finite and bounded");
    if(row[4]<=row[2] || row[5]<=row[3])throw py::value_error("PSF catalog rectangles must have positive area");
  }
  DoubleArray out({stars.shape(0),py::ssize_t(GLASS_PSF_COLUMNS)});
  if(stars.shape(0)==0)return out;
  {
    py::gil_scoped_release release;
    int count=int(stars.shape(0));
    // Admitted scratch is drawn from the caller's reservation in the job arena.
    // Free driver memory is small whenever the arena holds the device, so it
    // bounds only unadmitted (driver-allocated) scratch. Batch size never
    // changes per-source arithmetic or the fitted catalog.
    std::size_t budget=workspace_bytes?workspace_bytes:std::size_t(512)*1024*1024;
    if(!workspace){
      std::size_t free_bytes=0,total_bytes=0;
      check(cudaMemGetInfo(&free_bytes,&total_bytes),"PSF available device memory");
      budget=std::min(budget,free_bytes/8);
    }
    const std::size_t per_source=std::size_t(max_samples)*2*sizeof(double);
    if(workspace_bytes&&budget<per_source)throw std::runtime_error("PSF workspace reservation cannot fit one source");
    int batch=int(std::min(std::size_t(count),std::max(std::size_t(1),budget/per_source)));
    WbppDeviceReadLease input;std::unique_ptr<Allocation<float>> pixels;
    const float* pixel_data=nullptr;
    if(tensor){input=tensor->read(nullptr);pixel_data=static_cast<const float*>(input.data());}
    else{pixels=std::make_unique<Allocation<float>>(image.size());pixel_data=pixels->p;
      check(cudaMemcpy(pixels->p,image.data(),image.size()*sizeof(float),cudaMemcpyHostToDevice),"PSF image upload");}
    Allocation<double> catalog(stars.size(),tensor.get(),workspace),results(size_t(count)*GLASS_PSF_COLUMNS,tensor.get(),workspace);
    Allocation<double> work(size_t(batch)*max_samples*2,tensor.get(),workspace);
    check(cudaMemcpy(catalog.p,stars.data(),stars.size()*sizeof(double),cudaMemcpyHostToDevice),"PSF catalog upload");
    if(workspace)workspace->record_transfer_bytes(stars.size()*sizeof(double),0,0);
    for(int start=0;start<count;start+=batch) {
      if(cooperative)
        glass_wbpp_psf_cooperative_launch(pixel_data,width,height,catalog.p+size_t(start)*6,
          std::min(batch,count-start),results.p+size_t(start)*GLASS_PSF_COLUMNS,work.p,max_samples,
          model,adaptive,growth,tolerance,centroid_tolerance,background_variation,center_offset,centroid_filter);
      else
        glass_wbpp_psf_launch(pixel_data,width,height,catalog.p+size_t(start)*6,
          std::min(batch,count-start),results.p+size_t(start)*GLASS_PSF_COLUMNS,work.p,max_samples,
          model,adaptive,growth,tolerance,centroid_tolerance,background_variation,center_offset,centroid_filter,circular);
      check(cudaGetLastError(),"PSF fitting kernel");
    }
    if(reject_duplicates) {
      Allocation<int> flags(count,tensor.get(),workspace);
      glass_wbpp_psf_duplicates_launch(results.p,count,flags.p);
      check(cudaGetLastError(),"PSF duplicate kernel");
    }
    check(cudaMemcpy(out.mutable_data(),results.p,out.size()*sizeof(double),cudaMemcpyDeviceToHost),"PSF result download");
    if(workspace)workspace->record_transfer_bytes(0,out.size()*sizeof(double),0);
  }
  for(py::ssize_t i=0;i<out.shape(0);++i)out.mutable_at(i,26)=double(i);
  return out;
}
DoubleArray fit_psf(FloatImage image,DoubleArray stars,int model,bool adaptive,
    double growth,double tolerance,double centroid_tolerance,double background_variation,
    int max_samples,bool reject_duplicates,double center_offset,bool centroid_filter,bool circular,
    bool cooperative,std::size_t workspace_bytes){
  return fit_psf_impl(image,{},stars,model,adaptive,growth,tolerance,centroid_tolerance,background_variation,
    max_samples,reject_duplicates,center_offset,centroid_filter,circular,cooperative,workspace_bytes,nullptr);
}
py::dict fit_psf_device(std::shared_ptr<WbppDeviceTensor> image,DoubleArray stars,int model,bool adaptive,
    double growth,double tolerance,double centroid_tolerance,double background_variation,
    int max_samples,bool reject_duplicates,double center_offset,bool centroid_filter,bool circular,
    bool cooperative,std::size_t workspace_bytes,std::size_t workspace_limit_bytes){
  WbppMeasurementWorkspace workspace(*image,workspace_limit_bytes);
  auto records=fit_psf_impl(FloatImage(),image,stars,model,adaptive,growth,tolerance,centroid_tolerance,background_variation,
    max_samples,reject_duplicates,center_offset,centroid_filter,circular,cooperative,workspace_bytes,&workspace);
  py::dict audit;audit["limit_bytes"]=workspace.limit_bytes();audit["peak_bytes"]=workspace.peak_bytes();
  audit["allocations"]=workspace.allocations();audit["live_bytes_after_call"]=workspace.live_bytes();
  audit["accounting"]="job_owned_PSF_catalog_results_work_flags";
  audit["h2d_bytes"]=workspace.h2d_bytes();audit["d2h_bytes"]=workspace.d2h_bytes();audit["d2d_bytes"]=workspace.d2d_bytes();
  py::dict packet;packet["catalog"]=records;packet["workspace"]=audit;return packet;
}
DoubleArray fit_psf_crops(FloatImage images,DoubleArray stars,int model,double growth,
    double tolerance,double background_variation,int max_samples) {
  if(images.ndim()!=3 || images.shape(0)>INT_MAX || images.shape(1)<=0 || images.shape(2)<=0 ||
     images.shape(1)>INT_MAX || images.shape(2)>INT_MAX ||
     std::size_t(images.shape(1))*std::size_t(images.shape(2))>INT_MAX)
    throw py::value_error("PSF crops require shape (N,H,W) with positive int32-sized images");
  if(stars.ndim()!=2 || stars.shape(1)!=6 || stars.shape(0)!=images.shape(0))
    throw py::value_error("PSF crop catalog must have one (x,y,x0,y0,x1,y1) row per image");
  if(model< -1 || model>8)throw py::value_error("unknown PSF model");
  if(!std::isfinite(growth)||growth<.1||growth>10 || !std::isfinite(tolerance)||tolerance<1e-12||tolerance>1e-3 ||
     !std::isfinite(background_variation)||background_variation<double(.005F)||background_variation>1 ||
     max_samples<16||max_samples>1048576)
    throw py::value_error("invalid PSF crop fitting limits");
  for(py::ssize_t i=0;i<stars.shape(0);++i) {
    const double* row=stars.data(i,0);
    for(int j=0;j<6;++j)if(!std::isfinite(row[j]) || std::abs(row[j])>INT_MAX/8)
      throw py::value_error("PSF crop coordinates must be finite and bounded");
    if(row[4]<=row[2] || row[5]<=row[3])throw py::value_error("PSF crop rectangles must have positive area");
  }
  DoubleArray out({stars.shape(0),py::ssize_t(GLASS_PSF_COLUMNS)});
  if(stars.shape(0)==0)return out;
  {
    py::gil_scoped_release release;
    int count=int(stars.shape(0));
    Allocation<float> pixels(images.size());Allocation<double> catalog(stars.size()),results(out.size());
    Allocation<double> work(std::size_t(count)*max_samples*2);
    check(cudaMemcpy(pixels.p,images.data(),images.size()*sizeof(float),cudaMemcpyHostToDevice),"PSF crops upload");
    check(cudaMemcpy(catalog.p,stars.data(),stars.size()*sizeof(double),cudaMemcpyHostToDevice),"PSF crop catalog upload");
    glass_wbpp_psf_crops_launch(pixels.p,int(images.shape(2)),int(images.shape(1)),catalog.p,
      count,results.p,work.p,max_samples,model,growth,tolerance,background_variation);
    check(cudaGetLastError(),"PSF crop fitting kernel");
    check(cudaMemcpy(out.mutable_data(),results.p,out.size()*sizeof(double),cudaMemcpyDeviceToHost),"PSF crop result download");
  }
  return out;
}
DoubleArray sincos_probe(DoubleArray angles) {
  if(angles.ndim()!=1 || angles.size()>INT_MAX)
    throw py::value_error("sincos probe requires a one-dimensional array");
  DoubleArray output({angles.shape(0),py::ssize_t(2)});
  if(!angles.size())return output;
  {
    py::gil_scoped_release release;
    Allocation<double> input_gpu(angles.size()),output_gpu(output.size());
    check(cudaMemcpy(input_gpu.p,angles.data(),angles.size()*sizeof(double),cudaMemcpyHostToDevice),"sincos upload");
    glass_wbpp_psf_sincos_launch(input_gpu.p,output_gpu.p,angles.size());
    check(cudaGetLastError(),"sincos kernel");
    check(cudaMemcpy(output.mutable_data(),output_gpu.p,output.size()*sizeof(double),cudaMemcpyDeviceToHost),"sincos download");
  }
  return output;
}
DoubleArray atan2_probe(DoubleArray pairs) {
  if(pairs.ndim()!=2 || pairs.shape(1)!=2 || pairs.shape(0)>INT_MAX)
    throw py::value_error("atan2 probe requires an (N,2) array of y,x pairs");
  DoubleArray output(pairs.shape(0));
  if(!output.size())return output;
  {
    py::gil_scoped_release release;
    Allocation<double> input_gpu(pairs.size()),output_gpu(output.size());
    check(cudaMemcpy(input_gpu.p,pairs.data(),pairs.size()*sizeof(double),cudaMemcpyHostToDevice),"atan2 upload");
    glass_wbpp_psf_atan2_launch(input_gpu.p,output_gpu.p,output.size());
    check(cudaGetLastError(),"atan2 kernel");
    check(cudaMemcpy(output.mutable_data(),output_gpu.p,output.size()*sizeof(double),cudaMemcpyDeviceToHost),"atan2 download");
  }
  return output;
}
DoubleArray variable_math_probe(DoubleArray input,int operation) {
  if(input.ndim()!=1 || input.size()>INT_MAX || operation<0 || operation>4)
    throw py::value_error("variable math probe requires a 1-D array and operation 0..4");
  DoubleArray output(input.size());
  if(!input.size())return output;
  {
    py::gil_scoped_release release;
    Allocation<double> input_gpu(input.size()),output_gpu(output.size());
    check(cudaMemcpy(input_gpu.p,input.data(),input.size()*sizeof(double),cudaMemcpyHostToDevice),"variable math upload");
    glass_wbpp_psf_variable_math_launch(input_gpu.p,output_gpu.p,input.size(),operation);
    check(cudaGetLastError(),"variable math kernel");
    check(cudaMemcpy(output.mutable_data(),output_gpu.p,output.size()*sizeof(double),cudaMemcpyDeviceToHost),"variable math download");
  }
  return output;
}
py::dict refine_sa_psf_impl(FloatImage image,std::shared_ptr<WbppDeviceTensor> tensor,DoubleArray input,IntArray input_status,
    double centroid_tolerance,int max_samples,bool automatic_size,bool invert,
    int noise_radius,int hot_radius,int crossover,bool circular,
    std::size_t workspace_bytes,WbppMeasurementWorkspace* workspace,bool parallel_finalize,bool gpu_timing,bool cooperative_circular) {
  int width=0,height=0;std::size_t pixels_count=0;
  if(tensor){const auto& spec=tensor->spec();
    if(spec.dtype!=WbppDeviceDType::F32||spec.shape.size()!=2||spec.elements>INT_MAX||spec.shape[0]>INT_MAX||spec.shape[1]>INT_MAX)
      throw py::value_error("SA PSF device image requires a 2-D float32 tensor with int32 pixel count");
    int current=-1;check(cudaGetDevice(&current),"SA PSF active device");
    if(current!=tensor->device_id())throw py::value_error("SA PSF tensor must belong to the active CUDA device");
    height=int(spec.shape[0]);width=int(spec.shape[1]);pixels_count=spec.elements;
  }else{
    if(image.ndim()!=2||image.size()==0||image.shape(0)>INT_MAX||image.shape(1)>INT_MAX||image.size()>INT_MAX)
      throw py::value_error("SA PSF requires a nonempty 2-D image with int32 pixel count");
    height=int(image.shape(0));width=int(image.shape(1));pixels_count=image.size();
  }
  if(input.ndim()!=2||input.shape(1)!=24||input.shape(0)>INT_MAX||
     input_status.ndim()!=1||input_status.shape(0)!=input.shape(0))
    throw py::value_error("SA PSF requires the full detector (N,24) catalog and aligned status");
  if(!std::isfinite(centroid_tolerance)||centroid_tolerance<0||centroid_tolerance>1e9||
     max_samples<16||max_samples>1048576||noise_radius<0||noise_radius>64||
     hot_radius<0||hot_radius>3||crossover<3||crossover>257)
    throw py::value_error("invalid SA PSF controls");
  if(cooperative_circular&&!circular)throw py::value_error("Cooperative SA requires the circular five-parameter profile");
  int count=int(input.shape(0));
  for(int i=0;i<count;++i) {
    int status=input_status.at(i);
    if(status<0||status>14)throw py::value_error("unknown input detector status");
    if(status==0||status==13||status==14) {
      const double* row=input.data(i,0);
      for(int k=0;k<6;++k)if(!std::isfinite(row[k])||std::abs(row[k])>INT_MAX/8)
        throw py::value_error("SA PSF candidate coordinates must be finite and bounded");
      if(row[4]<=row[2]||row[5]<=row[3])throw py::value_error("SA PSF candidate rectangles must have positive area");
    }
  }
  DoubleArray catalog({py::ssize_t(count),py::ssize_t(24)}),psf({py::ssize_t(count),py::ssize_t(GLASS_PSF_COLUMNS)});
  IntArray regions({py::ssize_t(count),py::ssize_t(4)}),status(count),indices(count);
  py::array_t<unsigned char> valid(count);int summary[3]={};
  int fit_batch_slots=0,fit_batch_count=0;std::size_t fit_work_bytes=0;float fit_ms=0,final_ms=0;
  if(count) {
    py::gil_scoped_release release;
    WbppMeasurementWorkspaceScope scope(workspace);
    WbppDeviceReadLease image_lease;std::unique_ptr<Allocation<float>> pixels;
    const float* pixel_data=nullptr;
    const bool modifies_image=invert||noise_radius>0;
    if(tensor){image_lease=tensor->read(nullptr);pixel_data=static_cast<const float*>(image_lease.data());}
    if(!tensor||modifies_image){pixels=std::make_unique<Allocation<float>>(pixels_count,tensor.get(),workspace);
      check(cudaMemcpy(pixels->p,tensor?pixel_data:image.data(),pixels_count*sizeof(float),
                       tensor?cudaMemcpyDeviceToDevice:cudaMemcpyHostToDevice),"SA PSF image preparation");
      if(workspace)workspace->record_transfer_bytes(0,0,pixels_count*sizeof(float));
      pixel_data=pixels->p;}
    Allocation<double> input_gpu(input.size(),tensor.get(),workspace),catalog_gpu(catalog.size(),tensor.get(),workspace),psf_gpu(psf.size(),tensor.get(),workspace);
    Allocation<int> input_status_gpu(count,tensor.get(),workspace),region_gpu(regions.size(),tensor.get(),workspace),status_gpu(count,tensor.get(),workspace),indices_gpu(count,tensor.get(),workspace);
    Allocation<int> sizes(count,tensor.get(),workspace),deltas(count,tensor.get(),workspace),summary_gpu(3,tensor.get(),workspace);
    Allocation<unsigned char> valid_gpu(count,tensor.get(),workspace);
    const std::size_t per_source=std::size_t(max_samples)*2*sizeof(double);
    check(cudaMemcpy(input_gpu.p,input.data(),input.size()*sizeof(double),cudaMemcpyHostToDevice),"SA PSF catalog upload");
    if(workspace)workspace->record_transfer_bytes(input.size()*sizeof(double),0,0);
    check(cudaMemcpy(input_status_gpu.p,input_status.data(),count*sizeof(int),cudaMemcpyHostToDevice),"SA PSF status upload");
    if(workspace)workspace->record_transfer_bytes(count*sizeof(int),0,0);
    if(invert)glass_wbpp_sa_psf_invert(pixels->p,pixels_count);
    if(noise_radius>0) {
      glass_wbpp_star_median_filter(pixels->p,pixels->p,width,height,hot_radius);
      glass_wbpp_star_gaussian_filter(pixels->p,pixels->p,width,height,2*noise_radius+1,crossover);
    }
    // Filter temporaries finish/retire before fitting scratch is admitted.
    // Each independent source still gets the full configured sample capacity.
    std::size_t scratch_budget=workspace_bytes;
    if(!scratch_budget){
      // An admitted workspace bounds this scratch below; free driver memory only
      // bounds scratch that is not admitted into the job arena.
      if(tensor&&workspace&&workspace->limit_bytes())scratch_budget=std::size_t(512)*1024*1024;
      else if(tensor){std::size_t free_bytes=0,total_bytes=0;check(cudaMemGetInfo(&free_bytes,&total_bytes),"SA PSF available memory");
        scratch_budget=std::min(std::size_t(512)*1024*1024,free_bytes/8);}
      else scratch_budget=128*per_source; // Preserve the legacy host reference route.
    }
    if(workspace&&workspace->limit_bytes()){
      const auto remaining=workspace->limit_bytes()-workspace->live_bytes();
      scratch_budget=std::min(scratch_budget,remaining);
    }
    if(scratch_budget<per_source)throw std::runtime_error("SA PSF workspace reservation cannot fit one source");
    const int batch=int(std::min(std::size_t(count),scratch_budget/per_source));
    fit_batch_slots=batch;fit_batch_count=(count-1)/batch+1;fit_work_bytes=std::size_t(batch)*per_source;
    Allocation<double> work(std::size_t(batch)*max_samples*2,tensor.get(),workspace);
    SAStageTimer timer(gpu_timing);timer.begin();
    for(int start=0;start<count;start+=batch){
      if(cooperative_circular)glass_wbpp_sa_psf_circular_cooperative_launch(pixel_data,width,height,input_gpu.p,input_status_gpu.p,
        start,std::min(batch,count-start),catalog_gpu.p,psf_gpu.p,region_gpu.p,valid_gpu.p,status_gpu.p,work.p,max_samples,centroid_tolerance);
      else glass_wbpp_sa_psf_launch(pixel_data,width,height,input_gpu.p,input_status_gpu.p,
        start,std::min(batch,count-start),catalog_gpu.p,psf_gpu.p,region_gpu.p,valid_gpu.p,status_gpu.p,work.p,max_samples,centroid_tolerance,circular);
    }
    timer.end_fit();
    if(parallel_finalize)glass_wbpp_sa_psf_finalize_parallel(catalog_gpu.p,psf_gpu.p,valid_gpu.p,status_gpu.p,count,automatic_size,
      sizes.p,deltas.p,indices_gpu.p,summary_gpu.p);
    else glass_wbpp_sa_psf_finalize(catalog_gpu.p,psf_gpu.p,valid_gpu.p,status_gpu.p,count,automatic_size,
      sizes.p,deltas.p,indices_gpu.p,summary_gpu.p);
    timer.end_final();
    check(cudaGetLastError(),"SA PSF kernels");
    check(cudaMemcpy(summary,summary_gpu.p,sizeof(summary),cudaMemcpyDeviceToHost),"SA PSF summary download");
    if(workspace)workspace->record_transfer_bytes(0,sizeof(summary),0);
    timer.elapsed(fit_ms,final_ms); // The existing summary D2H already waits on compute.
    check(cudaMemcpy(catalog.mutable_data(),catalog_gpu.p,catalog.size()*sizeof(double),cudaMemcpyDeviceToHost),"SA PSF catalog download");
    if(workspace)workspace->record_transfer_bytes(0,catalog.size()*sizeof(double),0);
    check(cudaMemcpy(psf.mutable_data(),psf_gpu.p,psf.size()*sizeof(double),cudaMemcpyDeviceToHost),"SA PSF fits download");
    if(workspace)workspace->record_transfer_bytes(0,psf.size()*sizeof(double),0);
    check(cudaMemcpy(regions.mutable_data(),region_gpu.p,regions.size()*sizeof(int),cudaMemcpyDeviceToHost),"SA PSF regions download");
    if(workspace)workspace->record_transfer_bytes(0,regions.size()*sizeof(int),0);
    check(cudaMemcpy(status.mutable_data(),status_gpu.p,count*sizeof(int),cudaMemcpyDeviceToHost),"SA PSF status download");
    if(workspace)workspace->record_transfer_bytes(0,count*sizeof(int),0);
    check(cudaMemcpy(valid.mutable_data(),valid_gpu.p,count,cudaMemcpyDeviceToHost),"SA PSF validity download");
    if(workspace)workspace->record_transfer_bytes(0,count,0);
    check(cudaMemcpy(indices.mutable_data(),indices_gpu.p,summary[0]*sizeof(int),cudaMemcpyDeviceToHost),"SA PSF order download");
    if(workspace)workspace->record_transfer_bytes(0,summary[0]*sizeof(int),0);
  }
  DoubleArray stars({py::ssize_t(summary[0]),py::ssize_t(24)});IntArray sorted(summary[0]);
  for(int i=0;i<summary[0];++i) {
    sorted.mutable_at(i)=indices.at(i);
    std::memcpy(stars.mutable_data(i,0),catalog.data(indices.at(i),0),24*sizeof(double));
  }
  py::dict result;
  result["stars"]=stars;result["catalog"]=catalog;result["psf"]=psf;
  result["sampling_regions"]=regions;result["valid"]=valid;result["status"]=status;
  result["sorted_indices"]=sorted;result["min_star_size"]=summary[1];result["successful_fits"]=summary[2];
  if(tensor){py::dict scheduling;scheduling["batch_slots"]=fit_batch_slots;scheduling["batch_count"]=fit_batch_count;
    scheduling["per_source_sample_capacity"]=max_samples;scheduling["work_bytes"]=fit_work_bytes;
    scheduling["parallel_finalize"]=parallel_finalize;scheduling["cooperative_circular"]=cooperative_circular;result["device_scheduling"]=scheduling;}
  if(gpu_timing){py::dict timing;timing["fit_ms"]=fit_ms;timing["finalize_ms"]=final_ms;
    timing["scope"]="GPU default-stream fit/finalize intervals including scheduling gaps; allocation/upload/filtering/download excluded";result["gpu_stage_timing"]=timing;}
  return result;
}
py::dict refine_sa_psf(FloatImage image,DoubleArray input,IntArray input_status,double centroid_tolerance,int max_samples,
    bool automatic_size,bool invert,int noise_radius,int hot_radius,int crossover,bool circular){
  return refine_sa_psf_impl(image,{},input,input_status,centroid_tolerance,max_samples,automatic_size,invert,
                           noise_radius,hot_radius,crossover,circular,0,nullptr,false,false,false);
}
py::dict refine_sa_psf_device(std::shared_ptr<WbppDeviceTensor> image,DoubleArray input,IntArray input_status,double centroid_tolerance,int max_samples,
    bool automatic_size,bool invert,int noise_radius,int hot_radius,int crossover,bool circular,std::size_t workspace_bytes,std::size_t workspace_limit_bytes,
    bool parallel_finalize,bool gpu_timing,bool cooperative_circular){
  if(!image)throw py::type_error("SA PSF device image must be a native DeviceTensor");
  WbppMeasurementWorkspace workspace(*image,workspace_limit_bytes);
  auto result=refine_sa_psf_impl(FloatImage(),image,input,input_status,centroid_tolerance,max_samples,automatic_size,invert,
                               noise_radius,hot_radius,crossover,circular,workspace_bytes,&workspace,parallel_finalize,gpu_timing,cooperative_circular);
  py::dict audit;audit["limit_bytes"]=workspace.limit_bytes();audit["peak_bytes"]=workspace.peak_bytes();
  audit["allocations"]=workspace.allocations();audit["live_bytes_after_call"]=workspace.live_bytes();
  audit["h2d_bytes"]=workspace.h2d_bytes();audit["d2h_bytes"]=workspace.d2h_bytes();audit["d2d_bytes"]=workspace.d2d_bytes();
  audit["unclassified_default_copy_bytes"]=workspace.unclassified_default_bytes();
  audit["accounting"]="job_owned_SA_PSF_buffers_and_nested_filter_temporaries";
  result["device_workspace"]=audit;return result;
}
py::dict sa_refine_requirements(py::sequence shape,int count,int max_samples,bool invert,int noise_radius,
                              std::size_t workspace_bytes,std::size_t workspace_limit_bytes){
  if(shape.size()!=2)throw py::value_error("SA PSF requirements need a 2-D shape");
  const auto height=shape[0].cast<std::int64_t>(),width=shape[1].cast<std::int64_t>();
  const auto spec=glass_wbpp_tensor_spec(WbppDeviceDType::F32,{height,width});
  if(spec.elements>INT_MAX||count<0||max_samples<16||max_samples>1048576||noise_radius<0||noise_radius>64)
    throw py::value_error("invalid SA PSF requirement dimensions/count/sample capacity/filter radius");
  const std::size_t fixed=std::size_t(count)*653+12;
  const std::size_t image_bytes=(invert||noise_radius>0)?spec.nbytes:0;
  const std::size_t filter_size=std::size_t(2*noise_radius+1);
  const std::size_t filter_bytes=noise_radius>0?spec.nbytes*3+4*filter_size*filter_size:0;
  const std::size_t per_source=std::size_t(max_samples)*16;
  std::size_t scratch=workspace_bytes?workspace_bytes:std::size_t(512)*1024*1024;
  if(workspace_limit_bytes){
    if(workspace_limit_bytes<fixed+image_bytes+filter_bytes)
      throw py::value_error("SA PSF reservation cannot cover fixed/preprocessing buffers");
    scratch=std::min(scratch,workspace_limit_bytes-fixed-image_bytes);
  }
  const std::size_t slots=std::min(std::size_t(count),scratch/per_source);
  if(count&&!slots)throw py::value_error("SA PSF reservation cannot fit one full-capacity source");
  py::dict result;result["fixed_catalog_result_bytes"]=fixed;result["private_image_bytes"]=image_bytes;
  result["filter_suggestion_bytes"]=filter_bytes;result["per_source_work_bytes"]=per_source;
  result["batch_slots"]=slots;result["batch_count"]=count?((std::size_t(count)-1)/slots+1):0;
  result["work_bytes"]=slots*per_source;result["candidate_workspace_limit_bytes"]=scratch;
  result["suggested_limit_bytes"]=fixed+image_bytes+std::max(filter_bytes,slots*per_source);
  result["sample_capacity_unchanged"]=max_samples;result["science_rows_truncated"]=false;
  return result;
}
py::dict sa_finalize_probe_device(std::shared_ptr<WbppDeviceTensor> anchor,DoubleArray catalog,DoubleArray psf,
    ByteArray initial_valid,IntArray initial_status,bool automatic_size,bool parallel,std::size_t limit){
  if(!anchor)throw py::type_error("SA finalize probe requires a native DeviceTensor anchor");
  if(catalog.ndim()!=2||catalog.shape(1)!=24||catalog.shape(0)>INT_MAX||psf.ndim()!=2||psf.shape(1)!=GLASS_PSF_COLUMNS||
     psf.shape(0)!=catalog.shape(0)||initial_valid.ndim()!=1||initial_status.ndim()!=1||
     initial_valid.size()!=catalog.shape(0)||initial_status.size()!=catalog.shape(0))
    throw py::value_error("SA finalize probe requires matching full catalogs/PSFs/valid/status vectors");
  int current=-1;check(cudaGetDevice(&current),"SA finalize probe active device");
  if(current!=anchor->device_id())throw py::value_error("SA finalize probe anchor must belong to the active GPU");
  const int count=int(catalog.shape(0));ByteArray valid(count);IntArray status(count),indices(count);int summary[3]={};
  WbppMeasurementWorkspace workspace(*anchor,limit);
  if(count){py::gil_scoped_release release;WbppMeasurementWorkspaceScope scope(&workspace);
    Allocation<double> cg(catalog.size(),anchor.get(),&workspace),pg(psf.size(),anchor.get(),&workspace);
    Allocation<unsigned char> vg(count,anchor.get(),&workspace);Allocation<int> sg(count,anchor.get(),&workspace),
      sizes(count,anchor.get(),&workspace),deltas(count,anchor.get(),&workspace),order(count,anchor.get(),&workspace),sum(3,anchor.get(),&workspace);
    check(cudaMemcpy(cg.p,catalog.data(),catalog.size()*sizeof(double),cudaMemcpyHostToDevice),"SA finalize catalog upload");
    workspace.record_transfer_bytes(catalog.size()*sizeof(double),0,0);
    check(cudaMemcpy(pg.p,psf.data(),psf.size()*sizeof(double),cudaMemcpyHostToDevice),"SA finalize PSF upload");
    workspace.record_transfer_bytes(psf.size()*sizeof(double),0,0);
    check(cudaMemcpy(vg.p,initial_valid.data(),count,cudaMemcpyHostToDevice),"SA finalize validity upload");workspace.record_transfer_bytes(count,0,0);
    check(cudaMemcpy(sg.p,initial_status.data(),count*sizeof(int),cudaMemcpyHostToDevice),"SA finalize status upload");workspace.record_transfer_bytes(count*sizeof(int),0,0);
    if(parallel)glass_wbpp_sa_psf_finalize_parallel(cg.p,pg.p,vg.p,sg.p,count,automatic_size,sizes.p,deltas.p,order.p,sum.p);
    else glass_wbpp_sa_psf_finalize(cg.p,pg.p,vg.p,sg.p,count,automatic_size,sizes.p,deltas.p,order.p,sum.p);
    check(cudaGetLastError(),"SA finalize probe launch");
    check(cudaMemcpy(summary,sum.p,sizeof(summary),cudaMemcpyDeviceToHost),"SA finalize summary");workspace.record_transfer_bytes(0,sizeof(summary),0);
    check(cudaMemcpy(valid.mutable_data(),vg.p,count,cudaMemcpyDeviceToHost),"SA finalize validity");workspace.record_transfer_bytes(0,count,0);
    check(cudaMemcpy(status.mutable_data(),sg.p,count*sizeof(int),cudaMemcpyDeviceToHost),"SA finalize status");workspace.record_transfer_bytes(0,count*sizeof(int),0);
    check(cudaMemcpy(indices.mutable_data(),order.p,summary[0]*sizeof(int),cudaMemcpyDeviceToHost),"SA finalize order");workspace.record_transfer_bytes(0,summary[0]*sizeof(int),0);
  }
  IntArray sorted(summary[0]);for(int i=0;i<summary[0];++i)sorted.mutable_at(i)=indices.at(i);
  py::dict result;result["valid"]=valid;result["status"]=status;result["sorted_indices"]=sorted;
  result["min_star_size"]=summary[1];result["successful_fits"]=summary[2];
  py::dict audit;audit["limit_bytes"]=workspace.limit_bytes();audit["peak_bytes"]=workspace.peak_bytes();audit["live_bytes_after_call"]=workspace.live_bytes();
  audit["allocations"]=workspace.allocations();audit["h2d_bytes"]=workspace.h2d_bytes();audit["d2h_bytes"]=workspace.d2h_bytes();
  audit["d2d_bytes"]=workspace.d2d_bytes();audit["unclassified_default_copy_bytes"]=workspace.unclassified_default_bytes();result["workspace"]=audit;
  return result;
}
py::dict sa_circular_solver_probe_device(std::shared_ptr<WbppDeviceTensor> anchor,DoubleArray samples,
    DoubleArray initial,bool cooperative,std::size_t limit){
  if(!anchor)throw py::type_error("Solver probe requires a native DeviceTensor anchor");
  if(samples.ndim()!=2||samples.size()<5||samples.size()>INT_MAX||samples.shape(0)>INT_MAX||samples.shape(1)>INT_MAX||
      initial.ndim()!=1||initial.size()!=8)throw py::value_error("Solver probe requires at least5 samples and8 initial fields");
  int current=-1;check(cudaGetDevice(&current),"SA solver probe device");
  if(current!=anchor->device_id())throw py::value_error("Solver probe anchor must belong to the active GPU");
  for(py::ssize_t k=0;k<samples.size();++k)if(!std::isfinite(samples.data()[k]))throw py::value_error("Solver probe samples must be finite");
  for(int k=0;k<8;++k)if(!std::isfinite(initial.data()[k]))throw py::value_error("Solver probe initial fields must be finite");
  DoubleArray parameters(8);IntArray counters(3);WbppMeasurementWorkspace workspace(*anchor,limit);
  {py::gil_scoped_release release;WbppMeasurementWorkspaceScope scope(&workspace);
    Allocation<double> data(samples.size(),anchor.get(),&workspace),start(8,anchor.get(),&workspace),output(8,anchor.get(),&workspace);
    Allocation<int> info(3,anchor.get(),&workspace);
    check(cudaMemcpy(data.p,samples.data(),samples.size()*sizeof(double),cudaMemcpyHostToDevice),"SA probe samples upload");
    workspace.record_transfer_bytes(samples.size()*sizeof(double),0,0);
    check(cudaMemcpy(start.p,initial.data(),8*sizeof(double),cudaMemcpyHostToDevice),"SA probe initial upload");workspace.record_transfer_bytes(8*sizeof(double),0,0);
    glass_wbpp_sa_circular_solver_probe(data.p,int(samples.shape(1)),int(samples.shape(0)),start.p,output.p,info.p,cooperative);
    check(cudaGetLastError(),"SA circular solver probe launch");
    check(cudaMemcpy(parameters.mutable_data(),output.p,8*sizeof(double),cudaMemcpyDeviceToHost),"SA probe parameters");workspace.record_transfer_bytes(0,8*sizeof(double),0);
    check(cudaMemcpy(counters.mutable_data(),info.p,3*sizeof(int),cudaMemcpyDeviceToHost),"SA probe counters");workspace.record_transfer_bytes(0,3*sizeof(int),0);
  }
  py::dict result;result["parameters"]=parameters;result["counters"]=counters;
  py::dict audit;audit["limit_bytes"]=workspace.limit_bytes();audit["peak_bytes"]=workspace.peak_bytes();audit["live_bytes_after_call"]=workspace.live_bytes();
  audit["h2d_bytes"]=workspace.h2d_bytes();audit["d2h_bytes"]=workspace.d2h_bytes();audit["d2d_bytes"]=workspace.d2d_bytes();
  audit["unclassified_default_copy_bytes"]=workspace.unclassified_default_bytes();result["workspace"]=audit;return result;
}

#include "wbpp_psf_cohort_bindings.inl"
#include "wbpp_fixed_psf_cohort_bindings.inl"
}
void glass_wbpp_register_psf(py::module_& module) {
  module.attr("cuda_psf_fitting")=true;
  module.attr("cuda_psf_cooperative")=true;
  module.attr("cuda_psf_device_inputs")=true;
  module.attr("cuda_sa_psf_device_inputs")=true;
  module.attr("cuda_sa_psf_parallel_finalize")=true;
  module.attr("cuda_sa_psf_circular_cooperative")=true;
  module.attr("cuda_sa_psf_cohort")=true;
  module.attr("cuda_fixed_psf_cohort")=true;
  const auto cohort_error_name=py::cast<std::string>(module.attr("__name__"))+".SAPsfCohortWorkspaceError";
  auto cohort_error=py::reinterpret_steal<py::object>(PyErr_NewException(cohort_error_name.c_str(),PyExc_RuntimeError,nullptr));
  if(!cohort_error)throw py::error_already_set();sa_cohort_workspace_exception_type=cohort_error.ptr();module.attr("SAPsfCohortWorkspaceError")=cohort_error;
  module.def("sa_psf_cohort_worker_limit",&glass_wbpp_sa_psf_cohort_worker_limit);
  module.def("fit_fixed_psf_cohort_device",&fit_fixed_psf_cohort_device,py::arg("images"),py::arg("catalogs"),
    py::arg("model")=2,py::arg("adaptive")=true,py::arg("growth")=1.,py::arg("tolerance")=1e-6,
    py::arg("centroid_tolerance")=1.5,py::arg("background_variation")=.1,py::arg("max_samples")=32768,
    py::arg("reject_duplicates")=true,py::arg("center_offset")=.5,py::arg("centroid_filter")=true,
    py::arg("workspace_bytes")=0,py::arg("workspace_limit_bytes")=0,py::arg("maximum_workers")=2048);
  module.def("refine_sa_psf_cohort_device",&refine_sa_psf_cohort_device,py::arg("images"),py::arg("catalogs"),py::arg("statuses"),
    py::arg("centroid_tolerance")=.5,py::arg("max_samples")=32768,py::arg("automatic_size")=true,py::arg("invert")=false,
    py::arg("noise_radius")=0,py::arg("hot_radius")=1,py::arg("crossover")=17,py::arg("workspace_bytes")=0,
    py::arg("workspace_limit_bytes")=0,py::arg("maximum_workers")=2048,py::arg("gpu_timing")=false);
  module.def("sa_circular_solver_probe_device",&sa_circular_solver_probe_device,py::arg("anchor"),py::arg("samples"),py::arg("initial"),py::arg("cooperative")=false,py::arg("workspace_limit_bytes")=0);
  module.def("sa_refine_device_requirements",&sa_refine_requirements,py::arg("shape"),py::arg("candidate_count"),
    py::arg("max_samples")=32768,py::arg("invert")=false,py::arg("noise_radius")=0,
    py::arg("workspace_bytes")=0,py::arg("workspace_limit_bytes")=0);
  module.def("sa_refine_finalize_probe_device",&sa_finalize_probe_device,py::arg("anchor"),py::arg("catalog"),py::arg("psf"),
    py::arg("valid"),py::arg("status"),py::arg("automatic_size")=true,py::arg("parallel")=false,py::arg("workspace_limit_bytes")=0);
  module.def("_psf_sincos",&sincos_probe,py::arg("angles"));
  module.def("_psf_atan2",&atan2_probe,py::arg("pairs"));
  module.def("_psf_variable_math",&variable_math_probe,py::arg("values"),py::arg("operation"));
  module.def("fit_psf_crops",&fit_psf_crops,py::arg("images"),py::arg("stars"),
    py::arg("model")=8,py::arg("growth")=1.0,py::arg("tolerance")=1e-8,
    py::arg("background_variation")=.1,py::arg("max_samples")=1600);
  module.def("refine_sa_psf",&refine_sa_psf,py::arg("image"),py::arg("catalog"),py::arg("status"),
    py::arg("centroid_tolerance")=.5,py::arg("max_samples")=32768,py::arg("automatic_size")=true,
    py::arg("invert")=false,py::arg("noise_radius")=0,py::arg("hot_radius")=1,
    py::arg("crossover")=17,py::arg("circular")=true);
  module.def("refine_sa_psf_device",&refine_sa_psf_device,py::arg("image"),py::arg("catalog"),py::arg("status"),
    py::arg("centroid_tolerance")=.5,py::arg("max_samples")=32768,py::arg("automatic_size")=true,
    py::arg("invert")=false,py::arg("noise_radius")=0,py::arg("hot_radius")=1,
    py::arg("crossover")=17,py::arg("circular")=true,py::arg("workspace_bytes")=0,py::arg("workspace_limit_bytes")=0,
    py::arg("parallel_finalize")=false,py::arg("gpu_timing")=false,py::arg("cooperative_circular")=false);
  module.def("fit_psf_catalog",&fit_psf,py::arg("image"),py::arg("stars"),py::arg("model")=2,
    py::arg("adaptive")=true,py::arg("growth")=1.0,py::arg("tolerance")=1e-6,
    py::arg("centroid_tolerance")=1.5,py::arg("background_variation")=.1,
    py::arg("max_samples")=32768,py::arg("reject_duplicates")=true,
    py::arg("center_offset")=.5,py::arg("centroid_filter")=true,py::arg("circular")=false,
    py::arg("cooperative")=false,py::arg("workspace_bytes")=0);
  module.def("fit_psf_catalog_device",&fit_psf_device,py::arg("image"),py::arg("stars"),py::arg("model")=2,
    py::arg("adaptive")=true,py::arg("growth")=1.0,py::arg("tolerance")=1e-6,
    py::arg("centroid_tolerance")=1.5,py::arg("background_variation")=.1,
    py::arg("max_samples")=32768,py::arg("reject_duplicates")=true,
    py::arg("center_offset")=.5,py::arg("centroid_filter")=true,py::arg("circular")=false,
    py::arg("cooperative")=false,py::arg("workspace_bytes")=0,py::arg("workspace_limit_bytes")=0);
}
