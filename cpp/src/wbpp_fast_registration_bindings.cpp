#include "wbpp_fast_registration.hpp"
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace py=pybind11;
namespace {
using Doubles=py::array_t<double,py::array::c_style|py::array::forcecast>;
using Floats=py::array_t<float,py::array::c_style|py::array::forcecast>;
using Seeds=py::array_t<std::uint64_t,py::array::c_style|py::array::forcecast>;
using Ints=py::array_t<int>;
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>struct Buffer{
 T*p=nullptr;std::size_t count;explicit Buffer(std::size_t n):count(n){check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
 ~Buffer(){if(p)cudaFree(p);}Buffer(const Buffer&)=delete;
 void upload(const T*v){check(cudaMemcpy(p,v,count*sizeof(T),cudaMemcpyHostToDevice));}
 void download(T*v){check(cudaMemcpy(v,p,count*sizeof(T),cudaMemcpyDeviceToHost));}
};
int validate(const Doubles&a,int minimum){
 if(a.ndim()!=2||a.shape(1)!=2||a.shape(0)<minimum||a.shape(0)>262144)throw py::value_error("invalid FI catalog shape");
 for(py::ssize_t i=0;i<a.size();++i)if(!std::isfinite(a.data()[i])||std::abs(a.data()[i])>1e7)throw py::value_error("FI coordinates must be finite and <=1e7 in magnitude");
 return static_cast<int>(a.shape(0));
}
py::dict registration(Doubles reference,Doubles source,Seeds seeds,Floats weights,
 int per,float descriptor_tolerance,float tolerance,int iterations,bool paired){
 int nr=validate(reference,paired?8:5),ns=validate(source,paired?8:5);
 if(paired&&nr!=ns)throw py::value_error("FI paired catalogs must have equal lengths");
 if(!paired&&std::uint64_t(nr)*ns>100000000ull)throw py::value_error("FI vote matrix exceeds 100 million entries");
 if(seeds.ndim()!=1||seeds.size()<1||seeds.size()>1024)throw py::value_error("invalid FI worker seeds");
 for(py::ssize_t i=0;i<seeds.size();++i)if(!seeds.data()[i])throw py::value_error("FI worker seeds must be nonzero");
 if(weights.ndim()!=1||weights.size()!=4)throw py::value_error("four FI quality weights are required");
 for(int i=0;i<4;++i)if(!std::isfinite(weights.data()[i])||weights.data()[i]<0||weights.data()[i]>1e6f)throw py::value_error("invalid FI quality weights");
 if(per<1||per>200||!std::isfinite(descriptor_tolerance)||descriptor_tolerance<=0||descriptor_tolerance>.5f||!std::isfinite(tolerance)||tolerance<=0||tolerance>100||iterations<1||iterations>10000)throw py::value_error("invalid FI matcher parameters");
 WbppFastRegistrationOptions options;options.descriptors_per_star=per;options.descriptor_tolerance=descriptor_tolerance;options.tolerance=tolerance;options.iterations=iterations;std::copy(weights.data(),weights.data()+4,options.weights);
 int capacity=std::max(nr,8);Doubles H({3,3}),inverse({3,3}),errors(capacity);Ints pairs({capacity,2}),indices(capacity);WbppFastRegistrationSummary summary;
 {py::gil_scoped_release release;Buffer<double>r(reference.size()),s(source.size()),h(9),ih(9),e(capacity);Buffer<int>pi(std::size_t(capacity)*2),ids(capacity);Buffer<std::uint64_t>sd(seeds.size());Buffer<WbppFastRegistrationSummary>stats(1);
  r.upload(reference.data());s.upload(source.data());sd.upload(seeds.data());
  if(paired)glass_wbpp_fast_fit_pairs(r.p,s.p,nr,options,sd.p,int(seeds.size()),h.p,ih.p,ids.p,e.p,stats.p);
  else glass_wbpp_fast_match_catalogs(r.p,nr,s.p,ns,options,sd.p,int(seeds.size()),h.p,ih.p,pi.p,ids.p,e.p,stats.p);
  stats.download(&summary);
  if(!summary.status){h.download(H.mutable_data());ih.download(inverse.mutable_data());
   check(cudaMemcpy(errors.mutable_data(),e.p,summary.padded_candidates*sizeof(double),cudaMemcpyDeviceToHost));
   check(cudaMemcpy(indices.mutable_data(),ids.p,summary.inliers*sizeof(int),cudaMemcpyDeviceToHost));
   if(!paired)check(cudaMemcpy(pairs.mutable_data(),pi.p,summary.padded_candidates*2*sizeof(int),cudaMemcpyDeviceToHost));}}
 py::dict audit;audit["success"]=summary.status==0;audit["failure_code"]=summary.status;audit["candidate_count"]=summary.candidates;audit["padded_candidate_count"]=summary.padded_candidates;audit["inlier_count"]=summary.inliers;
 audit["iterations"]=summary.iterations;audit["best_iteration"]=summary.best_iteration;audit["selected_worker"]=summary.selected_worker;audit["quality"]=summary.quality;
 audit["rms"]=summary.rms;audit["error_deviation"]=summary.error_deviation;audit["peak_x"]=summary.peak_x;audit["peak_y"]=summary.peak_y;audit["inlier_fraction"]=summary.inlier_fraction;audit["overlap"]=summary.overlap;audit["regularity"]=summary.regularity;
 py::dict out;out["summary"]=audit;if(summary.status)return out;
 if(paired)for(int i=0;i<nr;++i){pairs.mutable_data()[2*i]=i;pairs.mutable_data()[2*i+1]=i;}
 Ints selected_pairs({summary.padded_candidates,2}),selected_indices(summary.inliers);Doubles selected_errors(summary.padded_candidates);
 std::copy(pairs.data(),pairs.data()+summary.padded_candidates*2,selected_pairs.mutable_data());std::copy(indices.data(),indices.data()+summary.inliers,selected_indices.mutable_data());std::copy(errors.data(),errors.data()+summary.padded_candidates,selected_errors.mutable_data());
 out["matrix"]=H;out["inverse_matrix"]=inverse;out["pair_indices"]=selected_pairs;out["inlier_indices"]=selected_indices;out["residuals"]=selected_errors;return out;
}
}
void glass_wbpp_register_fast_registration(pybind11::module_&m){
 m.attr("cuda_fast_registration")=true;
 m.def("fast_registration",&registration,py::arg("reference"),py::arg("source"),py::arg("worker_seeds"),py::arg("weights"),py::arg("descriptors_per_star")=20,py::arg("descriptor_tolerance")=.05f,py::arg("tolerance")=2.f,py::arg("iterations")=2000,py::arg("paired")=false);
}
