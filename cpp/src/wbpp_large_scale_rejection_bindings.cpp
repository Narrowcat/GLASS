#include "wbpp_large_scale_rejection.hpp"
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py=pybind11;
namespace {
void check(cudaError_t s) { if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
template<class T> struct Buffer {
  T* p=nullptr;
  explicit Buffer(std::size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))); }
  ~Buffer() { if(p) cudaFree(p); }
  Buffer(const Buffer&)=delete;
  Buffer& operator=(const Buffer&)=delete;
};
py::dict apply(py::array_t<std::uint8_t,py::array::c_style> masks,int layers,int growth) {
  if(masks.ndim()!=2 && masks.ndim()!=3) throw py::value_error("masks require H x W or frames x H x W");
  for(int i=0;i<masks.ndim();++i)
    if(masks.shape(i)<1 || masks.shape(i)>std::numeric_limits<int>::max()) throw py::value_error("invalid mask dimensions");
  if(layers<1 || layers>6 || growth<1 || growth>20)
    throw py::value_error("protected_layers must be 1..6 and growth 1..20");
  int w=int(masks.shape(masks.ndim()-1)),h=int(masks.shape(masks.ndim()-2));
  int frames=masks.ndim()==3 ? int(masks.shape(0)) : 1;
  std::size_t n=std::size_t(w)*h;
  std::vector<py::ssize_t> shape;
  for(int i=0;i<masks.ndim();++i) shape.push_back(masks.shape(i));
  py::array_t<std::uint8_t> expanded(shape),support(shape);
  std::uint64_t counts[2]={0,0};
  {
    py::gil_scoped_release release;
    Buffer<std::uint8_t> in(n),out(n),merged(n);
    Buffer<std::uint64_t> counters(2);
    check(cudaMemset(counters.p,0,2*sizeof(std::uint64_t)));
    for(int frame=0;frame<frames;++frame) {
      std::size_t start=std::size_t(frame)*n;
      check(cudaMemcpy(in.p,masks.data()+start,n,cudaMemcpyHostToDevice));
      glass_wbpp_large_scale_rejection(in.p,out.p,w,h,layers,growth);
      glass_wbpp_large_scale_union(in.p,out.p,merged.p,n,counters.p);
      check(cudaMemcpy(expanded.mutable_data()+start,merged.p,n,cudaMemcpyDeviceToHost));
      check(cudaMemcpy(support.mutable_data()+start,out.p,n,cudaMemcpyDeviceToHost));
    }
    check(cudaMemcpy(counts,counters.p,sizeof(counts),cudaMemcpyDeviceToHost));
  }
  py::dict audit;
  audit["backend"]="cuda";
  audit["algorithm"]="dyadic_two_disk_median_residual_uint8_circular_dilation";
  audit["protected_layers"]=layers; audit["growth"]=growth;
  audit["initial_rejections"]=counts[0]; audit["expanded_rejections"]=counts[1];
  audit["added_rejections"]=counts[1]-counts[0];
  audit["full_spatial_context"]=true;
  audit["workspace_policy"]="one full frame at a time";
  py::dict result;
  result["expanded"]=std::move(expanded); result["support"]=std::move(support); result["audit"]=std::move(audit);
  return result;
}
}
void glass_wbpp_register_large_scale_rejection(py::module_& module) {
  module.def("large_scale_rejection",&apply,py::arg("masks").noconvert(),
             py::arg("protected_layers")=2,py::arg("growth")=2);
}
