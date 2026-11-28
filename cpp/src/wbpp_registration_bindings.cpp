#include "wbpp_registration.hpp"
#include "wbpp_device_tensor.hpp"
#include "wbpp_cuda_device_guard.hpp"

#include <cuda_runtime.h>
#include "../cuda/wbpp_registration_workspace.cuh"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace py=pybind11;
namespace {
using Doubles=py::array_t<double,py::array::c_style|py::array::forcecast>;
using Floats=py::array_t<float>;
using Ints=py::array_t<int>;
using Bytes=py::array_t<std::uint8_t>;
void checked(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<typename T>using Buffer=WbppRegistrationBuffer<T>;
PyObject* workspace_exception_type=nullptr; // Borrowed from the extension module.
py::dict workspace_audit(const WbppMeasurementWorkspace& workspace,const WbppDeviceTensor& anchor,
    const WbppRegistrationSortStats& sort){
  py::dict d;d["limit_bytes"]=workspace.limit_bytes();d["peak_bytes"]=workspace.peak_bytes();
  d["allocations"]=workspace.allocations();d["live_bytes_after_call"]=workspace.live_bytes();
  d["allocation_requests"]=workspace.allocation_requests();d["reuse_hits"]=workspace.reuse_hits();
  d["scratch_evictions"]=workspace.evictions();d["retained_bytes_after_call"]=workspace.retained_bytes();
  d["h2d_bytes"]=workspace.h2d_bytes();d["d2h_bytes"]=workspace.d2h_bytes();d["d2d_bytes"]=workspace.d2d_bytes();
  d["unclassified_default_copy_bytes"]=workspace.unclassified_default_bytes();
  d["compute_stream"]="default";d["accounting_domain"]="workspace_anchor";d["device_id"]=anchor.device_id();
  d["allocation_cap_enforced"]=true;d["image_transfer_bytes"]=0;
  d["cooperative_sort_attempts"]=sort.cooperative_attempts;d["legacy_sort_attempts"]=sort.legacy_attempts;
  d["sort_budget_fallbacks"]=sort.budget_fallbacks;d["maximum_sort_cursor_bytes"]=sort.maximum_cursor_bytes;
  d["outer_cohort_requested_threads"]=sort.outer_cohort_requested_threads;
  d["outer_cohort_threads"]=sort.outer_cohort_threads;d["outer_cohort_ptds"]=sort.outer_cohort_ptds;return d;
}
template<class Function>void with_workspace(const std::shared_ptr<WbppDeviceTensor>& anchor,
    std::size_t limit,py::dict& audit,Function function,bool needs_stack=false){
  if(!anchor){
    if(limit)throw py::value_error("workspace_limit_bytes requires workspace_anchor");
    py::gil_scoped_release release;function();return;
  }
  if(!limit)throw py::value_error("workspace_anchor requires a positive workspace_limit_bytes");
  if(!anchor->published())throw py::value_error("workspace_anchor must be a published job-owned tensor");
  if(!anchor->asynchronous_allocation())throw py::value_error("registration metadata workspace requires asynchronous job allocation");
  WbppCudaDeviceGuard guard(anchor->device_id());
  // Registration scratch is private, unpublished and used only on the
  // default stream. Keep exact-size blocks within this admitted call.
  WbppMeasurementWorkspace workspace(*anchor,limit,true);
  WbppRegistrationSortStats sort;
  WbppRegistrationSortStatsScope sort_scope(&sort);
  try{
    py::gil_scoped_release release;
    WbppMeasurementWorkspaceScope scope(&workspace);
    if(needs_stack)wbpp_registration_stack();
    function();
    workspace.release_unused();
  }catch(const std::runtime_error& error){
    // A secondary retirement failure must not replace the frame's first error.
    std::string cleanup_error;
    try{workspace.release_unused();}catch(const std::exception& cleanup){cleanup_error=cleanup.what();}
    catch(...){cleanup_error="unknown registration scratch retirement failure";}
    audit=workspace_audit(workspace,*anchor,sort);
    if(!cleanup_error.empty())audit["cleanup_error"]=cleanup_error;
    const std::string message=error.what();
    const char* code=message.find("measurement_workspace_budget_exceeded")!=std::string::npos
        ? "registration_workspace_budget_exceeded"
        : message.find("registration_context_stack_not_prepared")!=std::string::npos
        ? "registration_context_stack_not_prepared" : "registration_workspace_execution_failed";
    audit["failure_code"]=code;
    auto type=py::reinterpret_borrow<py::object>(workspace_exception_type);
    auto exception=type(py::str(std::string(code)+": "+message));
    exception.attr("audit")=audit;exception.attr("code")=code;
    PyErr_SetObject(type.ptr(),exception.ptr());throw py::error_already_set();
  }
  audit=workspace_audit(workspace,*anchor,sort);
}
int validate(const Doubles& xy,int minimum=5){
  if(xy.ndim()!=2||xy.shape(1)!=2||xy.shape(0)<minimum||xy.shape(0)>262144)
    throw py::value_error("star catalogs must have shape (N,2), with 5 <= N <= 262144");
  for(py::ssize_t i=0;i<xy.size();++i)if(!std::isfinite(xy.data()[i])||std::abs(xy.data()[i])>1e7)
    throw py::value_error("catalog coordinates must be finite and have absolute value <= 1e7");
  return static_cast<int>(xy.shape(0));
}
WbppRegistrationOptions options(int per,double dt,double tol,int maxit,std::uint64_t seed,bool use_scale,double st){
  if(per<1||per>200||!std::isfinite(dt)||dt<=0||dt>.5||!std::isfinite(tol)||tol<=0||tol>100||maxit<1||maxit>10000||seed==0||!std::isfinite(st)||st<=0||st>1)
    throw py::value_error("invalid registration options");
  WbppRegistrationOptions o;o.descriptors_per_star=per;o.descriptor_tolerance=static_cast<float>(dt);o.tolerance=tol;o.max_iterations=maxit;o.seed=seed;o.use_scale=use_scale;o.scale_tolerance=static_cast<float>(st);return o;
}
py::dict descriptors(Doubles xy,int per,bool unique){
  int n=validate(xy);if(per<1||per>200)throw py::value_error("descriptors_per_star must lie in [1,200]");
  per=std::min(per,n-4);int count=n*per;
  Floats d({count,6});Ints ids({count,5}),scales(count),order(count);int kept=count;
  {py::gil_scoped_release release;Buffer<double> p(xy.size());Buffer<float> df(std::size_t(count)*6);Buffer<int> di(std::size_t(count)*5),ds(count);
    p.upload(xy.data());glass_wbpp_polygon_descriptors(p.p,n,per,df.p,di.p,ds.p);
    if(unique){Buffer<int> o(count),k(1);glass_wbpp_unique_descriptors(di.p,count,o.p,k.p);k.download(&kept);o.download(order.mutable_data());}
    df.download(d.mutable_data());di.download(ids.mutable_data());ds.download(scales.mutable_data());}
  py::dict result;
  if(unique){Floats kd({kept,6});Ints ki({kept,5}),ks(kept),ko(kept);
    for(int i=0;i<kept;++i){int j=order.data()[i];std::copy(d.data()+6*j,d.data()+6*j+6,kd.mutable_data()+6*i);
      std::copy(ids.data()+5*j,ids.data()+5*j+5,ki.mutable_data()+5*i);ks.mutable_data()[i]=scales.data()[j];ko.mutable_data()[i]=j;}
    result["descriptors"]=kd;result["indices"]=ki;result["scale"]=ks;result["raw_indices"]=ko;
  }else{result["descriptors"]=d;result["indices"]=ids;result["scale"]=scales;}
  result["descriptors_per_star"]=per;result["raw_descriptor_count"]=count;return result;
}
py::dict triangle_descriptors(Doubles xy,int per,bool scale,bool unique){
  int n=validate(xy,3);if(per<1||per>200)throw py::value_error("descriptors_per_star must lie in [1,200]");
  per=std::min(per,(n-1)/2);int count=n*per,kept=count;
  Doubles d({count,2});Ints ids({count,3}),scales(count);
  {py::gil_scoped_release release;Buffer<double> p(xy.size()),df(std::size_t(count)*2);Buffer<int> di(std::size_t(count)*3),ds(count),k(1);
    p.upload(xy.data());glass_wbpp_triangle_descriptors(p.p,n,per,scale,unique,df.p,di.p,ds.p,k.p);
    k.download(&kept);checked(wbpp_registration_copy(d.mutable_data(),df.p,std::size_t(kept)*2*sizeof(double),cudaMemcpyDeviceToHost));
    checked(wbpp_registration_copy(ids.mutable_data(),di.p,std::size_t(kept)*3*sizeof(int),cudaMemcpyDeviceToHost));
    checked(wbpp_registration_copy(scales.mutable_data(),ds.p,std::size_t(kept)*sizeof(int),cudaMemcpyDeviceToHost));}
  Doubles kd({kept,2});Ints ki({kept,3}),ks(kept);
  std::copy(d.data(),d.data()+2*kept,kd.mutable_data());std::copy(ids.data(),ids.data()+3*kept,ki.mutable_data());std::copy(scales.data(),scales.data()+kept,ks.mutable_data());
  py::dict result;result["descriptors"]=kd;result["indices"]=ki;result["scale"]=ks;result["descriptors_per_star"]=per;result["raw_descriptor_count"]=count;return result;
}
py::dict summary_dict(const WbppRegistrationSummary& s){
  py::dict d;d["success"]=bool(s.success);d["pairs"]=s.pairs;d["inliers"]=s.inliers;d["hypotheses"]=s.hypotheses;d["best_hypothesis"]=s.best_hypothesis;
  d["refinement_iterations"]=s.refinement_iterations;d["failure_code"]=s.failure;d["rms"]=s.rms;
  d["log_nfa"]=s.log_nfa;d["uncertainty"]=s.uncertainty;d["leverage"]=s.leverage;return d;
}
Ints vote_pairs(py::array_t<int,py::array::c_style|py::array::forcecast> votes){
  if(votes.ndim()!=2||votes.shape(0)<1||votes.shape(1)<1||votes.size()>100000000)
    throw py::value_error("votes must be a nonempty 2D matrix of at most 100 million entries");
  for(py::ssize_t i=0;i<votes.size();++i)if(votes.data()[i]<0)throw py::value_error("votes must be nonnegative");
  int nr=static_cast<int>(votes.shape(0)),ns=static_cast<int>(votes.shape(1)),count=0;
  Ints all({nr,4});
  {py::gil_scoped_release release;Buffer<int> v(votes.size()),o(std::size_t(nr)*4),n(1);v.upload(votes.data());
    glass_wbpp_resolve_registration_votes(v.p,nr,ns,o.p,n.p);n.download(&count);
    checked(wbpp_registration_copy(all.mutable_data(),o.p,std::size_t(count)*4*sizeof(int),cudaMemcpyDeviceToHost));}
  Ints result({count,4});std::copy(all.data(),all.data()+std::size_t(count)*4,result.mutable_data());return result;
}
py::dict registration(Doubles reference,Doubles source,int per,double dt,double tol,int maxit,std::uint64_t seed,bool use_scale,double st,bool paired,bool rigid,bool triangles,
    std::shared_ptr<WbppDeviceTensor> anchor=nullptr,std::size_t limit=0){
  int minimum=(paired&&rigid)||(!paired&&triangles)?3:5;
  int nr=validate(reference,minimum),ns=validate(source,minimum);if(paired&&nr!=ns)throw py::value_error("paired catalogs must have equal lengths");
  if(!paired&&std::uint64_t(nr)*ns>100000000ull)throw py::value_error("catalog vote matrix exceeds 100 million entries; split the field explicitly");
  auto o=options(per,dt,tol,maxit,seed,use_scale,st);o.rigid_transformations=rigid;o.use_triangles=triangles;Doubles H({3,3});Bytes mask(nr);Doubles residuals(nr);Ints pairs({nr,2}),votes(nr);WbppRegistrationSummary s;
  py::dict workspace;
  with_workspace(anchor,limit,workspace,[&]{Buffer<double> r(reference.size()),t(source.size()),h(9),e(nr);Buffer<std::uint8_t> m(nr);Buffer<int> pi(std::size_t(nr)*2),v(nr);Buffer<WbppRegistrationSummary> stats(1);
    r.upload(reference.data());t.upload(source.data());
    checked(cudaMemset(m.p,0,nr));checked(cudaMemset(e.p,0,nr*sizeof(double)));checked(cudaMemset(pi.p,0xff,nr*2*sizeof(int)));checked(cudaMemset(v.p,0,nr*sizeof(int)));
    if(paired)glass_wbpp_fit_pairs(r.p,t.p,nr,o,h.p,m.p,e.p,stats.p);
    else glass_wbpp_match_catalogs(r.p,nr,t.p,ns,o,h.p,pi.p,v.p,m.p,e.p,stats.p);
    h.download(H.mutable_data());m.download(mask.mutable_data());e.download(residuals.mutable_data());pi.download(pairs.mutable_data());v.download(votes.mutable_data());stats.download(&s);});
  if(paired)for(int i=0;i<nr;++i){pairs.mutable_data()[2*i]=i;pairs.mutable_data()[2*i+1]=i;}
  py::dict d;d["matrix"]=H;d["pair_indices"]=pairs;d["votes"]=votes;d["inlier_mask"]=mask;d["residuals"]=residuals;d["summary"]=summary_dict(s);if(anchor)d["device_workspace"]=workspace;return d;
}
py::dict direct_homography(Doubles reference,Doubles source){
  int n=validate(reference,4);if(validate(source,4)!=n)throw py::value_error("paired catalogs must have equal lengths");
  Doubles H({3,3}),inverse_H({3,3}),residuals(n);int success=0;
  {py::gil_scoped_release release;Buffer<double>r(reference.size()),s(source.size()),h(9),ih(9),e(n);Buffer<int>ok(1);
    r.upload(reference.data());s.upload(source.data());glass_wbpp_direct_homography(r.p,s.p,n,h.p,ih.p,e.p,ok.p);ok.download(&success);
    if(success){h.download(H.mutable_data());ih.download(inverse_H.mutable_data());e.download(residuals.mutable_data());}}
  py::dict result;result["success"]=bool(success);if(success){result["matrix"]=H;result["inverse_matrix"]=inverse_H;result["residuals"]=residuals;}return result;
}
py::dict spline_dict(const WbppDistortionSpline& spline){
  Doubles norm(3),values(spline.values.size());
  std::copy(spline.normalization,spline.normalization+3,norm.mutable_data());
  std::copy(spline.values.begin(),spline.values.end(),values.mutable_data());
  py::dict d;d["count"]=spline.count;d["normalization"]=norm;d["values"]=values;return d;
}
int validate_distortion_input(const Doubles&source,const Doubles&bounds,const Doubles&H){
  const int ns=validate(source,3);
  if(bounds.ndim()!=2||bounds.shape(0)!=ns||bounds.shape(1)!=4)throw py::value_error("source bounds must have shape (N,4)");
  if(H.ndim()!=2||H.shape(0)!=3||H.shape(1)!=3)throw py::value_error("matrix must have shape (3,3)");
  for(py::ssize_t i=0;i<bounds.size();++i)if(!std::isfinite(bounds.data()[i]))throw py::value_error("bounds must be finite");
  for(int i=0;i<ns;++i)if(bounds.data()[4*i+2]<=bounds.data()[4*i]||bounds.data()[4*i+3]<=bounds.data()[4*i+1])throw py::value_error("bounds must have positive width and height");
  for(int i=0;i<9;++i)if(!std::isfinite(H.data()[i]))throw py::value_error("matrix must be finite");
  return ns;
}
py::dict distortion_result(const WbppDistortionModel&model,const Ints&pairs,
    const py::dict&workspace,bool owned){
  py::dict audit;audit["success"]=model.status==0;audit["failure_code"]=model.status;audit["matched_stars"]=model.count;
  if(owned)audit["device_workspace"]=workspace;
  audit["matcher_tolerance"]=model.tolerance;audit["converged"]=model.converged;audit["max_spline_points"]=4000;
  audit["smoothing"]=double(.005f);audit["grid_delta"]=8;audit["backend"]="cuda";audit["cpu_numerical_fallback"]=false;
  audit["native_runtime_required"]=false;py::list iterations;
  for(const auto&i:model.iterations){py::dict d;d["matches"]=i.matches;d["retained"]=i.retained;d["score"]=i.score;d["threshold"]=i.threshold;iterations.append(d);}audit["iterations"]=iterations;
  py::dict result;result["audit"]=audit;Ints selected({model.count,2});std::copy(pairs.data(),pairs.data()+model.count*2,selected.mutable_data());result["pair_indices"]=selected;
  if(!model.status){py::dict m;Doubles matrix({3,3}),inverse({3,3});std::copy(model.H,model.H+9,matrix.mutable_data());std::copy(model.inverse_H,model.inverse_H+9,inverse.mutable_data());
    m["matrix"]=matrix;m["inverse_matrix"]=inverse;m["x"]=spline_dict(model.x);m["y"]=spline_dict(model.y);m["inverse_x"]=spline_dict(model.inverse_x);m["inverse_y"]=spline_dict(model.inverse_y);m["format"]="glass_tps_ddm_v1";result["model"]=m;}
  return result;
}
py::dict distortion(Doubles reference,Doubles source,Doubles bounds,Doubles H,
    std::shared_ptr<WbppDeviceTensor> anchor,std::size_t limit){
  const int nr=validate(reference,3),ns=validate_distortion_input(source,bounds,H);
  WbppDistortionModel model;Ints pairs({ns,2});py::dict workspace;
  with_workspace(anchor,limit,workspace,[&]{Buffer<double>r(reference.size()),s(source.size()),b(bounds.size()),h(9);Buffer<int>pi(std::size_t(ns)*2);
    r.upload(reference.data());s.upload(source.data());b.upload(bounds.data());h.upload(H.data());
    model=glass_wbpp_distortion(r.p,nr,s.p,ns,b.p,h.p,pi.p);
    if(model.count)checked(wbpp_registration_copy(pairs.mutable_data(),pi.p,std::size_t(model.count)*2*sizeof(int),cudaMemcpyDeviceToHost));},true);
  return distortion_result(model,pairs,workspace,bool(anchor));
}
py::dict distortion_cohort(Doubles reference,py::sequence sources,py::sequence source_bounds,
    py::sequence matrices,std::shared_ptr<WbppDeviceTensor>anchor,std::size_t limit){
  const int nr=validate(reference,3);const auto count=sources.size();
  if(count<1||count>64||source_bounds.size()!=count||matrices.size()!=count)throw py::value_error("distortion cohort requires 1..64 matching source/bounds/matrix entries");
  std::vector<Doubles>ss,bb,hh;std::vector<int>counts;std::vector<Ints>pairs;
  for(py::ssize_t i=0;i<count;++i){ss.push_back(py::cast<Doubles>(sources[i]));bb.push_back(py::cast<Doubles>(source_bounds[i]));hh.push_back(py::cast<Doubles>(matrices[i]));counts.push_back(validate_distortion_input(ss.back(),bb.back(),hh.back()));pairs.emplace_back(std::initializer_list<py::ssize_t>{counts.back(),2});}
  std::vector<WbppDistortionModel>models;bool cohort_used=false;py::dict workspace;
  WbppRegistrationSortStats unanchored_sort;
  WbppRegistrationSortStatsScope unanchored_sort_scope(&unanchored_sort);
  with_workspace(anchor,limit,workspace,[&]{
    Buffer<double>r(reference.size());r.upload(reference.data());std::vector<Buffer<double>>s,b,h;std::vector<Buffer<int>>pi;
    std::vector<const double*>sp,bp,hp;std::vector<int*>pp;
    for(size_t i=0;i<size_t(count);++i){s.emplace_back(ss[i].size());b.emplace_back(bb[i].size());h.emplace_back(9);pi.emplace_back(size_t(counts[i])*2);s.back().upload(ss[i].data());b.back().upload(bb[i].data());h.back().upload(hh[i].data());sp.push_back(s.back().p);bp.push_back(b.back().p);hp.push_back(h.back().p);pp.push_back(pi.back().p);}
    models=glass_wbpp_distortion_cohort(r.p,nr,sp,counts,bp,hp,pp,&cohort_used);
    for(size_t i=0;i<models.size();++i)if(models[i].count)checked(wbpp_registration_copy(pairs[i].mutable_data(),pi[i].p,size_t(models[i].count)*2*sizeof(int),cudaMemcpyDeviceToHost));
  },true);
  py::list results;for(size_t i=0;i<models.size();++i)results.append(distortion_result(models[i],pairs[i],py::dict(),false));
  py::dict audit;audit["frames"]=count;audit["outer_cohort_used"]=cohort_used;audit["compute_stream"]="default";audit["cpu_numerical_fallback"]=false;
  if(anchor){audit["device_workspace"]=workspace;
    for(const auto* key:{"outer_cohort_requested_threads","outer_cohort_threads","outer_cohort_ptds"})audit[key]=workspace[key];
  }else{audit["outer_cohort_requested_threads"]=unanchored_sort.outer_cohort_requested_threads;
    audit["outer_cohort_threads"]=unanchored_sort.outer_cohort_threads;audit["outer_cohort_ptds"]=unanchored_sort.outer_cohort_ptds;}
  py::dict result;result["results"]=results;result["cohort"]=audit;return result;
}
WbppDistortionSpline read_spline(py::handle value){
  py::dict d=py::cast<py::dict>(value);WbppDistortionSpline s;s.count=py::cast<int>(d["count"]);
  Doubles norm=py::cast<Doubles>(d["normalization"]),values=py::cast<Doubles>(d["values"]);
  if(s.count<3||s.count>262144||norm.ndim()!=1||norm.size()!=3||values.ndim()!=1||values.size()!=3*s.count+3)throw py::value_error("malformed distortion spline");
  for(int i=0;i<3;++i)if(!std::isfinite(norm.data()[i]))throw py::value_error("spline normalization must be finite");
  if(norm.data()[2]<=0)throw py::value_error("spline scale must be positive");
  for(py::ssize_t i=0;i<values.size();++i)if(!std::isfinite(values.data()[i]))throw py::value_error("spline values must be finite");
  std::copy(norm.data(),norm.data()+3,s.normalization);s.values.assign(values.data(),values.data()+values.size());return s;
}
WbppDistortionModel read_grid_model(py::dict m,int width,int height,bool reverse){
  if(width<1||height<1||width>1048576||height>1048576)throw py::value_error("invalid distortion grid domain");
  if(py::cast<std::string>(m["format"])!="glass_tps_ddm_v1")throw py::value_error("unknown distortion model format");
  WbppDistortionModel model;Doubles H=py::cast<Doubles>(m[reverse?"inverse_matrix":"matrix"]);
  if(H.ndim()!=2||H.shape(0)!=3||H.shape(1)!=3)throw py::value_error("matrix must have shape (3,3)");
  for(int i=0;i<9;++i)if(!std::isfinite(H.data()[i]))throw py::value_error("matrix must be finite");
  std::copy(H.data(),H.data()+9,reverse?model.inverse_H:model.H);
  if(reverse){model.inverse_x=read_spline(m["inverse_x"]);model.inverse_y=read_spline(m["inverse_y"]);}else{model.x=read_spline(m["x"]);model.y=read_spline(m["y"]);}
  int nx=1+(width+7)/8,ny=1+(height+7)/8;
  if(std::uint64_t(nx)*ny>100000000ull)throw py::value_error("distortion grid exceeds 100 million nodes");
  return model;
}
Doubles distortion_grid(py::dict m,int width,int height,bool reverse){
  auto model=read_grid_model(m,width,height,reverse);
  int nx=1+(width+7)/8,ny=1+(height+7)/8;
  Doubles grid({ny,nx,2});{py::gil_scoped_release release;Buffer<double>g(std::size_t(nx)*ny*2);glass_wbpp_distortion_grid(model,width,height,reverse,g.p);g.download(grid.mutable_data());}return grid;
}
py::dict distortion_grid_requirements(py::dict m,int width,int height,bool reverse){
  auto model=read_grid_model(m,width,height,reverse);
  const auto&x=reverse?model.inverse_x:model.x;const auto&y=reverse?model.inverse_y:model.y;
  int nx=1+(width+7)/8,ny=1+(height+7)/8;
  py::dict result;result["shape"]=py::make_tuple(ny,nx,2);
  result["output_nbytes"]=std::size_t(nx)*ny*2*sizeof(double);
  result["scratch_nbytes"]=(x.values.size()+y.values.size())*sizeof(double);
  result["h2d_bytes"]=(x.values.size()+y.values.size())*sizeof(double);
  result["compute_stream"]="default";return result;
}
std::shared_ptr<WbppDeviceTensor> distortion_grid_device(py::dict m,int width,int height,
    std::shared_ptr<WbppDeviceTensor> anchor,bool reverse){
  if(!anchor)throw py::value_error("a job-owned device tensor anchor is required");
  auto model=read_grid_model(m,width,height,reverse);
  const auto&x=reverse?model.inverse_x:model.x;const auto&y=reverse?model.inverse_y:model.y;
  int nx=1+(width+7)/8,ny=1+(height+7)/8;
  std::shared_ptr<WbppDeviceTensor> output;
  {py::gil_scoped_release release;
    WbppCudaDeviceGuard guard(anchor->device_id());
    output=anchor->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::F64,{ny,nx,2}),nullptr);
    auto dx=anchor->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::F64,{static_cast<std::int64_t>(x.values.size())}),nullptr);
    auto dy=anchor->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::F64,{static_cast<std::int64_t>(y.values.size())}),nullptr);
    auto*xptr=static_cast<double*>(dx->mutable_data(nullptr));auto*yptr=static_cast<double*>(dy->mutable_data(nullptr));
    try {
      checked(cudaMemcpyAsync(xptr,x.values.data(),dx->spec().nbytes,cudaMemcpyHostToDevice,nullptr));
      anchor->record_transfer_bytes(dx->spec().nbytes,0,0);
      checked(cudaMemcpyAsync(yptr,y.values.data(),dy->spec().nbytes,cudaMemcpyHostToDevice,nullptr));
      anchor->record_transfer_bytes(dy->spec().nbytes,0,0);
      dx->publish(nullptr);dy->publish(nullptr);
      auto rx=dx->read(nullptr),ry=dy->read(nullptr);
      glass_wbpp_distortion_grid_from_device(model,static_cast<const double*>(rx.data()),
          static_cast<const double*>(ry.data()),width,height,reverse,static_cast<double*>(output->mutable_data(nullptr)));
      output->publish(nullptr);
      // The model owns pageable coefficient vectors. Keep them alive until their
      // uploads/consumer finish, without draining independent H2D/D2H streams.
      checked(cudaStreamSynchronize(nullptr));
    } catch(...) {
      // Preserve the original error, while borrowed coefficient vectors remain
      // owned until any upload already submitted to this stream has finished.
      cudaStreamSynchronize(nullptr);
      throw;
    }
  }
  return output;
}
}
void glass_wbpp_register_registration(pybind11::module_& m){
  m.attr("cuda_registration")=true;
  m.attr("cuda_registration_workspace")=true;
  m.attr("cuda_registration_cooperative_sort")=true;
  const auto exception_name=py::cast<std::string>(m.attr("__name__"))+".RegistrationWorkspaceError";
  auto exception=py::reinterpret_steal<py::object>(PyErr_NewException(exception_name.c_str(),PyExc_RuntimeError,nullptr));
  if(!exception)throw py::error_already_set();workspace_exception_type=exception.ptr();m.attr("RegistrationWorkspaceError")=exception;
  m.def("registration_vote_pairs",&vote_pairs,py::arg("votes"));
  m.def("registration_homography",&direct_homography,py::arg("reference"),py::arg("source"));
  m.def("registration_distortion",&distortion,py::arg("reference"),py::arg("source"),py::arg("source_bounds"),py::arg("matrix"),
        py::arg("workspace_anchor")=py::none(),py::arg("workspace_limit_bytes")=0);
  m.def("registration_distortion_cohort",&distortion_cohort,py::arg("reference"),py::arg("sources"),py::arg("source_bounds"),py::arg("matrices"),
        py::arg("workspace_anchor")=py::none(),py::arg("workspace_limit_bytes")=0);
  m.def("registration_distortion_grid",&distortion_grid,py::arg("model"),py::arg("width"),py::arg("height"),py::arg("reverse")=false);
  m.def("registration_distortion_grid_requirements",&distortion_grid_requirements,
        py::arg("model"),py::arg("width"),py::arg("height"),py::arg("reverse")=false);
  m.def("registration_distortion_grid_device",&distortion_grid_device,
        py::arg("model"),py::arg("width"),py::arg("height"),py::arg("anchor"),py::arg("reverse")=false);
  m.def("registration_descriptors",&descriptors,py::arg("xy"),py::arg("descriptors_per_star")=20,py::arg("deduplicate")=false);
  m.def("registration_triangle_descriptors",&triangle_descriptors,py::arg("xy"),py::arg("descriptors_per_star")=20,py::arg("use_scale")=false,py::arg("deduplicate")=false);
  m.def("registration_catalogs",[](Doubles r,Doubles s,int per,double dt,double tol,int it,std::uint64_t seed,bool us,double st,bool rigid,bool triangles,
      std::shared_ptr<WbppDeviceTensor> anchor,std::size_t limit){return registration(r,s,per,dt,tol,it,seed,us,st,false,rigid,triangles,anchor,limit);},
        py::arg("reference"),py::arg("source"),py::arg("descriptors_per_star")=20,py::arg("descriptor_tolerance")=.05,py::arg("tolerance")=1.9,py::arg("max_iterations")=2000,py::arg("seed")=0x5A20260921ull,py::arg("use_scale")=false,py::arg("scale_tolerance")=.1,py::arg("rigid_transformations")=false,py::arg("use_triangles")=false,
        py::arg("workspace_anchor")=py::none(),py::arg("workspace_limit_bytes")=0);
  m.def("registration_pairs",[](Doubles r,Doubles s,double tol,int it,std::uint64_t seed,bool rigid){return registration(r,s,20,.05,tol,it,seed,false,.1,true,rigid,false);},
        py::arg("reference"),py::arg("source"),py::arg("tolerance")=1.9,py::arg("max_iterations")=2000,py::arg("seed")=0x5A20260921ull,py::arg("rigid_transformations")=false);
}
