#pragma once
#include "wbpp_registration_outer_model.cuh"
#include "wbpp_registration_distortion_spline_cohort.cuh"
#include <memory>
#include "wbpp_cuda_device_guard.hpp"
#include "wbpp_registration_frame_executor.hpp"
#include <cstdlib>

namespace native_distortion_outer {
struct DistortionRequest {const double*reference;int nr;const double*source;int ns;const double*bounds,*H;int*best_pairs;};
// Every frame owns its complete original iteration state. The coordinator
// batches only independent spline jobs; convergence never couples frames.
struct DistortionState {
 DistortionRequest input;DistortionResult out;bool iterating=true,needs_apply=false;
 int older=0,last=0,stagnant=0,current_n=0;double best_score=std::numeric_limits<double>::infinity();
 WbppMeasurementVector<double>working,next,p,q,qx,correction,inverse,global_inverse,errors,score,ratios,sorted,distances,threshold,x,y,zx,zy;
 WbppMeasurementVector<int>order,scratch,ok,matched,pairs,count,tol;
 wbpp_distortion::CompactSpline intermediate[2],final[4];
 explicit DistortionState(DistortionRequest request):input(request),working(input.ns*2),next(input.ns*2),p(input.ns*2),q(input.ns*2),qx(input.ns*2),correction(9),inverse(9),global_inverse(9),errors(input.ns),score(1),ratios(input.ns),sorted(input.ns),distances(input.ns),threshold(1),x(input.ns),y(input.ns),zx(input.ns),zy(input.ns),order(input.nr),scratch(input.nr),ok(1),matched(input.ns),pairs(input.ns*2),count(1),tol(1){}
 void initialize(){
  const auto&r=input;inverse_matrix<<<1,1>>>(r.H,ptr(global_inverse),ptr(ok));int status;wbpp_registration_copy(&status,ptr(ok),4,cudaMemcpyDeviceToHost);if(!status){out.status=10;iterating=false;return;}
  wbpp_registration_copy(out.H,r.H,72,cudaMemcpyDeviceToHost);wbpp_registration_copy(out.inverseH,ptr(global_inverse),72,cudaMemcpyDeviceToHost);
  matching_tolerance<<<1,1>>>(r.bounds,r.ns,1.f,ptr(tol));wbpp_registration_copy(&out.tolerance,ptr(tol),4,cudaMemcpyDeviceToHost);
  reference_order<<<1,1>>>(r.reference,r.nr,ptr(order),ptr(scratch),ptr(ok));wbpp_registration_copy(&status,ptr(ok),4,cudaMemcpyDeviceToHost);if(!status){out.status=11;iterating=false;return;}
  WBPP_REGISTRATION_LAUNCH(transform_points,transform_points_r,((r.ns+127)/128,128),(ptr(global_inverse),r.source,r.ns,ptr(working)));
 }
 bool advance(int it){
  if(!iterating)return false;const auto&r=input;int n,status;
  WBPP_REGISTRATION_LAUNCH(nearest_matches,nearest_matches_r,((r.ns+127)/128,128),(r.reference,r.nr,ptr(order),ptr(working),r.ns,out.tolerance,ptr(matched)));
  compact_matches<<<1,kMatchBlockThreads>>>(ptr(matched),r.ns,ptr(pairs),ptr(count));wbpp_registration_copy(&n,ptr(count),4,cudaMemcpyDeviceToHost);if(n<8){out.status=12;iterating=false;return false;}
  const int raw=n;WBPP_REGISTRATION_LAUNCH(outlier_ratios,outlier_ratios_r,((n+127)/128,128),(r.reference,r.nr,ptr(working),ptr(pairs),ptr(count),160,ptr(ratios)));
  glass_real::dispatch(glass_real::Component::registration,[&](auto tag){
   using Real=decltype(tag);
   // errors is idle here; direct_homography overwrites residuals before reading.
   if constexpr(std::is_same<Real,double>::value)filter_matches<<<1,kMatchBlockThreads>>>(ptr(pairs),ptr(count),ptr(ratios),4.,5.,ptr(sorted),ptr(distances),ptr(threshold),ptr(errors));
   else filter_matches_r<Real><<<1,1>>>(ptr(pairs),ptr(count),ptr(ratios),4.,5.,ptr(sorted),ptr(distances),ptr(threshold));
  });wbpp_registration_copy(&n,ptr(count),4,cudaMemcpyDeviceToHost);if(n<3){out.status=13;iterating=false;return false;}
  fitting_points<<<(n+127)/128,128>>>(r.reference,ptr(working),ptr(pairs),ptr(count),ptr(p),ptr(q));
  glass_wbpp_direct_homography(ptr(p),ptr(q),n,ptr(correction),ptr(inverse),ptr(errors),ptr(ok));wbpp_registration_copy(&status,ptr(ok),4,cudaMemcpyDeviceToHost);if(!status){out.status=14;iterating=false;return false;}
  WBPP_REGISTRATION_LAUNCH(correction_score,correction_score_r,(1,1),(ptr(correction),ptr(score)));double value,limit;wbpp_registration_copy(&value,ptr(score),8,cudaMemcpyDeviceToHost);wbpp_registration_copy(&limit,ptr(threshold),8,cudaMemcpyDeviceToHost);out.iterations.push_back({raw,n,value,limit});
  if(n>out.count||(n==out.count&&value<best_score)){out.count=n;best_score=value;stagnant=0;wbpp_registration_copy(r.best_pairs,ptr(pairs),n*8,cudaMemcpyDeviceToDevice);}else ++stagnant;
  out.converged=(it>1&&std::abs(older-last)<2&&std::abs(last-n)<2)||stagnant>4;if(out.converged||it==20){iterating=false;return false;}
  WBPP_REGISTRATION_LAUNCH(transform_points,transform_points_r,((r.ns+127)/128,128),(ptr(inverse),ptr(working),r.ns,ptr(next)));WBPP_REGISTRATION_LAUNCH(transform_points,transform_points_r,((n+127)/128,128),(ptr(inverse),ptr(q),n,ptr(qx)));
  WBPP_REGISTRATION_LAUNCH(residual_fields,residual_fields_r,((n+127)/128,128),(ptr(qx),ptr(p),n,ptr(x),ptr(y),ptr(zx),ptr(zy)));
  current_n=n;intermediate[0].prepare(ptr(x),ptr(y),ptr(zx),n,.005f,.2f,4000);intermediate[1].prepare(ptr(x),ptr(y),ptr(zy),n,.005f,.2f,4000);needs_apply=true;return true;
 }
 void apply(int it){
  if(!needs_apply)return;needs_apply=false;
  if(intermediate[0].result.status){out.status=100+intermediate[0].result.status;iterating=false;return;}
  if(intermediate[1].result.status){out.status=200+intermediate[1].result.status;iterating=false;return;}
  WBPP_REGISTRATION_LAUNCH(apply_residual_splines,apply_residual_splines_r,((input.ns+127)/128,128),(intermediate[0].out.view(),intermediate[1].out.view(),ptr(next),input.ns,ptr(working)));
  checked(cudaGetLastError());if(current_n>=last){if(it>1)older=last;last=current_n;}
 }
 void prepare_final(){
  if(out.status)return;const auto&r=input;int n=out.count;wbpp_registration_copy(ptr(count),&n,4,cudaMemcpyHostToDevice);
  fitting_points<<<(n+127)/128,128>>>(r.reference,r.source,r.best_pairs,ptr(count),ptr(p),ptr(q));
  wbpp_distortion::HomographyValue global{},back{};std::copy(out.H,out.H+9,global.h);std::copy(out.inverseH,out.inverseH+9,back.h);
  WBPP_REGISTRATION_LAUNCH(wbpp_distortion::point_residuals,wbpp_distortion::point_residuals_r,((n+127)/128,128),(ptr(p),ptr(q),n,global,ptr(x),ptr(y),ptr(zx),ptr(zy)));
  final[0].prepare(ptr(x),ptr(y),ptr(zx),n,.005f,.1f,4000);final[1].prepare(ptr(x),ptr(y),ptr(zy),n,.005f,.1f,4000);
  WBPP_REGISTRATION_LAUNCH(wbpp_distortion::point_residuals,wbpp_distortion::point_residuals_r,((n+127)/128,128),(ptr(q),ptr(p),n,back,ptr(x),ptr(y),ptr(zx),ptr(zy)));
  final[2].prepare(ptr(x),ptr(y),ptr(zx),n,.005f,.1f,4000);final[3].prepare(ptr(x),ptr(y),ptr(zy),n,.005f,.1f,4000);
 }
 DistortionResult finish(){
  if(!out.status)for(int i=0;i<4;++i)if(final[i].result.status){out.status=300+100*i+final[i].result.status;break;}
  if(!out.status){out.x=std::move(final[0].out);out.y=std::move(final[1].out);out.inverse_x=std::move(final[2].out);out.inverse_y=std::move(final[3].out);}
  return std::move(out);
 }
};
inline std::vector<DistortionResult> solve_distortion_cohort_impl(const std::vector<DistortionRequest>&requests){
 const std::size_t requested_threads=wbpp_registration_requested_threads(std::getenv("GLASS_WBPP_REG_THREADS"));
 std::size_t threads=1;
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM) && CUDA_API_PER_THREAD_DEFAULT_STREAM
 threads=std::min({requests.size(),std::max(std::size_t(1),requested_threads),std::size_t(188)});
#endif
 auto*sort_stats=wbpp_registration_sort_stats;
 if(sort_stats){sort_stats->outer_cohort_requested_threads=requested_threads;sort_stats->outer_cohort_threads=std::max(std::size_t(1),threads);
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM) && CUDA_API_PER_THREAD_DEFAULT_STREAM
  sort_stats->outer_cohort_ptds=true;
#endif
 }
 // Keep the original serial orchestration for 0/1 and non-PTDS builds.
 if(threads<=1){
 std::vector<std::unique_ptr<DistortionState>>states;
 for(auto request:requests){auto s=std::make_unique<DistortionState>(request);s->initialize();states.push_back(std::move(s));}
 for(int it=1;it<=20;++it){
  std::vector<wbpp_distortion::CompactSpline*>jobs;bool active=false;
  for(auto&s:states){if(s->advance(it)){jobs.push_back(s->intermediate);jobs.push_back(s->intermediate+1);}active|=s->iterating;}
  if(!active)break;
  wbpp_distortion::solve_compact_spline_cohort(jobs);for(auto&s:states)s->apply(it);checked(wbpp_registration_synchronize());
  for(auto&s:states)for(auto&job:s->intermediate)job=wbpp_distortion::CompactSpline{};
 }
 std::vector<wbpp_distortion::CompactSpline*>jobs;
 for(auto&s:states){s->prepare_final();if(!s->out.status)for(auto&job:s->final)jobs.push_back(&job);}
 wbpp_distortion::solve_compact_spline_cohort(jobs);std::vector<DistortionResult>result;
 for(auto&s:states)result.push_back(s->finish());return result;
 }
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM) && CUDA_API_PER_THREAD_DEFAULT_STREAM
 auto*workspace=wbpp_measurement_current_workspace;int device=0;checked(cudaGetDevice(&device));
 wbpp_registration_stack();
 std::vector<std::unique_ptr<DistortionState>>states;states.reserve(requests.size());
 for(auto request:requests)states.push_back(std::make_unique<DistortionState>(request));
 std::vector<WbppRegistrationSortStats>frame_stats(requests.size());
 struct MergeStats {
  WbppRegistrationSortStats*target;std::vector<WbppRegistrationSortStats>&frames;
  ~MergeStats(){if(target)for(const auto&s:frames){target->cooperative_attempts+=s.cooperative_attempts;target->legacy_attempts+=s.legacy_attempts;target->budget_fallbacks+=s.budget_fallbacks;target->maximum_cursor_bytes=std::max(target->maximum_cursor_bytes,s.maximum_cursor_bytes);}}
 }merge{sort_stats,frame_stats};
 WbppRegistrationFrameExecutor executor(requests.size(),threads);
 auto phase=[&](auto function){
  // Constructor fills and coordinator spline solves enqueue on the main PTDS.
  // A host rendezvous does not fence those writes for the worker PTDS streams.
  checked(cudaStreamSynchronize(nullptr));
  executor.run([&](std::size_t i){
   WbppCudaDeviceGuard guard(device);WbppMeasurementWorkspaceScope scope(workspace);
   WbppRegistrationSortStatsScope stats_scope(sort_stats?&frame_stats[i]:nullptr);
   WbppRegistrationWorkerStackScope stack_scope;std::exception_ptr error;
   try{function(*states[i]);}catch(...){error=std::current_exception();}
   // Also complete work when the frame method throws. This fence precedes
   // coordinator reads, cross-thread destruction, and every later phase.
   const auto completed=cudaStreamSynchronize(cudaStreamPerThread);
   if(completed!=cudaSuccess){if(workspace)workspace->record_stream_failure();
    if(!error)try{checked(completed);}catch(...){error=std::current_exception();}}
   if(error)std::rethrow_exception(error);
  });
 };
 phase([](DistortionState&s){s.initialize();});
 for(int it=1;it<=20;++it){
  phase([it](DistortionState&s){s.advance(it);});
  std::vector<wbpp_distortion::CompactSpline*>jobs;bool active=false;
  for(auto&s:states){if(s->needs_apply){jobs.push_back(s->intermediate);jobs.push_back(s->intermediate+1);}active|=s->iterating;}
  if(!active)break;
  wbpp_distortion::solve_compact_spline_cohort(jobs);
  phase([it](DistortionState&s){s.apply(it);});checked(wbpp_registration_synchronize());
  for(auto&s:states)for(auto&job:s->intermediate)job=wbpp_distortion::CompactSpline{};
 }
 phase([](DistortionState&s){s.prepare_final();});
 std::vector<wbpp_distortion::CompactSpline*>jobs;
 for(auto&s:states)if(!s->out.status)for(auto&job:s->final)jobs.push_back(&job);
 wbpp_distortion::solve_compact_spline_cohort(jobs);std::vector<DistortionResult>result;
 for(auto&s:states)result.push_back(s->finish());return result;
#else
 throw std::logic_error("registration parallel execution requires PTDS");
#endif
}
inline std::vector<DistortionResult> solve_distortion_cohort(const std::vector<DistortionRequest>&requests,bool*batched=nullptr){
 if(batched)*batched=false;
 try{auto result=solve_distortion_cohort_impl(requests);if(batched)*batched=true;return result;}
 catch(const std::runtime_error&e){if(std::string(e.what()).find("measurement_workspace_budget_exceeded:")!=0)throw;}
 if(wbpp_registration_sort_stats)wbpp_registration_sort_stats->outer_cohort_threads=1;
 std::vector<DistortionResult>result;for(auto r:requests)result.push_back(solve_distortion(r.reference,r.nr,r.source,r.ns,r.bounds,r.H,r.best_pairs));return result;
}
} // namespace native_distortion_outer
