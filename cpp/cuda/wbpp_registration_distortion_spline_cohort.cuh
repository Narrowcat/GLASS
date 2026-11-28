#pragma once
#include "wbpp_registration_precision.cuh"
#include "wbpp_registration_distortion_model.cuh"
#include "wbpp_registration_distortion_ddm_cohort.cuh"

namespace wbpp_distortion {
struct CompactSpline {
 OwnedSpline out;DeviceBuffer<double>rhs;BuildResult result;float smooth=0;
 void prepare(const double*x,const double*y,const double*z,int n,float smoothing,float rejection,int maxpoints){
  smooth=smoothing;result=prepare_compact_spline(x,y,z,n,rejection,maxpoints,out,rhs,nullptr);
 }
};
struct DenseSolveTask {const double*factor,*z;int n;double*cv;int*status;};
__global__ void cohort_spline_solve(const DenseSolveTask*tasks){
 const auto t=tasks[blockIdx.y];const double*P=t.factor+size_t(t.n)*t.n;
 solve_cooperative_one<128,4096>(t.factor,P,P+3*t.n,t.z,t.n,t.cv,const_cast<double*>(t.factor)+size_t(t.n)*t.n+6*t.n+3,t.status);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_spline_solve_r(const DenseSolveTask*tasks){
 const auto t=tasks[blockIdx.y];reg_real::ConstBuffer<Real> P=t.factor+size_t(t.n)*t.n;
 solve_cooperative_one_r<Real,128,4096>(t.factor,P,P+3*t.n,t.z,t.n,t.cv,const_cast<double*>(t.factor)+size_t(t.n)*t.n+6*t.n+3,t.status);
}

struct DenseSplineStorage {DeviceBuffer<double>work;DeviceBuffer<int>status;};
inline void solve_compact_spline_cohort_impl(const std::vector<CompactSpline*>&jobs){
 std::vector<DDMRequest>ddm;std::vector<CompactSpline*>ddm_jobs,dense_jobs;
 for(auto*job:jobs)if(!job->result.status){const int n=job->out.count;if(n>=2000){ddm.push_back({job->out.data.p,job->out.data.p+n,job->rhs.p,n,job->smooth,job->out.data.p+2*n});ddm_jobs.push_back(job);}else dense_jobs.push_back(job);}
 auto ddm_codes=generate_ddm_cohort(ddm);for(size_t i=0;i<ddm_jobs.size();++i)ddm_jobs[i]->result.status=ddm_codes[i];
 if(dense_jobs.empty())return;
 std::vector<DenseSplineStorage>storage;std::vector<DenseFactorTask>factors;std::vector<DenseSolveTask>solves;
 for(auto*job:dense_jobs){const int n=job->out.count;DenseSplineStorage s;s.work=DeviceBuffer<double>(size_t(n)*n+8*n+4);s.status=DeviceBuffer<int>(1);cudaMemsetAsync(s.status.p,0,4,nullptr);
  double*r=s.work.p+size_t(n)*n+7*n+3;WBPP_REGISTRATION_LAUNCH(smoothing,smoothing_r,(1,1),(job->out.data.p,job->out.data.p+n,n,job->smooth,r));
  factors.push_back({job->out.data.p,job->out.data.p+n,r,s.work.p,s.status.p,n});solves.push_back({s.work.p,job->rhs.p,n,job->out.data.p+2*n,s.status.p});storage.push_back(std::move(s));
 }
 ddm_factor_cohort(factors,nullptr);DeviceBuffer<DenseSolveTask>device(solves.size());device.upload(solves.data());WBPP_REGISTRATION_LAUNCH(cohort_spline_solve,cohort_spline_solve_r,(dim3(1,int(solves.size())),128),(device.p));
 for(size_t i=0;i<dense_jobs.size();++i)cudaMemcpyAsync(&dense_jobs[i]->result.status,storage[i].status.p,4,cudaMemcpyDeviceToHost,nullptr);
 wbpp_registration_checked(cudaStreamSynchronize(nullptr));
}
inline void solve_compact_spline_cohort(const std::vector<CompactSpline*>&jobs){
 try{solve_compact_spline_cohort_impl(jobs);return;}
 catch(const std::runtime_error&e){if(std::string(e.what()).find("measurement_workspace_budget_exceeded:")!=0)throw;}
 // Existing normalized fields survive a failed simultaneous admission. Retry
 // each valid field under the same cap, without changing its node selection.
 for(auto*job:jobs)if(!job->result.status)finish_compact_spline(job->out,job->rhs.p,job->smooth,job->result,nullptr);
}
} // namespace wbpp_distortion
