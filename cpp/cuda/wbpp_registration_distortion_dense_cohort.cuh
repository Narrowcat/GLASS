#pragma once
#include "wbpp_registration_precision.cuh"
#include "wbpp_registration_distortion_dense_batch.cuh"

namespace wbpp_distortion {
// DDM factors use smoothing from the full normalized surface, rather than
// smoothing recomputed from a gathered neighborhood or coarse subset.
struct DenseFactorTask {
 const double*x,*y,*reg;double*work;int*status;int n;
 __host__ __device__ double* P()const{return work+size_t(n)*n;}
 __host__ __device__ double* tau()const{return P()+3*n;}
 __host__ __device__ double* v()const{return tau()+3;}
 __host__ __device__ double* w()const{return v()+n;}
 __host__ __device__ double* u()const{return w()+n;}
};
__global__ void cohort_factor_assemble(const DenseFactorTask*tasks){const auto t=tasks[blockIdx.y];assemble_one(t.x,t.y,t.n,t.reg,t.work,t.P());}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_factor_assemble_r(const DenseFactorTask*tasks){const auto t=tasks[blockIdx.y];assemble_one_r<Real>(t.x,t.y,t.n,t.reg,t.work,t.P());}

__global__ void cohort_factor_qr(const DenseFactorTask*tasks){const auto t=tasks[blockIdx.y];qr_one(t.P(),t.n,t.tau(),t.status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_factor_qr_r(const DenseFactorTask*tasks){const auto t=tasks[blockIdx.y];qr_one_r<Real>(t.P(),t.n,t.tau(),t.status);}

__global__ void cohort_factor_columns(const DenseFactorTask*tasks,int j){const auto t=tasks[blockIdx.y];reflect_vectors_columns_one(t.work,t.P(),t.tau(),t.n,j,t.v(),t.w());}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_factor_columns_r(const DenseFactorTask*tasks,int j){const auto t=tasks[blockIdx.y];reflect_vectors_columns_one_r<Real>(t.work,t.P(),t.tau(),t.n,j,t.v(),t.w());}

__global__ void cohort_factor_finish(const DenseFactorTask*tasks,int j){const auto t=tasks[blockIdx.y];reflect_vectors_finish_one(t.tau(),t.n,j,t.v(),t.w(),t.u());}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_factor_finish_r(const DenseFactorTask*tasks,int j){const auto t=tasks[blockIdx.y];reflect_vectors_finish_one_r<Real>(t.tau(),t.n,j,t.v(),t.w(),t.u());}

__global__ void cohort_factor_reflect(const DenseFactorTask*tasks,int j){const auto t=tasks[blockIdx.y];reflect_update_one(t.work,t.n,t.tau(),j,t.v(),t.u());}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_factor_reflect_r(const DenseFactorTask*tasks,int j){const auto t=tasks[blockIdx.y];reflect_update_one_r<Real>(t.work,t.n,t.tau(),j,t.v(),t.u());}

__global__ void cohort_factor_diagonal(const DenseFactorTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.n)return;chol_diagonal_parallel_one(t.work,t.n,k,t.n-k<64?t.n-k:64,t.status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_factor_diagonal_r(const DenseFactorTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.n)return;chol_diagonal_parallel_one_r<Real>(t.work,t.n,k,t.n-k<64?t.n-k:64,t.status);}

__global__ void cohort_factor_panel(const DenseFactorTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.n)return;chol_panel_one(t.work,t.n,k,t.n-k<64?t.n-k:64,t.status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_factor_panel_r(const DenseFactorTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.n)return;chol_panel_one_r<Real>(t.work,t.n,k,t.n-k<64?t.n-k:64,t.status);}

__global__ void cohort_factor_update(const DenseFactorTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.n)return;chol_update_one(t.work,t.n,k,t.n-k<64?t.n-k:64,t.status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_factor_update_r(const DenseFactorTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.n)return;chol_update_one_r<Real>(t.work,t.n,k,t.n-k<64?t.n-k:64,t.status);}

__global__ void cohort_factor_bk(const DenseFactorTask*tasks){const auto t=tasks[blockIdx.y];bk_recover_one(t.x,t.y,t.n,t.reg,t.work,t.status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_factor_bk_r(const DenseFactorTask*tasks){const auto t=tasks[blockIdx.y];bk_recover_one_r<Real>(t.x,t.y,t.n,t.reg,t.work,t.status);}

inline void factor_dense_cohort(const DenseFactorTask*tasks,int count,int n,cudaStream_t stream){
 if(!count)return;
 WBPP_REGISTRATION_LAUNCH(cohort_factor_assemble,cohort_factor_assemble_r,(dim3((n*n+255)/256,count),256,0,stream),(tasks));
 WBPP_REGISTRATION_LAUNCH(cohort_factor_qr,cohort_factor_qr_r,(dim3(1,count),1,0,stream),(tasks));
 for(int j=0;j<3;++j){
  WBPP_REGISTRATION_LAUNCH(cohort_factor_columns,cohort_factor_columns_r,(dim3((n+127)/128,count),128,0,stream),(tasks,j));
  WBPP_REGISTRATION_LAUNCH(cohort_factor_finish,cohort_factor_finish_r,(dim3(1,count),1,0,stream),(tasks,j));
  WBPP_REGISTRATION_LAUNCH(cohort_factor_reflect,cohort_factor_reflect_r,(dim3((n*n+255)/256,count),256,0,stream),(tasks,j));
 }
 for(int k=3;k<n;k+=64){
  WBPP_REGISTRATION_LAUNCH(cohort_factor_diagonal,cohort_factor_diagonal_r,(dim3(1,count),64,0,stream),(tasks,k));
  const int m=n-k-(n-k<64?n-k:64);
  if(m){WBPP_REGISTRATION_LAUNCH(cohort_factor_panel,cohort_factor_panel_r,(dim3((m+127)/128,count),128,0,stream),(tasks,k));WBPP_REGISTRATION_LAUNCH(cohort_factor_update,cohort_factor_update_r,(dim3((m*m+255)/256,count),256,0,stream),(tasks,k));}
 }
 WBPP_REGISTRATION_LAUNCH(cohort_factor_bk,cohort_factor_bk_r,(dim3(1,count),1,0,stream),(tasks));
}
} // namespace wbpp_distortion
