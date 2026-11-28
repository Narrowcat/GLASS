#pragma once
#include "wbpp_registration_precision.cuh"
#include "wbpp_registration_distortion_dense.cuh"

namespace wbpp_distortion {

// Each task owns its normalized nodes, factor, RHS and status. Sibling models
// can have different simplifications and matrix sizes; no factor is shared.
struct DenseBatchTask {
 const double *x,*y,*z;double *cv,*work;int *status;int n;float smooth;
 __host__ __device__ double* P()const{return work+size_t(n)*n;}
 __host__ __device__ double* tau()const{return P()+3*n;}
 __host__ __device__ double* v()const{return tau()+3;}
 __host__ __device__ double* w()const{return v()+n;}
 __host__ __device__ double* u()const{return w()+n;}
 __host__ __device__ double* zs()const{return u()+n;}
 __host__ __device__ double* r()const{return zs()+n;}
};

// Grid Y selects independent models. Grid X and each arithmetic helper retain
// the scalar path's indexing, expressions, F64 order and fallback behavior.
__global__ void batch_smoothing(DenseBatchTask a,DenseBatchTask b){
 const auto t=blockIdx.y?b:a;smoothing_one(t.x,t.y,t.n,t.smooth,t.r());
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void batch_smoothing_r(DenseBatchTask a,DenseBatchTask b){
 const auto t=blockIdx.y?b:a;smoothing_one_r<Real>(t.x,t.y,t.n,t.smooth,t.r());
}

__global__ void batch_assemble(DenseBatchTask a,DenseBatchTask b){
 const auto t=blockIdx.y?b:a;assemble_one(t.x,t.y,t.n,t.r(),t.work,t.P());
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void batch_assemble_r(DenseBatchTask a,DenseBatchTask b){
 const auto t=blockIdx.y?b:a;assemble_one_r<Real>(t.x,t.y,t.n,t.r(),t.work,t.P());
}

__global__ void batch_qr(DenseBatchTask a,DenseBatchTask b){
 const auto t=blockIdx.y?b:a;qr_one(t.P(),t.n,t.tau(),t.status);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void batch_qr_r(DenseBatchTask a,DenseBatchTask b){
 const auto t=blockIdx.y?b:a;qr_one_r<Real>(t.P(),t.n,t.tau(),t.status);
}

__global__ void batch_reflect_columns(DenseBatchTask a,DenseBatchTask b,int j){
 const auto t=blockIdx.y?b:a;reflect_vectors_columns_one(t.work,t.P(),t.tau(),t.n,j,t.v(),t.w());
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void batch_reflect_columns_r(DenseBatchTask a,DenseBatchTask b,int j){
 const auto t=blockIdx.y?b:a;reflect_vectors_columns_one_r<Real>(t.work,t.P(),t.tau(),t.n,j,t.v(),t.w());
}

__global__ void batch_reflect_finish(DenseBatchTask a,DenseBatchTask b,int j){
 const auto t=blockIdx.y?b:a;reflect_vectors_finish_one(t.tau(),t.n,j,t.v(),t.w(),t.u());
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void batch_reflect_finish_r(DenseBatchTask a,DenseBatchTask b,int j){
 const auto t=blockIdx.y?b:a;reflect_vectors_finish_one_r<Real>(t.tau(),t.n,j,t.v(),t.w(),t.u());
}

__global__ void batch_reflect_update(DenseBatchTask a,DenseBatchTask b,int j){
 const auto t=blockIdx.y?b:a;reflect_update_one(t.work,t.n,t.tau(),j,t.v(),t.u());
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void batch_reflect_update_r(DenseBatchTask a,DenseBatchTask b,int j){
 const auto t=blockIdx.y?b:a;reflect_update_one_r<Real>(t.work,t.n,t.tau(),j,t.v(),t.u());
}

__global__ void batch_chol_diagonal(DenseBatchTask a,DenseBatchTask b,int k0){
 const auto t=blockIdx.y?b:a;if(k0>=t.n)return;
 const int kb=t.n-k0<64?t.n-k0:64;
 chol_diagonal_parallel_one(t.work,t.n,k0,kb,t.status);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void batch_chol_diagonal_r(DenseBatchTask a,DenseBatchTask b,int k0){
 const auto t=blockIdx.y?b:a;if(k0>=t.n)return;
 const int kb=t.n-k0<64?t.n-k0:64;
 chol_diagonal_parallel_one_r<Real>(t.work,t.n,k0,kb,t.status);
}

__global__ void batch_chol_panel(DenseBatchTask a,DenseBatchTask b,int k0){
 const auto t=blockIdx.y?b:a;if(k0>=t.n)return;
 const int kb=t.n-k0<64?t.n-k0:64;
 chol_panel_one(t.work,t.n,k0,kb,t.status);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void batch_chol_panel_r(DenseBatchTask a,DenseBatchTask b,int k0){
 const auto t=blockIdx.y?b:a;if(k0>=t.n)return;
 const int kb=t.n-k0<64?t.n-k0:64;
 chol_panel_one_r<Real>(t.work,t.n,k0,kb,t.status);
}

__global__ void batch_chol_update(DenseBatchTask a,DenseBatchTask b,int k0){
 const auto t=blockIdx.y?b:a;if(k0>=t.n)return;
 const int kb=t.n-k0<64?t.n-k0:64;
 chol_update_one(t.work,t.n,k0,kb,t.status);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void batch_chol_update_r(DenseBatchTask a,DenseBatchTask b,int k0){
 const auto t=blockIdx.y?b:a;if(k0>=t.n)return;
 const int kb=t.n-k0<64?t.n-k0:64;
 chol_update_one_r<Real>(t.work,t.n,k0,kb,t.status);
}

__global__ void batch_bk_recover(DenseBatchTask a,DenseBatchTask b){
 const auto t=blockIdx.y?b:a;bk_recover_one(t.x,t.y,t.n,t.r(),t.work,t.status);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void batch_bk_recover_r(DenseBatchTask a,DenseBatchTask b){
 const auto t=blockIdx.y?b:a;bk_recover_one_r<Real>(t.x,t.y,t.n,t.r(),t.work,t.status);
}

__global__ void batch_solve(DenseBatchTask a,DenseBatchTask b){
 const auto t=blockIdx.x?b:a;
 solve_cooperative_one<128,4096>(t.work,t.P(),t.tau(),t.z,t.n,t.cv,t.zs(),t.status);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void batch_solve_r(DenseBatchTask a,DenseBatchTask b){
 const auto t=blockIdx.x?b:a;
 solve_cooperative_one_r<Real,128,4096>(t.work,t.P(),t.tau(),t.z,t.n,t.cv,t.zs(),t.status);
}


inline void generate_dense_pair(DenseBatchTask a,DenseBatchTask b,cudaStream_t stream=0){
 const int n=a.n>b.n?a.n:b.n;
 WBPP_REGISTRATION_LAUNCH(batch_smoothing,batch_smoothing_r,(dim3(1,2),1,0,stream),(a,b));
 WBPP_REGISTRATION_LAUNCH(batch_assemble,batch_assemble_r,(dim3((n*n+255)/256,2),256,0,stream),(a,b));
 WBPP_REGISTRATION_LAUNCH(batch_qr,batch_qr_r,(dim3(1,2),1,0,stream),(a,b));
 for(int j=0;j<3;++j){
  WBPP_REGISTRATION_LAUNCH(batch_reflect_columns,batch_reflect_columns_r,(dim3((n+127)/128,2),128,0,stream),(a,b,j));
  WBPP_REGISTRATION_LAUNCH(batch_reflect_finish,batch_reflect_finish_r,(dim3(1,2),1,0,stream),(a,b,j));
  WBPP_REGISTRATION_LAUNCH(batch_reflect_update,batch_reflect_update_r,(dim3((n*n+255)/256,2),256,0,stream),(a,b,j));
 }
 for(int k0=3;k0<n;k0+=64){
  WBPP_REGISTRATION_LAUNCH(batch_chol_diagonal,batch_chol_diagonal_r,(dim3(1,2),64,0,stream),(a,b,k0));
  const int m=n-k0-(n-k0<64?n-k0:64);
  if(m){
   WBPP_REGISTRATION_LAUNCH(batch_chol_panel,batch_chol_panel_r,(dim3((m+127)/128,2),128,0,stream),(a,b,k0));
   WBPP_REGISTRATION_LAUNCH(batch_chol_update,batch_chol_update_r,(dim3((m*m+255)/256,2),256,0,stream),(a,b,k0));
  }
 }
 WBPP_REGISTRATION_LAUNCH(batch_bk_recover,batch_bk_recover_r,(dim3(1,2),1,0,stream),(a,b));
 WBPP_REGISTRATION_LAUNCH(batch_solve,batch_solve_r,(2,128,0,stream),(a,b));
}

} // namespace wbpp_distortion
