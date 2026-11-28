#pragma once
#include "wbpp_registration_precision.cuh"
#include <cuda_runtime.h>
#include <cmath>

namespace wbpp_distortion {
__device__ void ddm_lu_solve_one(const double*,int,const int*,const int*,
                               const double*,double*,double*);
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_lu_solve_one_r(reg_real::ConstBuffer<Real> ,int,const int*,const int*,
                               reg_real::ConstBuffer<Real> ,reg_real::Buffer<Real> ,reg_real::Buffer<Real> );


// Forward elimination retains the ascending-column F64 FMA chain for each
// independent row. Backward substitution prefetches complete rows
// and uses a 32-lane Float64 dot. The reassociation is validated numerically
// at the real solver/coordinate boundaries rather than asserted bit-identical.
template<int lanes>
__device__ void ddm_lu_solve_groups_cooperative_one(const double* LU,
    const int* ranges,int groups,const int* piv,const int* idx,
    const double* res,double* c,double* b){
  const int group=blockIdx.x,lane=threadIdx.x;
  if(group>=groups||blockDim.x!=lanes)return;
  size_t offset=0;
  for(int j=0;j<group;++j){int m=ranges[2*j+1]-ranges[2*j];offset+=size_t(m)*m;}
  const int begin=ranges[2*group],n=ranges[2*group+1]-begin;
  const double* A=LU+offset;
  const int* permutation=piv+begin;const int* order=idx+begin;
  if(n>1000||n<=32){
    if(lane==0)ddm_lu_solve_one(A,n,permutation,order,res,c,b+begin);
    return;
  }
  __shared__ double rhs[1000],coefficients[1000];
  for(int i=lane;i<n;i+=lanes)rhs[i]=res[order[i]];
  __syncthreads();
  if(lane==0)for(int j=0;j<n;++j)if(permutation[j]!=j){
    const double value=rhs[j];rhs[j]=rhs[permutation[j]];rhs[permutation[j]]=value;
  }
  __syncthreads();
  for(int column=0;column+1<n;++column){
    const double value=rhs[column];
    for(int row=column+1+lane;row<n;row+=lanes)
      rhs[row]=fma(-A[size_t(row)*n+column],value,rhs[row]);
    __syncthreads();
  }
  for(int row=n-1;row>=0;--row){
    for(int column=row+1+lane;column<n;column+=lanes)
      coefficients[column]=A[size_t(row)*n+column];
    __syncthreads();
    if(lane<32){
      // Same Float64 triangular equations; reassociate only the backward dot.
      // Real-model coordinate/residual evidence is required for this route.
      double sum=0;
      for(int column=row+1+lane;column<n;column+=32)
        sum=fma(-coefficients[column],rhs[column],sum);
      for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffU,sum,delta);
      if(lane==0)rhs[row]=(rhs[row]+sum)/A[size_t(row)*n+row];
    }
    __syncthreads();
  }
  for(int i=lane;i<n;i+=lanes){b[begin+i]=rhs[i];c[order[i]]=rhs[i];}
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real,int lanes>
__device__ void ddm_lu_solve_groups_cooperative_one_r(reg_real::ConstBuffer<Real>  LU,
    const int* ranges,int groups,const int* piv,const int* idx,
    reg_real::ConstBuffer<Real>  res,reg_real::Buffer<Real>  c,reg_real::Buffer<Real>  b){
  const int group=blockIdx.x,lane=threadIdx.x;
  if(group>=groups||blockDim.x!=lanes)return;
  size_t offset=0;
  for(int j=0;j<group;++j){int m=ranges[2*j+1]-ranges[2*j];offset+=size_t(m)*m;}
  const int begin=ranges[2*group],n=ranges[2*group+1]-begin;
  reg_real::ConstBuffer<Real> A=LU+offset;
  const int* permutation=piv+begin;const int* order=idx+begin;
  if(n>1000||n<=32){
    if(lane==0)ddm_lu_solve_one_r<Real>(A,n,permutation,order,res,c,b+begin);
    return;
  }
  __shared__ reg_real::Scalar<Real> rhs[1000],coefficients[1000];
  for(int i=lane;i<n;i+=lanes)rhs[i]=res[order[i]];
  __syncthreads();
  if(lane==0)for(int j=0;j<n;++j)if(permutation[j]!=j){
    const reg_real::Scalar<Real> value=rhs[j];rhs[j]=rhs[permutation[j]];rhs[permutation[j]]=value;
  }
  __syncthreads();
  for(int column=0;column+1<n;++column){
    const reg_real::Scalar<Real> value=rhs[column];
    for(int row=column+1+lane;row<n;row+=lanes)
      rhs[row]=reg_real::Math<Real>::fma(-A[size_t(row)*n+column],value,rhs[row]);
    __syncthreads();
  }
  for(int row=n-1;row>=0;--row){
    for(int column=row+1+lane;column<n;column+=lanes)
      coefficients[column]=A[size_t(row)*n+column];
    __syncthreads();
    if(lane<32){
      // Same Float64 triangular equations; reassociate only the backward dot.
      // Real-model coordinate/residual evidence is required for this route.
      reg_real::Scalar<Real> sum=0;
      for(int column=row+1+lane;column<n;column+=32)
        sum=reg_real::Math<Real>::fma(-coefficients[column],rhs[column],sum);
      for(int delta=16;delta;delta/=2)sum+=reg_real::Math<Real>::shuffle(0xffffffffU,sum,delta);
      if(lane==0)rhs[row]=(rhs[row]+sum)/A[size_t(row)*n+row];
    }
    __syncthreads();
  }
  for(int i=lane;i<n;i+=lanes){b[begin+i]=rhs[i];c[order[i]]=rhs[i];}
}

template<int lanes>
__global__ void ddm_lu_solve_groups_cooperative(const double* LU,
    const int* ranges,int groups,const int* piv,const int* idx,
    const double* res,double* c,double* b){ddm_lu_solve_groups_cooperative_one<lanes>(LU,ranges,groups,piv,idx,res,c,b);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real,int lanes>
__global__ void ddm_lu_solve_groups_cooperative_r(reg_real::ConstBuffer<Real>  LU,
    const int* ranges,int groups,const int* piv,const int* idx,
    reg_real::ConstBuffer<Real>  res,reg_real::Buffer<Real>  c,reg_real::Buffer<Real>  b){ddm_lu_solve_groups_cooperative_one_r<Real,lanes>(LU,ranges,groups,piv,idx,res,c,b);}

} // namespace wbpp_distortion
