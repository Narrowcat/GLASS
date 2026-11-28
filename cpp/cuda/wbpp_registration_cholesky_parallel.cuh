#pragma once
#include "wbpp_registration_precision.cuh"
#include <cuda_runtime.h>
#include <cmath>

namespace wbpp_distortion {

// A pivot depends on the preceding columns, but subsequent rows in the same
// diagonal panel are independent. Preserve each ascending-column F64 FMA
// chain and the original reciprocal multiply; no sum is reassociated.
__device__ void chol_diagonal_parallel_one(double* A, int n, int k0, int kb,
                                          int* status) {
  constexpr int lanes = 64;
  if (blockIdx.x != 0 || blockDim.x != lanes) return;
  __shared__ double inverse_diagonal;
  __shared__ int failed;
  const int lane = threadIdx.x;
  if (lane == 0) failed = *status;
  __syncthreads();
  if (failed) return;
  const int end = k0 + kb;
  for (int j = k0; j < end; ++j) {
    if (lane == 0) {
      double diagonal = A[size_t(j) * n + j];
      for (int column = k0; column < j; ++column)
        diagonal = fma(-A[size_t(j) * n + column],
                       A[size_t(j) * n + column], diagonal);
      if (!(diagonal > 0)) {
        failed = *status = 2;
      } else {
        diagonal = sqrt(diagonal);
        A[size_t(j) * n + j] = diagonal;
        inverse_diagonal = 1. / diagonal;
      }
    }
    __syncthreads();
    if (failed) return;
    for (int i = j + 1 + lane; i < end; i += lanes) {
      double value = A[size_t(i) * n + j];
      for (int column = k0; column < j; ++column)
        value = fma(-A[size_t(i) * n + column],
                    A[size_t(j) * n + column], value);
      A[size_t(i) * n + j] = value * inverse_diagonal;
    }
    __syncthreads();
  }
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void chol_diagonal_parallel_one_r(reg_real::Buffer<Real>  A, int n, int k0, int kb,
                                          int* status) {
  constexpr int lanes = 64;
  if (blockIdx.x != 0 || blockDim.x != lanes) return;
  __shared__ reg_real::Scalar<Real> inverse_diagonal;
  __shared__ int failed;
  const int lane = threadIdx.x;
  if (lane == 0) failed = *status;
  __syncthreads();
  if (failed) return;
  const int end = k0 + kb;
  for (int j = k0; j < end; ++j) {
    if (lane == 0) {
      reg_real::Scalar<Real> diagonal = A[size_t(j) * n + j];
      for (int column = k0; column < j; ++column)
        diagonal = reg_real::Math<Real>::fma(-A[size_t(j) * n + column],
                       A[size_t(j) * n + column], diagonal);
      if (!(diagonal > 0)) {
        failed = *status = 2;
      } else {
        diagonal = reg_real::Math<Real>::sqrt(diagonal);
        A[size_t(j) * n + j] = diagonal;
        inverse_diagonal = reg_real::Scalar<Real>(1.) / diagonal;
      }
    }
    __syncthreads();
    if (failed) return;
    for (int i = j + 1 + lane; i < end; i += lanes) {
      reg_real::Scalar<Real> value = A[size_t(i) * n + j];
      for (int column = k0; column < j; ++column)
        value = reg_real::Math<Real>::fma(-A[size_t(i) * n + column],
                    A[size_t(j) * n + column], value);
      A[size_t(i) * n + j] = value * inverse_diagonal;
    }
    __syncthreads();
  }
}


__global__ void chol_diagonal_parallel(double* A, int n, int k0, int kb,
                                      int* status) {
  chol_diagonal_parallel_one(A,n,k0,kb,status);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void chol_diagonal_parallel_r(reg_real::Buffer<Real>  A, int n, int k0, int kb,
                                      int* status) {
  chol_diagonal_parallel_one_r<Real>(A,n,k0,kb,status);
}


} // namespace wbpp_distortion
