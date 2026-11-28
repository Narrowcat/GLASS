#pragma once
#include "wbpp_registration_precision.cuh"
#include <cuda_runtime.h>
#include <cmath>

namespace wbpp_distortion {

// SurfaceSpline::LUFactor panel dependency order, implemented with independent
// CUDA rows. Pivot ties select the first row; each cell retains the original
// ascending-column F64 FMA chain. Only max/index selection and row swaps are
// collective, so no floating-point sum is reassociated.
__device__ void ddm_lu_panel_parallel_one(double* A, int n, int k0, int kb,
                                    int* piv, int* status){
  constexpr int lanes = 128;
  if (blockDim.x != lanes || blockIdx.x != 0) return;
  __shared__ double maxima[lanes], inverse_pivot;
  __shared__ int indices[lanes], pivot, failed;
  const int lane = threadIdx.x;
  if (lane == 0) failed = *status;
  __syncthreads();
  if (failed) return;
  const int k1 = k0 + kb;
  for (int j = k0; j < k1; ++j) {
    double local_max = -1;
    int local_index = n;
    for (int i = j + lane; i < n; i += lanes) {
      const double value = fabs(A[size_t(i) * n + j]);
      if (value > local_max) { local_max = value; local_index = i; }
    }
    maxima[lane] = local_max;
    indices[lane] = local_index;
    __syncthreads();
    for (int step = lanes / 2; step; step /= 2) {
      if (lane < step) {
        const double other = maxima[lane + step];
        const int other_index = indices[lane + step];
        if (other > maxima[lane] ||
            (other == maxima[lane] && other_index < indices[lane])) {
          maxima[lane] = other;
          indices[lane] = other_index;
        }
      }
      __syncthreads();
    }
    if (lane == 0) {
      // Preserve the serial comparator's behavior if its initial pivot is NaN.
      const bool unordered = isnan(A[size_t(j) * n + j]);
      pivot = unordered ? j : indices[0];
      piv[j] = pivot;
      if (!unordered && maxima[0] == 0) failed = *status = 7;
    }
    __syncthreads();
    if (failed) return;
    if (pivot != j) {
      for (int c = lane; c < n; c += lanes) {
        const size_t a = size_t(j) * n + c, b = size_t(pivot) * n + c;
        const double value = A[a]; A[a] = A[b]; A[b] = value;
      }
    }
    __syncthreads();
    if (lane == 0) inverse_pivot = 1. / A[size_t(j) * n + j];
    __syncthreads();
    for (int i = j + 1 + lane; i < n; i += lanes) {
      double* row = A + size_t(i) * n;
      const double multiplier = row[j] * inverse_pivot;
      row[j] = multiplier;
      for (int c = j + 1; c < k1; ++c)
        row[c] = fma(-multiplier, A[size_t(j) * n + c], row[c]);
    }
    __syncthreads();
  }
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_lu_panel_parallel_one_r(reg_real::Buffer<Real>  A, int n, int k0, int kb,
                                    int* piv, int* status){
  constexpr int lanes = 128;
  if (blockDim.x != lanes || blockIdx.x != 0) return;
  __shared__ reg_real::Scalar<Real> maxima[lanes], inverse_pivot;
  __shared__ int indices[lanes], pivot, failed;
  const int lane = threadIdx.x;
  if (lane == 0) failed = *status;
  __syncthreads();
  if (failed) return;
  const int k1 = k0 + kb;
  for (int j = k0; j < k1; ++j) {
    reg_real::Scalar<Real> local_max = -1;
    int local_index = n;
    for (int i = j + lane; i < n; i += lanes) {
      const reg_real::Scalar<Real> value = reg_real::Math<Real>::abs(A[size_t(i) * n + j]);
      if (value > local_max) { local_max = value; local_index = i; }
    }
    maxima[lane] = local_max;
    indices[lane] = local_index;
    __syncthreads();
    for (int step = lanes / 2; step; step /= 2) {
      if (lane < step) {
        const reg_real::Scalar<Real> other = maxima[lane + step];
        const int other_index = indices[lane + step];
        if (other > maxima[lane] ||
            (other == maxima[lane] && other_index < indices[lane])) {
          maxima[lane] = other;
          indices[lane] = other_index;
        }
      }
      __syncthreads();
    }
    if (lane == 0) {
      // Preserve the serial comparator's behavior if its initial pivot is NaN.
      const bool unordered = reg_real::Math<Real>::isnan(A[size_t(j) * n + j]);
      pivot = unordered ? j : indices[0];
      piv[j] = pivot;
      if (!unordered && maxima[0] == 0) failed = *status = 7;
    }
    __syncthreads();
    if (failed) return;
    if (pivot != j) {
      for (int c = lane; c < n; c += lanes) {
        const size_t a = size_t(j) * n + c, b = size_t(pivot) * n + c;
        const reg_real::Scalar<Real> value = A[a]; A[a] = A[b]; A[b] = value;
      }
    }
    __syncthreads();
    if (lane == 0) inverse_pivot = reg_real::Scalar<Real>(1.) / A[size_t(j) * n + j];
    __syncthreads();
    for (int i = j + 1 + lane; i < n; i += lanes) {
      reg_real::Buffer<Real> row = A + size_t(i) * n;
      const reg_real::Scalar<Real> multiplier = row[j] * inverse_pivot;
      row[j] = multiplier;
      for (int c = j + 1; c < k1; ++c)
        row[c] = reg_real::Math<Real>::fma(-multiplier, A[size_t(j) * n + c], row[c]);
    }
    __syncthreads();
  }
}

__global__ void ddm_lu_panel_parallel(double* A, int n, int k0, int kb,
                                    int* piv, int* status){ddm_lu_panel_parallel_one(A,n,k0,kb,piv,status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_lu_panel_parallel_r(reg_real::Buffer<Real>  A, int n, int k0, int kb,
                                    int* piv, int* status){ddm_lu_panel_parallel_one_r<Real>(A,n,k0,kb,piv,status);}


} // namespace wbpp_distortion
