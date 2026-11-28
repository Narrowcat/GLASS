#pragma once
#include <cuda_runtime.h>
#include <cmath>

namespace wbpp_distortion {
// Scratch-only scalar values; no point/index records are permuted here.
__device__ inline void scalar_insertion_sort(double* values,int n) {
  for(int i=1;i<n;++i){double value=values[i];int j=i;
    while(j&&values[j-1]>value){values[j]=values[j-1];--j;}values[j]=value;}
}
__device__ inline bool scalar_order_requires_stability(const double* values,int n) {
  for(int i=0;i<n;++i)
    if(!isfinite(values[i])||(values[i]==0&&signbit(values[i])))return true;
  return false;
}
__device__ inline double scalar_select_rank(double* values,int n,int rank) {
  if(n<=32||scalar_order_requires_stability(values,n)){
    scalar_insertion_sort(values,n);return values[rank];
  }
  int left=0,right=n-1;
  while(left<right){
    double pivot=values[(left+right)/2];int a=left,b=right;
    while(a<=b){
      while(values[a]<pivot)++a;
      while(values[b]>pivot)--b;
      if(a<=b){double value=values[a];values[a++]=values[b];values[b--]=value;}
    }
    if(rank<=b)right=b;else if(rank>=a)left=a;else break;
  }
  return values[rank];
}
__device__ inline double scalar_median(double* values,int n) {
  if(n<=32||scalar_order_requires_stability(values,n)){
    scalar_insertion_sort(values,n);
    return n&1?values[n/2]:.5*(values[n/2-1]+values[n/2]);
  }
  const double upper=scalar_select_rank(values,n,n/2);
  return n&1?upper:.5*(scalar_select_rank(values,n,n/2-1)+upper);
}
__device__ inline void scalar_sort(double* values,int n) {
  if(n<=32||scalar_order_requires_stability(values,n)){
    scalar_insertion_sort(values,n);return;
  }
  // Heap sort is needed only for the complete tolerance-threshold ordering.
  for(int root=n/2-1;root>=0;--root){
    int node=root;double value=values[node];
    while(2*node+1<n){int child=2*node+1;
      if(child+1<n&&values[child+1]>values[child])++child;
      if(values[child]<=value)break;values[node]=values[child];node=child;}
    values[node]=value;
  }
  for(int end=n-1;end>0;--end){
    double value=values[end];values[end]=values[0];int node=0;
    while(2*node+1<end){int child=2*node+1;
      if(child+1<end&&values[child+1]>values[child])++child;
      if(values[child]<=value)break;values[node]=values[child];node=child;}
    values[node]=value;
  }
}
} // namespace wbpp_distortion
