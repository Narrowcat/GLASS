// Independently implemented CUDA; native DLLs are development oracles only.
#pragma once
#include "wbpp_registration_precision.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

// Test-only counters; the production build has no tracing instructions.
#ifndef WBPP_REGISTRATION_S9_RECORD
#define WBPP_REGISTRATION_S9_RECORD(operation,route) do {} while (0)
#endif
namespace native_distortion_outer {
constexpr int kMatchBlockThreads=1024;
constexpr int kMatchBlockItems=4;
constexpr int kMatchSortCapacity=kMatchBlockThreads*kMatchBlockItems;
constexpr int kMatchBlockCapacity=16384;
using MatchRadix=cub::BlockRadixSort<unsigned long long,kMatchBlockThreads,kMatchBlockItems>;
using MatchScan=cub::BlockScan<int,kMatchBlockThreads>;
union MatchBlockStorage {MatchRadix::TempStorage radix;MatchScan::TempStorage scan;};
struct Region {double x0,y0,x1,y1;int begin,end;};
// Native QuadTree<StarPoint> uses bucket=40 and epsilon=1e-8. Only its
// depth-first visitation order is needed for exact nearest-point tie handling.
__device__ bool ordered_reference(const double*xy,int n,int*order,int*scratch){
 if(n<1)return true;
 double x0=xy[0],y0=xy[1],x1=x0,y1=y0;
 for(int i=0;i<n;++i){order[i]=i;double x=xy[2*i],y=xy[2*i+1];if(x<x0)x0=x;if(y<y0)y0=y;if(x>x1)x1=x;if(y>y1)y1=y;}
 Region stack[256];int top=0;stack[top++]={x0,y0,x1,y1,0,n};
 while(top){Region a=stack[--top];if(a.end-a.begin<=40)continue;
  double cx=(a.x0+a.x1)*.5,cy=(a.y0+a.y1)*.5;
  if(cx-a.x0<1e-8||a.x1-cx<1e-8||cy-a.y0<1e-8||a.y1-cy<1e-8)continue;
  int count[4]={0},begin[5];
  for(int i=a.begin;i<a.end;++i){int id=order[i],q=(xy[2*id]<=cx?0:1)+(xy[2*id+1]<=cy?0:2);++count[q];}
  begin[0]=a.begin;for(int j=0;j<4;++j)begin[j+1]=begin[j]+count[j];int cursor[4]={begin[0],begin[1],begin[2],begin[3]};
  for(int i=a.begin;i<a.end;++i){int id=order[i],q=(xy[2*id]<=cx?0:1)+(xy[2*id+1]<=cy?0:2);scratch[cursor[q]++]=id;}
  for(int i=a.begin;i<a.end;++i)order[i]=scratch[i];
  for(int j=3;j>=0;--j)if(count[j]){if(top==256)return false;stack[top++]={j&1?cx:a.x0,j&2?cy:a.y0,j&1?a.x1:cx,j&2?a.y1:cy,begin[j],begin[j+1]};}
 }
 return true;
}
__global__ void reference_order(const double*xy,int n,int*order,int*scratch,int*ok){if(blockIdx.x||threadIdx.x)return;*ok=ordered_reference(xy,n,order,scratch);}
__global__ void nearest_matches(const double*ref,int nr,const int*order,const double*working,int ns,int tolerance,int*matched){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=ns)return;
 double x=working[2*i],y=working[2*i+1],x0=x-tolerance,x1=x+tolerance,y0=y-tolerance,y1=y+tolerance,best=CUDART_INF;int index=-1;
 for(int k=0;k<nr;++k){int j=order[k];double u=ref[2*j],v=ref[2*j+1];if(u<x0||u>x1||v<y0||v>y1)continue;
  double dx=x-u,dy=y-v,dist=dy*dy+dx*dx;if(dist<best){best=dist;index=j;}}
 matched[i]=index;
}
// Selectable registration geometry; preserve the original FP64 route.
template<class Real>
__global__ void nearest_matches_r(reg_real::ConstBuffer<Real> ref,int nr,const int*order,reg_real::ConstBuffer<Real> working,int ns,int tolerance,int*matched){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=ns)return;
 reg_real::Scalar<Real> x=working[2*i],y=working[2*i+1],x0=x-tolerance,x1=x+tolerance,y0=y-tolerance,y1=y+tolerance,best=CUDART_INF;int index=-1;
 for(int k=0;k<nr;++k){int j=order[k];reg_real::Scalar<Real> u=ref[2*j],v=ref[2*j+1];if(u<x0||u>x1||v<y0||v>y1)continue;
  reg_real::Scalar<Real> dx=x-u,dy=y-v,dist=dy*dy+dx*dx;if(dist<best){best=dist;index=j;}}
 matched[i]=index;
}

// Stable tile-wise scan. No capacity limit or additional global buffers.
__global__ __launch_bounds__(kMatchBlockThreads) void compact_matches(const int*matched,int ns,int*pairs,int*count){
 if(blockIdx.x)return;
 if(blockDim.x!=kMatchBlockThreads){
  if(threadIdx.x)return;
  WBPP_REGISTRATION_S9_RECORD(1,1);
  int n=0;for(int i=0;i<ns;++i)if(matched[i]>=0){pairs[2*n]=matched[i];pairs[2*n+1]=i;++n;}*count=n;return;
 }
 WBPP_REGISTRATION_S9_RECORD(1,0);
 __shared__ MatchScan::TempStorage scan;
 __shared__ int offset;
 if(threadIdx.x==0)offset=0;
 __syncthreads();
 for(int base=0;base<ns;){
  int i=base+int(threadIdx.x),value=i<ns?matched[i]:-1;
  int position,total;
  MatchScan(scan).ExclusiveSum(int(value>=0),position,total);
  if(value>=0){int dst=offset+position;pairs[2*dst]=value;pairs[2*dst+1]=i;}
  __syncthreads();
  if(threadIdx.x==0)offset+=total;
  __syncthreads();
  if(ns-base<=kMatchBlockThreads)break;
  base+=kMatchBlockThreads;
 }
 if(threadIdx.x==0)*count=offset;
}
__global__ void outlier_ratios(const double*ref,int nr,const double*working,const int*pairs,const int*count,int radius,double*ratio){
 int i=blockIdx.x*blockDim.x+threadIdx.x,n=*count;if(i>=n)return;int id=pairs[2*i+1];double x=working[2*id],y=working[2*id+1];double x0=x-radius,x1=x+radius,y0=y-radius,y1=y+radius;
 unsigned long long a=0,b=0;for(int j=0;j<nr;++j){double u=ref[2*j],v=ref[2*j+1];if(u>=x0&&u<=x1&&v>=y0&&v<=y1)++a;}
 for(int j=0;j<n;++j){int k=pairs[2*j+1];double u=working[2*k],v=working[2*k+1];if(u>=x0&&u<=x1&&v>=y0&&v<=y1)++b;}
 ratio[i]=double(a)/double(b);
}
// Selectable registration geometry; preserve the original FP64 route.
template<class Real>
__global__ void outlier_ratios_r(reg_real::ConstBuffer<Real> ref,int nr,reg_real::ConstBuffer<Real> working,const int*pairs,const int*count,int radius,reg_real::Buffer<Real> ratio){
 int i=blockIdx.x*blockDim.x+threadIdx.x,n=*count;if(i>=n)return;int id=pairs[2*i+1];reg_real::Scalar<Real> x=working[2*id],y=working[2*id+1];reg_real::Scalar<Real> x0=x-radius,x1=x+radius,y0=y-radius,y1=y+radius;
 unsigned long long a=0,b=0;for(int j=0;j<nr;++j){reg_real::Scalar<Real> u=ref[2*j],v=ref[2*j+1];if(u>=x0&&u<=x1&&v>=y0&&v<=y1)++a;}
 for(int j=0;j<n;++j){int k=pairs[2*j+1];reg_real::Scalar<Real> u=working[2*k],v=working[2*k+1];if(u>=x0&&u<=x1&&v>=y0&&v<=y1)++b;}
 ratio[i]=reg_real::Scalar<Real>(a)/reg_real::Scalar<Real>(b);
}

struct LessDouble {__device__ bool operator()(double a,double b)const{return a<b;}};
__device__ double median_sn_threshold(const double*ratio,int n,double minimum,double sigma,double*sorted,double*distances){
 if(n<1)return minimum;for(int i=0;i<n;++i)sorted[i]=ratio[i];native_vote_order::pcl_quicksort(sorted,n,LessDouble{});
 double median=n&1?sorted[n/2]:(sorted[n/2-1]+sorted[n/2])*.5;
 double sn=0;
 if(n>=2){int h=n/2;for(int i=0;i<n;++i){int lo=max(0,i-h),hi=min(i,n-h-1);
   while(lo<hi){int m=lo+(hi-lo)/2;if(sorted[m+h+1]-sorted[i]<=sorted[i]-sorted[m])lo=m+1;else hi=m;}
   distances[i]=fmax(sorted[i]-sorted[lo],sorted[lo+h]-sorted[i]);}
  native_vote_order::pcl_quicksort(distances,n,LessDouble{});
  const double correction[]={0,0,.743,1.851,.954,1.351,.993,1.198,1.005,1.131};double k=n<10?correction[n]:(n&1?double(n)/(double(n)-.9):1.);
  sn=k*distances[((n+1)/2)-1];}
 double threshold=median+sn*(sigma*1.1926);return threshold>minimum?threshold:minimum;
}
// Selectable registration geometry; preserve the original FP64 route.
template<class Real>
__device__ reg_real::Scalar<Real> median_sn_threshold_r(reg_real::ConstBuffer<Real> ratio,int n,reg_real::Scalar<Real> minimum,reg_real::Scalar<Real> sigma,reg_real::Buffer<Real> sorted,reg_real::Buffer<Real> distances){
 if(n<1)return minimum;for(int i=0;i<n;++i)sorted[i]=ratio[i];native_vote_order::pcl_quicksort(sorted.raw,n,LessDouble{});
 reg_real::Scalar<Real> median=n&1?sorted[n/2]:(sorted[n/2-1]+sorted[n/2])*reg_real::Scalar<Real>(.5);
 reg_real::Scalar<Real> sn=0;
 if(n>=2){int h=n/2;for(int i=0;i<n;++i){int lo=max(0,i-h),hi=min(i,n-h-1);
   while(lo<hi){int m=lo+(hi-lo)/2;if(sorted[m+h+1]-sorted[i]<=sorted[i]-sorted[m])lo=m+1;else hi=m;}
   distances[i]=reg_real::Math<Real>::max(sorted[i]-sorted[lo],sorted[lo+h]-sorted[i]);}
  native_vote_order::pcl_quicksort(distances.raw,n,LessDouble{});
  const reg_real::Scalar<Real> correction[]={0,0,reg_real::Scalar<Real>(.743),reg_real::Scalar<Real>(1.851),reg_real::Scalar<Real>(.954),reg_real::Scalar<Real>(1.351),reg_real::Scalar<Real>(.993),reg_real::Scalar<Real>(1.198),reg_real::Scalar<Real>(1.005),reg_real::Scalar<Real>(1.131)};reg_real::Scalar<Real> k=n<10?correction[n]:(n&1?reg_real::Scalar<Real>(n)/(reg_real::Scalar<Real>(n)-reg_real::Scalar<Real>(.9)):reg_real::Scalar<Real>(1.));
  sn=k*distances[((n+1)/2)-1];}
 reg_real::Scalar<Real> threshold=median+sn*(sigma*reg_real::Scalar<Real>(1.1926));return threshold>minimum?threshold:minimum;
}

__device__ void filter_matches_serial(int*pairs,int*count,const double*ratio,double minimum,double sigma,double*sorted,double*distances,double*threshold){
 int n=*count;*threshold=median_sn_threshold(ratio,n,minimum,sigma,sorted,distances);int kept=0;
 for(int i=0;i<n;++i)if(ratio[i]<*threshold){pairs[2*kept]=pairs[2*i];pairs[2*kept+1]=pairs[2*i+1];++kept;}*count=kept;
}
// Merge sorted 4096-element runs in one block. Equal left keys precede equal
// right keys: lower_bound for the left run, upper_bound for the right run.
// This assigns every element a distinct destination even for all-equal runs.
__device__ void merge_match_runs(double*values,double*scratch,int n){
 double*source=values;double*target=scratch;
 for(int width=kMatchSortCapacity;width<n;width*=2){
  for(int i=int(threadIdx.x);i<n;i+=kMatchBlockThreads){
   int begin=(i/(2*width))*(2*width),middle=min(begin+width,n),end=min(begin+2*width,n);
   bool left=i<middle;int lo=left?middle:begin,hi=left?end:middle;
   double key=source[i];
   while(lo<hi){int m=lo+(hi-lo)/2;if(left?source[m]<key:source[m]<=key)lo=m+1;else hi=m;}
   int rank=left?(i-begin)+(lo-middle):(i-middle)+(lo-begin);
   target[begin+rank]=key;
  }
  __syncthreads();
  double*swap=source;source=target;target=swap;
 }
 if(source!=values){
  for(int i=int(threadIdx.x);i<n;i+=kMatchBlockThreads)values[i]=source[i];
  __syncthreads();
 }
}
// Nonnegative finite doubles have identical numerical and bitwise key order.
// Each Sn search retains the original scalar expression and branch sequence.
// Scratch is the caller's idle residual buffer; sorted/distances stay intact.
__device__ void median_sn_threshold_block(const double*ratio,int n,double minimum,double sigma,
 double*sorted,double*distances,double*threshold,double*scratch,MatchBlockStorage&storage){
 unsigned long long keys[kMatchBlockItems];
 for(int base=0;base<n;base+=kMatchSortCapacity){
  #pragma unroll
  for(int j=0;j<kMatchBlockItems;++j){int i=base+int(threadIdx.x)*kMatchBlockItems+j;keys[j]=i<n?__double_as_longlong(ratio[i]):~0ULL;}
  MatchRadix(storage.radix).Sort(keys);
  #pragma unroll
  for(int j=0;j<kMatchBlockItems;++j){int i=base+int(threadIdx.x)*kMatchBlockItems+j;if(i<n)sorted[i]=__longlong_as_double(keys[j]);}
  __syncthreads();
 }
 merge_match_runs(sorted,scratch,n);
 if(n>=2){int h=n/2;
  for(int base=0;base<n;base+=kMatchSortCapacity){
   #pragma unroll
   for(int j=0;j<kMatchBlockItems;++j){int i=base+int(threadIdx.x)*kMatchBlockItems+j;
    keys[j]=~0ULL;
    if(i<n){int lo=max(0,i-h),hi=min(i,n-h-1);
     while(lo<hi){int m=lo+(hi-lo)/2;if(sorted[m+h+1]-sorted[i]<=sorted[i]-sorted[m])lo=m+1;else hi=m;}
     double distance=fmax(sorted[i]-sorted[lo],sorted[lo+h]-sorted[i]);keys[j]=__double_as_longlong(distance);
    }
   }
   __syncthreads();
   MatchRadix(storage.radix).Sort(keys);
   #pragma unroll
   for(int j=0;j<kMatchBlockItems;++j){int i=base+int(threadIdx.x)*kMatchBlockItems+j;if(i<n)distances[i]=__longlong_as_double(keys[j]);}
   __syncthreads();
  }
  merge_match_runs(distances,scratch,n);
 }
 if(threadIdx.x==0){
  double median=n&1?sorted[n/2]:(sorted[n/2-1]+sorted[n/2])*.5;
  double sn=0;
  if(n>=2){const double correction[]={0,0,.743,1.851,.954,1.351,.993,1.198,1.005,1.131};double k=n<10?correction[n]:(n&1?double(n)/(double(n)-.9):1.);sn=k*distances[((n+1)/2)-1];}
  double value=median+sn*(sigma*1.1926);*threshold=value>minimum?value:minimum;
 }
 __syncthreads();
}
__global__ __launch_bounds__(kMatchBlockThreads) void filter_matches(int*pairs,int*count,const double*ratio,double minimum,double sigma,double*sorted,double*distances,double*threshold,double*merge_scratch){
 if(blockIdx.x)return;
 __shared__ int input_count;
 if(threadIdx.x==0)input_count=*count;
 __syncthreads();
 int n=input_count;
 if(blockDim.x!=kMatchBlockThreads||n>kMatchBlockCapacity){
  if(threadIdx.x==0){WBPP_REGISTRATION_S9_RECORD(0,n>kMatchBlockCapacity?1:3);filter_matches_serial(pairs,count,ratio,minimum,sigma,sorted,distances,threshold);}return;
 }
 if(n<1){if(threadIdx.x==0){WBPP_REGISTRATION_S9_RECORD(0,0);*threshold=minimum;*count=0;}return;}
 bool invalid=false;
 for(int i=int(threadIdx.x);i<n;i+=kMatchBlockThreads)invalid|=!isfinite(ratio[i])||signbit(ratio[i]);
 if(__syncthreads_or(invalid)){
  if(threadIdx.x==0){WBPP_REGISTRATION_S9_RECORD(0,2);filter_matches_serial(pairs,count,ratio,minimum,sigma,sorted,distances,threshold);}return;
 }
 WBPP_REGISTRATION_S9_RECORD(0,0);
 __shared__ MatchBlockStorage storage;
 median_sn_threshold_block(ratio,n,minimum,sigma,sorted,distances,threshold,merge_scratch,storage);
 __shared__ int offset;
 if(threadIdx.x==0)offset=0;
 __syncthreads();
 for(int base=0;base<n;base+=kMatchSortCapacity){
  int a[kMatchBlockItems],b[kMatchBlockItems],keep[kMatchBlockItems],position[kMatchBlockItems],total;
  #pragma unroll
  for(int j=0;j<kMatchBlockItems;++j){int i=base+int(threadIdx.x)*kMatchBlockItems+j;keep[j]=i<n&&ratio[i]<*threshold;a[j]=i<n?pairs[2*i]:0;b[j]=i<n?pairs[2*i+1]:0;}
  // Load the complete source tile before in-place writes. Destinations <= their
  // source indices, so writes cannot clobber any later tile's unread pairs.
  __syncthreads();
  MatchScan(storage.scan).ExclusiveSum(keep,position,total);
  #pragma unroll
  for(int j=0;j<kMatchBlockItems;++j)if(keep[j]){int dst=offset+position[j];pairs[2*dst]=a[j];pairs[2*dst+1]=b[j];}
  __syncthreads();
  if(threadIdx.x==0)offset+=total;
  __syncthreads();
 }
 if(threadIdx.x==0)*count=offset;
}
// Selectable registration geometry; preserve the original FP64 route.
template<class Real>
__global__ void filter_matches_r(int*pairs,int*count,reg_real::ConstBuffer<Real> ratio,reg_real::Scalar<Real> minimum,reg_real::Scalar<Real> sigma,reg_real::Buffer<Real> sorted,reg_real::Buffer<Real> distances,reg_real::Buffer<Real> threshold){
 if(blockIdx.x||threadIdx.x)return;int n=*count;*threshold=median_sn_threshold_r<Real>(ratio,n,minimum,sigma,sorted,distances);int kept=0;
 for(int i=0;i<n;++i)if(ratio[i]<*threshold){pairs[2*kept]=pairs[2*i];pairs[2*kept+1]=pairs[2*i+1];++kept;}*count=kept;
}

__global__ void fitting_points(const double*ref,const double*working,const int*pairs,const int*count,double*p,double*q){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=*count)return;int r=pairs[2*i],s=pairs[2*i+1];p[2*i]=ref[2*r];p[2*i+1]=ref[2*r+1];q[2*i]=working[2*s];q[2*i+1]=working[2*s+1];}
__global__ void transform_points(const double*H,const double*xy,int n,double*out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;double u,v;native_registration_numeric::project(H,xy[2*i],xy[2*i+1],u,v);out[2*i]=u;out[2*i+1]=v;}
// Selectable registration geometry; preserve the original FP64 route.
template<class Real>
__global__ void transform_points_r(const double*H,const double*xy,int n,double*out){
   using namespace glass_real;int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
   Real x(xy[2*i]),y(xy[2*i+1]);
   Real w=fma_rn(Real(H[6]),x,fma_rn(Real(H[7]),y,Real(H[8]))),iw=div_rn(Real(1),w);
   out[2*i]=to_double(mul_rn(fma_rn(Real(H[0]),x,fma_rn(Real(H[1]),y,Real(H[2]))),iw));
   out[2*i+1]=to_double(mul_rn(fma_rn(Real(H[3]),x,fma_rn(Real(H[4]),y,Real(H[5]))),iw));
  }

__global__ void inverse_matrix(const double*H,double*inv,int*ok){if(blockIdx.x||threadIdx.x)return;*ok=inverse3(H,inv);}
__global__ void subtract_points(const double*a,const double*b,int n,double*out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n*2)out[i]=a[i]-b[i];}
// Selectable registration geometry; preserve the original FP64 route.
template<class Real>
__global__ void subtract_points_r(reg_real::ConstBuffer<Real> a,reg_real::ConstBuffer<Real> b,int n,reg_real::Buffer<Real> out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n*2)out[i]=a[i]-b[i];}

__global__ void correction_score(const double*H,double*score){if(blockIdx.x||threadIdx.x)return;double x=0;for(int i=0;i<9;++i)x+=fabs(H[i]);*score=x-3.;}
// Selectable registration geometry; preserve the original FP64 route.
template<class Real>
__global__ void correction_score_r(reg_real::ConstBuffer<Real> H,reg_real::Buffer<Real> score){if(blockIdx.x||threadIdx.x)return;reg_real::Scalar<Real> x=0;for(int i=0;i<9;++i)x+=reg_real::Math<Real>::abs(H[i]);*score=x-reg_real::Scalar<Real>(3.);}

__global__ void matching_tolerance(const double*bounds,int n,float expansion,int*result){if(blockIdx.x||threadIdx.x)return;double side=CUDART_INF;for(int i=0;i<n;++i){side=fmin(side,fabs(bounds[4*i+2]-bounds[4*i]));side=fmin(side,fabs(bounds[4*i+3]-bounds[4*i+1]));}int base=max(2,int((side-2)*.75));*result=int(float(base)*expansion);}
} // namespace native_distortion_outer
