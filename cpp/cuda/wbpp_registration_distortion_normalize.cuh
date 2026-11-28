// Independently implemented CUDA; native DLLs are development oracles only.
#pragma once
#include "wbpp_registration_precision.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
#ifndef WBPP_REGISTRATION_S9_RECORD
#define WBPP_REGISTRATION_S9_RECORD(operation,route) do {} while (0)
#endif
namespace wbpp_distortion {
constexpr int kNormalizeBlockThreads=1024;
constexpr int kNormalizeBlockItems=4;
constexpr int kNormalizeBlockCapacity=kNormalizeBlockThreads*kNormalizeBlockItems;
using NormalizeRadix=cub::BlockRadixSort<unsigned long long,kNormalizeBlockThreads,kNormalizeBlockItems,int>;
using NormalizeScan=cub::BlockScan<int,kNormalizeBlockThreads>;
using NormalizeReduce=cub::BlockReduce<double,kNormalizeBlockThreads>;
struct NormalizeMaximum {__device__ double operator()(double a,double b)const{return fmax(a,b);}};
union NormalizeBlockStorage {
 NormalizeRadix::TempStorage radix;NormalizeScan::TempStorage scan;
 NormalizeReduce::TempStorage reduce;
 struct {double x[kNormalizeBlockThreads],y[kNormalizeBlockThreads];} tile;
};
struct SplineNodeData {double x,y,z;};
__device__ bool node_less(const SplineNodeData&a,const SplineNodeData&b){return a.x<b.x||(a.x==b.x&&a.y<b.y);}
__device__ void node_swap(SplineNodeData&a,SplineNodeData&b){auto t=a;a=b;b=t;}
__device__ void sort_nodes(SplineNodeData*p,int n){
 if(n<2)return;int stack[64],top=0,l=0,r=n-1;
 for(;;){if(r-l<11){for(int x=l+1;x<=r;++x){auto v=p[x];int j=x-1;while(j>=l&&node_less(v,p[j])){p[j+1]=p[j];--j;}p[j+1]=v;}if(!top)break;r=stack[--top];l=stack[--top];}
  else{int x=l+1,y=r;node_swap(p[x],p[(l+r)>>1]);if(node_less(p[y],p[l]))node_swap(p[l],p[y]);if(node_less(p[y],p[x]))node_swap(p[x],p[y]);if(node_less(p[x],p[l]))node_swap(p[x],p[l]);auto v=p[x];
   for(;;){while(node_less(p[++x],v)){}while(node_less(v,p[--y])){}if(y<x)break;node_swap(p[x],p[y]);}p[l+1]=p[y];p[y]=v;
   if(r-x+1>=y-l){stack[top++]=x;stack[top++]=r;r=y-1;}else{stack[top++]=l;stack[top++]=y-1;l=x;}
  }
 }
}
// One-thread deterministic catalog normalization/sanitization. norm={x0,y0,r0}.
// status 3: fewer than three nodes; 4: insignificant coordinate space;
// status 5: fewer than three distinct normalized nodes.
__device__ void normalize_nodes_serial(const double*x,const double*y,const double*z,int n,
 SplineNodeData*p,double*ox,double*oy,double*oz,double*norm,int*outcount,int*status){
 if(n<3){*status=3;*outcount=0;return;}double sx=0,sy=0;
 for(int i=0;i<n;++i){sx+=x[i];sy+=y[i];}double x0=sx/n,y0=sy/n,r2=0;
 for(int i=0;i<n;++i){double dx=x[i]-x0,dy=y[i]-y0;r2=fmax(r2,dx*dx+dy*dy);}double r=sqrt(r2);
 if(1.+r==1.){*status=4;*outcount=0;return;}r=1./r;norm[0]=x0;norm[1]=y0;norm[2]=r;
 for(int i=0;i<n;++i)p[i]={(x[i]-x0)*r,(y[i]-y0)*r,z[i]};sort_nodes(p,n);int m=0;
 for(int i=0;i<n;++i){if(i+1<n&&fabs(p[i].x-p[i+1].x)<=2.2204460492503131e-16&&fabs(p[i].y-p[i+1].y)<=2.2204460492503131e-16)continue;ox[m]=p[i].x;oy[m]=p[i].y;oz[m++]=p[i].z;}
 *outcount=m;if(m<3)*status=5;
}
// Signed-zero normalization applies only to the sort key, never the record.
__device__ unsigned long long node_order_key(double value){
 unsigned long long bits=value==0?0ULL:static_cast<unsigned long long>(__double_as_longlong(value));
 return bits^((bits>>63)?~0ULL:(1ULL<<63));
}
__global__ __launch_bounds__(kNormalizeBlockThreads) void normalize_nodes(const double*x,const double*y,const double*z,int n,
 SplineNodeData*p,double*ox,double*oy,double*oz,double*norm,int*outcount,int*status){
 if(blockIdx.x)return;
 if(blockDim.x!=kNormalizeBlockThreads){if(threadIdx.x==0){WBPP_REGISTRATION_S9_RECORD(2,4);normalize_nodes_serial(x,y,z,n,p,ox,oy,oz,norm,outcount,status);}return;}
 if(n<3){if(threadIdx.x==0){WBPP_REGISTRATION_S9_RECORD(2,0);*status=3;*outcount=0;}return;}
 bool invalid=false;
 for(int i=int(threadIdx.x);i<n;i+=kNormalizeBlockThreads)invalid|=!isfinite(x[i])||!isfinite(y[i])||!isfinite(z[i]);
 if(__syncthreads_or(invalid)){if(threadIdx.x==0){WBPP_REGISTRATION_S9_RECORD(2,2);normalize_nodes_serial(x,y,z,n,p,ox,oy,oz,norm,outcount,status);}return;}
 __shared__ NormalizeBlockStorage storage;
 __shared__ double x0,y0,r,radius;
 __shared__ int offset;
 double sx=0,sy=0;
 for(int base=0;base<n;){
  int i=base+int(threadIdx.x);
  if(i<n){storage.tile.x[threadIdx.x]=x[i];storage.tile.y[threadIdx.x]=y[i];}
  __syncthreads();
  if(threadIdx.x==0)for(int j=0;j<min(n-base,kNormalizeBlockThreads);++j){sx+=storage.tile.x[j];sy+=storage.tile.y[j];}
  __syncthreads();
  if(n-base<=kNormalizeBlockThreads)break;
  base+=kNormalizeBlockThreads;
 }
 if(threadIdx.x==0){x0=sx/n;y0=sy/n;}
 __syncthreads();
 if(!isfinite(x0)||!isfinite(y0)){if(threadIdx.x==0){WBPP_REGISTRATION_S9_RECORD(2,3);normalize_nodes_serial(x,y,z,n,p,ox,oy,oz,norm,outcount,status);}return;}
 double r2=0;invalid=false;
 for(int i=int(threadIdx.x);i<n;i+=kNormalizeBlockThreads){double dx=x[i]-x0,dy=y[i]-y0,value=dx*dx+dy*dy;r2=fmax(r2,value);invalid|=!isfinite(value);}
 if(__syncthreads_or(invalid)){if(threadIdx.x==0){WBPP_REGISTRATION_S9_RECORD(2,3);normalize_nodes_serial(x,y,z,n,p,ox,oy,oz,norm,outcount,status);}return;}
 double maximum=NormalizeReduce(storage.reduce).Reduce(r2,NormalizeMaximum{});
 if(threadIdx.x==0)radius=sqrt(maximum);
 __syncthreads();
 if(1.+radius==1.){if(threadIdx.x==0){WBPP_REGISTRATION_S9_RECORD(2,0);*status=4;*outcount=0;}return;}
 if(threadIdx.x==0){r=1./radius;norm[0]=x0;norm[1]=y0;norm[2]=r;}
 __syncthreads();
 for(int i=int(threadIdx.x);i<n;i+=kNormalizeBlockThreads)p[i]={(x[i]-x0)*r,(y[i]-y0)*r,z[i]};
 __syncthreads();
 if(n>kNormalizeBlockCapacity){
  // Oversized inputs keep ordered tiled sums and the exact original sorting.
  if(threadIdx.x==0){WBPP_REGISTRATION_S9_RECORD(2,1);sort_nodes(p,n);}
  __syncthreads();
 }else{
  unsigned long long keys[kNormalizeBlockItems];int ids[kNormalizeBlockItems];
  #pragma unroll
  for(int j=0;j<kNormalizeBlockItems;++j){int i=int(threadIdx.x)*kNormalizeBlockItems+j;ids[j]=i;keys[j]=i<n?node_order_key(p[i].y):~0ULL;}
  NormalizeRadix(storage.radix).Sort(keys,ids);
  __syncthreads();
  #pragma unroll
  for(int j=0;j<kNormalizeBlockItems;++j)keys[j]=ids[j]<n?node_order_key(p[ids[j]].x):~0ULL;
  // CUB's stable X sort retains the Y ordering from the preceding pass.
  NormalizeRadix(storage.radix).Sort(keys,ids);
  SplineNodeData values[kNormalizeBlockItems];
  #pragma unroll
  for(int j=0;j<kNormalizeBlockItems;++j)if(ids[j]<n)values[j]=p[ids[j]];
  __syncthreads();
  #pragma unroll
  for(int j=0;j<kNormalizeBlockItems;++j){int i=int(threadIdx.x)*kNormalizeBlockItems+j;if(i<n)p[i]=values[j];}
  __syncthreads();
  bool duplicate=false;
  for(int i=int(threadIdx.x);i+1<n;i+=kNormalizeBlockThreads)duplicate|=p[i].x==p[i+1].x&&p[i].y==p[i+1].y;
  if(__syncthreads_or(duplicate)){
   // The original unstable sort decides which tied Z survives. Start afresh.
   for(int i=int(threadIdx.x);i<n;i+=kNormalizeBlockThreads)p[i]={(x[i]-x0)*r,(y[i]-y0)*r,z[i]};
   __syncthreads();
   if(threadIdx.x==0){WBPP_REGISTRATION_S9_RECORD(2,5);sort_nodes(p,n);}
   __syncthreads();
  }else{WBPP_REGISTRATION_S9_RECORD(2,0);}
 }
 if(threadIdx.x==0)offset=0;
 __syncthreads();
 for(int base=0;base<n;){
  int i=base+int(threadIdx.x),keep=0,position,total;SplineNodeData value{};
  if(i<n){value=p[i];keep=!(i+1<n&&fabs(value.x-p[i+1].x)<=2.2204460492503131e-16&&fabs(value.y-p[i+1].y)<=2.2204460492503131e-16);}
  NormalizeScan(storage.scan).ExclusiveSum(keep,position,total);
  if(keep){int dst=offset+position;ox[dst]=value.x;oy[dst]=value.y;oz[dst]=value.z;}
  __syncthreads();
  if(threadIdx.x==0)offset+=total;
  __syncthreads();
  if(n-base<=kNormalizeBlockThreads)break;
  base+=kNormalizeBlockThreads;
 }
 if(threadIdx.x==0){*outcount=offset;if(offset<3)*status=5;}
}
template<class Real>
__global__ void normalize_nodes_r(const double*x,const double*y,const double*z,int n,
 SplineNodeData*p,double*ox,double*oy,double*oz,double*norm,int*outcount,int*status){
 using namespace glass_real;
 if(n<3){*status=3;*outcount=0;return;}Real sx(0),sy(0);
 for(int i=0;i<n;++i){sx+=Real(x[i]);sy+=Real(y[i]);}Real x0=sx/Real(n),y0=sy/Real(n),r2(0);
 for(int i=0;i<n;++i){Real dx=Real(x[i])-x0,dy=Real(y[i])-y0;r2=max_(r2,dx*dx+dy*dy);}Real r=sqrt_(r2);
 if(Real(1)+r==Real(1)){*status=4;*outcount=0;return;}r=Real(1)/r;
 norm[0]=to_double(x0);norm[1]=to_double(y0);norm[2]=to_double(r);
 for(int i=0;i<n;++i)p[i]={to_double((Real(x[i])-x0)*r),to_double((Real(y[i])-y0)*r),z[i]};
 sort_nodes(p,n);int m=0;
 // Native duplicate tolerance is retained, including its original value.
 for(int i=0;i<n;++i){if(i+1<n&&abs_(Real(p[i].x)-Real(p[i+1].x))<=Real(2.2204460492503131e-16)&&abs_(Real(p[i].y)-Real(p[i+1].y))<=Real(2.2204460492503131e-16))continue;
  ox[m]=p[i].x;oy[m]=p[i].y;oz[m++]=p[i].z;}
 *outcount=m;if(m<3)*status=5;
}
}
