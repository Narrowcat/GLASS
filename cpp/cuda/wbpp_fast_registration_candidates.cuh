#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <math.h>
#include "wbpp_registration_polygon_math.cuh"

// FI uses full-array native nearest-neighbor sorting and its own candidate order.
namespace fi_candidates {
constexpr double kPi=3.141592653589793238462643383279502884;
constexpr double kSqrt2=1.414213562373095048801688724209698079;
template<class T> __device__ __forceinline__ void record_swap(T& a,T& b) {
    T t=a;a=b;b=t;
}
// Faithful nonstable PCL QuickSort at RVA 0x250c40. Equivalent-key permutations
// matter: the source sort must consume the full array left by the reference sort.
// A 64-partition explicit stack covers all positive signed-64-bit array lengths
// because the smaller partition is processed immediately and the larger is pushed.
template<class T,class Less> __device__ void pcl_quicksort(T* a,long long n,Less less) {
    if(n<2) return;
    long long stack_lo[64],stack_hi[64];int depth=0;
    long long lo=0,hi=n-1;
    for(;;) {
        if(hi-lo<11) {
            for(long long i=lo+1;i<=hi;++i) {
                T t=a[i];long long j=i-1;
                while(j>=lo && less(t,a[j])) { a[j+1]=a[j];--j; }
                a[j+1]=t;
            }
            if(depth==0) return;
            --depth;lo=stack_lo[depth];hi=stack_hi[depth];
            continue;
        }
        const long long mid=lo+(hi-lo)/2;
        record_swap(a[lo+1],a[mid]);
        if(less(a[hi],a[lo])) record_swap(a[hi],a[lo]);
        if(less(a[hi],a[lo+1])) record_swap(a[hi],a[lo+1]);
        if(less(a[lo+1],a[lo])) record_swap(a[lo+1],a[lo]);
        const T pivot=a[lo+1];long long i=lo+1,j=hi;
        for(;;) {
            do { ++i; } while(less(a[i],pivot));
            do { --j; } while(less(pivot,a[j]));
            if(j<i) break;
            record_swap(a[i],a[j]);
        }
        a[lo+1]=a[j];a[j]=pivot;
        if(hi-i+1>=j-lo) {
            stack_lo[depth]=i;stack_hi[depth]=hi;++depth;hi=j-1;
        } else {
            stack_lo[depth]=lo;stack_hi[depth]=j-1;++depth;lo=i;
        }
    }
}

struct Neighbor {int id,pad;double distance;};
struct NeighborLess {__device__ bool operator()(const Neighbor&a,const Neighbor&b)const{return a.distance<b.distance;}};
__device__ double pair_distance(const double*p,int a,int b){double x=p[2*a]-p[2*b],y=p[2*a+1]-p[2*b+1];return __dsqrt_rn(__fma_rn(y,y,__dmul_rn(x,x)));}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__device__ reg_real::Scalar<Real> pair_distance_r(const double* p,int a,int b){reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(p))[2*a]-reg_real::Buffer<Real>(const_cast<double*>(p))[2*b],y=reg_real::Buffer<Real>(const_cast<double*>(p))[2*a+1]-reg_real::Buffer<Real>(const_cast<double*>(p))[2*b+1];return reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(y,y,reg_real::Math<Real>::mul(x,x)));}

// FI nearest0xbefe0 sorts ALL n-1 records with PCL's nonstable quicksort.
// scratch Neighbor[n*(n-1)]; out IDs[n*k], k=per+3, per=min(requested,n-4).
__global__ void nearest(const double*p,int n,int k,Neighbor* scratch,int*out){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  Neighbor*a=scratch+(long long)i*(n-1);int z=0;
  for(int j=0;j<n;++j)if(j!=i)a[z++]={j,0,pair_distance(p,i,j)};
  pcl_quicksort(a,n-1,NeighborLess{});
  for(int j=0;j<k;++j)out[(long long)i*k+j]=a[j].id;
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__global__ void nearest_r(const double* p,int n,int k,Neighbor* scratch,int*out){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  Neighbor*a=scratch+(long long)i*(n-1);int z=0;
  for(int j=0;j<n;++j)if(j!=i)a[z++]={j,0,double(pair_distance_r<Real>(p,i,j))};
  pcl_quicksort(a,n-1,NeighborLess{});
  for(int j=0;j<k;++j)out[(long long)i*k+j]=a[j].id;
}

__global__ void polygons(const double* p,int n,int per,int k,const int* nbr,
                         float* desc,int* ids,int* scales) {
  int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n*per)return;
  int anchor=t/per,offset=t%per;int v[5]={anchor,0,0,0,0};
  for(int j=1;j<5;++j)v[j]=nbr[anchor*k+offset+j-1];
  double longest=-1;int ia=0,ib=1;
  for(int a=0;a<4;++a)for(int b=a+1;b<5;++b){
    double d=pair_distance(p,v[a],v[b]);if(d>=longest){longest=d;ia=a;ib=b;}
  }
  int ordered[5]={v[ia],v[ib],0,0,0};int z=2;
  for(int a=0;a<5;++a)if(a!=ia&&a!=ib)ordered[z++]=v[a];
  float h[6];
  if(!(longest>0)){for(int j=0;j<6;++j)h[j]=CUDART_INF_F;}
  else {
    double theta=glass_wbpp_psf_atan2(p[2*ordered[1]+1]-p[2*ordered[0]+1],
                       p[2*ordered[1]]-p[2*ordered[0]])-kPi/4;
    double scale=kSqrt2/longest,meanx=0;
    for(int a=2;a<5;++a){
      double dx=p[2*ordered[a]]-p[2*ordered[0]],dy=p[2*ordered[a]+1]-p[2*ordered[0]+1];
      double angle=glass_wbpp_psf_atan2(dy,dx)-theta,s,c;wbpp_polygon_math::polygon_sincos(angle,s,c);
      double r=scale*pair_distance(p,ordered[a],ordered[0]);
      h[2*(a-2)]=static_cast<float>(c*r);h[2*(a-2)+1]=static_cast<float>(s*r);
      meanx+=h[2*(a-2)];
    }
    if(meanx/3>0.5){int swap=ordered[0];ordered[0]=ordered[1];ordered[1]=swap;
      for(int a=0;a<6;++a)h[a]=1.0f-h[a];}
    // Native selection sort compares only x, keeping existing equal-x order.
    for(int a=0;a<2;++a){int m=a;for(int b=a+1;b<3;++b)if(h[2*b]<h[2*m])m=b;
      if(m!=a){for(int c=0;c<2;++c){float q=h[2*a+c];h[2*a+c]=h[2*m+c];h[2*m+c]=q;}
        int q=ordered[a+2];ordered[a+2]=ordered[m+2];ordered[m+2]=q;}}
  }
  for(int a=0;a<6;++a)desc[6*t+a]=h[a];
  for(int a=0;a<5;++a)ids[5*t+a]=ordered[a];
  scales[t]=__double2int_rn(longest);
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__global__ void polygons_r(const double*  p,int n,int per,int k,const int* nbr,
                         float* desc,int* ids,int* scales) {
  int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n*per)return;
  int anchor=t/per,offset=t%per;int v[5]={anchor,0,0,0,0};
  for(int j=1;j<5;++j)v[j]=nbr[anchor*k+offset+j-1];
  reg_real::Scalar<Real> longest=-1;int ia=0,ib=1;
  for(int a=0;a<4;++a)for(int b=a+1;b<5;++b){
    reg_real::Scalar<Real> d=pair_distance_r<Real>(p,v[a],v[b]);if(d>=longest){longest=d;ia=a;ib=b;}
  }
  int ordered[5]={v[ia],v[ib],0,0,0};int z=2;
  for(int a=0;a<5;++a)if(a!=ia&&a!=ib)ordered[z++]=v[a];
  float h[6];
  if(!(longest>0)){for(int j=0;j<6;++j)h[j]=CUDART_INF_F;}
  else {
    reg_real::Scalar<Real> theta=reg_real::Math<Real>::atan2(reg_real::Buffer<Real>(const_cast<double*>(p))[2*ordered[1]+1]-reg_real::Buffer<Real>(const_cast<double*>(p))[2*ordered[0]+1],
                       reg_real::Buffer<Real>(const_cast<double*>(p))[2*ordered[1]]-reg_real::Buffer<Real>(const_cast<double*>(p))[2*ordered[0]])-kPi/4;
    reg_real::Scalar<Real> scale=kSqrt2/longest,meanx=0;
    for(int a=2;a<5;++a){
      reg_real::Scalar<Real> dx=reg_real::Buffer<Real>(const_cast<double*>(p))[2*ordered[a]]-reg_real::Buffer<Real>(const_cast<double*>(p))[2*ordered[0]],dy=reg_real::Buffer<Real>(const_cast<double*>(p))[2*ordered[a]+1]-reg_real::Buffer<Real>(const_cast<double*>(p))[2*ordered[0]+1];
      reg_real::Scalar<Real> angle=reg_real::Math<Real>::atan2(dy,dx)-theta,s,c;s=reg_real::Math<Real>::sin(angle);c=reg_real::Math<Real>::cos(angle);
      reg_real::Scalar<Real> r=scale*pair_distance_r<Real>(p,ordered[a],ordered[0]);
      h[2*(a-2)]=static_cast<float>(c*r);h[2*(a-2)+1]=static_cast<float>(s*r);
      meanx+=h[2*(a-2)];
    }
    if(meanx/3>reg_real::Scalar<Real>(0.5)){int swap=ordered[0];ordered[0]=ordered[1];ordered[1]=swap;
      for(int a=0;a<6;++a)h[a]=1.0f-h[a];}
    // Native selection sort compares only x, keeping existing equal-x order.
    for(int a=0;a<2;++a){int m=a;for(int b=a+1;b<3;++b)if(h[2*b]<h[2*m])m=b;
      if(m!=a){for(int c=0;c<2;++c){float q=h[2*a+c];h[2*a+c]=h[2*m+c];h[2*m+c]=q;}
        int q=ordered[a+2];ordered[a+2]=ordered[m+2];ordered[m+2]=q;}}
  }
  for(int a=0;a<6;++a)desc[6*t+a]=h[a];
  for(int a=0;a<5;++a)ids[5*t+a]=ordered[a];
  scales[t]=reg_real::Math<Real>::round_int(longest);
}


struct DescriptorLess {
  const int* ids;
  __device__ bool operator()(int a,int b)const{
    for(int j=0;j<5;++j){if(ids[5*a+j]<ids[5*b+j])return true;if(ids[5*a+j]>ids[5*b+j])return false;}return false;
  }
};
__global__ void descriptor_unique(const int* ids,int n,int* order,int* count){
  if(threadIdx.x||blockIdx.x)return;for(int i=0;i<n;++i)order[i]=i;
  pcl_quicksort(order,n,DescriptorLess{ids});int k=0,previous=-1;
  for(int i=0;i<n;++i){int current=order[i];bool same=previous>=0;
    if(same)for(int j=0;j<5;++j)if(ids[5*current+j]!=ids[5*previous+j]){same=false;break;}
    if(!same)order[k++]=current;previous=current;
  }*count=k;
}


// Default optional brightness/scale relations are both disabled.
// Native range bounds are FLOAT32 subtraction/addition in every dimension.
__global__ void vote(const float*r,const int*ri,const int*ro,const int*rn,
                     const float*s,const int*si,const int*so,const int*sn,
                     int nsrc,int*votes,float tolerance=.05f){
  long long total=(long long)*rn * *sn;
  for(long long t=(long long)blockIdx.x*blockDim.x+threadIdx.x;t<total;t+=(long long)gridDim.x*blockDim.x){
    int i=ro[t/ *sn],j=so[t% *sn];bool ok=true;
    for(int k=0;k<6;++k){float lo=__fsub_rn(r[6*i+k],tolerance),hi=__fadd_rn(r[6*i+k],tolerance),v=s[6*j+k];if(!(v>=lo&&v<=hi)){ok=false;break;}}
    if(ok)for(int k=0;k<5;++k)atomicAdd(votes+(long long)ri[5*i+k]*nsrc+si[5*j+k],1);
  }
}
struct VoteRecord {int ref,src,vote;};
struct VoteLess {int side;__device__ bool operator()(const VoteRecord&a,const VoteRecord&b)const{int x=side?a.src:a.ref,y=side?b.src:b.ref;return x==y?a.vote>b.vote:x<y;}};
// FI finalizer0x5eb710 emits reference-ascending 2-int mutual pairs. It does
// NOT have SA's quality sort or second-vote metadata. Exact native tie order
// still requires source sorting the SAME full array left by the reference sort.
// workspace records[nref*nsrc], refBest[nref], srcBest[nsrc], pairs[min(nref,nsrc)*2].
__global__ void finalize(const int*votes,int nr,int ns,VoteRecord*records,int*refBest,int*srcBest,int*pairs,int*count){
  if(blockIdx.x||threadIdx.x)return;int n=0;
  for(int r=0;r<nr;++r){refBest[r]=-1;for(int s=0;s<ns;++s)if(votes[(long long)r*ns+s]>0)records[n++]={r,s,votes[(long long)r*ns+s]};}
  for(int s=0;s<ns;++s)srcBest[s]=-1;
  pcl_quicksort(records,n,VoteLess{0});
  for(int i=0;i<n;++i)if(i==0||records[i].ref!=records[i-1].ref)refBest[records[i].ref]=records[i].src;
  pcl_quicksort(records,n,VoteLess{1});
  for(int i=0;i<n;++i)if(i==0||records[i].src!=records[i-1].src)srcBest[records[i].src]=records[i].ref;
  int out=0;for(int r=0;r<nr;++r){int s=refBest[r];if(s>=0&&srcBest[s]==r){pairs[2*out]=r;pairs[2*out+1]=s;++out;}}
  *count=out;
}
} // namespace fi_candidates
