#include "wbpp_registration.hpp"
#include "wbpp_registration_precision.cuh"
#include "wbpp_psf_atan2.cuh"
#include "wbpp_registration_polygon_math.cuh"
#include "wbpp_psf_sincos.cuh"

#include <cuda_runtime.h>
#include <cuda/barrier>
#include "wbpp_registration_workspace.cuh"
#include "wbpp_measurement_workspace.cuh"
#include <math_constants.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <thrust/functional.h>
#include <thrust/count.h>
#include <thrust/copy.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
constexpr double kSqrt2 = 1.4142135623730950488;
constexpr double kPi = 3.14159265358979323846;

void checked(cudaError_t e) {
  if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
template <typename T> T* ptr(WbppMeasurementVector<T>& v) {
  return thrust::raw_pointer_cast(v.data());
}
__device__ double dist2(const double* p, int i, int j) {
  double x=p[2*i]-p[2*j], y=p[2*i+1]-p[2*j+1]; return x*x+y*y;
}
__device__ void identity(double* H) {
  for(int i=0;i<9;++i) H[i]=(i%4==0)?1:0;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ void identity_r(double*  H) {
  for(int i=0;i<9;++i) reg_real::Buffer<Real>(const_cast<double*>(H))[i]=(i%4==0)?1:0;
}

// Native ImageRegistration-pxm.dll SHA256 bcb1115648b69b3592f3e4abb62cab2095a70b789e4c4759016f22775983b5ae
// Read-only audit output, intended to be copied into production by the owner.
// Tested against actual native ComputeMetrics/Cost on 100 random cases and
// against actual FitSimilarity on 800 cases, including n=2 and reflection.
namespace native_registration_numeric {

__device__ inline void project(const double* H, double x, double y,
                               double& u, double& v) {
  const double w=fma(H[6],x,fma(H[7],y,H[8]));
  const double iw=__ddiv_rn(1.0,w);
  u=__dmul_rn(fma(H[0],x,fma(H[1],y,H[2])),iw);
  v=__dmul_rn(fma(H[3],x,fma(H[4],y,H[5])),iw);
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ inline void project_r(const double*  H, reg_real::Scalar<Real> x, reg_real::Scalar<Real> y,
                               reg_real::Scalar<Real>& u, reg_real::Scalar<Real>& v) {
  const reg_real::Scalar<Real> w=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[6],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[7],y,reg_real::Buffer<Real>(const_cast<double*>(H))[8]));
  const reg_real::Scalar<Real> iw=reg_real::Math<Real>::div(reg_real::Scalar<Real>(1.0),w);
  u=reg_real::Math<Real>::mul(reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[0],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[1],y,reg_real::Buffer<Real>(const_cast<double*>(H))[2])),iw);
  v=reg_real::Math<Real>::mul(reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[3],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[4],y,reg_real::Buffer<Real>(const_cast<double*>(H))[5])),iw);
}


__device__ inline void residual(const double* H,double x,double y,
                               double qx,double qy,double& dx,double& dy) {
  const double w=fma(H[6],x,fma(H[7],y,H[8]));
  const double iw=__ddiv_rn(1.0,w);
  const double nx=fma(H[0],x,fma(H[1],y,H[2]));
  const double ny=fma(H[3],x,fma(H[4],y,H[5]));
  dx=fma(nx,iw,-qx);dy=fma(ny,iw,-qy);
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ inline void residual_r(const double*  H,reg_real::Scalar<Real> x,reg_real::Scalar<Real> y,
                               reg_real::Scalar<Real> qx,reg_real::Scalar<Real> qy,reg_real::Scalar<Real>& dx,reg_real::Scalar<Real>& dy) {
  const reg_real::Scalar<Real> w=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[6],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[7],y,reg_real::Buffer<Real>(const_cast<double*>(H))[8]));
  const reg_real::Scalar<Real> iw=reg_real::Math<Real>::div(reg_real::Scalar<Real>(1.0),w);
  const reg_real::Scalar<Real> nx=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[0],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[1],y,reg_real::Buffer<Real>(const_cast<double*>(H))[2]));
  const reg_real::Scalar<Real> ny=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[3],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[4],y,reg_real::Buffer<Real>(const_cast<double*>(H))[5]));
  dx=reg_real::Math<Real>::fma(nx,iw,-qx);dy=reg_real::Math<Real>::fma(ny,iw,-qy);
}


// Independent Cost (0x51de50), Grow consensus (0x520b43),
// EvaluateLocal support (0x51e4cf), Significance (0x5217b3),
// Uncertainty residual SSR (0x52256f): Y-square fused.
__device__ inline double square_y_fused(double dx,double dy) {
  return fma(dy,dy,__dmul_rn(dx,dx));
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ inline reg_real::Scalar<Real> square_y_fused_r(reg_real::Scalar<Real> dx,reg_real::Scalar<Real> dy) {
  return reg_real::Math<Real>::fma(dy,dy,reg_real::Math<Real>::mul(dx,dx));
}

// Grow's final inline Cost (0x520e83), LocalOptimization inline Cost
// (0x521353), and Search's non-projective inline Cost (0x523d54):
// X-square fused. The out-of-line Cost in projective Search and Refine
// uses square_y_fused instead.
__device__ inline double square_x_fused(double dx,double dy) {
  return fma(dx,dx,__dmul_rn(dy,dy));
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ inline reg_real::Scalar<Real> square_x_fused_r(reg_real::Scalar<Real> dx,reg_real::Scalar<Real> dy) {
  return reg_real::Math<Real>::fma(dx,dx,reg_real::Math<Real>::mul(dy,dy));
}

// Final ComputeMetrics only (0x51aea8..0x51aebb): neither square fused.
__device__ inline double square_metrics(double dx,double dy) {
  return __dadd_rn(__dmul_rn(dx,dx),__dmul_rn(dy,dy));
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ inline reg_real::Scalar<Real> square_metrics_r(reg_real::Scalar<Real> dx,reg_real::Scalar<Real> dy) {
  return reg_real::Math<Real>::add(reg_real::Math<Real>::mul(dx,dx),reg_real::Math<Real>::mul(dy,dy));
}


// Exact n=2 specialization of native FitSimilarity (0x520170).
// Original order is i then j. Inputs must be finite nondegenerate pairs.
__device__ inline bool similarity_from_pair(const double* p,const double* q,
                                           int i,int j,bool reflect,double* M) {
  const int ids[2]={i,j};double sx=0,sy=0,su=0,sv=0;
  for(int k=0;k<2;++k){const int z=ids[k];
    sx=__dadd_rn(sx,p[2*z]);sy=__dadd_rn(sy,p[2*z+1]);
    su=__dadd_rn(su,q[2*z]);sv=__dadd_rn(sv,q[2*z+1]);}
  const double invn=0.5,cx=__dmul_rn(sx,invn),cy=__dmul_rn(sy,invn);
  const double s=reflect?-1.0:1.0;double sxx=0,sa=0,sb=0;
  for(int k=0;k<2;++k){const int z=ids[k];
    const double x=__dsub_rn(p[2*z],cx),y=__dmul_rn(__dsub_rn(p[2*z+1],cy),s);
    const double u=fma(-su,invn,q[2*z]),v=fma(-sv,invn,q[2*z+1]);
    sxx=__dadd_rn(sxx,fma(y,y,__dmul_rn(x,x)));
    sa=__dadd_rn(sa,fma(y,v,__dmul_rn(u,x)));
    sb=__dadd_rn(sb,fma(x,v,-__dmul_rn(u,y)));
  }
  if(sxx==0.0)return false;
  const double invs=__ddiv_rn(1.0,sxx),a=__dmul_rn(invs,sa),b=__dmul_rn(invs,sb);
  M[0]=a;M[1]=-__dmul_rn(b,s);M[3]=b;M[4]=__dmul_rn(a,s);
  M[2]=fma(su,invn,-fma(cy,M[1],__dmul_rn(cx,a)));
  M[5]=fma(sv,invn,-fma(cy,M[4],__dmul_rn(cx,b)));
  M[6]=0;M[7]=0;M[8]=1;
  return true;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ inline bool similarity_from_pair_r(const double*  p,const double*  q,
                                           int i,int j,bool reflect,double*  M) {
  const int ids[2]={i,j};reg_real::Scalar<Real> sx=0,sy=0,su=0,sv=0;
  for(int k=0;k<2;++k){const int z=ids[k];
    sx=reg_real::Math<Real>::add(sx,reg_real::Buffer<Real>(const_cast<double*>(p))[2*z]);sy=reg_real::Math<Real>::add(sy,reg_real::Buffer<Real>(const_cast<double*>(p))[2*z+1]);
    su=reg_real::Math<Real>::add(su,reg_real::Buffer<Real>(const_cast<double*>(q))[2*z]);sv=reg_real::Math<Real>::add(sv,reg_real::Buffer<Real>(const_cast<double*>(q))[2*z+1]);}
  const reg_real::Scalar<Real> invn=reg_real::Scalar<Real>(0.5),cx=reg_real::Math<Real>::mul(sx,invn),cy=reg_real::Math<Real>::mul(sy,invn);
  const reg_real::Scalar<Real> s=reflect?-reg_real::Scalar<Real>(1.0):reg_real::Scalar<Real>(1.0);reg_real::Scalar<Real> sxx=0,sa=0,sb=0;
  for(int k=0;k<2;++k){const int z=ids[k];
    const reg_real::Scalar<Real> x=reg_real::Math<Real>::sub(reg_real::Buffer<Real>(const_cast<double*>(p))[2*z],cx),y=reg_real::Math<Real>::mul(reg_real::Math<Real>::sub(reg_real::Buffer<Real>(const_cast<double*>(p))[2*z+1],cy),s);
    const reg_real::Scalar<Real> u=reg_real::Math<Real>::fma(-su,invn,reg_real::Buffer<Real>(const_cast<double*>(q))[2*z]);const reg_real::Scalar<Real> v=reg_real::Math<Real>::fma(-sv,invn,reg_real::Buffer<Real>(const_cast<double*>(q))[2*z+1]);
    sxx=reg_real::Math<Real>::add(sxx,reg_real::Math<Real>::fma(y,y,reg_real::Math<Real>::mul(x,x)));
    sa=reg_real::Math<Real>::add(sa,reg_real::Math<Real>::fma(y,v,reg_real::Math<Real>::mul(u,x)));
    sb=reg_real::Math<Real>::add(sb,reg_real::Math<Real>::fma(x,v,-reg_real::Math<Real>::mul(u,y)));
  }
  if(sxx==reg_real::Scalar<Real>(0.0))return false;
  const reg_real::Scalar<Real> invs=reg_real::Math<Real>::div(reg_real::Scalar<Real>(1.0),sxx),a=reg_real::Math<Real>::mul(invs,sa),b=reg_real::Math<Real>::mul(invs,sb);
  reg_real::Buffer<Real>(const_cast<double*>(M))[0]=a;reg_real::Buffer<Real>(const_cast<double*>(M))[1]=-reg_real::Math<Real>::mul(b,s);reg_real::Buffer<Real>(const_cast<double*>(M))[3]=b;reg_real::Buffer<Real>(const_cast<double*>(M))[4]=reg_real::Math<Real>::mul(a,s);
  reg_real::Buffer<Real>(const_cast<double*>(M))[2]=reg_real::Math<Real>::fma(su,invn,-reg_real::Math<Real>::fma(cy,reg_real::Buffer<Real>(const_cast<double*>(M))[1],reg_real::Math<Real>::mul(cx,a)));
  reg_real::Buffer<Real>(const_cast<double*>(M))[5]=reg_real::Math<Real>::fma(sv,invn,-reg_real::Math<Real>::fma(cy,reg_real::Buffer<Real>(const_cast<double*>(M))[4],reg_real::Math<Real>::mul(cx,b)));
  reg_real::Buffer<Real>(const_cast<double*>(M))[6]=0;reg_real::Buffer<Real>(const_cast<double*>(M))[7]=0;reg_real::Buffer<Real>(const_cast<double*>(M))[8]=1;
  return true;
}

} // namespace native_registration_numeric

__device__ void transform(const double* H,double x,double y,double& u,double& v) {
  native_registration_numeric::project(H,x,y,u,v);
}
__device__ void fused_residuals(const double* H,const double* p,const double* q,int i,double& dx,double& dy){
  native_registration_numeric::residual(H,p[2*i],p[2*i+1],q[2*i],q[2*i+1],dx,dy);
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ void fused_residuals_r(const double*  H,const double*  p,const double*  q,int i,reg_real::Scalar<Real>& dx,reg_real::Scalar<Real>& dy){
  native_registration_numeric::residual_r<Real>(H,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i],reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1],reg_real::Buffer<Real>(const_cast<double*>(q))[2*i],reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1],dx,dy);
}

__device__ double error2(const double* H,const double* p,const double* q,int i) {
  double dx,dy;fused_residuals(H,p,q,i,dx,dy);return native_registration_numeric::square_y_fused(dx,dy);
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ reg_real::Scalar<Real> error2_r(const double*  H,const double*  p,const double*  q,int i) {
  reg_real::Scalar<Real> dx,dy;fused_residuals_r<Real>(H,p,q,i,dx,dy);return native_registration_numeric::square_y_fused_r<Real>(dx,dy);
}

__device__ double error2_x(const double* H,const double* p,const double* q,int i) {
  double dx,dy;fused_residuals(H,p,q,i,dx,dy);return native_registration_numeric::square_x_fused(dx,dy);
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ reg_real::Scalar<Real> error2_x_r(const double*  H,const double*  p,const double*  q,int i) {
  reg_real::Scalar<Real> dx,dy;fused_residuals_r<Real>(H,p,q,i,dx,dy);return native_registration_numeric::square_x_fused_r<Real>(dx,dy);
}

__device__ double local_distance2(const double* p,int i,int j){
  double dx=p[2*i]-p[2*j],dy=p[2*i+1]-p[2*j+1];return fma(dy,dy,dx*dx);
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ reg_real::Scalar<Real> local_distance2_r(const double*  p,int i,int j){
  reg_real::Scalar<Real> dx=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]-reg_real::Buffer<Real>(const_cast<double*>(p))[2*j],dy=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]-reg_real::Buffer<Real>(const_cast<double*>(p))[2*j+1];return reg_real::Math<Real>::fma(dy,dy,dx*dx);
}


// Binary-audited PolygonStarMatcher::BuilderThread: sliding nearest-neighbor
// windows, rather than arbitrary combinations or triangle descriptors.
__global__ void nearest(const double* p,int n,int k,int* out) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
  double d[203];int id[203];int used=0;
  for(int j=0;j<n;++j)if(i!=j){
    double t=sqrt(dist2(p,i,j));int at=used;
    if(at==k){if(t>=d[k-1])continue;at=k-1;}else ++used;
    while(at>0&&t<d[at-1]){d[at]=d[at-1];id[at]=id[at-1];--at;}
    d[at]=t;id[at]=j;
  }
  for(int j=0;j<k;++j)out[i*k+j]=id[j];
}

__global__ void polygons(const double* p,int n,int per,int k,const int* nbr,
                         float* desc,int* ids,int* scales) {
  int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=n*per)return;
  int anchor=t/per,offset=t%per;int v[5]={anchor,0,0,0,0};
  for(int j=1;j<5;++j)v[j]=nbr[anchor*k+offset+j-1];
  double longest=-1;int ia=0,ib=1;
  for(int a=0;a<4;++a)for(int b=a+1;b<5;++b){
    double d=sqrt(dist2(p,v[a],v[b]));if(d>=longest){longest=d;ia=a;ib=b;}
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
      double r=scale*sqrt(dist2(p,ordered[a],ordered[0]));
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

__global__ void first_coordinates(const float* d,const int* input_order,int n,float* x,int* indices) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){int j=input_order[i];x[i]=d[6*j];indices[i]=j;}
}
__global__ void descriptor_votes(const float* r,const int* ri,const int* rs,const int* rorder,int rd,
                                 const float* s,const int* si,const int* ss,int sd,
                                 const float* sorted_x,const int* order,float tolerance,
                                 bool use_scale,float scale_tolerance,int ns,int* votes) {
  int tid=blockIdx.x*blockDim.x+threadIdx.x;if(tid>=rd)return;int i=rorder[tid];
  float lo=r[6*i]-tolerance,hi=r[6*i]+tolerance;if(!isfinite(lo)||!isfinite(hi))return;
  int a=0,b=sd;while(a<b){int m=(a+b)/2;if(sorted_x[m]<lo)a=m+1;else b=m;}
  for(int k=a;k<sd&&sorted_x[k]<=hi;++k){int j=order[k];bool match=true;
    for(int c=1;c<6;++c)if(s[6*j+c]<r[6*i+c]-tolerance||s[6*j+c]>r[6*i+c]+tolerance){match=false;break;}
    if(!match)continue;
    if(use_scale){int m=max(rs[i],ss[j]);if(m<=0||float(abs(rs[i]-ss[j]))/float(m)>=scale_tolerance)continue;}
    for(int c=0;c<5;++c)atomicAdd(votes+ri[5*i+c]*ns+si[5*j+c],1);
  }
}

// Native ImageRegistration 1706 vote ordering, audited against DLL SHA256
// bcb1115648b69b3592f3e4abb62cab2095a70b789e4c4759016f22775983b5ae.
// Development evidence: audit_vote_order.py, probe_vote_finalizer.py.
// Input is the flattened positive-vote map, initially ref ascending, src ascending.
// Run by one CUDA thread per matching task; all buffers are caller-owned device memory.
namespace native_vote_order {
struct VoteRecord { int ref, src, vote; };
struct MatchRecord { int ref, src, vote, second; };
static_assert(sizeof(VoteRecord)==12, "VoteRecord must be 12 bytes");
static_assert(sizeof(MatchRecord)==16, "MatchRecord must be 16 bytes");
struct VoteLess {
    int side;
    __device__ __forceinline__ bool operator()(const VoteRecord& a,const VoteRecord& b) const {
        const int x=side==0?a.ref:a.src, y=side==0?b.ref:b.src;
        return x!=y ? x<y : a.vote>b.vote;
    }
};
struct MatchLess {
    __device__ __forceinline__ bool operator()(const MatchRecord& a,const MatchRecord& b) const {
        if(a.vote!=b.vote) return a.vote>b.vote;
        // With equal votes, larger (vote-second) means smaller second.
        // Votes originate as positive counts, so the native signed-int subtraction
        // does not overflow for a valid accumulator.
        if(a.second!=b.second) return a.second<b.second;
        return a.ref<b.ref;
    }
};
template<class T> __device__ __forceinline__ void record_swap(T& a,T& b) {
    T t=a;a=b;b=t;
}
// Faithful nonstable PCL QuickSort at RVA 0x250c40. Equivalent-key permutations
// matter: the source sort must consume the full array left by the reference sort.
// A 64-partition explicit stack covers all positive signed-64-bit array lengths
// because the smaller partition is processed immediately and the larger is pushed.
template<class T,class Less> __device__ __noinline__ void pcl_quicksort(T* a,long long n,Less less) {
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
// Scratch sizes: ref_best_src/ref_best_vote/ref_second each n_ref ints;
// src_best_ref n_src ints. Output capacity >= min(n_ref,n_src).
// Preconditions: 0<=ref<n_ref, 0<=src<n_src, unique (ref,src), vote>0.
// Returns match count; records is reordered in place. This does NOT greedily
// fill unused sources or fall back to a reference's second choice.
__device__ int finalize(VoteRecord* records,long long count,int n_ref,int n_src,
                       int* ref_best_src,int* ref_best_vote,int* ref_second,
                       int* src_best_ref,MatchRecord* output) {
    for(int r=0;r<n_ref;++r) { ref_best_src[r]=-1;ref_best_vote[r]=0;ref_second[r]=0; }
    for(int s=0;s<n_src;++s) src_best_ref[s]=-1;
    pcl_quicksort(records,count,VoteLess{0});
    for(long long i=0;i<count;) {
        const VoteRecord first=records[i];long long j=i+1;
        while(j<count && records[j].ref==first.ref) ++j;
        ref_best_src[first.ref]=first.src;
        ref_best_vote[first.ref]=first.vote;
        ref_second[first.ref]=(j-i>=2)?records[i+1].vote:0;
        i=j;
    }
    pcl_quicksort(records,count,VoteLess{1});
    for(long long i=0;i<count;) {
        const VoteRecord first=records[i];long long j=i+1;
        while(j<count && records[j].src==first.src) ++j;
        src_best_ref[first.src]=first.ref;i=j;
    }
    int out_count=0;
    for(int r=0;r<n_ref;++r) {
        const int s=ref_best_src[r];
        if(s>=0 && src_best_ref[s]==r)
            output[out_count++]=MatchRecord{r,s,ref_best_vote[r],ref_second[r]};
    }
    pcl_quicksort(output,(long long)out_count,MatchLess{});
    return out_count;
}
} // namespace native_vote_order
#include "wbpp_registration_quicksort_parallel.cuh"
#include "wbpp_registration_quicksort_cooperative.cuh"
struct DescriptorLess {
  const int* ids;
  __device__ bool operator()(int a,int b)const{
    for(int j=0;j<5;++j){if(ids[5*a+j]<ids[5*b+j])return true;if(ids[5*a+j]>ids[5*b+j])return false;}return false;
  }
};
__global__ void descriptor_unique(const int* ids,int n,int* order,int* count){
  if(threadIdx.x||blockIdx.x)return;for(int i=0;i<n;++i)order[i]=i;
  native_vote_order::pcl_quicksort(order,n,DescriptorLess{ids});int k=0,previous=-1;
  for(int i=0;i<n;++i){int current=order[i];bool same=previous>=0;
    if(same)for(int j=0;j<5;++j)if(ids[5*current+j]!=ids[5*previous+j]){same=false;break;}
    if(!same)order[k++]=current;previous=current;
  }*count=k;
}
__global__ void descriptor_order_initialize(int n,int* order){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)order[i]=i;
}
__global__ void descriptor_unique_finish(const int* ids,int n,int* order,int* count){
  int k=0,previous=-1;
  for(int i=0;i<n;++i){int current=order[i];bool same=previous>=0;
    if(same)for(int j=0;j<5;++j)if(ids[5*current+j]!=ids[5*previous+j]){same=false;break;}
    if(!same)order[k++]=current;previous=current;
  }*count=k;
}
void descriptor_unique_parallel(const int* ids,int n,int* order,int* count){
  if(n<=256){descriptor_unique<<<1,1>>>(ids,n,order,count);return;}
  descriptor_order_initialize<<<(n+127)/128,128>>>(n,order);
  native_vote_order::pcl_quicksort_admitted(order,n,DescriptorLess{ids});
  descriptor_unique_finish<<<1,1>>>(ids,n,order,count);
}

// RANSACNeighborhoods for PI 1.9.5 build 1706.
// Requires native_vote_order::pcl_quicksort from vote_order_device.txt.
// Native constructor RVA 0x51d2f0; Find RVA 0x51e630.
// One CUDA thread per query. scratch has n ints; output has min(k,n-1) ints.
namespace native_ransac_neighborhood {
struct Grid {
    double x0,y0,cell,inv_cell;
    int nx,ny;
    __device__ __forceinline__ int cell_x(double x) const {
        int v=__double2int_rz(__dmul_rn(__dsub_rn(x,x0),inv_cell));
        return v<0?0:(v>=nx?nx-1:v);
    }
    __device__ __forceinline__ int cell_y(double y) const {
        int v=__double2int_rz(__dmul_rn(__dsub_rn(y,y0),inv_cell));
        return v<0?0:(v>=ny?ny-1:v);
    }
};
__device__ Grid make_grid(const double* xy,int n,int k) {
    double x0=xy[0],x1=x0,y0=xy[1],y1=y0;
    for(int i=1;i<n;++i) {
        double x=xy[2LL*i],y=xy[2LL*i+1];
        if(x<x0)x0=x;if(x>x1)x1=x;if(y<y0)y0=y;if(y>y1)y1=y;
    }
    const double w=__dsub_rn(x1,x0),h=__dsub_rn(y1,y0);
    double area=__dmul_rn(w,h);if(area<1.0e-12)area=1.0e-12;
    const int effective=k<n-1?k:n-1;
    double cell=__dsqrt_rn(__ddiv_rn(__dmul_rn(area,(double)(effective>1?effective:1)),(double)n));
    if(cell<1.0e-6)cell=1.0e-6;
    const double inv=__ddiv_rn(1.0,cell);
    int nx=__double2int_rz(__dmul_rn(w,inv))+1;
    int ny=__double2int_rz(__dmul_rn(h,inv))+1;
    if(nx>4096)nx=4096;if(ny>4096)ny=4096;
    return Grid{x0,y0,cell,inv,nx,ny};
}
struct RingLess {
    const double* xy;Grid grid;int cx,cy;
    __device__ __forceinline__ int ring(int i) const {
        int dx=grid.cell_x(xy[2LL*i])-cx,dy=grid.cell_y(xy[2LL*i+1])-cy;
        if(dx<0)dx=-dx;if(dy<0)dy=-dy;return dx>dy?dx:dy;
    }
    __device__ __forceinline__ bool operator()(int a,int b) const {
        int ax=grid.cell_x(xy[2LL*a]),ay=grid.cell_y(xy[2LL*a+1]);
        int bx=grid.cell_x(xy[2LL*b]),by=grid.cell_y(xy[2LL*b+1]);
        int adx=ax-cx,ady=ay-cy,bdx=bx-cx,bdy=by-cy;
        if(adx<0)adx=-adx;if(ady<0)ady=-ady;if(bdx<0)bdx=-bdx;if(bdy<0)bdy=-bdy;
        const int ar=adx>ady?adx:ady,br=bdx>bdy?bdx:bdy;
        if(ar!=br)return ar<br;if(ay!=by)return ay<by;if(ax!=bx)return ax<bx;
        return a<b;
    }
};
struct DistanceLess {
    const double* xy;double qx,qy;
    __device__ __forceinline__ double distance(int a) const {
        double dx=__dsub_rn(qx,xy[2LL*a]),dy=__dsub_rn(qy,xy[2LL*a+1]);
        // RVA 0x51eaa4 vmulsd dx*dx; 0x51eaa8 vfmadd231sd dy*dy+previous.
        return __fma_rn(dy,dy,__dmul_rn(dx,dx));
    }
    __device__ __forceinline__ bool operator()(int a,int b) const {
        return distance(a)<distance(b); // Deliberately no index tie-break.
    }
};
// points are finite; native PCL TruncInt preconditions apply to grid ratios.
// Return -1 for an invalid native grid dimension, otherwise number of neighbors.
__device__ __noinline__ int find(const double* xy,int n,int query,int k,int* scratch,int* output) {
    if(n<=1 || k<=0)return 0;
    k=k<n-1?k:n-1;
    Grid g=make_grid(xy,n,k);if(g.nx<=0 || g.ny<=0)return -1;
    RingLess ring_less{xy,g,g.cell_x(xy[2LL*query]),g.cell_y(xy[2LL*query+1])};
    int count=0;for(int j=0;j<n;++j)if(j!=query)scratch[count++]=j;
    // This unique-key sort exactly reproduces ring -> y -> x -> cell insertion
    // order without allocating or visiting empty grid cells.
    native_vote_order::pcl_quicksort(scratch,(long long)count,ring_less);
    // Actual source increments extra and stops when ++extra>1: TWO extra rings.
    const int stop_ring=ring_less.ring(scratch[k-1])+2;
    int candidates=k;while(candidates<count && ring_less.ring(scratch[candidates])<=stop_ring)++candidates;
    native_vote_order::pcl_quicksort(scratch,(long long)candidates,DistanceLess{xy,xy[2LL*query],xy[2LL*query+1]});
    for(int j=0;j<k;++j)output[j]=scratch[j];
    return k;
}
} // namespace native_ransac_neighborhood

struct PositiveVote {
  const int* votes;
  __device__ bool operator()(int i) const { return votes[i]>0; }
};
__global__ void vote_records(const int* votes,const int* indices,int count,int ns,native_vote_order::VoteRecord* records){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count){int flat=indices[i];records[i]={flat/ns,flat%ns,votes[flat]};}
}
__global__ void resolve_votes(native_vote_order::VoteRecord* records,int count,int nr,int ns,int* scratch,int* output,int* nout){
  if(threadIdx.x||blockIdx.x)return;
  *nout=native_vote_order::finalize(records,count,nr,ns,scratch,scratch+nr,scratch+2*nr,scratch+3*nr,
                                     reinterpret_cast<native_vote_order::MatchRecord*>(output));
}
__global__ void initialize_vote_choices(int nr,int ns,int* scratch){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<nr){scratch[i]=-1;scratch[nr+i]=0;scratch[2*nr+i]=0;}
  if(i<ns)scratch[3*nr+i]=-1;
}
__global__ void vote_reference_choices(const native_vote_order::VoteRecord* records,int count,int nr,int* scratch){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  const auto first=records[i];if(i&&records[i-1].ref==first.ref)return;
  scratch[first.ref]=first.src;scratch[nr+first.ref]=first.vote;
  scratch[2*nr+first.ref]=(i+1<count&&records[i+1].ref==first.ref)?records[i+1].vote:0;
}
__global__ void vote_source_choices(const native_vote_order::VoteRecord* records,int count,int nr,int* scratch){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  const auto first=records[i];if(!i||records[i-1].src!=first.src)scratch[3*nr+first.src]=first.ref;
}
__global__ void emit_vote_matches(int nr,const int* scratch,int* output,int* nout){
  auto* matches=reinterpret_cast<native_vote_order::MatchRecord*>(output);int count=0;
  for(int r=0;r<nr;++r){int s=scratch[r];if(s>=0&&scratch[3*nr+s]==r)
    matches[count++]={r,s,scratch[nr+r],scratch[2*nr+r]};}
  native_vote_order::pcl_quicksort(matches,count,native_vote_order::MatchLess{});*nout=count;
}
void resolve_votes_parallel(native_vote_order::VoteRecord* records,int count,int nr,int ns,int* scratch,int* output,int* nout){
  if(count<=256){resolve_votes<<<1,1>>>(records,count,nr,ns,scratch,output,nout);return;}
  initialize_vote_choices<<<(std::max(nr,ns)+127)/128,128>>>(nr,ns,scratch);
  native_vote_order::pcl_quicksort_admitted(records,count,native_vote_order::VoteLess{0});
  vote_reference_choices<<<(count+127)/128,128>>>(records,count,nr,scratch);
  native_vote_order::pcl_quicksort_admitted(records,count,native_vote_order::VoteLess{1});
  vote_source_choices<<<(count+127)/128,128>>>(records,count,nr,scratch);
  emit_vote_matches<<<1,1>>>(nr,scratch,output,nout);
}
// ImageRegistration 1.5.4.0 triangle branch; compile --fmad=false.
// Caller owns all memory. No allocation, host numerical solver, or recursion.
namespace native_triangles {
struct Descriptor {
    double r[2]; int ids[3]; int perimeter; unsigned flags, padding;
};
static_assert(sizeof(Descriptor)==40,"descriptor ABI");
struct Neighbor { int id, padding; double distance; };
struct Edge { int a,b; double d; };
__device__ __forceinline__ double distance(const double* xy,int a,int b) {
    // Base StarMatcher::Match RVA 0x82eb9f..0x82ebc0.
    double dx=xy[2*b]-xy[2*a],dy=xy[2*b+1]-xy[2*a+1];
    return __dsqrt_rn(__fma_rn(dy,dy,__dmul_rn(dx,dx)));
}
__host__ __device__ inline int per_star(int n,int requested) {
    return n<3?0:((n-1)/2<requested?(n-1)/2:requested);
}
__device__ __forceinline__ void edge_swap(Edge& a,Edge& b) {Edge t=a;a=b;b=t;}
__device__ __forceinline__ int intersection(const Edge& a,const Edge& b) {
    return a.a==b.a || a.a==b.b ? a.a : a.b;
}
// Raw output order is anchor ascending then disjoint nearest-neighbor pairs.
// scratch has n*(2*effective_per) Neighbor entries; output n*effective_per.
__global__ void build_raw(const double* xy,const float* flux,int n,int requested,
                          bool brightness,bool scale,Neighbor* scratch,Descriptor* out) {
    int anchor=blockIdx.x*blockDim.x+threadIdx.x,per=per_star(n,requested);
    if(anchor>=n || per==0)return;
    int k=2*per,have=0;Neighbor* neighbors=scratch+(long long)anchor*k;
    for(int j=0;j<n;++j)if(j!=anchor) {
        double d=distance(xy,anchor,j);int pos;
        if(have<k)pos=have++;
        else {if(d>=neighbors[k-1].distance)continue;pos=k-1;}
        while(pos>0 && !(d>=neighbors[pos-1].distance)) {neighbors[pos]=neighbors[pos-1];--pos;}
        neighbors[pos]=Neighbor{j,0,d};
    }
    for(int j=0;j<per;++j) {
        int b=neighbors[2*j].id,c=neighbors[2*j+1].id;
        Edge e0{anchor,b,neighbors[2*j].distance},e1{b,c,distance(xy,b,c)},e2{c,anchor,neighbors[2*j+1].distance};
        // Strict descending three-edge sort, equal lengths retain edge order.
        if(!(e0.d>=e1.d))edge_swap(e0,e1);
        if(!(e0.d>=e2.d))edge_swap(e0,e2);
        if(!(e1.d>=e2.d))edge_swap(e1,e2);
        Descriptor d{};
        d.ids[0]=intersection(e0,e2);d.ids[1]=intersection(e0,e1);d.ids[2]=intersection(e1,e2);
        d.r[0]=__ddiv_rn(e1.d,e0.d);d.r[1]=__ddiv_rn(e2.d,e1.d);
        if(scale)d.perimeter=__double2int_rn(__dadd_rn(__dadd_rn(e0.d,e1.d),e2.d))&0x3fffffff;
        if(brightness)d.flags=(flux[d.ids[1]]>flux[d.ids[0]]?1u:0u)|(flux[d.ids[2]]>flux[d.ids[1]]?2u:0u);
        out[(long long)anchor*per+j]=d;
    }
}
struct IndexLess {
    __device__ __forceinline__ bool operator()(const Descriptor& a,const Descriptor& b)const {
        for(int i=0;i<3;++i)if(a.ids[i]!=b.ids[i])return a.ids[i]<b.ids[i];
        return false;
    }
};
// Same PCL nonstable permutation as native pointer sort RVA 0x251b00;
// retain first ordered-index triple, not unordered three-star set.
__global__ void sort_unique(Descriptor* records,long long count,int* unique_count) {
    if(blockIdx.x || threadIdx.x)return;
    native_vote_order::pcl_quicksort(records,count,IndexLess{});
    int out=0;
    for(long long i=0;i<count;++i) {
        if(out && records[i].ids[0]==records[out-1].ids[0] && records[i].ids[1]==records[out-1].ids[1] && records[i].ids[2]==records[out-1].ids[2])continue;
        records[out++]=records[i];
    }
    *unique_count=out;
}
__device__ __forceinline__ bool accepts(const Descriptor& r,const Descriptor& s,
                                      bool brightness,bool scale,float scale_tolerance,
                                      float tolerance=0.003f) {
    const double t=(double)tolerance;
    // Native quad-tree inclusive component bounds (not Euclidean distance).
    if(!(s.r[0]>=r.r[0]-t && s.r[0]<=r.r[0]+t && s.r[1]>=r.r[1]-t && s.r[1]<=r.r[1]+t))return false;
    if(brightness && ((r.flags^s.flags)&3))return false;
    if(scale) {
        unsigned a=(unsigned)r.perimeter&0x3fffffffu,b=(unsigned)s.perimeter&0x3fffffffu;
        float delta=(float)(a>b?a-b:b-a),denom=(float)(a>b?a:b);
        float ratio=__fdiv_rn(delta,denom);
        // Native JAE rejects >= only; 0/0 NaN proceeds to vote.
        if(ratio>=scale_tolerance)return false;
    }
    return true;
}
// dense_votes must be zeroed before launch; shape [nref,nsource].
// Counts remain device-side, so build/sort/vote need no CPU synchronization.
__global__ void accumulate(const Descriptor* ref,const int* nr,const Descriptor* src,const int* ns,
                           int nsource,bool brightness,bool scale,float scale_tolerance,
                           int* dense_votes,float tolerance=0.003f) {
    long long total=(long long)*nr * *ns;
    for(long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;i<total;i+=(long long)gridDim.x*blockDim.x) {
        const Descriptor& r=ref[i/ *ns];const Descriptor& s=src[i% *ns];
        if(accepts(r,s,brightness,scale,scale_tolerance,tolerance))
            for(int j=0;j<3;++j)atomicAdd(dense_votes+(long long)r.ids[j]*nsource+s.ids[j],1);
    }
}
#include "wbpp_registration_triangles_precision.cuh"
} // namespace native_triangles

__global__ void gather_pairs(const double* r,const double* s,const int* records,const int* count,
                             int* pairs,int* quality,double* p,double* q){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=*count)return;int a=records[4*i],b=records[4*i+1];
  pairs[2*i]=a;pairs[2*i+1]=b;quality[i]=records[4*i+2];
  for(int c=0;c<2;++c){p[2*i+c]=r[2*a+c];q[2*i+c]=s[2*b+c];}
}

// Golub-Reinsch decomposition with the same scaled norm and convergence tests
// as the installed PCL Algebra.cpp. The fixed nine-column implementation owns
// no host state and also computes U, because the QR recurrence requires it.
__device__ double stable_hypot(double a,double b){
  a=fabs(a);b=fabs(b);if(a>b){double r=b/a;return a*sqrt(fma(r,r,1.0));}
  if(b==0)return 0;double r=a/b;return b*sqrt(fma(r,r,1.0));
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ reg_real::Scalar<Real> stable_hypot_r(reg_real::Scalar<Real> a,reg_real::Scalar<Real> b){
  a=reg_real::Math<Real>::abs(a);b=reg_real::Math<Real>::abs(b);if(a>b){reg_real::Scalar<Real> r=b/a;return a*reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(r,r,reg_real::Scalar<Real>(1.0)));}
  if(b==0)return 0;reg_real::Scalar<Real> r=a/b;return b*reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(r,r,reg_real::Scalar<Real>(1.0)));
}

__device__ __noinline__ bool bidiagonal_svd(double* a,double* w,double* v){
  double rv[9]={0},g=0,scale=0,anorm=0;int l=0;
  for(int i=0;i<9;++i){l=i+1;rv[i]=scale*g;g=scale=0;double sum=0;
    for(int k=i;k<9;++k)scale+=fabs(a[9*k+i]);
    if(scale!=0){for(int k=i;k<9;++k){a[9*k+i]*=(1.0/scale);sum+=a[9*k+i]*a[9*k+i];}
      double f=a[9*i+i];g=f>=0?-sqrt(sum):sqrt(sum);double h=fma(f,g,-sum);a[9*i+i]=f-g;
      for(int j=l;j<9;++j){sum=0;for(int k=i;k<9;++k)sum+=a[9*k+i]*a[9*k+j];f=sum*(1.0/h);
        for(int k=i;k<9;++k)a[9*k+j]=fma(f,a[9*k+i],a[9*k+j]);}
      for(int k=i;k<9;++k)a[9*k+i]*=scale;}
    w[i]=scale*g;g=scale=sum=0;
    if(i!=8){if(i==0){double t[8];for(int k=0;k<8;++k)t[k]=fabs(a[k+1]);scale=((t[0]+t[4])+(t[1]+t[5]))+((t[2]+t[6])+(t[3]+t[7]));}else for(int k=l;k<9;++k)scale+=fabs(a[9*i+k]);
      if(scale!=0){if(i==0){double t[8];for(int k=0;k<8;++k){a[k+1]/=scale;t[k]=a[k+1]*a[k+1];}sum=((t[0]+t[4])+(t[1]+t[5]))+((t[2]+t[6])+(t[3]+t[7]));}else for(int k=l;k<9;++k){a[9*i+k]*=(1.0/scale);sum+=a[9*i+k]*a[9*i+k];}
        double f=a[9*i+l];g=f>=0?-sqrt(sum):sqrt(sum);double h=fma(f,g,-sum);a[9*i+l]=f-g;
        for(int k=l;k<9;++k)rv[k]=a[9*i+k]*(1.0/h);
        for(int j=l;j<9;++j){sum=0;if(i==0){double t[8];for(int k=0;k<8;++k)t[k]=a[9*j+k+1]*a[k+1];sum=((t[0]+t[4])+(t[1]+t[5]))+((t[2]+t[6])+(t[3]+t[7]));}else for(int k=l;k<9;++k)sum+=a[9*j+k]*a[9*i+k];for(int k=l;k<9;++k)a[9*j+k]+=sum*rv[k];}
        for(int k=l;k<9;++k)a[9*i+k]*=scale;}}
    anorm=fmax(anorm,fabs(w[i])+fabs(rv[i]));}
  for(int i=8;i>=0;--i){if(i<8){if(g!=0){for(int j=l;j<9;++j)v[9*j+i]=a[9*i+j]/(a[9*i+l]*g);
          for(int j=l;j<9;++j){double sum=0;for(int k=l;k<9;++k)sum+=a[9*i+k]*v[9*k+j];for(int k=l;k<9;++k)v[9*k+j]=fma(sum,v[9*k+i],v[9*k+j]);}}
      for(int j=l;j<9;++j)v[9*i+j]=v[9*j+i]=0;}
    v[9*i+i]=1;g=rv[i];l=i;}
  for(int i=8;i>=0;--i){l=i+1;g=w[i];for(int j=l;j<9;++j)a[9*i+j]=0;
    if(g!=0){g=1/g;for(int j=l;j<9;++j){double sum=0;for(int k=l;k<9;++k)sum+=a[9*k+i]*a[9*k+j];double f=(sum/a[9*i+i])*g;
        for(int k=i;k<9;++k)a[9*k+j]=fma(f,a[9*k+i],a[9*k+j]);}for(int j=i;j<9;++j)a[9*j+i]*=g;}
    else for(int j=i;j<9;++j)a[9*j+i]=0;++a[9*i+i];}
  for(int k=8;k>=0;--k)for(int it=1;it<=30;++it){bool flag=true;int nm=0;
    for(l=k;l>=0;--l){nm=l-1;if(fabs(rv[l])+anorm==anorm){flag=false;break;}if(nm>=0&&fabs(w[nm])+anorm==anorm)break;}
    if(l<0)return false;
    if(flag){double c=0,s=1;for(int i=l;i<=k;++i){double f=s*rv[i];rv[i]=c*rv[i];if(fabs(f)+anorm==anorm)break;
        g=w[i];double h=stable_hypot(f,g);w[i]=h;h=1/h;c=g*h;s=-f*h;
        for(int j=0;j<9;++j){double y=a[9*j+nm],z=a[9*j+i];a[9*j+nm]=fma(y,c,z*s);a[9*j+i]=fma(z,c,-y*s);}}}
    double z=w[k];if(l==k){if(z<0){w[k]=-z;for(int j=0;j<9;++j)v[9*j+k]=-v[9*j+k];}break;}
    if(it==30)return false;
    double x=w[l];nm=k-1;double y=w[nm];g=rv[nm];double h=rv[k];double f=fma(g-h,g+h,(y-z)*(y+z))/(2*h*y);
    g=fabs(f)>1?stable_hypot(f,1):sqrt(1+f*f);f=fma(h,(y/(f+(f>=0?fabs(g):-fabs(g))))-h,(x-z)*(x+z))/x;
    double c=1,s=1;
    for(int j=l;j<=nm;++j){int i=j+1;g=rv[i];y=w[i];h=s*g;g=c*g;z=stable_hypot(f,h);rv[j]=z;double iz=1.0/z;c=f*iz;s=h*iz;
      f=fma(x,c,g*s);g=fma(g,c,-x*s);h=y*s;y*=c;
      for(int jj=0;jj<9;++jj){x=v[9*jj+j];z=v[9*jj+i];v[9*jj+j]=fma(x,c,z*s);v[9*jj+i]=fma(z,c,-x*s);}
      z=stable_hypot(f,h);w[j]=z;if(z!=0){z=1/z;c=f*z;s=h*z;}f=fma(s,y,c*g);x=fma(c,y,-s*g);
      for(int jj=0;jj<9;++jj){y=a[9*jj+j];z=a[9*jj+i];a[9*jj+j]=fma(y,c,z*s);a[9*jj+i]=fma(z,c,-y*s);}}
    rv[l]=0;rv[k]=f;w[k]=x;}
  return true;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ __noinline__ bool bidiagonal_svd_r(double*  a,double*  w,double*  v){
  double rv[9]={double(0)};reg_real::Scalar<Real> g=0;reg_real::Scalar<Real> scale=0;reg_real::Scalar<Real> anorm=0;int l=0;
  for(int i=0;i<9;++i){l=i+1;reg_real::Buffer<Real>(const_cast<double*>(rv))[i]=scale*g;g=scale=0;reg_real::Scalar<Real> sum=0;
    for(int k=i;k<9;++k)scale+=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]);
    if(scale!=0){for(int k=i;k<9;++k){reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]*=(reg_real::Scalar<Real>(1.0)/scale);sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]*reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i];}
      reg_real::Scalar<Real> f=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+i];g=f>=0?-reg_real::Math<Real>::sqrt(sum):reg_real::Math<Real>::sqrt(sum);reg_real::Scalar<Real> h=reg_real::Math<Real>::fma(f,g,-sum);reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+i]=f-g;
      for(int j=l;j<9;++j){sum=0;for(int k=i;k<9;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]*reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j];f=sum*(reg_real::Scalar<Real>(1.0)/h);
        for(int k=i;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j]=reg_real::Math<Real>::fma(f,reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i],reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j]);}
      for(int k=i;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]*=scale;}
    reg_real::Buffer<Real>(const_cast<double*>(w))[i]=scale*g;g=scale=sum=0;
    if(i!=8){if(i==0){double t[8];for(int k=0;k<8;++k)reg_real::Buffer<Real>(const_cast<double*>(t))[k]=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(a))[k+1]);scale=((reg_real::Buffer<Real>(const_cast<double*>(t))[0]+reg_real::Buffer<Real>(const_cast<double*>(t))[4])+(reg_real::Buffer<Real>(const_cast<double*>(t))[1]+reg_real::Buffer<Real>(const_cast<double*>(t))[5]))+((reg_real::Buffer<Real>(const_cast<double*>(t))[2]+reg_real::Buffer<Real>(const_cast<double*>(t))[6])+(reg_real::Buffer<Real>(const_cast<double*>(t))[3]+reg_real::Buffer<Real>(const_cast<double*>(t))[7]));}else for(int k=l;k<9;++k)scale+=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]);
      if(scale!=0){if(i==0){double t[8];for(int k=0;k<8;++k){reg_real::Buffer<Real>(const_cast<double*>(a))[k+1]/=scale;reg_real::Buffer<Real>(const_cast<double*>(t))[k]=reg_real::Buffer<Real>(const_cast<double*>(a))[k+1]*reg_real::Buffer<Real>(const_cast<double*>(a))[k+1];}sum=((reg_real::Buffer<Real>(const_cast<double*>(t))[0]+reg_real::Buffer<Real>(const_cast<double*>(t))[4])+(reg_real::Buffer<Real>(const_cast<double*>(t))[1]+reg_real::Buffer<Real>(const_cast<double*>(t))[5]))+((reg_real::Buffer<Real>(const_cast<double*>(t))[2]+reg_real::Buffer<Real>(const_cast<double*>(t))[6])+(reg_real::Buffer<Real>(const_cast<double*>(t))[3]+reg_real::Buffer<Real>(const_cast<double*>(t))[7]));}else for(int k=l;k<9;++k){reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]*=(reg_real::Scalar<Real>(1.0)/scale);sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]*reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k];}
        reg_real::Scalar<Real> f=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+l];g=f>=0?-reg_real::Math<Real>::sqrt(sum):reg_real::Math<Real>::sqrt(sum);reg_real::Scalar<Real> h=reg_real::Math<Real>::fma(f,g,-sum);reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+l]=f-g;
        for(int k=l;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(rv))[k]=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]*(reg_real::Scalar<Real>(1.0)/h);
        for(int j=l;j<9;++j){sum=0;if(i==0){double t[8];for(int k=0;k<8;++k)reg_real::Buffer<Real>(const_cast<double*>(t))[k]=reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+k+1]*reg_real::Buffer<Real>(const_cast<double*>(a))[k+1];sum=((reg_real::Buffer<Real>(const_cast<double*>(t))[0]+reg_real::Buffer<Real>(const_cast<double*>(t))[4])+(reg_real::Buffer<Real>(const_cast<double*>(t))[1]+reg_real::Buffer<Real>(const_cast<double*>(t))[5]))+((reg_real::Buffer<Real>(const_cast<double*>(t))[2]+reg_real::Buffer<Real>(const_cast<double*>(t))[6])+(reg_real::Buffer<Real>(const_cast<double*>(t))[3]+reg_real::Buffer<Real>(const_cast<double*>(t))[7]));}else for(int k=l;k<9;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+k]*reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k];for(int k=l;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+k]+=sum*reg_real::Buffer<Real>(const_cast<double*>(rv))[k];}
        for(int k=l;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]*=scale;}}
    anorm=reg_real::Math<Real>::max(anorm,reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(w))[i])+reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(rv))[i]));}
  for(int i=8;i>=0;--i){if(i<8){if(g!=0){for(int j=l;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(v))[9*j+i]=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+j]/(reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+l]*g);
          for(int j=l;j<9;++j){reg_real::Scalar<Real> sum=0;for(int k=l;k<9;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+k]*reg_real::Buffer<Real>(const_cast<double*>(v))[9*k+j];for(int k=l;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(v))[9*k+j]=reg_real::Math<Real>::fma(sum,reg_real::Buffer<Real>(const_cast<double*>(v))[9*k+i],reg_real::Buffer<Real>(const_cast<double*>(v))[9*k+j]);}}
      for(int j=l;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(v))[9*i+j]=reg_real::Buffer<Real>(const_cast<double*>(v))[9*j+i]=0;}
    reg_real::Buffer<Real>(const_cast<double*>(v))[9*i+i]=1;g=reg_real::Buffer<Real>(const_cast<double*>(rv))[i];l=i;}
  for(int i=8;i>=0;--i){l=i+1;g=reg_real::Buffer<Real>(const_cast<double*>(w))[i];for(int j=l;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+j]=0;
    if(g!=0){g=1/g;for(int j=l;j<9;++j){reg_real::Scalar<Real> sum=0;for(int k=l;k<9;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i]*reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j];reg_real::Scalar<Real> f=(sum/reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+i])*g;
        for(int k=i;k<9;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j]=reg_real::Math<Real>::fma(f,reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+i],reg_real::Buffer<Real>(const_cast<double*>(a))[9*k+j]);}for(int j=i;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+i]*=g;}
    else for(int j=i;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+i]=0;++reg_real::Buffer<Real>(const_cast<double*>(a))[9*i+i];}
  for(int k=8;k>=0;--k)for(int it=1;it<=30;++it){bool flag=true;int nm=0;
    for(l=k;l>=0;--l){nm=l-1;if(reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(rv))[l])+anorm==anorm){flag=false;break;}if(nm>=0&&reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(w))[nm])+anorm==anorm)break;}
    if(l<0)return false;
    if(flag){reg_real::Scalar<Real> c=0,s=1;for(int i=l;i<=k;++i){reg_real::Scalar<Real> f=s*reg_real::Buffer<Real>(const_cast<double*>(rv))[i];reg_real::Buffer<Real>(const_cast<double*>(rv))[i]=c*reg_real::Buffer<Real>(const_cast<double*>(rv))[i];if(reg_real::Math<Real>::abs(f)+anorm==anorm)break;
        g=reg_real::Buffer<Real>(const_cast<double*>(w))[i];reg_real::Scalar<Real> h=stable_hypot_r<Real>(f,g);reg_real::Buffer<Real>(const_cast<double*>(w))[i]=h;h=1/h;c=g*h;s=-f*h;
        for(int j=0;j<9;++j){reg_real::Scalar<Real> y=reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+nm],z=reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+i];reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+nm]=reg_real::Math<Real>::fma(y,c,z*s);reg_real::Buffer<Real>(const_cast<double*>(a))[9*j+i]=reg_real::Math<Real>::fma(z,c,-y*s);}}}
    reg_real::Scalar<Real> z=reg_real::Buffer<Real>(const_cast<double*>(w))[k];if(l==k){if(z<0){reg_real::Buffer<Real>(const_cast<double*>(w))[k]=-z;for(int j=0;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(v))[9*j+k]=-reg_real::Buffer<Real>(const_cast<double*>(v))[9*j+k];}break;}
    if(it==30)return false;
    reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(w))[l];nm=k-1;reg_real::Scalar<Real> y=reg_real::Buffer<Real>(const_cast<double*>(w))[nm];g=reg_real::Buffer<Real>(const_cast<double*>(rv))[nm];reg_real::Scalar<Real> h=reg_real::Buffer<Real>(const_cast<double*>(rv))[k];reg_real::Scalar<Real> f=reg_real::Math<Real>::fma(g-h,g+h,(y-z)*(y+z))/(2*h*y);
    g=reg_real::Math<Real>::abs(f)>1?stable_hypot_r<Real>(f,1):reg_real::Math<Real>::sqrt(1+f*f);f=reg_real::Math<Real>::fma(h,(y/(f+(f>=0?reg_real::Math<Real>::abs(g):-reg_real::Math<Real>::abs(g))))-h,(x-z)*(x+z))/x;
    reg_real::Scalar<Real> c=1,s=1;
    for(int j=l;j<=nm;++j){int i=j+1;g=reg_real::Buffer<Real>(const_cast<double*>(rv))[i];y=reg_real::Buffer<Real>(const_cast<double*>(w))[i];h=s*g;g=c*g;z=stable_hypot_r<Real>(f,h);reg_real::Buffer<Real>(const_cast<double*>(rv))[j]=z;reg_real::Scalar<Real> iz=reg_real::Scalar<Real>(1.0)/z;c=f*iz;s=h*iz;
      f=reg_real::Math<Real>::fma(x,c,g*s);g=reg_real::Math<Real>::fma(g,c,-x*s);h=y*s;y*=c;
      for(int jj=0;jj<9;++jj){x=reg_real::Buffer<Real>(const_cast<double*>(v))[9*jj+j];z=reg_real::Buffer<Real>(const_cast<double*>(v))[9*jj+i];reg_real::Buffer<Real>(const_cast<double*>(v))[9*jj+j]=reg_real::Math<Real>::fma(x,c,z*s);reg_real::Buffer<Real>(const_cast<double*>(v))[9*jj+i]=reg_real::Math<Real>::fma(z,c,-x*s);}
      z=stable_hypot_r<Real>(f,h);reg_real::Buffer<Real>(const_cast<double*>(w))[j]=z;if(z!=0){z=1/z;c=f*z;s=h*z;}f=reg_real::Math<Real>::fma(s,y,c*g);x=reg_real::Math<Real>::fma(c,y,-s*g);
      for(int jj=0;jj<9;++jj){y=reg_real::Buffer<Real>(const_cast<double*>(a))[9*jj+j];z=reg_real::Buffer<Real>(const_cast<double*>(a))[9*jj+i];reg_real::Buffer<Real>(const_cast<double*>(a))[9*jj+j]=reg_real::Math<Real>::fma(y,c,z*s);reg_real::Buffer<Real>(const_cast<double*>(a))[9*jj+i]=reg_real::Math<Real>::fma(z,c,-y*s);}}
    reg_real::Buffer<Real>(const_cast<double*>(rv))[l]=0;reg_real::Buffer<Real>(const_cast<double*>(rv))[k]=f;reg_real::Buffer<Real>(const_cast<double*>(w))[k]=x;}
  return true;
}


// RigidTransformation::LS_SVD and RigidFromTwoPairs: independently audited against
// native RVAs 0x51be30/0x523400 (400 LS fits and 800 hypotheses, binary64 exact).
__device__ __noinline__ bool bidiagonal_svd2(double* a,double* w,double* v){
  double rv[2]={0},g=0,scale=0,anorm=0;int l=0;
  for(int i=0;i<2;++i){l=i+1;rv[i]=scale*g;g=scale=0;double sum=0;
    for(int k=i;k<2;++k)scale+=fabs(a[2*k+i]);
    if(scale!=0){for(int k=i;k<2;++k){a[2*k+i]*=(1.0/scale);sum+=a[2*k+i]*a[2*k+i];}
      double f=a[2*i+i];g=f>=0?-sqrt(sum):sqrt(sum);double h=fma(f,g,-sum);a[2*i+i]=f-g;
      for(int j=l;j<2;++j){sum=0;for(int k=i;k<2;++k)sum+=a[2*k+i]*a[2*k+j];f=sum*(1.0/h);
        for(int k=i;k<2;++k)a[2*k+j]=fma(f,a[2*k+i],a[2*k+j]);}
      for(int k=i;k<2;++k)a[2*k+i]*=scale;}
    w[i]=scale*g;g=scale=sum=0;
    if(i!=1){for(int k=l;k<2;++k)scale+=fabs(a[2*i+k]);
      if(scale!=0){for(int k=l;k<2;++k){a[2*i+k]*=(1.0/scale);sum+=a[2*i+k]*a[2*i+k];}
        double f=a[2*i+l];g=f>=0?-sqrt(sum):sqrt(sum);double h=fma(f,g,-sum);a[2*i+l]=f-g;
        for(int k=l;k<2;++k)rv[k]=a[2*i+k]*(1.0/h);
        for(int j=l;j<2;++j){sum=0;for(int k=l;k<2;++k)sum+=a[2*j+k]*a[2*i+k];for(int k=l;k<2;++k)a[2*j+k]+=sum*rv[k];}
        for(int k=l;k<2;++k)a[2*i+k]*=scale;}}
    anorm=fmax(anorm,fabs(w[i])+fabs(rv[i]));}
  for(int i=1;i>=0;--i){if(i<1){if(g!=0){for(int j=l;j<2;++j)v[2*j+i]=a[2*i+j]/(a[2*i+l]*g);
          for(int j=l;j<2;++j){double sum=0;for(int k=l;k<2;++k)sum+=a[2*i+k]*v[2*k+j];for(int k=l;k<2;++k)v[2*k+j]=fma(sum,v[2*k+i],v[2*k+j]);}}
      for(int j=l;j<2;++j)v[2*i+j]=v[2*j+i]=0;}
    v[2*i+i]=1;g=rv[i];l=i;}
  for(int i=1;i>=0;--i){l=i+1;g=w[i];for(int j=l;j<2;++j)a[2*i+j]=0;
    if(g!=0){g=1/g;for(int j=l;j<2;++j){double sum=0;for(int k=l;k<2;++k)sum+=a[2*k+i]*a[2*k+j];double f=(sum/a[2*i+i])*g;
        for(int k=i;k<2;++k)a[2*k+j]=fma(f,a[2*k+i],a[2*k+j]);}for(int j=i;j<2;++j)a[2*j+i]*=g;}
    else for(int j=i;j<2;++j)a[2*j+i]=0;++a[2*i+i];}
  for(int k=1;k>=0;--k)for(int it=1;it<=30;++it){bool flag=true;int nm=0;
    for(l=k;l>=0;--l){nm=l-1;if(fabs(rv[l])+anorm==anorm){flag=false;break;}if(nm>=0&&fabs(w[nm])+anorm==anorm)break;}
    if(l<0)return false;
    if(flag){double c=0,s=1;for(int i=l;i<=k;++i){double f=s*rv[i];rv[i]=c*rv[i];if(fabs(f)+anorm==anorm)break;
        g=w[i];double h=stable_hypot(f,g);w[i]=h;h=1/h;c=g*h;s=-f*h;
        for(int j=0;j<2;++j){double y=a[2*j+nm],z=a[2*j+i];a[2*j+nm]=fma(y,c,z*s);a[2*j+i]=fma(z,c,-y*s);}}}
    double z=w[k];if(l==k){if(z<0){w[k]=-z;for(int j=0;j<2;++j)v[2*j+k]=-v[2*j+k];}break;}
    if(it==30)return false;
    double x=w[l];nm=k-1;double y=w[nm];g=rv[nm];double h=rv[k];double f=fma(g-h,g+h,(y-z)*(y+z))/(2*h*y);
    g=fabs(f)>1?stable_hypot(f,1):sqrt(1+f*f);f=fma(h,(y/(f+(f>=0?fabs(g):-fabs(g))))-h,(x-z)*(x+z))/x;
    double c=1,s=1;
    for(int j=l;j<=nm;++j){int i=j+1;g=rv[i];y=w[i];h=s*g;g=c*g;z=stable_hypot(f,h);rv[j]=z;double iz=1.0/z;c=f*iz;s=h*iz;
      f=fma(x,c,g*s);g=fma(g,c,-x*s);h=y*s;y*=c;
      for(int jj=0;jj<2;++jj){x=v[2*jj+j];z=v[2*jj+i];v[2*jj+j]=fma(x,c,z*s);v[2*jj+i]=fma(z,c,-x*s);}
      z=stable_hypot(f,h);w[j]=z;if(z!=0){z=1/z;c=f*z;s=h*z;}f=fma(s,y,c*g);x=fma(c,y,-s*g);
      for(int jj=0;jj<2;++jj){y=a[2*jj+j];z=a[2*jj+i];a[2*jj+j]=fma(y,c,z*s);a[2*jj+i]=fma(z,c,-y*s);}}
    rv[l]=0;rv[k]=f;w[k]=x;}
  if(w[1]>w[0]){double t=w[0];w[0]=w[1];w[1]=t;for(int r=0;r<2;++r){t=a[2*r];a[2*r]=a[2*r+1];a[2*r+1]=t;t=v[2*r];v[2*r]=v[2*r+1];v[2*r+1]=t;}}
  return true;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ __noinline__ bool bidiagonal_svd2_r(double*  a,double*  w,double*  v){
  double rv[2]={double(0)};reg_real::Scalar<Real> g=0;reg_real::Scalar<Real> scale=0;reg_real::Scalar<Real> anorm=0;int l=0;
  for(int i=0;i<2;++i){l=i+1;reg_real::Buffer<Real>(const_cast<double*>(rv))[i]=scale*g;g=scale=0;reg_real::Scalar<Real> sum=0;
    for(int k=i;k<2;++k)scale+=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+i]);
    if(scale!=0){for(int k=i;k<2;++k){reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+i]*=(reg_real::Scalar<Real>(1.0)/scale);sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+i]*reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+i];}
      reg_real::Scalar<Real> f=reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+i];g=f>=0?-reg_real::Math<Real>::sqrt(sum):reg_real::Math<Real>::sqrt(sum);reg_real::Scalar<Real> h=reg_real::Math<Real>::fma(f,g,-sum);reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+i]=f-g;
      for(int j=l;j<2;++j){sum=0;for(int k=i;k<2;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+i]*reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+j];f=sum*(reg_real::Scalar<Real>(1.0)/h);
        for(int k=i;k<2;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+j]=reg_real::Math<Real>::fma(f,reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+i],reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+j]);}
      for(int k=i;k<2;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+i]*=scale;}
    reg_real::Buffer<Real>(const_cast<double*>(w))[i]=scale*g;g=scale=sum=0;
    if(i!=1){for(int k=l;k<2;++k)scale+=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+k]);
      if(scale!=0){for(int k=l;k<2;++k){reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+k]*=(reg_real::Scalar<Real>(1.0)/scale);sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+k]*reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+k];}
        reg_real::Scalar<Real> f=reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+l];g=f>=0?-reg_real::Math<Real>::sqrt(sum):reg_real::Math<Real>::sqrt(sum);reg_real::Scalar<Real> h=reg_real::Math<Real>::fma(f,g,-sum);reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+l]=f-g;
        for(int k=l;k<2;++k)reg_real::Buffer<Real>(const_cast<double*>(rv))[k]=reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+k]*(reg_real::Scalar<Real>(1.0)/h);
        for(int j=l;j<2;++j){sum=0;for(int k=l;k<2;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[2*j+k]*reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+k];for(int k=l;k<2;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[2*j+k]+=sum*reg_real::Buffer<Real>(const_cast<double*>(rv))[k];}
        for(int k=l;k<2;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+k]*=scale;}}
    anorm=reg_real::Math<Real>::max(anorm,reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(w))[i])+reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(rv))[i]));}
  for(int i=1;i>=0;--i){if(i<1){if(g!=0){for(int j=l;j<2;++j)reg_real::Buffer<Real>(const_cast<double*>(v))[2*j+i]=reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+j]/(reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+l]*g);
          for(int j=l;j<2;++j){reg_real::Scalar<Real> sum=0;for(int k=l;k<2;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+k]*reg_real::Buffer<Real>(const_cast<double*>(v))[2*k+j];for(int k=l;k<2;++k)reg_real::Buffer<Real>(const_cast<double*>(v))[2*k+j]=reg_real::Math<Real>::fma(sum,reg_real::Buffer<Real>(const_cast<double*>(v))[2*k+i],reg_real::Buffer<Real>(const_cast<double*>(v))[2*k+j]);}}
      for(int j=l;j<2;++j)reg_real::Buffer<Real>(const_cast<double*>(v))[2*i+j]=reg_real::Buffer<Real>(const_cast<double*>(v))[2*j+i]=0;}
    reg_real::Buffer<Real>(const_cast<double*>(v))[2*i+i]=1;g=reg_real::Buffer<Real>(const_cast<double*>(rv))[i];l=i;}
  for(int i=1;i>=0;--i){l=i+1;g=reg_real::Buffer<Real>(const_cast<double*>(w))[i];for(int j=l;j<2;++j)reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+j]=0;
    if(g!=0){g=1/g;for(int j=l;j<2;++j){reg_real::Scalar<Real> sum=0;for(int k=l;k<2;++k)sum+=reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+i]*reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+j];reg_real::Scalar<Real> f=(sum/reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+i])*g;
        for(int k=i;k<2;++k)reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+j]=reg_real::Math<Real>::fma(f,reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+i],reg_real::Buffer<Real>(const_cast<double*>(a))[2*k+j]);}for(int j=i;j<2;++j)reg_real::Buffer<Real>(const_cast<double*>(a))[2*j+i]*=g;}
    else for(int j=i;j<2;++j)reg_real::Buffer<Real>(const_cast<double*>(a))[2*j+i]=0;++reg_real::Buffer<Real>(const_cast<double*>(a))[2*i+i];}
  for(int k=1;k>=0;--k)for(int it=1;it<=30;++it){bool flag=true;int nm=0;
    for(l=k;l>=0;--l){nm=l-1;if(reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(rv))[l])+anorm==anorm){flag=false;break;}if(nm>=0&&reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(w))[nm])+anorm==anorm)break;}
    if(l<0)return false;
    if(flag){reg_real::Scalar<Real> c=0,s=1;for(int i=l;i<=k;++i){reg_real::Scalar<Real> f=s*reg_real::Buffer<Real>(const_cast<double*>(rv))[i];reg_real::Buffer<Real>(const_cast<double*>(rv))[i]=c*reg_real::Buffer<Real>(const_cast<double*>(rv))[i];if(reg_real::Math<Real>::abs(f)+anorm==anorm)break;
        g=reg_real::Buffer<Real>(const_cast<double*>(w))[i];reg_real::Scalar<Real> h=stable_hypot_r<Real>(f,g);reg_real::Buffer<Real>(const_cast<double*>(w))[i]=h;h=1/h;c=g*h;s=-f*h;
        for(int j=0;j<2;++j){reg_real::Scalar<Real> y=reg_real::Buffer<Real>(const_cast<double*>(a))[2*j+nm],z=reg_real::Buffer<Real>(const_cast<double*>(a))[2*j+i];reg_real::Buffer<Real>(const_cast<double*>(a))[2*j+nm]=reg_real::Math<Real>::fma(y,c,z*s);reg_real::Buffer<Real>(const_cast<double*>(a))[2*j+i]=reg_real::Math<Real>::fma(z,c,-y*s);}}}
    reg_real::Scalar<Real> z=reg_real::Buffer<Real>(const_cast<double*>(w))[k];if(l==k){if(z<0){reg_real::Buffer<Real>(const_cast<double*>(w))[k]=-z;for(int j=0;j<2;++j)reg_real::Buffer<Real>(const_cast<double*>(v))[2*j+k]=-reg_real::Buffer<Real>(const_cast<double*>(v))[2*j+k];}break;}
    if(it==30)return false;
    reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(w))[l];nm=k-1;reg_real::Scalar<Real> y=reg_real::Buffer<Real>(const_cast<double*>(w))[nm];g=reg_real::Buffer<Real>(const_cast<double*>(rv))[nm];reg_real::Scalar<Real> h=reg_real::Buffer<Real>(const_cast<double*>(rv))[k];reg_real::Scalar<Real> f=reg_real::Math<Real>::fma(g-h,g+h,(y-z)*(y+z))/(2*h*y);
    g=reg_real::Math<Real>::abs(f)>1?stable_hypot_r<Real>(f,1):reg_real::Math<Real>::sqrt(1+f*f);f=reg_real::Math<Real>::fma(h,(y/(f+(f>=0?reg_real::Math<Real>::abs(g):-reg_real::Math<Real>::abs(g))))-h,(x-z)*(x+z))/x;
    reg_real::Scalar<Real> c=1,s=1;
    for(int j=l;j<=nm;++j){int i=j+1;g=reg_real::Buffer<Real>(const_cast<double*>(rv))[i];y=reg_real::Buffer<Real>(const_cast<double*>(w))[i];h=s*g;g=c*g;z=stable_hypot_r<Real>(f,h);reg_real::Buffer<Real>(const_cast<double*>(rv))[j]=z;reg_real::Scalar<Real> iz=reg_real::Scalar<Real>(1.0)/z;c=f*iz;s=h*iz;
      f=reg_real::Math<Real>::fma(x,c,g*s);g=reg_real::Math<Real>::fma(g,c,-x*s);h=y*s;y*=c;
      for(int jj=0;jj<2;++jj){x=reg_real::Buffer<Real>(const_cast<double*>(v))[2*jj+j];z=reg_real::Buffer<Real>(const_cast<double*>(v))[2*jj+i];reg_real::Buffer<Real>(const_cast<double*>(v))[2*jj+j]=reg_real::Math<Real>::fma(x,c,z*s);reg_real::Buffer<Real>(const_cast<double*>(v))[2*jj+i]=reg_real::Math<Real>::fma(z,c,-x*s);}
      z=stable_hypot_r<Real>(f,h);reg_real::Buffer<Real>(const_cast<double*>(w))[j]=z;if(z!=0){z=1/z;c=f*z;s=h*z;}f=reg_real::Math<Real>::fma(s,y,c*g);x=reg_real::Math<Real>::fma(c,y,-s*g);
      for(int jj=0;jj<2;++jj){y=reg_real::Buffer<Real>(const_cast<double*>(a))[2*jj+j];z=reg_real::Buffer<Real>(const_cast<double*>(a))[2*jj+i];reg_real::Buffer<Real>(const_cast<double*>(a))[2*jj+j]=reg_real::Math<Real>::fma(y,c,z*s);reg_real::Buffer<Real>(const_cast<double*>(a))[2*jj+i]=reg_real::Math<Real>::fma(z,c,-y*s);}}
    reg_real::Buffer<Real>(const_cast<double*>(rv))[l]=0;reg_real::Buffer<Real>(const_cast<double*>(rv))[k]=f;reg_real::Buffer<Real>(const_cast<double*>(w))[k]=x;}
  if(reg_real::Buffer<Real>(const_cast<double*>(w))[1]>reg_real::Buffer<Real>(const_cast<double*>(w))[0]){reg_real::Scalar<Real> t=reg_real::Buffer<Real>(const_cast<double*>(w))[0];reg_real::Buffer<Real>(const_cast<double*>(w))[0]=reg_real::Buffer<Real>(const_cast<double*>(w))[1];reg_real::Buffer<Real>(const_cast<double*>(w))[1]=t;for(int r=0;r<2;++r){t=reg_real::Buffer<Real>(const_cast<double*>(a))[2*r];reg_real::Buffer<Real>(const_cast<double*>(a))[2*r]=reg_real::Buffer<Real>(const_cast<double*>(a))[2*r+1];reg_real::Buffer<Real>(const_cast<double*>(a))[2*r+1]=t;t=reg_real::Buffer<Real>(const_cast<double*>(v))[2*r];reg_real::Buffer<Real>(const_cast<double*>(v))[2*r]=reg_real::Buffer<Real>(const_cast<double*>(v))[2*r+1];reg_real::Buffer<Real>(const_cast<double*>(v))[2*r+1]=t;}}
  return true;
}



__device__ __noinline__ bool rigid_fit(const double*p,const double*q,const int*ids,int n,double*H){
 if(n<3)return false;
 double cx=0,cy=0,cu=0,cv=0;
 for(int j=0;j<n;++j){int i=ids?ids[j]:j;cx+=p[2*i];cy+=p[2*i+1];cu+=q[2*i];cv+=q[2*i+1];}
 const double inv=1.0/n;cx*=inv;cy*=inv;cu/=n;cv/=n;
 double U[4]={0},V[4]={0},W[2];
 for(int j=0;j<n;++j){int i=ids?ids[j]:j;double x=p[2*i]-cx,y=p[2*i+1]-cy,u=q[2*i]-cu,v=q[2*i+1]-cv;
   U[0]+=x*u;U[1]+=x*v;U[2]+=y*u;U[3]+=y*v;}
 if(!bidiagonal_svd2(U,W,V))return false;
 for(int r=0;r<2;++r)for(int c=0;c<2;++c){double z=0;for(int k=0;k<2;++k)z+=V[2*r+k]*U[2*c+k];H[3*r+c]=z;}
 H[2]=fma(-cy,H[1],fma(-cx,H[0],cu));H[5]=fma(-cy,H[4],fma(-cx,H[3],cv));H[6]=H[7]=0;H[8]=1;return true;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ __noinline__ bool rigid_fit_r(const double* p,const double* q,const int*ids,int n,double* H){
 if(n<3)return false;
 reg_real::Scalar<Real> cx=0,cy=0,cu=0,cv=0;
 for(int j=0;j<n;++j){int i=ids?ids[j]:j;cx+=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i];cy+=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1];cu+=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i];cv+=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1];}
 const reg_real::Scalar<Real> inv=reg_real::Scalar<Real>(1.0)/n;cx*=inv;cy*=inv;cu/=n;cv/=n;
 double U[4]={double(0)};double V[4]={double(0)};double W[2];
 for(int j=0;j<n;++j){int i=ids?ids[j]:j;reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]-cx,y=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]-cy,u=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]-cu,v=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]-cv;
   reg_real::Buffer<Real>(const_cast<double*>(U))[0]+=x*u;reg_real::Buffer<Real>(const_cast<double*>(U))[1]+=x*v;reg_real::Buffer<Real>(const_cast<double*>(U))[2]+=y*u;reg_real::Buffer<Real>(const_cast<double*>(U))[3]+=y*v;}
 if(!bidiagonal_svd2_r<Real>(U,W,V))return false;
 for(int r=0;r<2;++r)for(int c=0;c<2;++c){reg_real::Scalar<Real> z=0;for(int k=0;k<2;++k)z+=reg_real::Buffer<Real>(const_cast<double*>(V))[2*r+k]*reg_real::Buffer<Real>(const_cast<double*>(U))[2*c+k];reg_real::Buffer<Real>(const_cast<double*>(H))[3*r+c]=z;}
 reg_real::Buffer<Real>(const_cast<double*>(H))[2]=reg_real::Math<Real>::fma(-cy,reg_real::Buffer<Real>(const_cast<double*>(H))[1],reg_real::Math<Real>::fma(-cx,reg_real::Buffer<Real>(const_cast<double*>(H))[0],cu));reg_real::Buffer<Real>(const_cast<double*>(H))[5]=reg_real::Math<Real>::fma(-cy,reg_real::Buffer<Real>(const_cast<double*>(H))[4],reg_real::Math<Real>::fma(-cx,reg_real::Buffer<Real>(const_cast<double*>(H))[3],cv));reg_real::Buffer<Real>(const_cast<double*>(H))[6]=reg_real::Buffer<Real>(const_cast<double*>(H))[7]=0;reg_real::Buffer<Real>(const_cast<double*>(H))[8]=1;return true;
}

__device__ void rigid_pair(const double*p,const double*q,bool reflect,double*H){
 const double sign=reflect?-1.:1.;
 double a=glass_wbpp_psf_atan2(q[3]-q[1],q[2]-q[0])-glass_wbpp_psf_atan2(sign*(p[3]-p[1]),p[2]-p[0]);
 double st,ct;glass_wbpp_psf_sincos(a,st,ct);
 H[0]=ct;H[1]=-sign*st;H[3]=st;H[4]=sign*ct;H[6]=H[7]=0;H[8]=1;
 double cx=.5*(p[0]+p[2]),cy=.5*(p[1]+p[3]);
 H[2]=fma(q[0]+q[2],.5,-fma(cy,H[1],cx*H[0]));
 H[5]=fma(q[1]+q[3],.5,-fma(cy,H[4],cx*H[3]));
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ void rigid_pair_r(const double* p,const double* q,bool reflect,double* H){
 const reg_real::Scalar<Real> sign=reflect?-reg_real::Scalar<Real>(1.):reg_real::Scalar<Real>(1.);
 reg_real::Scalar<Real> a=reg_real::Math<Real>::atan2(reg_real::Buffer<Real>(const_cast<double*>(q))[3]-reg_real::Buffer<Real>(const_cast<double*>(q))[1],reg_real::Buffer<Real>(const_cast<double*>(q))[2]-reg_real::Buffer<Real>(const_cast<double*>(q))[0])-reg_real::Math<Real>::atan2(sign*(reg_real::Buffer<Real>(const_cast<double*>(p))[3]-reg_real::Buffer<Real>(const_cast<double*>(p))[1]),reg_real::Buffer<Real>(const_cast<double*>(p))[2]-reg_real::Buffer<Real>(const_cast<double*>(p))[0]);
 reg_real::Scalar<Real> st,ct;st=reg_real::Math<Real>::sin(a);ct=reg_real::Math<Real>::cos(a);
 reg_real::Buffer<Real>(const_cast<double*>(H))[0]=ct;reg_real::Buffer<Real>(const_cast<double*>(H))[1]=-sign*st;reg_real::Buffer<Real>(const_cast<double*>(H))[3]=st;reg_real::Buffer<Real>(const_cast<double*>(H))[4]=sign*ct;reg_real::Buffer<Real>(const_cast<double*>(H))[6]=reg_real::Buffer<Real>(const_cast<double*>(H))[7]=0;reg_real::Buffer<Real>(const_cast<double*>(H))[8]=1;
 reg_real::Scalar<Real> cx=reg_real::Scalar<Real>(.5)*(reg_real::Buffer<Real>(const_cast<double*>(p))[0]+reg_real::Buffer<Real>(const_cast<double*>(p))[2]),cy=reg_real::Scalar<Real>(.5)*(reg_real::Buffer<Real>(const_cast<double*>(p))[1]+reg_real::Buffer<Real>(const_cast<double*>(p))[3]);
 reg_real::Buffer<Real>(const_cast<double*>(H))[2]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(q))[0]+reg_real::Buffer<Real>(const_cast<double*>(q))[2],reg_real::Scalar<Real>(.5),-reg_real::Math<Real>::fma(cy,reg_real::Buffer<Real>(const_cast<double*>(H))[1],cx*reg_real::Buffer<Real>(const_cast<double*>(H))[0]));
 reg_real::Buffer<Real>(const_cast<double*>(H))[5]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(q))[1]+reg_real::Buffer<Real>(const_cast<double*>(q))[3],reg_real::Scalar<Real>(.5),-reg_real::Math<Real>::fma(cy,reg_real::Buffer<Real>(const_cast<double*>(H))[4],cx*reg_real::Buffer<Real>(const_cast<double*>(H))[3]));
}


__device__ __noinline__ void jacobi9(double* R,double* W,double* V){for(int i=0;i<81;++i)V[i]=(i%10==0)?1:0;
  for(int sweep=0;sweep<60;++sweep){bool changed=false;
    for(int a=0;a<8;++a)for(int b=a+1;b<9;++b){double aa=0,bb=0,ab=0;
      for(int i=0;i<9;++i){aa+=R[9*i+a]*R[9*i+a];bb+=R[9*i+b]*R[9*i+b];ab+=R[9*i+a]*R[9*i+b];}
      if(ab==0||!(fabs(ab)/sqrt(aa*bb)>4.440892098500626e-16))continue;
      double z=(bb-aa)*(0.5/ab),t=(z>=0?1.0:-1.0)/(fabs(z)+sqrt(fma(z,z,1.0)));double c=1/sqrt(fma(t,t,1.0)),s=c*t;changed=true;
      for(int i=0;i<9;++i){double x=R[9*i+a],y=R[9*i+b];R[9*i+a]=fma(c,x,-s*y);R[9*i+b]=fma(s,x,c*y);
        x=V[9*i+a];y=V[9*i+b];V[9*i+a]=fma(c,x,-s*y);V[9*i+b]=fma(s,x,c*y);}}
    if(!changed)break;}
  for(int j=0;j<9;++j){double z=0;for(int i=0;i<9;++i)z+=R[9*i+j]*R[9*i+j];W[j]=sqrt(z);}
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ __noinline__ void jacobi9_r(double*  R,double*  W,double*  V){for(int i=0;i<81;++i)reg_real::Buffer<Real>(const_cast<double*>(V))[i]=(i%10==0)?1:0;
  for(int sweep=0;sweep<60;++sweep){bool changed=false;
    for(int a=0;a<8;++a)for(int b=a+1;b<9;++b){reg_real::Scalar<Real> aa=0,bb=0,ab=0;
      for(int i=0;i<9;++i){aa+=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+a]*reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+a];bb+=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+b]*reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+b];ab+=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+a]*reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+b];}
      if(ab==0||!(reg_real::Math<Real>::abs(ab)/reg_real::Math<Real>::sqrt(aa*bb)>reg_real::Scalar<Real>(4.440892098500626e-16)))continue;
      reg_real::Scalar<Real> z=(bb-aa)*(reg_real::Scalar<Real>(0.5)/ab),t=(z>=0?reg_real::Scalar<Real>(1.0):-reg_real::Scalar<Real>(1.0))/(reg_real::Math<Real>::abs(z)+reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(z,z,reg_real::Scalar<Real>(1.0))));reg_real::Scalar<Real> c=1/reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(t,t,reg_real::Scalar<Real>(1.0))),s=c*t;changed=true;
      for(int i=0;i<9;++i){reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+a],y=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+b];reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+a]=reg_real::Math<Real>::fma(c,x,-s*y);reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+b]=reg_real::Math<Real>::fma(s,x,c*y);
        x=reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+a];y=reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+b];reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+a]=reg_real::Math<Real>::fma(c,x,-s*y);reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+b]=reg_real::Math<Real>::fma(s,x,c*y);}}
    if(!changed)break;}
  for(int j=0;j<9;++j){reg_real::Scalar<Real> z=0;for(int i=0;i<9;++i)z+=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j]*reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j];reg_real::Buffer<Real>(const_cast<double*>(W))[j]=reg_real::Math<Real>::sqrt(z);}
}

__device__ bool inverse3(const double* a,double* b){
  double d1=fma(a[4],a[8],-a[5]*a[7]),d2=fma(a[5],a[6],-a[3]*a[8]),d3=fma(a[3],a[7],-a[4]*a[6]);
  double d=fma(a[2],d3,fma(a[1],d2,a[0]*d1));if(d==0)return false;double r=1.0/d;
  b[0]=d1*r;b[1]=fma(a[7],a[2],-a[8]*a[1])*r;b[2]=fma(a[1],a[5],-a[4]*a[2])*r;
  b[3]=d2*r;b[4]=fma(a[8],a[0],-a[2]*a[6])*r;b[5]=fma(a[2],a[3],-a[0]*a[5])*r;
  b[6]=d3*r;b[7]=fma(a[6],a[1],-a[0]*a[7])*r;b[8]=fma(a[0],a[4],-a[1]*a[3])*r;return true;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ bool inverse3_r(const double*  a,double*  b){
  reg_real::Scalar<Real> d1=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[4],reg_real::Buffer<Real>(const_cast<double*>(a))[8],-reg_real::Buffer<Real>(const_cast<double*>(a))[5]*reg_real::Buffer<Real>(const_cast<double*>(a))[7]);reg_real::Scalar<Real> d2=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[5],reg_real::Buffer<Real>(const_cast<double*>(a))[6],-reg_real::Buffer<Real>(const_cast<double*>(a))[3]*reg_real::Buffer<Real>(const_cast<double*>(a))[8]);reg_real::Scalar<Real> d3=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[3],reg_real::Buffer<Real>(const_cast<double*>(a))[7],-reg_real::Buffer<Real>(const_cast<double*>(a))[4]*reg_real::Buffer<Real>(const_cast<double*>(a))[6]);
  reg_real::Scalar<Real> d=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[2],d3,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[1],d2,reg_real::Buffer<Real>(const_cast<double*>(a))[0]*d1));if(d==0)return false;reg_real::Scalar<Real> r=reg_real::Scalar<Real>(1.0)/d;
  reg_real::Buffer<Real>(const_cast<double*>(b))[0]=d1*r;reg_real::Buffer<Real>(const_cast<double*>(b))[1]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[7],reg_real::Buffer<Real>(const_cast<double*>(a))[2],-reg_real::Buffer<Real>(const_cast<double*>(a))[8]*reg_real::Buffer<Real>(const_cast<double*>(a))[1])*r;reg_real::Buffer<Real>(const_cast<double*>(b))[2]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[1],reg_real::Buffer<Real>(const_cast<double*>(a))[5],-reg_real::Buffer<Real>(const_cast<double*>(a))[4]*reg_real::Buffer<Real>(const_cast<double*>(a))[2])*r;
  reg_real::Buffer<Real>(const_cast<double*>(b))[3]=d2*r;reg_real::Buffer<Real>(const_cast<double*>(b))[4]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[8],reg_real::Buffer<Real>(const_cast<double*>(a))[0],-reg_real::Buffer<Real>(const_cast<double*>(a))[2]*reg_real::Buffer<Real>(const_cast<double*>(a))[6])*r;reg_real::Buffer<Real>(const_cast<double*>(b))[5]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[2],reg_real::Buffer<Real>(const_cast<double*>(a))[3],-reg_real::Buffer<Real>(const_cast<double*>(a))[0]*reg_real::Buffer<Real>(const_cast<double*>(a))[5])*r;
  reg_real::Buffer<Real>(const_cast<double*>(b))[6]=d3*r;reg_real::Buffer<Real>(const_cast<double*>(b))[7]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[6],reg_real::Buffer<Real>(const_cast<double*>(a))[1],-reg_real::Buffer<Real>(const_cast<double*>(a))[0]*reg_real::Buffer<Real>(const_cast<double*>(a))[7])*r;reg_real::Buffer<Real>(const_cast<double*>(b))[8]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(a))[0],reg_real::Buffer<Real>(const_cast<double*>(a))[4],-reg_real::Buffer<Real>(const_cast<double*>(a))[1]*reg_real::Buffer<Real>(const_cast<double*>(a))[3])*r;return true;
}


// Normalized DLT with source-ordered normalization, QR and adaptive SVD.
// ImageRegistration 1706 GaussJordanInPlaceImp<double>, RVA 0x68e720.
// Full pivoting, last equal-magnitude candidate, explicit native negative FMA.
// The installed /fp:fast binary tests pivot==0 (source 1+pivot==1 is simplified).
__device__ __noinline__ bool inverse8_native(const double* input,double* inverse){
  int ipiv[8]={0},indxr[8],indxc[8];
  for(int i=0;i<64;++i)inverse[i]=input[i];
  for(int i=0;i<8;++i){double big=0;int irow=0,icol=0;
    for(int j=0;j<8;++j)if(ipiv[j]!=1)for(int k=0;k<8;++k)if(ipiv[k]==0)
      if(fabs(inverse[8*j+k])>=big){big=fabs(inverse[8*j+k]);irow=j;icol=k;}
    ++ipiv[icol];
    if(irow!=icol)for(int l=0;l<8;++l){double t=inverse[8*irow+l];inverse[8*irow+l]=inverse[8*icol+l];inverse[8*icol+l]=t;}
    indxr[i]=irow;indxc[i]=icol;double pivot=inverse[8*icol+icol];if(pivot==0)return false;
    double pivinv=1.0/pivot;inverse[8*icol+icol]=1;
    for(int l=0;l<8;++l)inverse[8*icol+l]*=pivinv;
    for(int ll=0;ll<8;++ll)if(ll!=icol){double dum=inverse[8*ll+icol];inverse[8*ll+icol]=0;
      for(int l=0;l<8;++l)inverse[8*ll+l]=fma(-inverse[8*icol+l],dum,inverse[8*ll+l]);}
  }
  for(int l=7;l>=0;--l)if(indxr[l]!=indxc[l])for(int k=0;k<8;++k){double t=inverse[8*k+indxr[l]];inverse[8*k+indxr[l]]=inverse[8*k+indxc[l]];inverse[8*k+indxc[l]]=t;}
  return true;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ __noinline__ bool inverse8_native_r(const double*  input,double*  inverse){
  int ipiv[8]={0},indxr[8],indxc[8];
  for(int i=0;i<64;++i)reg_real::Buffer<Real>(const_cast<double*>(inverse))[i]=reg_real::Buffer<Real>(const_cast<double*>(input))[i];
  for(int i=0;i<8;++i){reg_real::Scalar<Real> big=0;int irow=0,icol=0;
    for(int j=0;j<8;++j)if(ipiv[j]!=1)for(int k=0;k<8;++k)if(ipiv[k]==0)
      if(reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*j+k])>=big){big=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*j+k]);irow=j;icol=k;}
    ++ipiv[icol];
    if(irow!=icol)for(int l=0;l<8;++l){reg_real::Scalar<Real> t=reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*irow+l];reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*irow+l]=reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*icol+l];reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*icol+l]=t;}
    indxr[i]=irow;indxc[i]=icol;reg_real::Scalar<Real> pivot=reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*icol+icol];if(pivot==0)return false;
    reg_real::Scalar<Real> pivinv=reg_real::Scalar<Real>(1.0)/pivot;reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*icol+icol]=1;
    for(int l=0;l<8;++l)reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*icol+l]*=pivinv;
    for(int ll=0;ll<8;++ll)if(ll!=icol){reg_real::Scalar<Real> dum=reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*ll+icol];reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*ll+icol]=0;
      for(int l=0;l<8;++l)reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*ll+l]=reg_real::Math<Real>::fma(-reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*icol+l],dum,reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*ll+l]);}
  }
  for(int l=7;l>=0;--l)if(indxr[l]!=indxc[l])for(int k=0;k<8;++k){reg_real::Scalar<Real> t=reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*k+indxr[l]];reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*k+indxr[l]]=reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*k+indxc[l]];reg_real::Buffer<Real>(const_cast<double*>(inverse))[8*k+indxc[l]]=t;}
  return true;
}


__device__ bool invert(double* A,double* inverse,int n) {
  if(n==3)return inverse3(A,inverse);
  if(n==8)return inverse8_native(A,inverse);
  for(int i=0;i<n*n;++i)inverse[i]=(i%(n+1)==0)?1:0;
  for(int k=0;k<n;++k){int pivot=k;double b=fabs(A[k*n+k]);
    for(int i=k+1;i<n;++i)if(fabs(A[i*n+k])>b){b=fabs(A[i*n+k]);pivot=i;}
    if(!(b>1e-20)||!isfinite(b))return false;
    if(pivot!=k)for(int j=0;j<n;++j){double t=A[k*n+j];A[k*n+j]=A[pivot*n+j];A[pivot*n+j]=t;
      t=inverse[k*n+j];inverse[k*n+j]=inverse[pivot*n+j];inverse[pivot*n+j]=t;}
    double d=A[k*n+k];for(int j=0;j<n;++j){A[k*n+j]/=d;inverse[k*n+j]/=d;}
    for(int i=0;i<n;++i)if(i!=k){double v=A[i*n+k];for(int j=0;j<n;++j){A[i*n+j]-=v*A[k*n+j];inverse[i*n+j]-=v*inverse[k*n+j];}}
  }return true;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ bool invert_r(double*  A,double*  inverse,int n) {
  if(n==3)return inverse3_r<Real>(A,inverse);
  if(n==8)return inverse8_native_r<Real>(A,inverse);
  for(int i=0;i<n*n;++i)reg_real::Buffer<Real>(const_cast<double*>(inverse))[i]=(i%(n+1)==0)?1:0;
  for(int k=0;k<n;++k){int pivot=k;reg_real::Scalar<Real> b=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(A))[k*n+k]);
    for(int i=k+1;i<n;++i)if(reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(A))[i*n+k])>b){b=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(A))[i*n+k]);pivot=i;}
    if(!(b>reg_real::Scalar<Real>(1e-20))||!reg_real::Math<Real>::isfinite(b))return false;
    if(pivot!=k)for(int j=0;j<n;++j){reg_real::Scalar<Real> t=reg_real::Buffer<Real>(const_cast<double*>(A))[k*n+j];reg_real::Buffer<Real>(const_cast<double*>(A))[k*n+j]=reg_real::Buffer<Real>(const_cast<double*>(A))[pivot*n+j];reg_real::Buffer<Real>(const_cast<double*>(A))[pivot*n+j]=t;
      t=reg_real::Buffer<Real>(const_cast<double*>(inverse))[k*n+j];reg_real::Buffer<Real>(const_cast<double*>(inverse))[k*n+j]=reg_real::Buffer<Real>(const_cast<double*>(inverse))[pivot*n+j];reg_real::Buffer<Real>(const_cast<double*>(inverse))[pivot*n+j]=t;}
    reg_real::Scalar<Real> d=reg_real::Buffer<Real>(const_cast<double*>(A))[k*n+k];for(int j=0;j<n;++j){reg_real::Buffer<Real>(const_cast<double*>(A))[k*n+j]/=d;reg_real::Buffer<Real>(const_cast<double*>(inverse))[k*n+j]/=d;}
    for(int i=0;i<n;++i)if(i!=k){reg_real::Scalar<Real> v=reg_real::Buffer<Real>(const_cast<double*>(A))[i*n+k];for(int j=0;j<n;++j){reg_real::Buffer<Real>(const_cast<double*>(A))[i*n+j]-=v*reg_real::Buffer<Real>(const_cast<double*>(A))[k*n+j];reg_real::Buffer<Real>(const_cast<double*>(inverse))[i*n+j]-=v*reg_real::Buffer<Real>(const_cast<double*>(inverse))[k*n+j];}}
  }return true;
}

__device__ void multiply3(const double* A,const double* B,double* C) {
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){double s=0;for(int k=0;k<3;++k)s+=A[3*i+k]*B[3*k+j];C[3*i+j]=s;}
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ void multiply3_r(const double*  A,const double*  B,double*  C) {
  for(int i=0;i<3;++i)for(int j=0;j<3;++j){reg_real::Scalar<Real> s=0;for(int k=0;k<3;++k)s+=reg_real::Buffer<Real>(const_cast<double*>(A))[3*i+k]*reg_real::Buffer<Real>(const_cast<double*>(B))[3*k+j];reg_real::Buffer<Real>(const_cast<double*>(C))[3*i+j]=s;}
}

__device__ __noinline__ bool dlt(const double* p,const double* q,const int* ids,int n,double* H,double* A) {
  if(n<4)return false;double cx=0,cy=0,cu=0,cv=0;
  for(int j=0;j<n;++j){int i=ids[j];cx+=p[2*i];cy+=p[2*i+1];cu+=q[2*i];cv+=q[2*i+1];}
  double inv_n=1.0/n;cx*=inv_n;cy*=inv_n;cu*=inv_n;cv*=inv_n;double d1=0,d2=0;
  for(int j=0;j<n;++j){int i=ids[j];double x=p[2*i]-cx,y=p[2*i+1]-cy,u=q[2*i]-cu,v=q[2*i+1]-cv;
    d1+=sqrt(x*x+y*y);d2+=sqrt(u*u+v*v);}
  d1/=n;d2/=n;if(!(d1>0&&d2>0)||!isfinite(d1)||!isfinite(d2))return false;
  double s1=kSqrt2/d1,s2=kSqrt2/d2;
  int rows=max(2*n,9);for(int i=0;i<rows*9;++i)A[i]=0;
  for(int j=0;j<n;++j){int i=ids[j];double x=s1*(p[2*i]-cx),y=s1*(p[2*i+1]-cy),u=s2*(q[2*i]-cu),v=s2*(q[2*i+1]-cv);
    double* a=A+18*j;double* b=a+9;
    a[3]=-x;a[4]=-y;a[5]=-1;a[6]=v*x;a[7]=v*y;a[8]=v;
    b[0]=x;b[1]=y;b[2]=1;b[6]=-u*x;b[7]=-u*y;b[8]=-u;}
  if(n>4)for(int k=0;k<9;++k){double sums[9]={0};double norm=0,x0=A[9*k+k];
    for(int i=k+1;i<rows;++i){double t=A[9*i+k];norm+=t*t;for(int j=k+1;j<9;++j)sums[j]+=t*A[9*i+j];}
    if(norm==0)continue;double alpha=sqrt(x0*x0+norm);if(x0>0)alpha=-alpha;
    double v0=x0-alpha,tau=2/(v0*v0+norm);
    for(int j=k+1;j<9;++j){sums[j]=tau*(sums[j]+v0*A[9*k+j]);A[9*k+j]-=sums[j]*v0;}
    for(int i=k+1;i<rows;++i){double t=A[9*i+k];for(int j=k+1;j<9;++j)A[9*i+j]-=sums[j]*t;}
    A[9*k+k]=alpha;}
  double R[81],V[81],W[9];for(int i=0;i<9;++i)for(int j=0;j<9;++j){R[9*i+j]=(n<=4||j>=i)?A[9*i+j]:0;V[9*i+j]=(i==j)?1:0;}
  double cmin=0,cmax=0;for(int j=0;j<9;++j){double z=0;for(int i=0;i<9;++i)z+=R[9*i+j]*R[9*i+j];
    if(z>0){if(cmin==0||z<cmin)cmin=z;if(cmax==0||z>cmax)cmax=z;}}
  bool jacobi=cmin<=0||cmax/cmin>1e12;
  if(!jacobi){if(!bidiagonal_svd(R,W,V))return false;}
  else jacobi9(R,W,V);
  // Native SVD orders descending with selection swaps; the last column of V
  // is the DLT null vector, including an exact-zero singular value for n=4.
  for(int i=0;i<8;++i){int k=i;for(int j=i+1;j<9;++j)if(W[j]>W[k])k=j;
    if(k!=i){double w=W[i];W[i]=W[k];W[k]=w;for(int r=0;r<9;++r){double x=V[9*r+i];V[9*r+i]=V[9*r+k];V[9*r+k]=x;}}}
  double T1[9]={s1,0,-s1*cx,0,s1,-s1*cy,0,0,1},T2[9]={s2,0,-s2*cu,0,s2,-s2*cv,0,0,1},T2i[9],N[9],tmp[9];
  if(!inverse3(T2,T2i))return false;
  for(int i=0;i<9;++i)N[i]=V[9*i+8];if(fabs(N[8])<=2.220446049250313e-16)return false;
  multiply3(T2i,N,tmp);multiply3(tmp,T1,H);
  if(fabs(H[8])<=2.220446049250313e-16)return false;
  double factor=1/H[8];for(int i=0;i<9;++i){H[i]*=factor;if(!isfinite(H[i]))return false;}
  return true;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ __noinline__ bool dlt_r(const double*  p,const double*  q,const int* ids,int n,double*  H,double*  A) {
  if(n<4)return false;reg_real::Scalar<Real> cx=0,cy=0,cu=0,cv=0;
  for(int j=0;j<n;++j){int i=ids[j];cx+=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i];cy+=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1];cu+=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i];cv+=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1];}
  reg_real::Scalar<Real> inv_n=reg_real::Scalar<Real>(1.0)/n;cx*=inv_n;cy*=inv_n;cu*=inv_n;cv*=inv_n;reg_real::Scalar<Real> d1=0,d2=0;
  for(int j=0;j<n;++j){int i=ids[j];reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]-cx,y=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]-cy,u=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]-cu,v=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]-cv;
    d1+=reg_real::Math<Real>::sqrt(x*x+y*y);d2+=reg_real::Math<Real>::sqrt(u*u+v*v);}
  d1/=n;d2/=n;if(!(d1>0&&d2>0)||!reg_real::Math<Real>::isfinite(d1)||!reg_real::Math<Real>::isfinite(d2))return false;
  reg_real::Scalar<Real> s1=kSqrt2/d1,s2=kSqrt2/d2;
  int rows=max(2*n,9);for(int i=0;i<rows*9;++i)reg_real::Buffer<Real>(const_cast<double*>(A))[i]=0;
  for(int j=0;j<n;++j){int i=ids[j];reg_real::Scalar<Real> x=s1*(reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]-cx),y=s1*(reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]-cy),u=s2*(reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]-cu),v=s2*(reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]-cv);
    double*  a=A+18*j;double*  b=a+9;
    reg_real::Buffer<Real>(const_cast<double*>(a))[3]=-x;reg_real::Buffer<Real>(const_cast<double*>(a))[4]=-y;reg_real::Buffer<Real>(const_cast<double*>(a))[5]=-1;reg_real::Buffer<Real>(const_cast<double*>(a))[6]=v*x;reg_real::Buffer<Real>(const_cast<double*>(a))[7]=v*y;reg_real::Buffer<Real>(const_cast<double*>(a))[8]=v;
    reg_real::Buffer<Real>(const_cast<double*>(b))[0]=x;reg_real::Buffer<Real>(const_cast<double*>(b))[1]=y;reg_real::Buffer<Real>(const_cast<double*>(b))[2]=1;reg_real::Buffer<Real>(const_cast<double*>(b))[6]=-u*x;reg_real::Buffer<Real>(const_cast<double*>(b))[7]=-u*y;reg_real::Buffer<Real>(const_cast<double*>(b))[8]=-u;}
  if(n>4)for(int k=0;k<9;++k){double sums[9]={double(0)};reg_real::Scalar<Real> norm=0,x0=reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+k];
    for(int i=k+1;i<rows;++i){reg_real::Scalar<Real> t=reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+k];norm+=t*t;for(int j=k+1;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(sums))[j]+=t*reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+j];}
    if(norm==0)continue;reg_real::Scalar<Real> alpha=reg_real::Math<Real>::sqrt(x0*x0+norm);if(x0>0)alpha=-alpha;
    reg_real::Scalar<Real> v0=x0-alpha,tau=2/(v0*v0+norm);
    for(int j=k+1;j<9;++j){reg_real::Buffer<Real>(const_cast<double*>(sums))[j]=tau*(reg_real::Buffer<Real>(const_cast<double*>(sums))[j]+v0*reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+j]);reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+j]-=reg_real::Buffer<Real>(const_cast<double*>(sums))[j]*v0;}
    for(int i=k+1;i<rows;++i){reg_real::Scalar<Real> t=reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+k];for(int j=k+1;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+j]-=reg_real::Buffer<Real>(const_cast<double*>(sums))[j]*t;}
    reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+k]=alpha;}
  double R[81];double V[81];double W[9];for(int i=0;i<9;++i)for(int j=0;j<9;++j){reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j]=(n<=4||j>=i)?reg_real::Scalar<Real>(reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+j]):reg_real::Scalar<Real>(0);reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+j]=(i==j)?1:0;}
  reg_real::Scalar<Real> cmin=0,cmax=0;for(int j=0;j<9;++j){reg_real::Scalar<Real> z=0;for(int i=0;i<9;++i)z+=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j]*reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j];
    if(z>0){if(cmin==0||z<cmin)cmin=z;if(cmax==0||z>cmax)cmax=z;}}
  bool jacobi=cmin<=0||cmax/cmin>reg_real::Scalar<Real>(1e12);
  if(!jacobi){if(!bidiagonal_svd_r<Real>(R,W,V))return false;}
  else jacobi9_r<Real>(R,W,V);
  // Native SVD orders descending with selection swaps; the last column of V
  // is the DLT null vector, including an exact-zero singular value for n=reg_real::Scalar<Real>(4.)
  for(int i=0;i<8;++i){int k=i;for(int j=i+1;j<9;++j)if(reg_real::Buffer<Real>(const_cast<double*>(W))[j]>reg_real::Buffer<Real>(const_cast<double*>(W))[k])k=j;
    if(k!=i){reg_real::Scalar<Real> w=reg_real::Buffer<Real>(const_cast<double*>(W))[i];reg_real::Buffer<Real>(const_cast<double*>(W))[i]=reg_real::Buffer<Real>(const_cast<double*>(W))[k];reg_real::Buffer<Real>(const_cast<double*>(W))[k]=w;for(int r=0;r<9;++r){reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+i];reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+i]=reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+k];reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+k]=x;}}}
  double T1[9]={double(s1),double(0),double(-s1*cx),double(0),double(s1),double(-s1*cy),double(0),double(0),double(1)};double T2[9]={double(s2),double(0),double(-s2*cu),double(0),double(s2),double(-s2*cv),double(0),double(0),double(1)};double T2i[9];double N[9];double tmp[9];
  if(!inverse3_r<Real>(T2,T2i))return false;
  for(int i=0;i<9;++i)reg_real::Buffer<Real>(const_cast<double*>(N))[i]=reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+8];if(reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(N))[8])<=reg_real::Scalar<Real>(2.220446049250313e-16))return false;
  multiply3_r<Real>(T2i,N,tmp);multiply3_r<Real>(tmp,T1,H);
  if(reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(H))[8])<=reg_real::Scalar<Real>(2.220446049250313e-16))return false;
  reg_real::Scalar<Real> factor=1/reg_real::Buffer<Real>(const_cast<double*>(H))[8];for(int i=0;i<9;++i){reg_real::Buffer<Real>(const_cast<double*>(H))[i]*=factor;if(!reg_real::Math<Real>::isfinite(reg_real::Buffer<Real>(const_cast<double*>(H))[i]))return false;}
  return true;
}


#include "wbpp_registration_dlt_cooperative.cuh"

// Native FitAffine RVA 0x51f6e0, default projective FitModel fallback for 3..7 pairs.
// Requires the already-audited native inverse3(const double*,double*) helper.
// IDs retain caller order; no normalization, sorting, or rank tolerance is added.
__device__ __noinline__ bool affine_fit_native(const double* p,const double* q,
                                               const int* ids,int n,double* H) {
  if(n<3)return false;
  double normal[9]={0},inverse[9],bx[3]={0},by[3]={0};
  for(int j=0;j<n;++j){const int i=ids?ids[j]:j;
    const double r[3]={p[2*i],p[2*i+1],1.0};
    for(int a=0;a<3;++a){
      for(int b=0;b<3;++b)normal[3*a+b]=fma(r[a],r[b],normal[3*a+b]);
      bx[a]=fma(r[a],q[2*i],bx[a]);by[a]=fma(r[a],q[2*i+1],by[a]);
    }
  }
  if(!inverse3(normal,inverse))return false;
  for(int a=0;a<3;++a){double x=0,y=0;
    for(int b=0;b<3;++b){
      x=__dadd_rn(x,__dmul_rn(inverse[3*a+b],bx[b]));
      y=__dadd_rn(y,__dmul_rn(inverse[3*a+b],by[b]));
    }
    H[a]=x;H[a+3]=y;
  }
  H[6]=0;H[7]=0;H[8]=1;
  return true;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ __noinline__ bool affine_fit_native_r(const double*  p,const double*  q,
                                               const int* ids,int n,double*  H) {
  if(n<3)return false;
  double normal[9]={double(0)};double inverse[9];double bx[3]={double(0)};double by[3]={double(0)};
  for(int j=0;j<n;++j){const int i=ids?ids[j]:j;
    const double r[3]={double(p[2*i]),double(p[2*i+1]),double(1.0)};
    for(int a=0;a<3;++a){
      for(int b=0;b<3;++b)reg_real::Buffer<Real>(const_cast<double*>(normal))[3*a+b]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(r))[a],reg_real::Buffer<Real>(const_cast<double*>(r))[b],reg_real::Buffer<Real>(const_cast<double*>(normal))[3*a+b]);
      reg_real::Buffer<Real>(const_cast<double*>(bx))[a]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(r))[a],reg_real::Buffer<Real>(const_cast<double*>(q))[2*i],reg_real::Buffer<Real>(const_cast<double*>(bx))[a]);reg_real::Buffer<Real>(const_cast<double*>(by))[a]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(r))[a],reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1],reg_real::Buffer<Real>(const_cast<double*>(by))[a]);
    }
  }
  if(!inverse3_r<Real>(normal,inverse))return false;
  for(int a=0;a<3;++a){reg_real::Scalar<Real> x=0,y=0;
    for(int b=0;b<3;++b){
      x=reg_real::Math<Real>::add(x,reg_real::Math<Real>::mul(reg_real::Buffer<Real>(const_cast<double*>(inverse))[3*a+b],reg_real::Buffer<Real>(const_cast<double*>(bx))[b]));
      y=reg_real::Math<Real>::add(y,reg_real::Math<Real>::mul(reg_real::Buffer<Real>(const_cast<double*>(inverse))[3*a+b],reg_real::Buffer<Real>(const_cast<double*>(by))[b]));
    }
    reg_real::Buffer<Real>(const_cast<double*>(H))[a]=x;reg_real::Buffer<Real>(const_cast<double*>(H))[a+3]=y;
  }
  reg_real::Buffer<Real>(const_cast<double*>(H))[6]=0;reg_real::Buffer<Real>(const_cast<double*>(H))[7]=0;reg_real::Buffer<Real>(const_cast<double*>(H))[8]=1;
  return true;
}


__device__ __noinline__ bool fit(const double* p,const double* q,const int* ids,int n,double* H,double* A) {
  if(n>=8)return dlt(p,q,ids,n,H,A);
  return affine_fit_native(p,q,ids,n,H);
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ __noinline__ bool fit_r(const double*  p,const double*  q,const int* ids,int n,double*  H,double*  A) {
  if(n>=8)return dlt_r<Real>(p,q,ids,n,H,A);
  return affine_fit_native_r<Real>(p,q,ids,n,H);
}


// Binary-audited PropagatedUncertainty (RVA 0x521c60).
__device__ void uncertainty_jacobian_native(const double* H,double x,double y,double* G){
  double D=fma(H[7],y,H[6]*x)+1,invD=1.0/D,negInvD=-1.0/D;
  double u=(fma(H[1],y,H[0]*x)+H[2])*invD;
  double v=(fma(H[4],y,H[3]*x)+H[5])*invD;
  for(int i=0;i<16;++i)G[i]=0;
  G[0]=G[11]=x*invD;G[1]=G[12]=y*invD;G[2]=G[13]=invD;
  G[6]=(u*x)*negInvD;G[7]=(u*y)*negInvD;G[14]=(v*x)*negInvD;G[15]=(v*y)*negInvD;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ void uncertainty_jacobian_native_r(const double*  H,reg_real::Scalar<Real> x,reg_real::Scalar<Real> y,double*  G){
  reg_real::Scalar<Real> D=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[7],y,reg_real::Buffer<Real>(const_cast<double*>(H))[6]*x)+1;reg_real::Scalar<Real> invD=reg_real::Scalar<Real>(1.0)/D;reg_real::Scalar<Real> negInvD=-reg_real::Scalar<Real>(1.0)/D;
  reg_real::Scalar<Real> u=(reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[1],y,reg_real::Buffer<Real>(const_cast<double*>(H))[0]*x)+reg_real::Buffer<Real>(const_cast<double*>(H))[2])*invD;
  reg_real::Scalar<Real> v=(reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[4],y,reg_real::Buffer<Real>(const_cast<double*>(H))[3]*x)+reg_real::Buffer<Real>(const_cast<double*>(H))[5])*invD;
  for(int i=0;i<16;++i)reg_real::Buffer<Real>(const_cast<double*>(G))[i]=0;
  reg_real::Buffer<Real>(const_cast<double*>(G))[0]=reg_real::Buffer<Real>(const_cast<double*>(G))[11]=x*invD;reg_real::Buffer<Real>(const_cast<double*>(G))[1]=reg_real::Buffer<Real>(const_cast<double*>(G))[12]=y*invD;reg_real::Buffer<Real>(const_cast<double*>(G))[2]=reg_real::Buffer<Real>(const_cast<double*>(G))[13]=invD;
  reg_real::Buffer<Real>(const_cast<double*>(G))[6]=(u*x)*negInvD;reg_real::Buffer<Real>(const_cast<double*>(G))[7]=(u*y)*negInvD;reg_real::Buffer<Real>(const_cast<double*>(G))[14]=(v*x)*negInvD;reg_real::Buffer<Real>(const_cast<double*>(G))[15]=(v*y)*negInvD;
}

__device__ __noinline__ double propagated_uncertainty_native(const double* p,const double* q,int n,const int* ids,int count,const double* H,double tolerance,double& leverage){
  const double failure=1.7976931348623157e308;leverage=failure;if(count<8)return failure;
  double cx=0,cy=0,cu=0,cv=0;for(int j=0;j<count;++j){int i=ids[j];cx+=p[2*i];cy+=p[2*i+1];cu+=q[2*i];cv+=q[2*i+1];}
  double invk=1.0/count;cx*=invk;cy*=invk;cu*=invk;cv*=invk;
  double d1=0,d2=0;for(int j=0;j<count;++j){int i=ids[j];double x=cx-p[2*i],y=cy-p[2*i+1],u=cu-q[2*i],v=cv-q[2*i+1];d1+=sqrt(fma(y,y,x*x));d2+=sqrt(fma(v,v,u*u));}
  if(d1==0||d2==0)return failure;double numerator=1.4142135623730950488*count,s1=numerator/d1,s2=numerator/d2;
  double T1[9]={s1,0,-s1*cx,0,s1,-s1*cy,0,0,1},T2[9]={s2,0,-s2*cu,0,s2,-s2*cv,0,0,1},T1i[9],Hn[9],tmp[9];
  if(!inverse3(T1,T1i))return failure;multiply3(T2,H,tmp);multiply3(tmp,T1i,Hn);if(Hn[8]==0)return failure;
  double invh=1.0/Hn[8];for(int j=0;j<9;++j)Hn[j]*=invh;
  double J[64]={0},C[64],ssr=0;
  for(int j=0;j<count;++j){int i=ids[j];double x=p[2*i],y=p[2*i+1],G[16];uncertainty_jacobian_native(Hn,s1*(x-cx),s1*(y-cy),G);
    for(int a=0;a<8;++a)for(int b=0;b<8;++b)J[8*a+b]+=fma(G[8+a],G[8+b],G[a]*G[b]);
    double invw=1.0/fma(H[6],x,fma(H[7],y,H[8]));
    double dx=fma(-fma(H[0],x,fma(H[1],y,H[2])),invw,q[2*i]);
    double dy=fma(-fma(H[3],x,fma(H[4],y,H[5])),invw,q[2*i+1]);ssr+=fma(dy,dy,dx*dx);
  }
  double sigma2=fmax(ssr/(2*count-8),(tolerance*tolerance)*0.0025000000000000005)*s2*s2;
  double invs2=1.0/s2,sigma=sqrt(sigma2)*invs2;
  if(!inverse8_native(J,C))return failure;for(int j=0;j<64;++j)C[j]*=sigma2;
  double xmin=p[0],xmax=p[0],ymin=p[1],ymax=p[1],umin=q[0],umax=q[0],vmin=q[1],vmax=q[1];
  for(int i=1;i<n;++i){xmin=fmin(xmin,p[2*i]);xmax=fmax(xmax,p[2*i]);ymin=fmin(ymin,p[2*i+1]);ymax=fmax(ymax,p[2*i+1]);umin=fmin(umin,q[2*i]);umax=fmax(umax,q[2*i]);vmin=fmin(vmin,q[2*i+1]);vmax=fmax(vmax,q[2*i+1]);}
  double uncertainty=0;for(int i=0;i<=8;++i)for(int j=0;j<=8;++j){double x=fma(fabs(xmax-xmin)*i,0.125,xmin),y=fma(fabs(ymax-ymin)*j,0.125,ymin);
    double invw=1.0/fma(H[6],x,fma(H[7],y,H[8]));double u=fma(H[0],x,fma(H[1],y,H[2]))*invw,v=fma(H[3],x,fma(H[4],y,H[5]))*invw;
    if(u<umin||v<vmin||u>umax||v>vmax)continue;
    double G[16];uncertainty_jacobian_native(Hn,s1*(x-cx),s1*(y-cy),G);double xx=0,yy=0,xy=0;
    for(int a=0;a<8;++a)for(int b=0;b<8;++b){xx=fma(G[a]*C[8*a+b],G[b],xx);yy=fma(G[8+a]*C[8*a+b],G[8+b],yy);xy=fma(G[a]*C[8*a+b],G[8+b],xy);}
    double tr=xx+yy,det=fma(xx,yy,-xy*xy),ev=0.5*(tr+sqrt(fmax(0.,fma(tr,tr,-4*det))));uncertainty=fmax(uncertainty,sqrt(ev)*invs2);
  }
  leverage=uncertainty/sigma;return uncertainty;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ __noinline__ reg_real::Scalar<Real> propagated_uncertainty_native_r(const double*  p,const double*  q,int n,const int* ids,int count,const double*  H,reg_real::Scalar<Real> tolerance,reg_real::Scalar<Real>& leverage){
  const reg_real::Scalar<Real> failure=reg_real::Scalar<Real>(1.7976931348623157e308);leverage=failure;if(count<8)return failure;
  reg_real::Scalar<Real> cx=0,cy=0,cu=0,cv=0;for(int j=0;j<count;++j){int i=ids[j];cx+=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i];cy+=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1];cu+=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i];cv+=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1];}
  reg_real::Scalar<Real> invk=reg_real::Scalar<Real>(1.0)/count;cx*=invk;cy*=invk;cu*=invk;cv*=invk;
  reg_real::Scalar<Real> d1=0,d2=0;for(int j=0;j<count;++j){int i=ids[j];reg_real::Scalar<Real> x=cx-reg_real::Buffer<Real>(const_cast<double*>(p))[2*i],y=cy-reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1],u=cu-reg_real::Buffer<Real>(const_cast<double*>(q))[2*i],v=cv-reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1];d1+=reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(y,y,x*x));d2+=reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(v,v,u*u));}
  if(d1==0||d2==0)return failure;reg_real::Scalar<Real> numerator=reg_real::Scalar<Real>(1.4142135623730950488)*count,s1=numerator/d1,s2=numerator/d2;
  double T1[9]={double(s1),double(0),double(-s1*cx),double(0),double(s1),double(-s1*cy),double(0),double(0),double(1)};double T2[9]={double(s2),double(0),double(-s2*cu),double(0),double(s2),double(-s2*cv),double(0),double(0),double(1)};double T1i[9];double Hn[9];double tmp[9];
  if(!inverse3_r<Real>(T1,T1i))return failure;multiply3_r<Real>(T2,H,tmp);multiply3_r<Real>(tmp,T1i,Hn);if(reg_real::Buffer<Real>(const_cast<double*>(Hn))[8]==0)return failure;
  reg_real::Scalar<Real> invh=reg_real::Scalar<Real>(1.0)/reg_real::Buffer<Real>(const_cast<double*>(Hn))[8];for(int j=0;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(Hn))[j]*=invh;
  double J[64]={double(0)};double C[64];reg_real::Scalar<Real> ssr=0;
  for(int j=0;j<count;++j){int i=ids[j];reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i];reg_real::Scalar<Real> y=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1];double G[16];uncertainty_jacobian_native_r<Real>(Hn,s1*(x-cx),s1*(y-cy),G);
    for(int a=0;a<8;++a)for(int b=0;b<8;++b)reg_real::Buffer<Real>(const_cast<double*>(J))[8*a+b]+=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(G))[8+a],reg_real::Buffer<Real>(const_cast<double*>(G))[8+b],reg_real::Buffer<Real>(const_cast<double*>(G))[a]*reg_real::Buffer<Real>(const_cast<double*>(G))[b]);
    reg_real::Scalar<Real> invw=reg_real::Scalar<Real>(1.0)/reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[6],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[7],y,reg_real::Buffer<Real>(const_cast<double*>(H))[8]));
    reg_real::Scalar<Real> dx=reg_real::Math<Real>::fma(-reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[0],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[1],y,reg_real::Buffer<Real>(const_cast<double*>(H))[2])),invw,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]);
    reg_real::Scalar<Real> dy=reg_real::Math<Real>::fma(-reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[3],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[4],y,reg_real::Buffer<Real>(const_cast<double*>(H))[5])),invw,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]);ssr+=reg_real::Math<Real>::fma(dy,dy,dx*dx);
  }
  reg_real::Scalar<Real> sigma2=reg_real::Math<Real>::max(ssr/(2*count-8),(tolerance*tolerance)*reg_real::Scalar<Real>(0.0025000000000000005))*s2*s2;
  reg_real::Scalar<Real> invs2=reg_real::Scalar<Real>(1.0)/s2,sigma=reg_real::Math<Real>::sqrt(sigma2)*invs2;
  if(!inverse8_native_r<Real>(J,C))return failure;for(int j=0;j<64;++j)reg_real::Buffer<Real>(const_cast<double*>(C))[j]*=sigma2;
  reg_real::Scalar<Real> xmin=reg_real::Buffer<Real>(const_cast<double*>(p))[0],xmax=reg_real::Buffer<Real>(const_cast<double*>(p))[0],ymin=reg_real::Buffer<Real>(const_cast<double*>(p))[1],ymax=reg_real::Buffer<Real>(const_cast<double*>(p))[1],umin=reg_real::Buffer<Real>(const_cast<double*>(q))[0],umax=reg_real::Buffer<Real>(const_cast<double*>(q))[0],vmin=reg_real::Buffer<Real>(const_cast<double*>(q))[1],vmax=reg_real::Buffer<Real>(const_cast<double*>(q))[1];
  for(int i=1;i<n;++i){xmin=reg_real::Math<Real>::min(xmin,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]);xmax=reg_real::Math<Real>::max(xmax,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]);ymin=reg_real::Math<Real>::min(ymin,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]);ymax=reg_real::Math<Real>::max(ymax,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]);umin=reg_real::Math<Real>::min(umin,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]);umax=reg_real::Math<Real>::max(umax,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]);vmin=reg_real::Math<Real>::min(vmin,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]);vmax=reg_real::Math<Real>::max(vmax,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]);}
  reg_real::Scalar<Real> uncertainty=0;for(int i=0;i<=8;++i)for(int j=0;j<=8;++j){reg_real::Scalar<Real> x=reg_real::Math<Real>::fma(reg_real::Math<Real>::abs(xmax-xmin)*i,reg_real::Scalar<Real>(0.125),xmin),y=reg_real::Math<Real>::fma(reg_real::Math<Real>::abs(ymax-ymin)*j,reg_real::Scalar<Real>(0.125),ymin);
    reg_real::Scalar<Real> invw=reg_real::Scalar<Real>(1.0)/reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[6],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[7],y,reg_real::Buffer<Real>(const_cast<double*>(H))[8]));reg_real::Scalar<Real> u=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[0],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[1],y,reg_real::Buffer<Real>(const_cast<double*>(H))[2]))*invw;reg_real::Scalar<Real> v=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[3],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[4],y,reg_real::Buffer<Real>(const_cast<double*>(H))[5]))*invw;
    if(u<umin||v<vmin||u>umax||v>vmax)continue;
    double G[16];uncertainty_jacobian_native_r<Real>(Hn,s1*(x-cx),s1*(y-cy),G);reg_real::Scalar<Real> xx=0,yy=0,xy=0;
    for(int a=0;a<8;++a)for(int b=0;b<8;++b){xx=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(G))[a]*reg_real::Buffer<Real>(const_cast<double*>(C))[8*a+b],reg_real::Buffer<Real>(const_cast<double*>(G))[b],xx);yy=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(G))[8+a]*reg_real::Buffer<Real>(const_cast<double*>(C))[8*a+b],reg_real::Buffer<Real>(const_cast<double*>(G))[8+b],yy);xy=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(G))[a]*reg_real::Buffer<Real>(const_cast<double*>(C))[8*a+b],reg_real::Buffer<Real>(const_cast<double*>(G))[8+b],xy);}
    reg_real::Scalar<Real> tr=xx+yy,det=reg_real::Math<Real>::fma(xx,yy,-xy*xy),ev=reg_real::Scalar<Real>(0.5)*(tr+reg_real::Math<Real>::sqrt(reg_real::Math<Real>::max(reg_real::Scalar<Real>(0.),reg_real::Math<Real>::fma(tr,tr,-4*det))));uncertainty=reg_real::Math<Real>::max(uncertainty,reg_real::Math<Real>::sqrt(ev)*invs2);
  }
  leverage=uncertainty/sigma;return uncertainty;
}


// Positive finite binary64 log/log10 matching current Windows UCRT AVX/FMA path.
// Tables regenerated from 120-digit logarithms, split high/low with truncation.
namespace wbpp_ucrt_math {
__device__ __constant__ double log_hi[257] = {
  0x0.0p+0, 0x1.ff00aa0000000p-9, 0x1.fe02a60000000p-8, 0x1.7dc4750000000p-7,
  0x1.fc0a8b0000000p-7, 0x1.3cea440000000p-6, 0x1.7b91b00000000p-6, 0x1.b9fc020000000p-6,
  0x1.f829b00000000p-6, 0x1.1b0d980000000p-5, 0x1.39e87b0000000p-5, 0x1.58a5ba0000000p-5,
  0x1.77458f0000000p-5, 0x1.95c8300000000p-5, 0x1.b42dd70000000p-5, 0x1.d276b80000000p-5,
  0x1.f0a30c0000000p-5, 0x1.0759830000000p-4, 0x1.16536e0000000p-4, 0x1.253f620000000p-4,
  0x1.341d790000000p-4, 0x1.42edcb0000000p-4, 0x1.51b0730000000p-4, 0x1.60658a0000000p-4,
  0x1.6f0d280000000p-4, 0x1.7da7660000000p-4, 0x1.8c345d0000000p-4, 0x1.9ab4240000000p-4,
  0x1.a926d30000000p-4, 0x1.b78c820000000p-4, 0x1.c5e5480000000p-4, 0x1.d4313d0000000p-4,
  0x1.e270760000000p-4, 0x1.f0a30c0000000p-4, 0x1.fec9130000000p-4, 0x1.0671510000000p-3,
  0x1.0d77e70000000p-3, 0x1.1478580000000p-3, 0x1.1b72ad0000000p-3, 0x1.2266f10000000p-3,
  0x1.29552f0000000p-3, 0x1.303d710000000p-3, 0x1.371fc20000000p-3, 0x1.3dfc2b0000000p-3,
  0x1.44d2b60000000p-3, 0x1.4ba36f0000000p-3, 0x1.526e5e0000000p-3, 0x1.59338d0000000p-3,
  0x1.5ff3070000000p-3, 0x1.66acd40000000p-3, 0x1.6d60fe0000000p-3, 0x1.740f8f0000000p-3,
  0x1.7ab8900000000p-3, 0x1.815c0a0000000p-3, 0x1.87fa060000000p-3, 0x1.8e928d0000000p-3,
  0x1.9525a90000000p-3, 0x1.9bb3620000000p-3, 0x1.a23bc10000000p-3, 0x1.a8becf0000000p-3,
  0x1.af3c940000000p-3, 0x1.b5b5190000000p-3, 0x1.bc28670000000p-3, 0x1.c296850000000p-3,
  0x1.c8ff7c0000000p-3, 0x1.cf63540000000p-3, 0x1.d5c2160000000p-3, 0x1.dc1bca0000000p-3,
  0x1.e270760000000p-3, 0x1.e8c0250000000p-3, 0x1.ef0adc0000000p-3, 0x1.f550a50000000p-3,
  0x1.fb91860000000p-3, 0x1.00e6c40000000p-2, 0x1.0402590000000p-2, 0x1.071b850000000p-2,
  0x1.0a324e0000000p-2, 0x1.0d46b50000000p-2, 0x1.1058bf0000000p-2, 0x1.1368700000000p-2,
  0x1.1675ca0000000p-2, 0x1.1980d20000000p-2, 0x1.1c898c0000000p-2, 0x1.1f8ff90000000p-2,
  0x1.22941f0000000p-2, 0x1.2596010000000p-2, 0x1.2895a10000000p-2, 0x1.2b93030000000p-2,
  0x1.2e8e2b0000000p-2, 0x1.31871c0000000p-2, 0x1.347dd90000000p-2, 0x1.3772660000000p-2,
  0x1.3a64c50000000p-2, 0x1.3d54fa0000000p-2, 0x1.4043080000000p-2, 0x1.432ef20000000p-2,
  0x1.4618bc0000000p-2, 0x1.4900680000000p-2, 0x1.4be5f90000000p-2, 0x1.4ec9730000000p-2,
  0x1.51aad80000000p-2, 0x1.548a2c0000000p-2, 0x1.5767710000000p-2, 0x1.5a42ab0000000p-2,
  0x1.5d1bdb0000000p-2, 0x1.5ff3070000000p-2, 0x1.62c82f0000000p-2, 0x1.659b570000000p-2,
  0x1.686c810000000p-2, 0x1.6b3bb20000000p-2, 0x1.6e08ea0000000p-2, 0x1.70d42e0000000p-2,
  0x1.739d7f0000000p-2, 0x1.7664e10000000p-2, 0x1.792a550000000p-2, 0x1.7bede00000000p-2,
  0x1.7eaf830000000p-2, 0x1.816f410000000p-2, 0x1.842d1d0000000p-2, 0x1.86e9190000000p-2,
  0x1.89a3380000000p-2, 0x1.8c5b7c0000000p-2, 0x1.8f11e80000000p-2, 0x1.91c67e0000000p-2,
  0x1.9479410000000p-2, 0x1.972a340000000p-2, 0x1.99d9580000000p-2, 0x1.9c86b00000000p-2,
  0x1.9f323e0000000p-2, 0x1.a1dc060000000p-2, 0x1.a484090000000p-2, 0x1.a72a490000000p-2,
  0x1.a9cec90000000p-2, 0x1.ac718c0000000p-2, 0x1.af12930000000p-2, 0x1.b1b1e00000000p-2,
  0x1.b44f770000000p-2, 0x1.b6eb590000000p-2, 0x1.b985890000000p-2, 0x1.bc1e080000000p-2,
  0x1.beb4d90000000p-2, 0x1.c149ff0000000p-2, 0x1.c3dd7a0000000p-2, 0x1.c66f4e0000000p-2,
  0x1.c8ff7c0000000p-2, 0x1.cb8e070000000p-2, 0x1.ce1af00000000p-2, 0x1.d0a63a0000000p-2,
  0x1.d32fe70000000p-2, 0x1.d5b7f90000000p-2, 0x1.d83e720000000p-2, 0x1.dac3530000000p-2,
  0x1.dd46a00000000p-2, 0x1.dfc8590000000p-2, 0x1.e248810000000p-2, 0x1.e4c71a0000000p-2,
  0x1.e744260000000p-2, 0x1.e9bfa60000000p-2, 0x1.ec399d0000000p-2, 0x1.eeb20c0000000p-2,
  0x1.f128f50000000p-2, 0x1.f39e5b0000000p-2, 0x1.f6123f0000000p-2, 0x1.f884a30000000p-2,
  0x1.faf5880000000p-2, 0x1.fd64f20000000p-2, 0x1.ffd2e00000000p-2, 0x1.011fab0000000p-1,
  0x1.02552a0000000p-1, 0x1.0389ee0000000p-1, 0x1.04bdf90000000p-1, 0x1.05f14b0000000p-1,
  0x1.0723e50000000p-1, 0x1.0855c80000000p-1, 0x1.0986f40000000p-1, 0x1.0ab76b0000000p-1,
  0x1.0be72e0000000p-1, 0x1.0d163c0000000p-1, 0x1.0e44980000000p-1, 0x1.0f72410000000p-1,
  0x1.109f390000000p-1, 0x1.11cb810000000p-1, 0x1.12f7190000000p-1, 0x1.1422020000000p-1,
  0x1.154c3d0000000p-1, 0x1.1675ca0000000p-1, 0x1.179eab0000000p-1, 0x1.18c6e00000000p-1,
  0x1.19ee6b0000000p-1, 0x1.1b154b0000000p-1, 0x1.1c3b810000000p-1, 0x1.1d610f0000000p-1,
  0x1.1e85f50000000p-1, 0x1.1faa340000000p-1, 0x1.20cdcd0000000p-1, 0x1.21f0bf0000000p-1,
  0x1.23130d0000000p-1, 0x1.2434b60000000p-1, 0x1.2555bc0000000p-1, 0x1.2676200000000p-1,
  0x1.2795e10000000p-1, 0x1.28b5000000000p-1, 0x1.29d37f0000000p-1, 0x1.2af15f0000000p-1,
  0x1.2c0e9e0000000p-1, 0x1.2d2b400000000p-1, 0x1.2e47430000000p-1, 0x1.2f62a90000000p-1,
  0x1.307d730000000p-1, 0x1.3197a00000000p-1, 0x1.32b1330000000p-1, 0x1.33ca2b0000000p-1,
  0x1.34e2890000000p-1, 0x1.35fa4e0000000p-1, 0x1.37117b0000000p-1, 0x1.38280f0000000p-1,
  0x1.393e0d0000000p-1, 0x1.3a53730000000p-1, 0x1.3b68440000000p-1, 0x1.3c7c7f0000000p-1,
  0x1.3d90260000000p-1, 0x1.3ea3390000000p-1, 0x1.3fb5b80000000p-1, 0x1.40c7a40000000p-1,
  0x1.41d8fe0000000p-1, 0x1.42e9c60000000p-1, 0x1.43f9fe0000000p-1, 0x1.4509a50000000p-1,
  0x1.4618bc0000000p-1, 0x1.4727430000000p-1, 0x1.48353d0000000p-1, 0x1.4942a80000000p-1,
  0x1.4a4f850000000p-1, 0x1.4b5bd60000000p-1, 0x1.4c679a0000000p-1, 0x1.4d72d30000000p-1,
  0x1.4e7d810000000p-1, 0x1.4f87a30000000p-1, 0x1.50913c0000000p-1, 0x1.519a4c0000000p-1,
  0x1.52a2d20000000p-1, 0x1.53aad00000000p-1, 0x1.54b2460000000p-1, 0x1.55b9350000000p-1,
  0x1.56bf9d0000000p-1, 0x1.57c57f0000000p-1, 0x1.58cadb0000000p-1, 0x1.59cfb20000000p-1,
  0x1.5ad4040000000p-1, 0x1.5bd7d30000000p-1, 0x1.5cdb1d0000000p-1, 0x1.5ddde50000000p-1,
  0x1.5ee02a0000000p-1, 0x1.5fe1ed0000000p-1, 0x1.60e32f0000000p-1, 0x1.61e3ef0000000p-1,
  0x1.62e42e0000000p-1,
};
__device__ __constant__ double log_lo[257] = {
  0x0.0p+0, 0x1.5885e0250435ap-36, 0x1.620cf11f86ed2p-33, 0x1.f0214edba4a25p-32,
  0x1.f807c79f3db4ep-36, 0x1.a352ba779a52bp-33, 0x1.f56c46aa49fd5p-32, 0x1.ebe465fef5196p-32,
  0x1.cf0660099f1f8p-31, 0x1.247b2ff85945dp-30, 0x1.3fd7abf5202b6p-30, 0x1.f91c9a918d51ep-30,
  0x1.8cb73f118d3cap-31, 0x1.d91c7d6fad074p-30, 0x1.1971bec28d14cp-33, 0x1.5b616a423c78ap-30,
  0x1.162a6617cc971p-37, 0x1.66391c4c06d29p-30, 0x1.d46f5c1d0c4b8p-29, 0x1.e14282df1f6d3p-29,
  0x1.86f47424a660dp-30, 0x1.d4c8de077753ep-29, 0x1.e0c307ed24f1cp-29, 0x1.26ea18763bdd3p-29,
  0x1.5cad69737c933p-29, 0x1.af62599088901p-29, 0x1.8c66c83d6b2d0p-30, 0x1.880ceb36fb30fp-30,
  0x1.495aac6ca17a4p-29, 0x1.761db4210878cp-29, 0x1.eb78e862bac2fp-29, 0x1.9b2cd75790dd9p-30,
  0x1.c55e5cbd3d50fp-29, 0x1.162a6617cc971p-36, 0x1.dbeabaaa2e519p-32, 0x1.652cb7150c647p-30,
  0x1.9a11cb2cd2ee2p-28, 0x1.19d0ab1a28813p-29, 0x1.4bd9e80a41811p-29, 0x1.214b596faa3dfp-28,
  0x1.03fea46980bb8p-28, 0x1.1c8ffa5fd28c7p-28, 0x1.e8f743bcd96c5p-35, 0x1.d98c5395315c6p-32,
  0x1.996fa3ccfa7b2p-28, 0x1.cd2af2ad13037p-30, 0x1.d0da1bd17200ep-30, 0x1.330410ba68b75p-28,
  0x1.4f27a790e7c41p-32, 0x1.3956a86f6ff1bp-30, 0x1.c6748723551d9p-29, 0x1.500de9326cdfcp-29,
  0x1.086c848df1b59p-30, 0x1.4357ead6836ffp-31, 0x1.4832442408024p-29, 0x1.d10da8154b13dp-28,
  0x1.9e8ad68ec8260p-28, 0x1.cfbf706abaf18p-28, 0x1.fc56ac6326e23p-28, 0x1.9105e3185cf21p-28,
  0x1.d017fe5b19cc0p-28, 0x1.d1f6b48dd13fep-28, 0x1.0b63358a7e73ap-29, 0x1.63063028c211cp-29,
  0x1.e6a6886b09760p-29, 0x1.c138bb891cd03p-28, 0x1.69f7722b7221ap-28, 0x1.57d8fac1a628cp-32,
  0x1.c55e5cbd3d50fp-28, 0x1.552d2ff48fe2ep-30, 0x1.7b8b26ca431bcp-28, 0x1.92decdc1c5f6dp-29,
  0x1.abc7c551aaa8cp-28, 0x1.6b540731a354bp-28, 0x1.2d341036b89efp-28, 0x1.f9ab21a3a2e0fp-27,
  0x1.39c871afb9fbdp-29, 0x1.e6add2c81f640p-28, 0x1.35c95aa313f41p-27, 0x1.49d4582f6cc53p-29,
  0x1.7574c1c07398fp-27, 0x1.ba846dece9e8dp-27, 0x1.6999fafbc68e7p-30, 0x1.c9145e51b0103p-27,
  0x1.79ef2cb44850ap-27, 0x1.beec73de11275p-31, 0x1.ef4351af5a498p-29, 0x1.5713a493b4a50p-27,
  0x1.5c23a61385992p-27, 0x1.2a88309f57299p-27, 0x1.530faa9ac8acep-27, 0x1.5fec2d792a758p-29,
  0x1.5a517a71cbcd7p-28, 0x1.707dc3e1cd9a3p-28, 0x1.a1a9f8ef43049p-28, 0x1.409d0276b3674p-27,
  0x1.0e2f613e85bd9p-29, 0x1.0027433001e5fp-32, 0x1.5dde2836d3265p-28, 0x1.300134d7aaf04p-29,
  0x1.cb7e0b42724f5p-28, 0x1.d6e93167e6308p-29, 0x1.d1569b1526adbp-28, 0x1.e99fc338a1a41p-31,
  0x1.eb01394a11b1cp-27, 0x1.4f27a790e7c41p-31, 0x1.5ce3ca97b7af9p-29, 0x1.81f0f940ed857p-29,
  0x1.d36295d88857cp-27, 0x1.1aca1ec4af526p-29, 0x1.45743c7182726p-27, 0x1.3c491aead337ep-29,
  0x1.aef401a738931p-28, 0x1.1cede76092a29p-29, 0x1.fba8f44f82bb4p-27, 0x1.46f5f7f3c3e1ap-27,
  0x1.7055f86c9674bp-27, 0x1.b41a92b6b6e1ap-27, 0x1.43d162e927628p-27, 0x1.466174013f9b1p-27,
  0x1.b05096ad69c62p-28, 0x1.0b169150faa58p-27, 0x1.cd98b1df85da7p-28, 0x1.68b507b0f8fa8p-27,
  0x1.8422df57499bap-27, 0x1.1351586970274p-30, 0x1.17e08acba92eep-30, 0x1.6e04314dd0229p-29,
  0x1.97f3097e56d1ap-27, 0x1.356e655901286p-28, 0x1.cb761457f94d6p-31, 0x1.9af67a85a9dacp-28,
  0x1.53410931a909fp-27, 0x1.2c587206058f5p-29, 0x1.23bc358899c22p-29, 0x1.d7bf8b6d223cbp-27,
  0x1.7991ec5197ddbp-27, 0x1.a79e6bb3a9219p-27, 0x1.a4c43ed663ec5p-28, 0x1.61b5a1484f438p-27,
  0x1.b4e36f7ef0c3ap-27, 0x1.15f026acd0d1bp-30, 0x1.f36b535cecf05p-28, 0x1.ffb7fbf3eb5c6p-29,
  0x1.e6a6886b09760p-28, 0x1.135eb27f5bbc3p-28, 0x1.70be7d6f6fa57p-27, 0x1.ce43cc84ab338p-27,
  0x1.c01d7aac3bd91p-27, 0x1.5c58d07961060p-27, 0x1.628bcf941456ep-28, 0x1.c58b2a8461cd2p-27,
  0x1.3071282fb989ap-28, 0x1.20dab6a80f09cp-27, 0x1.4f8d84c397b1ep-27, 0x1.0d0ee08599e48p-27,
  0x1.d68787e37da36p-30, 0x1.66187d591bafcp-28, 0x1.2346600bae772p-29, 0x1.90377d0d61b8ep-28,
  0x1.f5e0dd966b907p-27, 0x1.9023cb79a00e2p-27, 0x1.4e05158c28ad8p-27, 0x1.bfa7b08b18ae4p-28,
  0x1.ef1e63db35f67p-27, 0x1.ec2ae39493d4fp-31, 0x1.0afe930ab2fa0p-27, 0x1.25ff8a1810dd4p-29,
  0x1.69743fb1a71a5p-27, 0x1.f9cc676785571p-26, 0x1.b524da4cbf982p-26, 0x1.a4c8b381535b8p-26,
  0x1.839be809caf2cp-26, 0x1.0968a1cb82c13p-26, 0x1.eae6a41723fb5p-26, 0x1.d9c29a380a4dbp-26,
  0x1.094aa0ada625ep-27, 0x1.973ad6fc108cap-26, 0x1.747322fdbab97p-27, 0x1.93692fa9d4221p-26,
  0x1.c5a992dfbc7d9p-26, 0x1.e1f33e102387ap-27, 0x1.64fbef14c048cp-27, 0x1.490f513ca5e3bp-27,
  0x1.7a6af4d4c799dp-28, 0x1.7574c1c07398fp-26, 0x1.7b133417f8c1cp-26, 0x1.feb9e0c176514p-26,
  0x1.19f25bb3172f7p-27, 0x1.5f68a7bbfb852p-27, 0x1.ee278497929f1p-26, 0x1.ccee006109d58p-26,
  0x1.ce081a07bd8b3p-26, 0x1.70e12981817b8p-26, 0x1.92ab6d93503d0p-29, 0x1.8cb7dd7c3b61ep-26,
  0x1.efafd0a0b78dap-27, 0x1.e907267c4288ep-26, 0x1.d31ef96780875p-26, 0x1.3430dfcd2ad50p-29,
  0x1.44d88d75bc1f9p-28, 0x1.bec0f055e04fcp-26, 0x1.d85611590b9adp-26, 0x1.320568e583229p-32,
  0x1.a891d1772f538p-26, 0x1.2edc9dabba74dp-29, 0x1.b9009a1015086p-27, 0x1.2a12a8c5b1a19p-26,
  0x1.a7885f0fdac85p-28, 0x1.f4ffcd43ac691p-26, 0x1.2243ae2640aadp-26, 0x1.46513299035d3p-26,
  0x1.b39c3a62dd725p-26, 0x1.ba6dd40049f51p-26, 0x1.51d1ed7177409p-27, 0x1.cb0f2fd7f5216p-26,
  0x1.ab150cd4e2213p-28, 0x1.cfd7bf3193844p-26, 0x1.3fff8455f1dbdp-26, 0x1.fee640b905fc9p-26,
  0x1.4e2adf548084cp-26, 0x1.b597adc1ecdd2p-28, 0x1.345bd096d3a75p-27, 0x1.101b9d2453c8bp-26,
  0x1.08ce55cc8c979p-26, 0x1.bbf017e595f71p-26, 0x1.7ce733bd393dcp-28, 0x1.33bb0a503f8a1p-29,
  0x1.0e2f613e85bd9p-28, 0x1.e67555a635b3cp-26, 0x1.ea88df73d5e8bp-29, 0x1.d17e03bda18a8p-28,
  0x1.b607d76044f7ep-26, 0x1.2adc4e71bc2fcp-26, 0x1.f99dc7362d1d9p-26, 0x1.473fa008e6a6ap-26,
  0x1.b75bb09cb0985p-29, 0x1.ea04dd10b9abap-26, 0x1.802d0d6979674p-26, 0x1.74688ccd99094p-30,
  0x1.96f16abb9df22p-27, 0x1.6e66df2aa374fp-27, 0x1.e66525ea4550ap-27, 0x1.2d02f34f20cbdp-27,
  0x1.6cfce65047188p-27, 0x1.9b78c842d58b8p-28, 0x1.735e624c24bc9p-27, 0x1.7eba1f7dd1adfp-27,
  0x1.86b3e59f65355p-26, 0x1.ce38e637f1b4dp-30, 0x1.8d82ec919edc7p-26, 0x1.c52648ddcfa37p-27,
  0x1.2482ceae1ac12p-26, 0x1.5a312311aba4fp-26, 0x1.11e236329f225p-27, 0x1.b48c8cd2f246cp-26,
  0x1.efa39ef35793cp-25,
};
__device__ __constant__ double log10_hi[257] = {
  0x0.0p+0, 0x1.bbd9e90000000p-10, 0x1.bafd470000000p-9, 0x1.4b99560000000p-8,
  0x1.b9476a0000000p-8, 0x1.1344da0000000p-7, 0x1.49b0850000000p-7, 0x1.7fe71c0000000p-7,
  0x1.b5e9080000000p-7, 0x1.ebb6af0000000p-7, 0x1.10a83a0000000p-6, 0x1.2b5b5e0000000p-6,
  0x1.45f4f50000000p-6, 0x1.6075300000000p-6, 0x1.7adc3d0000000p-6, 0x1.952a4f0000000p-6,
  0x1.af5f920000000p-6, 0x1.c97c370000000p-6, 0x1.e3806a0000000p-6, 0x1.fd6c5b0000000p-6,
  0x1.0ba01a0000000p-5, 0x1.187e120000000p-5, 0x1.25502c0000000p-5, 0x1.32167c0000000p-5,
  0x1.3ed1190000000p-5, 0x1.4b80180000000p-5, 0x1.58238e0000000p-5, 0x1.64bb910000000p-5,
  0x1.7148340000000p-5, 0x1.7dc98c0000000p-5, 0x1.8a3fad0000000p-5, 0x1.96aaac0000000p-5,
  0x1.a30a9d0000000p-5, 0x1.af5f920000000p-5, 0x1.bba9a00000000p-5, 0x1.c7e8d90000000p-5,
  0x1.d41d510000000p-5, 0x1.e0471a0000000p-5, 0x1.ec66470000000p-5, 0x1.f87aeb0000000p-5,
  0x1.02428c0000000p-4, 0x1.08426f0000000p-4, 0x1.0e3d290000000p-4, 0x1.1432c30000000p-4,
  0x1.1a23440000000p-4, 0x1.200eb60000000p-4, 0x1.25f5210000000p-4, 0x1.2bd68e0000000p-4,
  0x1.31b3050000000p-4, 0x1.378a8e0000000p-4, 0x1.3d5d330000000p-4, 0x1.432afa0000000p-4,
  0x1.48f3ed0000000p-4, 0x1.4eb8120000000p-4, 0x1.5477730000000p-4, 0x1.5a32160000000p-4,
  0x1.5fe8040000000p-4, 0x1.6599440000000p-4, 0x1.6b45df0000000p-4, 0x1.70eddb0000000p-4,
  0x1.7691400000000p-4, 0x1.7c30160000000p-4, 0x1.81ca630000000p-4, 0x1.8760300000000p-4,
  0x1.8cf1830000000p-4, 0x1.927e640000000p-4, 0x1.9806d90000000p-4, 0x1.9d8aea0000000p-4,
  0x1.a30a9d0000000p-4, 0x1.a885fa0000000p-4, 0x1.adfd070000000p-4, 0x1.b36fcb0000000p-4,
  0x1.b8de4d0000000p-4, 0x1.be48930000000p-4, 0x1.c3aea40000000p-4, 0x1.c910870000000p-4,
  0x1.ce6e410000000p-4, 0x1.d3c7da0000000p-4, 0x1.d91d580000000p-4, 0x1.de6ec00000000p-4,
  0x1.e3bc1a0000000p-4, 0x1.e9056b0000000p-4, 0x1.ee4aba0000000p-4, 0x1.f38c0c0000000p-4,
  0x1.f8c9680000000p-4, 0x1.fe02d30000000p-4, 0x1.019c2a0000000p-3, 0x1.0434f70000000p-3,
  0x1.06cbd60000000p-3, 0x1.0960c80000000p-3, 0x1.0bf3d00000000p-3, 0x1.0e84f10000000p-3,
  0x1.11142f0000000p-3, 0x1.13a18a0000000p-3, 0x1.162d080000000p-3, 0x1.18b6a90000000p-3,
  0x1.1b3e710000000p-3, 0x1.1dc4630000000p-3, 0x1.2048810000000p-3, 0x1.22cace0000000p-3,
  0x1.254b4d0000000p-3, 0x1.27c9ff0000000p-3, 0x1.2a46e80000000p-3, 0x1.2cc20b0000000p-3,
  0x1.2f3b690000000p-3, 0x1.31b3050000000p-3, 0x1.3428e20000000p-3, 0x1.369d020000000p-3,
  0x1.390f680000000p-3, 0x1.3b80160000000p-3, 0x1.3def0e0000000p-3, 0x1.405c530000000p-3,
  0x1.42c7e70000000p-3, 0x1.4531cd0000000p-3, 0x1.479a070000000p-3, 0x1.4a00970000000p-3,
  0x1.4c65800000000p-3, 0x1.4ec8c30000000p-3, 0x1.512a640000000p-3, 0x1.538a630000000p-3,
  0x1.55e8c50000000p-3, 0x1.5845890000000p-3, 0x1.5aa0b40000000p-3, 0x1.5cfa470000000p-3,
  0x1.5f52440000000p-3, 0x1.61a8ad0000000p-3, 0x1.63fd850000000p-3, 0x1.6650cd0000000p-3,
  0x1.68a2880000000p-3, 0x1.6af2b80000000p-3, 0x1.6d415e0000000p-3, 0x1.6f8e7d0000000p-3,
  0x1.71da170000000p-3, 0x1.74242e0000000p-3, 0x1.766cc40000000p-3, 0x1.78b3da0000000p-3,
  0x1.7af9730000000p-3, 0x1.7d3d910000000p-3, 0x1.7f80350000000p-3, 0x1.81c1620000000p-3,
  0x1.8401190000000p-3, 0x1.863f5c0000000p-3, 0x1.887c2e0000000p-3, 0x1.8ab7900000000p-3,
  0x1.8cf1830000000p-3, 0x1.8f2a0a0000000p-3, 0x1.9161270000000p-3, 0x1.9396db0000000p-3,
  0x1.95cb280000000p-3, 0x1.97fe100000000p-3, 0x1.9a2f950000000p-3, 0x1.9c5fb70000000p-3,
  0x1.9e8e7b0000000p-3, 0x1.a0bbdf0000000p-3, 0x1.a2e7e80000000p-3, 0x1.a512960000000p-3,
  0x1.a73bea0000000p-3, 0x1.a963e70000000p-3, 0x1.ab8a8f0000000p-3, 0x1.adafe20000000p-3,
  0x1.afd3e30000000p-3, 0x1.b1f6930000000p-3, 0x1.b417f40000000p-3, 0x1.b638070000000p-3,
  0x1.b856cf0000000p-3, 0x1.ba744b0000000p-3, 0x1.bc907f0000000p-3, 0x1.beab6c0000000p-3,
  0x1.c0c5130000000p-3, 0x1.c2dd750000000p-3, 0x1.c4f4950000000p-3, 0x1.c70a740000000p-3,
  0x1.c91f130000000p-3, 0x1.cb32740000000p-3, 0x1.cd44980000000p-3, 0x1.cf55810000000p-3,
  0x1.d165300000000p-3, 0x1.d373a60000000p-3, 0x1.d580e60000000p-3, 0x1.d78cf00000000p-3,
  0x1.d997c70000000p-3, 0x1.dba16a0000000p-3, 0x1.dda9dd0000000p-3, 0x1.dfb11f0000000p-3,
  0x1.e1b7330000000p-3, 0x1.e3bc1a0000000p-3, 0x1.e5bfd50000000p-3, 0x1.e7c2660000000p-3,
  0x1.e9c3ce0000000p-3, 0x1.ebc40e0000000p-3, 0x1.edc3280000000p-3, 0x1.efc11d0000000p-3,
  0x1.f1bdee0000000p-3, 0x1.f3b99d0000000p-3, 0x1.f5b42a0000000p-3, 0x1.f7ad980000000p-3,
  0x1.f9a5e70000000p-3, 0x1.fb9d190000000p-3, 0x1.fd932f0000000p-3, 0x1.ff882a0000000p-3,
  0x1.00be050000000p-2, 0x1.01b76a0000000p-2, 0x1.02b0430000000p-2, 0x1.03a8910000000p-2,
  0x1.04a0540000000p-2, 0x1.05978e0000000p-2, 0x1.068e3f0000000p-2, 0x1.0784670000000p-2,
  0x1.087a080000000p-2, 0x1.096f210000000p-2, 0x1.0a63b30000000p-2, 0x1.0b57bf0000000p-2,
  0x1.0c4b450000000p-2, 0x1.0d3e460000000p-2, 0x1.0e30c30000000p-2, 0x1.0f22bc0000000p-2,
  0x1.1014310000000p-2, 0x1.1105240000000p-2, 0x1.11f5940000000p-2, 0x1.12e5830000000p-2,
  0x1.13d4f00000000p-2, 0x1.14c3dd0000000p-2, 0x1.15b24a0000000p-2, 0x1.16a0370000000p-2,
  0x1.178da50000000p-2, 0x1.187a940000000p-2, 0x1.1967060000000p-2, 0x1.1a52fa0000000p-2,
  0x1.1b3e710000000p-2, 0x1.1c296c0000000p-2, 0x1.1d13eb0000000p-2, 0x1.1dfdef0000000p-2,
  0x1.1ee7770000000p-2, 0x1.1fd0860000000p-2, 0x1.20b91a0000000p-2, 0x1.21a1350000000p-2,
  0x1.2288d70000000p-2, 0x1.2370010000000p-2, 0x1.2456b30000000p-2, 0x1.253ced0000000p-2,
  0x1.2622b00000000p-2, 0x1.2707fd0000000p-2, 0x1.27ecd40000000p-2, 0x1.28d1360000000p-2,
  0x1.29b5220000000p-2, 0x1.2a989a0000000p-2, 0x1.2b7b9e0000000p-2, 0x1.2c5e2e0000000p-2,
  0x1.2d404b0000000p-2, 0x1.2e21f50000000p-2, 0x1.2f032c0000000p-2, 0x1.2fe3f20000000p-2,
  0x1.30c4470000000p-2, 0x1.31a42b0000000p-2, 0x1.32839e0000000p-2, 0x1.3362a10000000p-2,
  0x1.3441350000000p-2,
};
__device__ __constant__ double log10_lo[257] = {
  0x0.0p+0, 0x1.20abc22b2208fp-36, 0x1.10f69332e0dd4p-36, 0x1.e950de87ed257p-35,
  0x1.3f3443b626d69p-34, 0x1.45aeaa5363e57p-32, 0x1.443683ce1bf0bp-35, 0x1.989cd60c6a511p-32,
  0x1.d626f201f2e9fp-32, 0x1.94f8bb8dabdcdp-33, 0x1.088d8ef423015p-31, 0x1.80413a62b79adp-31,
  0x1.59717c0eed3c4p-31, 0x1.d4a77add44902p-37, 0x1.e763ff037300ep-31, 0x1.162d74706f6c3p-33,
  0x1.601cc1f4dbc14p-31, 0x1.af3e051f6e5bfp-33, 0x1.97a0b1e1af3ebp-31, 0x1.0a38970c002c7p-35,
  0x1.02e000057c751p-30, 0x1.55b00eecd6e0ep-30, 0x1.f86297003b5afp-34, 0x1.057b9b336a36dp-30,
  0x1.34bc84a06ea4fp-30, 0x1.643da9ea1bcadp-30, 0x1.d66a7b4f7ea2ap-30, 0x1.6b2e038f7fcefp-32,
  0x1.3e954c670f088p-32, 0x1.47209093acab3p-31, 0x1.d708fe7275da7p-30, 0x1.fdf9e7771b9e7p-30,
  0x1.827bfa70a0660p-31, 0x1.601cc1f4dbc14p-30, 0x1.637f6106a5e5bp-31, 0x1.26a13f17c624bp-30,
  0x1.93eb2ce80623ap-31, 0x1.430d1e91594dep-30, 0x1.d6b10108fa031p-30, 0x1.6879c0bbaf241p-30,
  0x1.f08015ea6bc2bp-32, 0x1.9b63dcdc6676cp-29, 0x1.b022cbcc4ab2cp-29, 0x1.917d07ddd6544p-32,
  0x1.540605703379ep-30, 0x1.cd18b947a1b60p-31, 0x1.7ad65277ca97ep-30, 0x1.1884dc59f5fa9p-30,
  0x1.711c46006d082p-30, 0x1.f092e3c3108f8p-29, 0x1.714c5e32be13ap-30, 0x1.6bba7fd734f9ap-29,
  0x1.df48fb5e08483p-32, 0x1.32f9bc74d0b95p-29, 0x1.973e848790c13p-32, 0x1.eccbc08c6586ep-30,
  0x1.115e9f9524a98p-29, 0x1.f1740593131b8p-29, 0x1.bcf8b25643835p-30, 0x1.f5fa81d8bed80p-30,
  0x1.44a4df929d9e4p-29, 0x1.29820d8220c94p-30, 0x1.a0b489304e309p-29, 0x1.f4d56aba665fep-30,
  0x1.10c9019365163p-29, 0x1.80f78fe592736p-32, 0x1.0528825c81ccap-30, 0x1.095537d6d746ap-33,
  0x1.827bfa70a0660p-30, 0x1.6b0a8ec45933cp-31, 0x1.05af81bf5dba9p-30, 0x1.7e2fa2655d515p-30,
  0x1.d59ecbfaee4bfp-31, 0x1.d8b2fda683fa3p-30, 0x1.4b8ddfd3a3737p-29, 0x1.3827e61ae1204p-30,
  0x1.c8c7b49e90f9fp-29, 0x1.9eaf01597591dp-29, 0x1.9aaa66e317b36p-30, 0x1.e725609720655p-29,
  0x1.61c33fc7aac54p-29, 0x1.9662bcf61a252p-29, 0x1.843c811c42730p-30, 0x1.064bb0b5acb36p-29,
  0x1.a340c842701a4p-31, 0x1.a8e55b58f79d6p-30, 0x1.92d219c5e9d9ap-33, 0x1.f63e60d7ffd6ap-28,
  0x1.e9b0ed9516314p-29, 0x1.923901962350cp-29, 0x1.26f8838785e81p-28, 0x1.b5b6a4caba6afp-28,
  0x1.0226adc8e761cp-32, 0x1.c4ad7313a1aedp-28, 0x1.564e87c738d17p-30, 0x1.38fecf18a6618p-28,
  0x1.d929ef5777666p-28, 0x1.9483bf08da0b8p-28, 0x1.bdd0eeeaa5826p-28, 0x1.9c4dd590237bap-28,
  0x1.af3e9e0ebcac7p-30, 0x1.5ce5382270dacp-28, 0x1.94f74532ab9bap-28, 0x1.7342795888654p-31,
  0x1.c5a000be34bf0p-31, 0x1.711c46006d082p-29, 0x1.50025b4ed8cf8p-29, 0x1.ed18bcef2d2a0p-29,
  0x1.1282e0c0a7554p-29, 0x1.d70f33359a7cap-31, 0x1.b7f7e13a84025p-29, 0x1.3306ec321891ep-28,
  0x1.fc7f8038b7550p-28, 0x1.eb0358cd71d64p-28, 0x1.a76c822859474p-28, 0x1.d0ec652de86e3p-28,
  0x1.fa4cce08658afp-29, 0x1.b84a2d2c00a9ep-28, 0x1.0a5b0f2c25bd1p-29, 0x1.dd660225bf699p-28,
  0x1.8b10f859bf037p-31, 0x1.e8823b590cbe1p-28, 0x1.61311f31e96f6p-28, 0x1.e1f875ca20f9ap-29,
  0x1.c95724939b9a5p-29, 0x1.805957a3e58e2p-28, 0x1.ff126ea9f0334p-29, 0x1.953f5598e5609p-28,
  0x1.6c16ff856c448p-28, 0x1.4cb220ff261f4p-29, 0x1.5e120d53d53a2p-28, 0x1.a527f6189f256p-28,
  0x1.856fcffd49c0fp-28, 0x1.00c2e8228d7dap-28, 0x1.113d09444dfe0p-32, 0x1.510630eea59a6p-29,
  0x1.62e780f32d711p-29, 0x1.d3ed91a10f8cfp-33, 0x1.3654a7e4bcd85p-29, 0x1.55b784980ad21p-31,
  0x1.12f2dd4b16e64p-29, 0x1.7c4add939f50cp-28, 0x1.81784627180fcp-29, 0x1.a5162c7e14961p-33,
  0x1.10c9019365163p-28, 0x1.73c4d2ba17688p-28, 0x1.ae8a5e0e93d81p-29, 0x1.ab0c6f01621afp-29,
  0x1.01e8b74dd5b66p-28, 0x1.d206fecbb5494p-29, 0x1.0b48b724fcc00p-32, 0x1.f831f0b61e229p-28,
  0x1.81a97c407bcafp-32, 0x1.e286c1ccbb7aap-28, 0x1.8630b49220a93p-29, 0x1.f0b15c1a22c5cp-32,
  0x1.55445e71c0946p-28, 0x1.be630f8066d85p-28, 0x1.599dff0d96c39p-29, 0x1.6cc85b18fb081p-28,
  0x1.4476d001ea8c8p-28, 0x1.73f889e16d31fp-28, 0x1.357100d792a87p-28, 0x1.bd179ae6101f6p-28,
  0x1.ca31056c3f6e2p-31, 0x1.d2870629c08fbp-28, 0x1.aba3880d2673fp-28, 0x1.c3633cb297da6p-29,
  0x1.1843899efea02p-29, 0x1.bccc99d2008e6p-28, 0x1.8000544bdd350p-28, 0x1.b91c226606ae1p-29,
  0x1.a7adf26b62bdfp-29, 0x1.8764fc8826ec9p-30, 0x1.f4f3de50f68f0p-30, 0x1.760ca757995e3p-32,
  0x1.c667ed3805147p-32, 0x1.733f6196adf6fp-28, 0x1.fb710f33e836bp-29, 0x1.9886eba641013p-28,
  0x1.b5368d0af8c1ap-32, 0x1.58c691b8d2971p-28, 0x1.e9465226d08fbp-32, 0x1.3587e063f0097p-28,
  0x1.618e702129f18p-28, 0x1.61c33fc7aac54p-28, 0x1.f07a68408604ap-28, 0x1.c34bfe4945421p-28,
  0x1.8b1f00e41300bp-28, 0x1.f434284d61b63p-28, 0x1.a63095e397436p-28, 0x1.4428656b919dep-28,
  0x1.6ca9201b2d9a6p-28, 0x1.738823a2a931cp-29, 0x1.c11880e179230p-28, 0x1.13ddc8d6d52fep-28,
  0x1.3eed58922e917p-28, 0x1.95992846bdd50p-29, 0x1.ddb4d5f2e278bp-31, 0x1.1a5f12a0635c4p-32,
  0x1.642f0882c3c34p-27, 0x1.aee9ba7f6475ep-29, 0x1.64b7f834a60e4p-29, 0x1.90d42e243792ep-29,
  0x1.c272008134f01p-27, 0x1.a782e16d6cf5bp-27, 0x1.4505c79da6648p-27, 0x1.ca9d4ea4dcd21p-27,
  0x1.97d3d627cd5bcp-29, 0x1.0b15cf9bcaa13p-29, 0x1.15b2063cf76ddp-28, 0x1.983e6f3aa2748p-29,
  0x1.f4c64f4ffe994p-28, 0x1.6beba7ce85a0fp-27, 0x1.b9c69fd4ea6b8p-28, 0x1.b6aa5835fa4abp-29,
  0x1.3ccc3790fedd1p-27, 0x1.9c04cc4404fe0p-29, 0x1.0734b7a75d89dp-27, 0x1.b4404c4e01612p-30,
  0x1.0c565c2ce4894p-27, 0x1.3c71441d935cdp-28, 0x1.2a492556b3b4ep-40, 0x1.0fa090341dc43p-29,
  0x1.e8f7009e3d9f4p-29, 0x1.b1bf68b048a45p-27, 0x1.eee52dffaa956p-28, 0x1.56b0900e465bdp-27,
  0x1.d929ef5777666p-27, 0x1.86ea28637e260p-27, 0x1.665aff10ca2f0p-27, 0x1.f11fdaf48ec74p-29,
  0x1.cbe1b86a4d1c7p-27, 0x1.5b05bfea87665p-29, 0x1.1cec20a1a4a1dp-27, 0x1.1cd5f0a409b9fp-27,
  0x1.53656c8265070p-27, 0x1.77ed835282260p-28, 0x1.417bc3040b9d2p-29, 0x1.08eef7b79eff2p-27,
  0x1.dc76f39dc57e9p-27, 0x1.c0493a70cf457p-27, 0x1.a83d6cea5a60cp-27, 0x1.0d6700dc557bap-28,
  0x1.4c96c12e8bd0ap-27, 0x1.d2c1993e32315p-28, 0x1.2c721135f8242p-29, 0x1.79a3e4dda747dp-29,
  0x1.cf89f6941a72bp-32, 0x1.149a702f10831p-29, 0x1.ead4b7c8175dbp-27, 0x1.e6930fe63e70ap-27,
  0x1.1e106bed9ee2fp-27, 0x1.d682b82f11c92p-29, 0x1.a07f188dba47cp-28, 0x1.0f9342dc172f6p-27,
  0x1.3ef3fde623e25p-31,
};
__device__ __constant__ double inv[257] = {
  0x1.0000000000000p+1, 0x1.fe01fe01fe020p+0, 0x1.fc07f01fc07f0p+0, 0x1.fa11caa01fa12p+0,
  0x1.f81f81f81f820p+0, 0x1.f6310aca0dbb5p+0, 0x1.f44659e4a4271p+0, 0x1.f25f644230ab5p+0,
  0x1.f07c1f07c1f08p+0, 0x1.ee9c7f8458e02p+0, 0x1.ecc07b301ecc0p+0, 0x1.eae807aba01ebp+0,
  0x1.e9131abf0b767p+0, 0x1.e741aa59750e4p+0, 0x1.e573ac901e574p+0, 0x1.e3a9179dc1a73p+0,
  0x1.e1e1e1e1e1e1ep+0, 0x1.e01e01e01e01ep+0, 0x1.de5d6e3f8868ap+0, 0x1.dca01dca01dcap+0,
  0x1.dae6076b981dbp+0, 0x1.d92f2231e7f8ap+0, 0x1.d77b654b82c34p+0, 0x1.d5cac807572b2p+0,
  0x1.d41d41d41d41dp+0, 0x1.d272ca3fc5b1ap+0, 0x1.d0cb58f6ec074p+0, 0x1.cf26e5c44bfc6p+0,
  0x1.cd85689039b0bp+0, 0x1.cbe6d9601cbe7p+0, 0x1.ca4b3055ee191p+0, 0x1.c8b265afb8a42p+0,
  0x1.c71c71c71c71cp+0, 0x1.c5894d10d4986p+0, 0x1.c3f8f01c3f8f0p+0, 0x1.c26b5392ea01cp+0,
  0x1.c0e070381c0e0p+0, 0x1.bf583ee868d8bp+0, 0x1.bdd2b899406f7p+0, 0x1.bc4fd65883e7bp+0,
  0x1.bacf914c1bad0p+0, 0x1.b951e2b18ff23p+0, 0x1.b7d6c3dda338bp+0, 0x1.b65e2e3beee05p+0,
  0x1.b4e81b4e81b4fp+0, 0x1.b37484ad806cep+0, 0x1.b2036406c80d9p+0, 0x1.b094b31d922a4p+0,
  0x1.af286bca1af28p+0, 0x1.adbe87f94905ep+0, 0x1.ac5701ac5701bp+0, 0x1.aaf1d2f87ebfdp+0,
  0x1.a98ef606a63bep+0, 0x1.a82e65130e159p+0, 0x1.a6d01a6d01a6dp+0, 0x1.a574107688a4ap+0,
  0x1.a41a41a41a41ap+0, 0x1.a2c2a87c51ca0p+0, 0x1.a16d3f97a4b02p+0, 0x1.a01a01a01a01ap+0,
  0x1.9ec8e951033d9p+0, 0x1.9d79f176b682dp+0, 0x1.9c2d14ee4a102p+0, 0x1.9ae24ea5510dap+0,
  0x1.999999999999ap+0, 0x1.9852f0d8ec0ffp+0, 0x1.970e4f80cb872p+0, 0x1.95cbb0be377aep+0,
  0x1.948b0fcd6e9e0p+0, 0x1.934c67f9b2ce6p+0, 0x1.920fb49d0e229p+0, 0x1.90d4f120190d5p+0,
  0x1.8f9c18f9c18fap+0, 0x1.8e6527af1373fp+0, 0x1.8d3018d3018d3p+0, 0x1.8bfce8062ff3ap+0,
  0x1.8acb90f6bf3aap+0, 0x1.899c0f601899cp+0, 0x1.886e5f0abb04ap+0, 0x1.87427bcc092b9p+0,
  0x1.8618618618618p+0, 0x1.84f00c2780614p+0, 0x1.83c977ab2beddp+0, 0x1.82a4a0182a4a0p+0,
  0x1.8181818181818p+0, 0x1.8060180601806p+0, 0x1.7f405fd017f40p+0, 0x1.7e225515a4f1dp+0,
  0x1.7d05f417d05f4p+0, 0x1.7beb3922e017cp+0, 0x1.7ad2208e0ecc3p+0, 0x1.79baa6bb6398bp+0,
  0x1.78a4c8178a4c8p+0, 0x1.77908119ac60dp+0, 0x1.767dce434a9b1p+0, 0x1.756cac201756dp+0,
  0x1.745d1745d1746p+0, 0x1.734f0c541fe8dp+0, 0x1.724287f46debcp+0, 0x1.713786d9c7c09p+0,
  0x1.702e05c0b8170p+0, 0x1.6f26016f26017p+0, 0x1.6e1f76b4337c7p+0, 0x1.6d1a62681c861p+0,
  0x1.6c16c16c16c17p+0, 0x1.6b1490aa31a3dp+0, 0x1.6a13cd1537290p+0, 0x1.691473a88d0c0p+0,
  0x1.6816816816817p+0, 0x1.6719f3601671ap+0, 0x1.661ec6a5122f9p+0, 0x1.6524f853b4aa3p+0,
  0x1.642c8590b2164p+0, 0x1.63356b88ac0dep+0, 0x1.623fa77016240p+0, 0x1.614b36831ae94p+0,
  0x1.6058160581606p+0, 0x1.5f66434292dfcp+0, 0x1.5e75bb8d015e7p+0, 0x1.5d867c3ece2a5p+0,
  0x1.5c9882b931057p+0, 0x1.5babcc647fa91p+0, 0x1.5ac056b015ac0p+0, 0x1.59d61f123ccaap+0,
  0x1.58ed2308158edp+0, 0x1.5805601580560p+0, 0x1.571ed3c506b3ap+0, 0x1.56397ba7c52e2p+0,
  0x1.5555555555555p+0, 0x1.54725e6bb82fep+0, 0x1.5390948f40febp+0, 0x1.52aff56a8054bp+0,
  0x1.51d07eae2f815p+0, 0x1.50f22e111c4c5p+0, 0x1.5015015015015p+0, 0x1.4f38f62dd4c9bp+0,
  0x1.4e5e0a72f0539p+0, 0x1.4d843bedc2c4cp+0, 0x1.4cab88725af6ep+0, 0x1.4bd3edda68fe1p+0,
  0x1.4afd6a052bf5bp+0, 0x1.4a27fad76014ap+0, 0x1.49539e3b2d067p+0, 0x1.4880522014880p+0,
  0x1.47ae147ae147bp+0, 0x1.46dce34596066p+0, 0x1.460cbc7f5cf9ap+0, 0x1.453d9e2c776cap+0,
  0x1.446f86562d9fbp+0, 0x1.43a2730abee4dp+0, 0x1.42d6625d51f87p+0, 0x1.420b5265e5951p+0,
  0x1.4141414141414p+0, 0x1.40782d10e6566p+0, 0x1.3fb013fb013fbp+0, 0x1.3ee8f42a5af07p+0,
  0x1.3e22cbce4a902p+0, 0x1.3d5d991aa75c6p+0, 0x1.3c995a47babe7p+0, 0x1.3bd60d9232955p+0,
  0x1.3b13b13b13b14p+0, 0x1.3a524387ac822p+0, 0x1.3991c2c187f63p+0, 0x1.38d22d366088ep+0,
  0x1.3813813813814p+0, 0x1.3755bd1c945eep+0, 0x1.3698df3de0748p+0, 0x1.35dce5f9f2af8p+0,
  0x1.3521cfb2b78c1p+0, 0x1.34679ace01346p+0, 0x1.33ae45b57bcb2p+0, 0x1.32f5ced6a1dfap+0,
  0x1.323e34a2b10bfp+0, 0x1.3187758e9ebb6p+0, 0x1.30d190130d190p+0, 0x1.301c82ac40260p+0,
  0x1.2f684bda12f68p+0, 0x1.2eb4ea1fed14bp+0, 0x1.2e025c04b8097p+0, 0x1.2d50a012d50a0p+0,
  0x1.2c9fb4d812ca0p+0, 0x1.2bef98e5a3711p+0, 0x1.2b404ad012b40p+0, 0x1.2a91c92f3c105p+0,
  0x1.29e4129e4129ep+0, 0x1.293725bb804a5p+0, 0x1.288b01288b013p+0, 0x1.27dfa38a1ce4dp+0,
  0x1.27350b8812735p+0, 0x1.268b37cd60127p+0, 0x1.25e22708092f1p+0, 0x1.2539d7e9177b2p+0,
  0x1.2492492492492p+0, 0x1.23eb79717605bp+0, 0x1.23456789abcdfp+0, 0x1.22a0122a0122ap+0,
  0x1.21fb78121fb78p+0, 0x1.21579804855e6p+0, 0x1.20b470c67c0d9p+0, 0x1.2012012012012p+0,
  0x1.1f7047dc11f70p+0, 0x1.1ecf43c7fb84cp+0, 0x1.1e2ef3b3fb874p+0, 0x1.1d8f5672e4abdp+0,
  0x1.1cf06ada2811dp+0, 0x1.1c522fc1ce059p+0, 0x1.1bb4a4046ed29p+0, 0x1.1b17c67f2bae3p+0,
  0x1.1a7b9611a7b96p+0, 0x1.19e0119e0119ep+0, 0x1.19453808ca29cp+0, 0x1.18ab083902bdbp+0,
  0x1.1811811811812p+0, 0x1.1778a191bd684p+0, 0x1.16e0689427379p+0, 0x1.1648d50fc3201p+0,
  0x1.15b1e5f75270dp+0, 0x1.151b9a3fdd5c9p+0, 0x1.1485f0e0acd3bp+0, 0x1.13f0e8d344724p+0,
  0x1.135c81135c811p+0, 0x1.12c8b89edc0acp+0, 0x1.12358e75d3033p+0, 0x1.11a3019a74826p+0,
  0x1.1111111111111p+0, 0x1.107fbbe011080p+0, 0x1.0fef010fef011p+0, 0x1.0f5edfab325a2p+0,
  0x1.0ecf56be69c90p+0, 0x1.0e40655826011p+0, 0x1.0db20a88f4696p+0, 0x1.0d24456359e3ap+0,
  0x1.0c9714fbcda3bp+0, 0x1.0c0a7868b4171p+0, 0x1.0b7e6ec259dc8p+0, 0x1.0af2f722eecb5p+0,
  0x1.0a6810a6810a7p+0, 0x1.09ddba6af8360p+0, 0x1.0953f39010954p+0, 0x1.08cabb37565e2p+0,
  0x1.0842108421084p+0, 0x1.07b9f29b8eae2p+0, 0x1.073260a47f7c6p+0, 0x1.06ab59c7912fbp+0,
  0x1.0624dd2f1a9fcp+0, 0x1.059eea0727586p+0, 0x1.05197f7d73404p+0, 0x1.04949cc1664c5p+0,
  0x1.0410410410410p+0, 0x1.038c6b78247fcp+0, 0x1.03091b51f5e1ap+0, 0x1.02864fc7729e9p+0,
  0x1.0204081020408p+0, 0x1.0182436517a37p+0, 0x1.0101010101010p+0, 0x1.0080402010080p+0,
  0x1.0000000000000p+0,
};

__device__ __noinline__ double log_positive(double x, bool base10=false) {
  unsigned long long u=__double_as_longlong(x);
  if((u&0x7ff0000000000000ull)==0x7ff0000000000000ull) {
    if(u&0x000fffffffffffffull) return __longlong_as_double(u|0x0008000000000000ull);
    return (u>>63) ? __longlong_as_double(0xfff8000000000000ull) : x;
  }
  if(x==0.0) return __longlong_as_double(0xfff0000000000000ull);
  if(x<0.0) return __longlong_as_double(0xfff8000000000000ull);
  int e=int(u>>52)-1023;
  unsigned long long m=u&0x000fffffffffffffull;
  double delta=x-1.0;
  if(e==-1023) {
    double t=__longlong_as_double(m|0x3ff0000000000000ull)-1.0;
    u=__double_as_longlong(t); e=int(u>>52)-2045;
    m=u&0x000fffffffffffffull;u=m;
  }
  if(fabs(delta)<0.0625) {
    double f=x-1.0;
    double t=f/(2.0+f), correction=f*t;
    t=t+t; double t2=t*t;
    double p=fma(0x1.9999999bac6d4p-7,t2,0x1.55555555554e6p-4);
    double q=fma(0x1.c8034c85dfff0p-12,t2,0x1.2492307f1519fp-9);
    double t3=t2*t; p=p*t3; double t7=(t3*t3)*t;
    if(!base10) return f+(fma(q,t7,p)-correction);
    p=p+q*t7; p=p-correction;
    double fh=__longlong_as_double(__double_as_longlong(f)&0xffffffff00000000ull);
    f=f-fh;p=p+f;
    double a=p*0x1.bcb7800000000p-2;
    p=p*0x1.8a93728719535p-21;
    f=fh*0x1.8a93728719535p-21;
    fh=fh*0x1.bcb7800000000p-2;
    return ((f+p)+a)+fh;
  }
  unsigned long long rounded=(u&0x000ff00000000000ull)+((u&0x0000080000000000ull)<<1);
  int idx=int(rounded>>44);
  double r=(__longlong_as_double(rounded|0x3fe0000000000000ull)-__longlong_as_double(m|0x3fe0000000000000ull))*inv[idx];
  double r2=r*r;
  double p=fma(0x1.5555555555555p-3,r,0x1.999999999999ap-3);
  double q=fma(0x1.5555555555555p-2,r,0.5);
  p=fma(p,r,0.25);double r4=r2*r2;
  r=fma(q,r2,r);r=fma(p,r4,r);
  if(base10) {
    r=r*0x1.bcb7b1526e50ep-2;
    double low=fma(0x1.3ef3fde623e25p-31,double(e),-r);
    return fma(double(e),0x1.3441350000000p-2,log10_hi[idx])+(log10_lo[idx]+low);
  }
  double low=fma(0x1.efa39ef35793cp-25,double(e),-r);
  return fma(double(e),0x1.62e42e0000000p-1,log_hi[idx])+(log_lo[idx]+low);
}
__device__ double log(double x) { return log_positive(x,false); }
__device__ double log10(double x) { return log_positive(x,true); }
} // namespace wbpp_ucrt_math

__device__ __constant__ double native_factorial_small[128]={
1.000000000000000e+000,
1.000000000000000e+000,
2.000000000000000e+000,
6.000000000000000e+000,
2.400000000000000e+001,
1.200000000000000e+002,
7.200000000000000e+002,
5.040000000000000e+003,
4.032000000000000e+004,
3.628800000000000e+005,
3.628800000000000e+006,
3.991680000000000e+007,
4.790016000000000e+008,
6.227020800000000e+009,
8.717829120000000e+010,
1.307674368000000e+012,
2.092278988800000e+013,
3.556874280960000e+014,
6.402373705728000e+015,
1.216451004088320e+017,
2.432902008176640e+018,
5.109094217170944e+019,
1.124000727777608e+021,
2.585201673888498e+022,
6.204484017332394e+023,
1.551121004333099e+025,
4.032914611266057e+026,
1.088886945041835e+028,
3.048883446117138e+029,
8.841761993739701e+030,
2.652528598121910e+032,
8.222838654177922e+033,
2.631308369336935e+035,
8.683317618811886e+036,
2.952327990396041e+038,
1.033314796638614e+040,
3.719933267899012e+041,
1.376375309122634e+043,
5.230226174666010e+044,
2.039788208119744e+046,
8.159152832478977e+047,
3.345252661316380e+049,
1.405006117752880e+051,
6.041526306337383e+052,
2.658271574788449e+054,
1.196222208654802e+056,
5.502622159812088e+057,
2.586232415111682e+059,
1.241391559253607e+061,
6.082818640342675e+062,
3.041409320171338e+064,
1.551118753287382e+066,
8.065817517094388e+067,
4.274883284060025e+069,
2.308436973392414e+071,
1.269640335365828e+073,
7.109985878048635e+074,
4.052691950487722e+076,
2.350561331282879e+078,
1.386831185456899e+080,
8.320987112741392e+081,
5.075802138772248e+083,
3.146997326038794e+085,
1.982608315404440e+087,
1.268869321858842e+089,
8.247650592082472e+090,
5.443449390774431e+092,
3.647111091818868e+094,
2.480035542436831e+096,
1.711224524281413e+098,
1.197857166996989e+100,
8.504785885678623e+101,
6.123445837688609e+103,
4.470115461512685e+105,
3.307885441519387e+107,
2.480914081139540e+109,
1.885494701666051e+111,
1.451830920282859e+113,
1.132428117820630e+115,
8.946182130782979e+116,
7.156945704626382e+118,
5.797126020747370e+120,
4.753643337012843e+122,
3.945523969720660e+124,
3.314240134565354e+126,
2.817104114380551e+128,
2.422709538367274e+130,
2.107757298379528e+132,
1.854826422573984e+134,
1.650795516090846e+136,
1.485715964481761e+138,
1.352001527678403e+140,
1.243841405464131e+142,
1.156772507081642e+144,
1.087366156656743e+146,
1.032997848823906e+148,
9.916779348709498e+149,
9.619275968248213e+151,
9.426890448883249e+153,
9.332621544394417e+155,
9.332621544394415e+157,
9.425947759838360e+159,
9.614466715035127e+161,
9.902900716486180e+163,
1.029901674514563e+166,
1.081396758240291e+168,
1.146280563734708e+170,
1.226520203196138e+172,
1.324641819451829e+174,
1.443859583202493e+176,
1.588245541522743e+178,
1.762952551090244e+180,
1.974506857221074e+182,
2.231192748659814e+184,
2.543559733472188e+186,
2.925093693493016e+188,
3.393108684451898e+190,
3.969937160808721e+192,
4.684525849754290e+194,
5.574585761207606e+196,
6.689502913449126e+198,
8.094298525273443e+200,
9.875044200833599e+202,
1.214630436702533e+205,
1.506141741511141e+207,
1.882677176888926e+209,
2.372173242880046e+211,
3.012660018457659e+213
};

__device__ double native_ln_factorial(int n){if(n<=127)return wbpp_ucrt_math::log(native_factorial_small[n]);double x=double(n+1);return (fma(x-0.5,wbpp_ucrt_math::log(x),-x)+0.91893853320467267)-1.0/((x*x)*(360.0*x));}
__device__ __noinline__ double significance_native(const double*p,const double*q,int n,const double*H,double tol,double*errors,int sample_size=4){
  const double failure=1.7976931348623157e308;if(n<=sample_size)return failure;
  double xmin=q[0],xmax=q[0],ymin=q[1],ymax=q[1];
  for(int i=0;i<n;++i){double x=p[2*i],y=p[2*i+1];double invw=1.0/fma(H[6],x,fma(H[7],y,H[8]));double dx=fma(-fma(H[0],x,fma(H[1],y,H[2])),invw,q[2*i]),dy=fma(-fma(H[3],x,fma(H[4],y,H[5])),invw,q[2*i+1]);errors[i]=sqrt(fma(dy,dy,dx*dx));xmin=fmin(xmin,q[2*i]);xmax=fmax(xmax,q[2*i]);ymin=fmin(ymin,q[2*i+1]);ymax=fmax(ymax,q[2*i+1]);}
  for(int start=n/2-1;start>=0;--start){int root=start;double v=errors[root];while(2*root+1<n){int child=2*root+1;if(child+1<n&&errors[child]<errors[child+1])++child;if(v>=errors[child])break;errors[root]=errors[child];root=child;}errors[root]=v;}
  for(int end=n-1;end>0;--end){double v=errors[end];errors[end]=errors[0];int root=0;while(2*root+1<end){int child=2*root+1;if(child+1<end&&errors[child]<errors[child+1])++child;if(v>=errors[child])break;errors[root]=errors[child];root=child;}errors[root]=v;}
  double invarea=1.0/fmax(fabs((ymax-ymin)*(xmax-xmin)),1e-12),emin=.025*tol,best=failure;
  double lnn=native_ln_factorial(n),ln4=native_ln_factorial(sample_size),base=wbpp_ucrt_math::log10(double(n-sample_size));
  for(int k=sample_size+1;k<=n;++k){double lnk=native_ln_factorial(k),a=(lnn-lnk)-native_ln_factorial(n-k),b=(lnk-ln4)-native_ln_factorial(k-sample_size);double c=(a+b)*0.43429448190325176;double r=fmax(errors[k-1],emin);double alpha=fmin(1.0,(invarea*r)*(r*3.14159265358979323846));double v=(c+base)+wbpp_ucrt_math::log10(alpha)*double(k-sample_size);best=fmin(best,v);}
  return best;
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ __noinline__ reg_real::Scalar<Real> significance_native_r(const double* p,const double* q,int n,const double* H,reg_real::Scalar<Real> tol,double* errors,int sample_size=4){
  const reg_real::Scalar<Real> failure=reg_real::Scalar<Real>(1.7976931348623157e308);if(n<=sample_size)return failure;
  reg_real::Scalar<Real> xmin=reg_real::Buffer<Real>(const_cast<double*>(q))[0],xmax=reg_real::Buffer<Real>(const_cast<double*>(q))[0],ymin=reg_real::Buffer<Real>(const_cast<double*>(q))[1],ymax=reg_real::Buffer<Real>(const_cast<double*>(q))[1];
  for(int i=0;i<n;++i){reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i],y=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1];reg_real::Scalar<Real> invw=reg_real::Scalar<Real>(1.0)/reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[6],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[7],y,reg_real::Buffer<Real>(const_cast<double*>(H))[8]));reg_real::Scalar<Real> dx=reg_real::Math<Real>::fma(-reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[0],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[1],y,reg_real::Buffer<Real>(const_cast<double*>(H))[2])),invw,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]);reg_real::Scalar<Real> dy=reg_real::Math<Real>::fma(-reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[3],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[4],y,reg_real::Buffer<Real>(const_cast<double*>(H))[5])),invw,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]);reg_real::Buffer<Real>(const_cast<double*>(errors))[i]=reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(dy,dy,dx*dx));xmin=reg_real::Math<Real>::min(xmin,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]);xmax=reg_real::Math<Real>::max(xmax,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]);ymin=reg_real::Math<Real>::min(ymin,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]);ymax=reg_real::Math<Real>::max(ymax,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]);}
  for(int start=n/2-1;start>=0;--start){int root=start;reg_real::Scalar<Real> v=reg_real::Buffer<Real>(const_cast<double*>(errors))[root];while(2*root+1<n){int child=2*root+1;if(child+1<n&&reg_real::Buffer<Real>(const_cast<double*>(errors))[child]<reg_real::Buffer<Real>(const_cast<double*>(errors))[child+1])++child;if(v>=reg_real::Buffer<Real>(const_cast<double*>(errors))[child])break;reg_real::Buffer<Real>(const_cast<double*>(errors))[root]=reg_real::Buffer<Real>(const_cast<double*>(errors))[child];root=child;}reg_real::Buffer<Real>(const_cast<double*>(errors))[root]=v;}
  for(int end=n-1;end>0;--end){reg_real::Scalar<Real> v=reg_real::Buffer<Real>(const_cast<double*>(errors))[end];reg_real::Buffer<Real>(const_cast<double*>(errors))[end]=reg_real::Buffer<Real>(const_cast<double*>(errors))[0];int root=0;while(2*root+1<end){int child=2*root+1;if(child+1<end&&reg_real::Buffer<Real>(const_cast<double*>(errors))[child]<reg_real::Buffer<Real>(const_cast<double*>(errors))[child+1])++child;if(v>=reg_real::Buffer<Real>(const_cast<double*>(errors))[child])break;reg_real::Buffer<Real>(const_cast<double*>(errors))[root]=reg_real::Buffer<Real>(const_cast<double*>(errors))[child];root=child;}reg_real::Buffer<Real>(const_cast<double*>(errors))[root]=v;}
  reg_real::Scalar<Real> invarea=reg_real::Scalar<Real>(1.0)/reg_real::Math<Real>::max(reg_real::Math<Real>::abs((ymax-ymin)*(xmax-xmin)),reg_real::Scalar<Real>(1e-12)),emin=reg_real::Scalar<Real>(.025)*tol,best=failure;
  reg_real::Scalar<Real> lnn=reg_real::Scalar<Real>(native_ln_factorial(n)),ln4=reg_real::Scalar<Real>(native_ln_factorial(sample_size)),base=reg_real::Math<Real>::log10(reg_real::Scalar<Real>(n-sample_size));
  for(int k=sample_size+1;k<=n;++k){reg_real::Scalar<Real> lnk=reg_real::Scalar<Real>(native_ln_factorial(k)),a=(lnn-lnk)-reg_real::Scalar<Real>(native_ln_factorial(n-k)),b=(lnk-ln4)-reg_real::Scalar<Real>(native_ln_factorial(k-sample_size));reg_real::Scalar<Real> c=(a+b)*reg_real::Scalar<Real>(0.43429448190325176);reg_real::Scalar<Real> r=reg_real::Math<Real>::max(reg_real::Buffer<Real>(const_cast<double*>(errors))[k-1],emin);reg_real::Scalar<Real> alpha=reg_real::Math<Real>::min(reg_real::Scalar<Real>(1.0),(invarea*r)*(r*reg_real::Scalar<Real>(3.14159265358979323846)));reg_real::Scalar<Real> v=(c+base)+reg_real::Math<Real>::log10(alpha)*reg_real::Scalar<Real>(k-sample_size);best=reg_real::Math<Real>::min(best,v);}
  return best;
}


// Exact default projective Search arithmetic, native RVA 0x5237a0.
// Requires independently audited wbpp_ucrt_math::log10.
// Compile with --fmad=false, as required by that math helper and production CMake.
// Call adaptive_needed only after improved && count>0. Default m is 2 or 4.
__device__ inline int native_prosac_pool(int n,int n0,int h,int max_iterations) {
  const double product=__dmul_rn(double(n-n0),double(h));
  const int growth=__double2int_rz(__ddiv_rn(product,double(max_iterations)));
  return min(n,n0+growth);
}
__device__ inline double native_adaptive_k(int count,int n,int m,int max_iterations) {
  const double w=__ddiv_rn(double(count),double(n));
  const double w2=__dmul_rn(w,w);
  const double pw=m==2?w2:__dmul_rn(w2,w2); // default Search m=2 or m=4 only
  double k=1.0;
  if(pw<1.0){
    if(pw<=1.0e-12)return double(max_iterations);
    const double denominator=wbpp_ucrt_math::log10(__dsub_rn(1.0,pw));
    k=__dsub_rn(1.0,__ddiv_rn(4.0,denominator));
  }
  return k;
}
__device__ inline int native_adaptive_needed(int count,int n,int m,int max_iterations) {
  const double k=native_adaptive_k(count,n,m,max_iterations);
  if(k>=double(max_iterations))return max_iterations;
  return max(50,__double2int_rz(k));
}

struct Random {
  unsigned long long s[4];
  __device__ explicit Random(unsigned long long seed){for(int i=0;i<4;++i){unsigned long long z=(seed+=0x9e3779b97f4a7c15ull);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ull;z=(z^(z>>27))*0x94d049bb133111ebull;s[i]=z^(z>>31);}}
  __device__ unsigned long long next(){unsigned long long v=s[1]*5;v=((v<<7)|(v>>57))*9;unsigned long long t=s[1]<<17;
    s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=(s[3]<<45)|(s[3]>>19);return v;}
  __device__ int uniform(int n){return int(next()%n);}
};

constexpr int kNeighborhoodPrefix=50;
constexpr int kNeighborhoodWidth=24;
// Work layout: best/work/tmp (3*n), neighbors (24*n), lengths (n),
// prefix count + query IDs (51), and one n-element scratch slice per query.
inline std::size_t registration_solver_work_ints(int n){return std::size_t(78)*n+52;}
__global__ void prepare_neighbor_queries(const double*p,const int*n_ptr,int fixed_n,
                                        WbppRegistrationOptions o,int* workspace){
  int n=n_ptr?*n_ptr:fixed_n;int* lengths=workspace+27*n,*list=workspace+28*n;
  for(int i=0;i<n;++i)lengths[i]=-2;list[0]=0;
  if(n<(o.rigid_transformations?3:8))return;
  auto grid=native_ransac_neighborhood::make_grid(p,n,kNeighborhoodWidth);
  if(grid.nx<=0||grid.ny<=0)return;
  Random random(o.seed+1);const int n0=max(3,min(n,20)),nn=min(kNeighborhoodWidth,n-1);
  const int prefix=min(kNeighborhoodPrefix,o.max_iterations);
  for(int h=0;h<prefix;++h){
    int query=random.uniform(native_prosac_pool(n,n0,h,o.max_iterations));
    random.uniform(nn); // Native local search consumes this second draw.
    if(lengths[query]==-2){lengths[query]=-3;list[++list[0]]=query;}
  }
}
__global__ void prepare_neighbor_results(const double*p,const int*n_ptr,int fixed_n,int* workspace){
  int n=n_ptr?*n_ptr:fixed_n;const int task=blockIdx.x;
  const int*list=workspace+28*n;if(task>=list[0])return;
  const int query=list[1+task];int*result=workspace+3*n+kNeighborhoodWidth*query;
  int*scratch=workspace+28*n+52+std::size_t(task)*n;
  const int count=native_ransac_neighborhood::find(p,n,query,kNeighborhoodWidth,scratch,result);
  workspace[27*n+query]=count;
}

struct Engine {
  const double* p;const double* q;int n;WbppRegistrationOptions o;
  double* H;int* best;int* work;int* tmp;double* A;double* errors;
  int* neighbor_results;int* neighbor_lengths;DltCooperativeRequest* dlt_request_state=nullptr;
  int count=0,hypotheses=0,best_hypothesis=0,best_local=0,refinements=0;
  double best_cost;
  double uncertainty=std::numeric_limits<double>::infinity();
  double leverage=std::numeric_limits<double>::infinity();
  double log_nfa=std::numeric_limits<double>::infinity();
  __device__ bool fit_model(const int* ids,int k,double* M){if(o.rigid_transformations)return rigid_fit(p,q,ids,k,M);return dlt_request_state&&k>=8?dlt_request(dlt_request_state,p,q,ids,k,M,A):fit(p,q,ids,k,M,A);}
  __device__ int cost(const double* M,int* ids,double& c,double tol,bool x_fused=false){int k=0;c=0;double t2=tol*tol;
    for(int i=0;i<n;++i){double e=x_fused?error2_x(M,p,q,i):error2(M,p,q,i);if(e<=t2){c+=e;ids[k++]=i;}else c+=t2;}return k;}
  __device__ bool consider(const double* M,const int* ids,int k,double c){if(c<best_cost&&k>=(o.rigid_transformations?2:3)){
    for(int i=0;i<9;++i)H[i]=M[i];for(int i=0;i<k;++i)best[i]=ids[i];count=k;best_cost=c;best_hypothesis=hypotheses;return true;}return false;}
  __device__ bool equal(const int* a,int na,const int* b,int nb){if(na!=nb)return false;for(int i=0;i<na;++i)if(a[i]!=b[i])return false;return true;}
  __device__ __noinline__ void optimize(const int* ids,int k){for(int i=0;i<k;++i)work[i]=ids[i];
    for(int it=0;it<8;++it){double M[9],c;if(!fit_model(work,k,M))return;int z=cost(M,tmp,c,o.tolerance,true);consider(M,tmp,z,c);
      if(equal(work,k,tmp,z))return;k=z;for(int i=0;i<k;++i)work[i]=tmp[i];}}
  __device__ __noinline__ void grow(const double* initial){double M[9];for(int i=0;i<9;++i)M[i]=initial[i];int k=0;
    for(int it=0;it<12;++it){double c;int z=cost(M,tmp,c,o.tolerance*(it<3?3-it:1));
      if(z<(o.rigid_transformations?3:4)||!fit_model(tmp,z,M))return;
      if(it>=3&&equal(work,k,tmp,z))break;k=z;for(int i=0;i<k;++i)work[i]=tmp[i];}
    double c;int z=cost(M,tmp,c,o.tolerance,true);if(consider(M,tmp,z,c))optimize(tmp,z);}
  __device__ int neighbors(int i,int* ids){
    int count=neighbor_lengths[i];
    if(count==-2){
      count=native_ransac_neighborhood::find(p,n,i,kNeighborhoodWidth,tmp,ids);
      for(int j=0;j<count;++j)neighbor_results[kNeighborhoodWidth*i+j]=ids[j];
      neighbor_lengths[i]=count;
    }else for(int j=0;j<count;++j)ids[j]=neighbor_results[kNeighborhoodWidth*i+j];
    return count;
  }
  __device__ __noinline__ bool local(int i,int j,const int* N,int nn){if(local_distance2(p,i,j)<4*o.tolerance*o.tolerance||local_distance2(q,i,j)<4*o.tolerance*o.tolerance)return false;
    bool improved=false;
    for(int reflect=0;reflect<2;++reflect){double M[9];
      if(o.rigid_transformations){double a[4]={p[2*i],p[2*i+1],p[2*j],p[2*j+1]},b[4]={q[2*i],q[2*i+1],q[2*j],q[2*j+1]};rigid_pair(a,b,reflect!=0,M);}
      else if(!native_registration_numeric::similarity_from_pair(p,q,i,j,reflect!=0,M))continue;
      int support=2;for(int t=0;t<nn;++t)if(N[t]!=j&&error2(M,p,q,N[t])<=4*o.tolerance*o.tolerance)++support;
      if(support>=4&&(support>best_local||(support>=6&&count==0))){best_local=max(best_local,support);double previous=best_cost;grow(M);if(best_cost<previous)improved=true;}
    }return improved;}
  __device__ __noinline__ void search(bool local_mode,int stage){Random random(o.seed+stage);int m=local_mode?2:4,n0=max(m+1,min(n,20)),needed=o.max_iterations;
    for(int h=0;h<needed;++h){++hypotheses;int pool=native_prosac_pool(n,n0,h,o.max_iterations);bool improved=false;
      if(local_mode){int i=random.uniform(pool),N[24];int nn=neighbors(i,N);if(nn>0)improved=local(i,N[random.uniform(nn)],N,nn);}
      else{int sample[4];for(int j=0;j<4;++j){int guard=0;bool repeated;do{sample[j]=random.uniform(pool);repeated=false;
        for(int k=0;k<j;++k)if(sample[k]==sample[j])repeated=true;}while(repeated&&++guard<100);}
        double M[9],c;if(dlt(p,q,sample,4,M,A)){int k=cost(M,tmp,c,o.tolerance);if(consider(M,tmp,k,c)){improved=true;optimize(tmp,k);}}}
      if(improved&&count)needed=native_adaptive_needed(count,n,m,o.max_iterations);
    }}
  __device__ __noinline__ bool refine(){if(count<8)return false;for(int it=0;it<5;++it){++refinements;for(int j=0;j<count;++j)work[j]=best[j];
    double M[9],c;if(!(dlt_request_state?dlt_request(dlt_request_state,p,q,work,count,M,A):fit(p,q,work,count,M,A)))break;for(int j=0;j<9;++j)H[j]=M[j];int k=cost(H,tmp,c,o.tolerance);
    bool same=equal(best,count,tmp,k);count=k;for(int j=0;j<k;++j)best[j]=tmp[j];if(same)break;}return count>=8;}
  __device__ __noinline__ bool accept(){if(count<(o.rigid_transformations?3:8))return false;
    log_nfa=significance_native(p,q,n,H,o.tolerance,errors,o.rigid_transformations?2:4);
    if(!(log_nfa<0))return false;
    if(o.rigid_transformations){uncertainty=0;leverage=0;return true;}
    uncertainty=propagated_uncertainty_native(p,q,n,best,count,H,o.tolerance,leverage);
    return uncertainty<=.25*o.tolerance||leverage<=2.;
  }
};
template<class Real>
struct Engine_r {
  const double*  p;const double*  q;int n;WbppRegistrationOptions o;
  double*  H;int* best;int* work;int* tmp;double*  A;double*  errors;
  int* neighbor_results;int* neighbor_lengths;DltCooperativeRequest* dlt_request_state=nullptr;
  int count=0,hypotheses=0,best_hypothesis=0,best_local=0,refinements=0;
  reg_real::Scalar<Real> best_cost;
  reg_real::Scalar<Real> uncertainty=std::numeric_limits<double>::infinity();
  reg_real::Scalar<Real> leverage=std::numeric_limits<double>::infinity();
  reg_real::Scalar<Real> log_nfa=std::numeric_limits<double>::infinity();
  __device__ bool fit_model(const int* ids,int k,double*  M){if(o.rigid_transformations)return rigid_fit_r<Real>(p,q,ids,k,M);return dlt_request_state&&k>=8?dlt_request_r<Real>(dlt_request_state,p,q,ids,k,M,A):fit_r<Real>(p,q,ids,k,M,A);}
  __device__ int cost(const double*  M,int* ids,reg_real::Scalar<Real>& c,reg_real::Scalar<Real> tol,bool x_fused=false){int k=0;c=0;reg_real::Scalar<Real> t2=tol*tol;
    for(int i=0;i<n;++i){reg_real::Scalar<Real> e=x_fused?error2_x_r<Real>(M,p,q,i):error2_r<Real>(M,p,q,i);if(e<=t2){c+=e;ids[k++]=i;}else c+=t2;}return k;}
  __device__ bool consider(const double*  M,const int* ids,int k,reg_real::Scalar<Real> c){if(c<best_cost&&k>=(o.rigid_transformations?2:3)){
    for(int i=0;i<9;++i)reg_real::Buffer<Real>(const_cast<double*>(H))[i]=reg_real::Buffer<Real>(const_cast<double*>(M))[i];for(int i=0;i<k;++i)best[i]=ids[i];count=k;best_cost=c;best_hypothesis=hypotheses;return true;}return false;}
  __device__ bool equal(const int* a,int na,const int* b,int nb){if(na!=nb)return false;for(int i=0;i<na;++i)if(a[i]!=b[i])return false;return true;}
  __device__ __noinline__ void optimize(const int* ids,int k){for(int i=0;i<k;++i)work[i]=ids[i];
    for(int it=0;it<8;++it){double M[9];reg_real::Scalar<Real> c;if(!fit_model(work,k,M))return;int z=cost(M,tmp,c,reg_real::Scalar<Real>(o.tolerance),true);consider(M,tmp,z,c);
      if(equal(work,k,tmp,z))return;k=z;for(int i=0;i<k;++i)work[i]=tmp[i];}}
  __device__ __noinline__ void grow(const double*  initial){double M[9];for(int i=0;i<9;++i)reg_real::Buffer<Real>(const_cast<double*>(M))[i]=reg_real::Buffer<Real>(const_cast<double*>(initial))[i];int k=0;
    for(int it=0;it<12;++it){reg_real::Scalar<Real> c;int z=cost(M,tmp,c,reg_real::Scalar<Real>(o.tolerance)*(it<3?3-it:1));
      if(z<(o.rigid_transformations?3:4)||!fit_model(tmp,z,M))return;
      if(it>=3&&equal(work,k,tmp,z))break;k=z;for(int i=0;i<k;++i)work[i]=tmp[i];}
    reg_real::Scalar<Real> c;int z=cost(M,tmp,c,reg_real::Scalar<Real>(o.tolerance),true);if(consider(M,tmp,z,c))optimize(tmp,z);}
  __device__ int neighbors(int i,int* ids){
    int count=neighbor_lengths[i];
    if(count==-2){
      count=native_ransac_neighborhood::find(p,n,i,kNeighborhoodWidth,tmp,ids);
      for(int j=0;j<count;++j)neighbor_results[kNeighborhoodWidth*i+j]=ids[j];
      neighbor_lengths[i]=count;
    }else for(int j=0;j<count;++j)ids[j]=neighbor_results[kNeighborhoodWidth*i+j];
    return count;
  }
  __device__ __noinline__ bool local(int i,int j,const int* N,int nn){if(local_distance2_r<Real>(p,i,j)<4*reg_real::Scalar<Real>(o.tolerance)*reg_real::Scalar<Real>(o.tolerance)||local_distance2_r<Real>(q,i,j)<4*reg_real::Scalar<Real>(o.tolerance)*reg_real::Scalar<Real>(o.tolerance))return false;
    bool improved=false;
    for(int reflect=0;reflect<2;++reflect){double M[9];
      if(o.rigid_transformations){double a[4]={double(p[2*i]),double(p[2*i+1]),double(p[2*j]),double(p[2*j+1])};double b[4]={double(q[2*i]),double(q[2*i+1]),double(q[2*j]),double(q[2*j+1])};rigid_pair_r<Real>(a,b,reflect!=0,M);}
      else if(!native_registration_numeric::similarity_from_pair_r<Real>(p,q,i,j,reflect!=0,M))continue;
      int support=2;for(int t=0;t<nn;++t)if(N[t]!=j&&error2_r<Real>(M,p,q,N[t])<=4*reg_real::Scalar<Real>(o.tolerance)*reg_real::Scalar<Real>(o.tolerance))++support;
      if(support>=4&&(support>best_local||(support>=6&&count==0))){best_local=max(best_local,support);reg_real::Scalar<Real> previous=best_cost;grow(M);if(best_cost<previous)improved=true;}
    }return improved;}
  __device__ __noinline__ void search(bool local_mode,int stage){Random random(o.seed+stage);int m=local_mode?2:4,n0=max(m+1,min(n,20)),needed=o.max_iterations;
    for(int h=0;h<needed;++h){++hypotheses;int pool=native_prosac_pool(n,n0,h,o.max_iterations);bool improved=false;
      if(local_mode){int i=random.uniform(pool),N[24];int nn=neighbors(i,N);if(nn>0)improved=local(i,N[random.uniform(nn)],N,nn);}
      else{int sample[4];for(int j=0;j<4;++j){int guard=0;bool repeated;do{sample[j]=random.uniform(pool);repeated=false;
        for(int k=0;k<j;++k)if(sample[k]==sample[j])repeated=true;}while(repeated&&++guard<100);}
        double M[9];reg_real::Scalar<Real> c;if(dlt_r<Real>(p,q,sample,4,M,A)){int k=cost(M,tmp,c,reg_real::Scalar<Real>(o.tolerance));if(consider(M,tmp,k,c)){improved=true;optimize(tmp,k);}}}
      if(improved&&count)needed=native_adaptive_needed(count,n,m,o.max_iterations);
    }}
  __device__ __noinline__ bool refine(){if(count<8)return false;for(int it=0;it<5;++it){++refinements;for(int j=0;j<count;++j)work[j]=best[j];
    double M[9];reg_real::Scalar<Real> c;if(!(dlt_request_state?dlt_request_r<Real>(dlt_request_state,p,q,work,count,M,A):fit_r<Real>(p,q,work,count,M,A)))break;for(int j=0;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(H))[j]=reg_real::Buffer<Real>(const_cast<double*>(M))[j];int k=cost(H,tmp,c,reg_real::Scalar<Real>(o.tolerance));
    bool same=equal(best,count,tmp,k);count=k;for(int j=0;j<k;++j)best[j]=tmp[j];if(same)break;}return count>=8;}
  __device__ __noinline__ bool accept(){if(count<(o.rigid_transformations?3:8))return false;
    log_nfa=significance_native_r<Real>(p,q,n,H,reg_real::Scalar<Real>(o.tolerance),errors,o.rigid_transformations?2:4);
    if(!(log_nfa<0))return false;
    if(o.rigid_transformations){uncertainty=0;leverage=0;return true;}
    uncertainty=propagated_uncertainty_native_r<Real>(p,q,n,best,count,H,reg_real::Scalar<Real>(o.tolerance),leverage);
    return uncertainty<=reg_real::Scalar<Real>(.25)*reg_real::Scalar<Real>(o.tolerance)||leverage<=reg_real::Scalar<Real>(2.);
  }
};


__global__ void solve(const double* p,const double* q,const int* n_ptr,int fixed_n,
                      WbppRegistrationOptions o,double* H,std::uint8_t* mask,double* residuals,
                      WbppRegistrationSummary* result,int* workspace,double* A,double* errors) {
  if(threadIdx.x||blockIdx.x)return;int n=n_ptr?*n_ptr:fixed_n;*result={};result->pairs=n;identity(H);
  for(int i=0;i<n;++i){mask[i]=0;residuals[i]=CUDART_INF;}
  if(n<(o.rigid_transformations?3:8)){result->failure=1;return;}
  Engine e{p,q,n,o,H,workspace,workspace+n,workspace+2*n,A,errors,workspace+3*n,workspace+27*n};e.best_cost=n*o.tolerance*o.tolerance;
  e.search(true,1);bool ok=o.rigid_transformations?e.accept():(e.refine()&&e.accept());if(!ok&&!o.rigid_transformations){e.search(false,2);ok=e.refine()&&e.accept();}
  result->hypotheses=e.hypotheses;result->best_hypothesis=e.best_hypothesis;result->refinement_iterations=e.refinements;
  result->log_nfa=e.log_nfa;result->uncertainty=e.uncertainty;result->leverage=e.leverage;
  if(!ok){result->failure=2;identity(H);return;}
  double ss=0;int count=0;for(int i=0;i<n;++i){double dx,dy;fused_residuals(H,p,q,i,dx,dy);dx=fabs(dx);dy=fabs(dy);
    residuals[i]=sqrt(dx*dx+dy*dy);mask[i]=(dx<=o.tolerance&&dy<=o.tolerance);if(mask[i]){++count;ss+=dx*dx+dy*dy;}}
  result->success=1;result->inliers=count;result->rms=sqrt(ss/count);
}
__device__ __noinline__ void solve_controller(const double*p,const double*q,const int*n_ptr,int fixed_n,WbppRegistrationOptions o,double*H,std::uint8_t*mask,double*residuals,WbppRegistrationSummary*result,int*workspace,double*A,double*errors,DltCooperativeRequest*request){
  int n=n_ptr?*n_ptr:fixed_n;*result={};result->pairs=n;identity(H);
  for(int i=0;i<n;++i){mask[i]=0;residuals[i]=CUDART_INF;}
  if(n<(o.rigid_transformations?3:8)){result->failure=1;return;}
  Engine e{p,q,n,o,H,workspace,workspace+n,workspace+2*n,A,errors,workspace+3*n,workspace+27*n,request};e.best_cost=n*o.tolerance*o.tolerance;
  e.search(true,1);bool ok=o.rigid_transformations?e.accept():(e.refine()&&e.accept());if(!ok&&!o.rigid_transformations){e.search(false,2);ok=e.refine()&&e.accept();}
  result->hypotheses=e.hypotheses;result->best_hypothesis=e.best_hypothesis;result->refinement_iterations=e.refinements;
  result->log_nfa=e.log_nfa;result->uncertainty=e.uncertainty;result->leverage=e.leverage;
  if(!ok){result->failure=2;identity(H);return;}
  double ss=0;int count=0;for(int i=0;i<n;++i){double dx,dy;fused_residuals(H,p,q,i,dx,dy);dx=fabs(dx);dy=fabs(dy);
    residuals[i]=sqrt(dx*dx+dy*dy);mask[i]=(dx<=o.tolerance&&dy<=o.tolerance);if(mask[i]){++count;ss+=dx*dx+dy*dy;}}
  result->success=1;result->inliers=count;result->rms=sqrt(ss/count);

}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__device__ __noinline__ void solve_controller_r(const double* p,const double* q,const int*n_ptr,int fixed_n,WbppRegistrationOptions o,double* H,std::uint8_t*mask,double* residuals,WbppRegistrationSummary*result,int*workspace,double* A,double* errors,DltCooperativeRequest*request){
  int n=n_ptr?*n_ptr:fixed_n;*result={};result->pairs=n;identity_r<Real>(H);
  for(int i=0;i<n;++i){mask[i]=0;reg_real::Buffer<Real>(const_cast<double*>(residuals))[i]=CUDART_INF;}
  if(n<(o.rigid_transformations?3:8)){result->failure=1;return;}
  Engine_r<Real> e{p,q,n,o,H,workspace,workspace+n,workspace+2*n,A,errors,workspace+3*n,workspace+27*n,request};e.best_cost=n*reg_real::Scalar<Real>(o.tolerance)*reg_real::Scalar<Real>(o.tolerance);
  e.search(true,1);bool ok=o.rigid_transformations?e.accept():(e.refine()&&e.accept());if(!ok&&!o.rigid_transformations){e.search(false,2);ok=e.refine()&&e.accept();}
  result->hypotheses=e.hypotheses;result->best_hypothesis=e.best_hypothesis;result->refinement_iterations=e.refinements;
  result->log_nfa=double(e.log_nfa);result->uncertainty=double(e.uncertainty);result->leverage=double(e.leverage);
  if(!ok){result->failure=2;identity_r<Real>(H);return;}
  reg_real::Scalar<Real> ss=0;int count=0;for(int i=0;i<n;++i){reg_real::Scalar<Real> dx,dy;fused_residuals_r<Real>(H,p,q,i,dx,dy);dx=reg_real::Math<Real>::abs(dx);dy=reg_real::Math<Real>::abs(dy);
    reg_real::Buffer<Real>(const_cast<double*>(residuals))[i]=reg_real::Math<Real>::sqrt(dx*dx+dy*dy);mask[i]=(dx<=reg_real::Scalar<Real>(o.tolerance)&&dy<=reg_real::Scalar<Real>(o.tolerance));if(mask[i]){++count;ss+=dx*dx+dy*dy;}}
  result->success=1;result->inliers=count;result->rms=double(reg_real::Math<Real>::sqrt(ss/count));

}



__global__ void solve_with_cooperative_dlt(const double*p,const double*q,const int*n_ptr,int fixed_n,WbppRegistrationOptions o,double*H,std::uint8_t*mask,double*residuals,WbppRegistrationSummary*result,int*workspace,double*A,double*errors){
 if(blockIdx.x||blockDim.x!=160)return;__shared__ DltCooperativeRequest request;__shared__ DltBarrier gate;
 if(threadIdx.x==0){init(&gate,129);request.gate=&gate;}__syncthreads();
 if(threadIdx.x>0&&threadIdx.x<32)return;
 if(threadIdx.x==0){solve_controller(p,q,n_ptr,fixed_n,o,H,mask,residuals,result,workspace,A,errors,&request);request.command=2;gate.arrive_and_wait();}
 else for(;;){
  gate.arrive_and_wait();if(request.command==2)break;
  dlt_cooperative_state(p,q,request.ids,request.n,request.H,A,request.scratch,&gate);
  gate.arrive_and_wait();
 }
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__global__ void solve_with_cooperative_dlt_r(const double* p,const double* q,const int*n_ptr,int fixed_n,WbppRegistrationOptions o,double* H,std::uint8_t*mask,double* residuals,WbppRegistrationSummary*result,int*workspace,double* A,double* errors){
 if(blockIdx.x||blockDim.x!=160)return;__shared__ DltCooperativeRequest request;__shared__ DltBarrier gate;
 if(threadIdx.x==0){init(&gate,129);request.gate=&gate;}__syncthreads();
 if(threadIdx.x>0&&threadIdx.x<32)return;
 if(threadIdx.x==0){solve_controller_r<Real>(p,q,n_ptr,fixed_n,o,H,mask,residuals,result,workspace,A,errors,&request);request.command=2;gate.arrive_and_wait();}
 else for(;;){
  gate.arrive_and_wait();if(request.command==2)break;
  dlt_cooperative_state_r<Real>(p,q,request.ids,request.n,request.H,A,request.scratch,&gate);
  gate.arrive_and_wait();
 }
}


void registration_solver(const double*p,const double*q,const int*n_ptr,int fixed_n,
                         WbppRegistrationOptions o,double*H,std::uint8_t*mask,double*residuals,
                         WbppRegistrationSummary*result,int*workspace,double*A,double*errors){
  prepare_neighbor_queries<<<1,1>>>(p,n_ptr,fixed_n,o,workspace);
  prepare_neighbor_results<<<kNeighborhoodPrefix,1>>>(p,n_ptr,fixed_n,workspace);
  WBPP_REGISTRATION_LAUNCH(solve_with_cooperative_dlt,solve_with_cooperative_dlt_r,(1,160),(p,q,n_ptr,fixed_n,o,H,mask,residuals,result,workspace,A,errors));
}
__global__ void direct_homography(const double*p,const double*q,int n,double*H,double*inverse_H,double*residuals,int*success,int*ids,double*A){
  if(blockIdx.x||threadIdx.x)return;for(int i=0;i<n;++i)ids[i]=i;
  *success=dlt(p,q,ids,n,H,A)?1:0;if(!*success)return;if(inverse_H&&!inverse3(H,inverse_H)){*success=0;return;}
  for(int i=0;i<n;++i){double u,v;native_registration_numeric::project(H,p[2*i],p[2*i+1],u,v);
    double dx=u-q[2*i],dy=v-q[2*i+1];residuals[i]=sqrt(fma(dy,dy,dx*dx));}
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__global__ void direct_homography_r(const double* p,const double* q,int n,double* H,double* inverse_H,double* residuals,int*success,int*ids,double* A){
  if(blockIdx.x||threadIdx.x)return;for(int i=0;i<n;++i)ids[i]=i;
  *success=dlt_r<Real>(p,q,ids,n,H,A)?1:0;if(!*success)return;if(inverse_H&&!inverse3_r<Real>(H,inverse_H)){*success=0;return;}
  for(int i=0;i<n;++i){reg_real::Scalar<Real> u,v;native_registration_numeric::project_r<Real>(H,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i],reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1],u,v);
    reg_real::Scalar<Real> dx=u-reg_real::Buffer<Real>(const_cast<double*>(q))[2*i],dy=v-reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1];reg_real::Buffer<Real>(const_cast<double*>(residuals))[i]=reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(dy,dy,dx*dx));}
}

__global__ void direct_homography_cooperative(const double*p,const double*q,int n,double*H,double*inverse_H,double*residuals,int*success,int*ids,double*A){
 if(blockIdx.x||blockDim.x!=128)return;const int lane=threadIdx.x;
 for(int i=lane;i<n;i+=blockDim.x)ids[i]=i;__syncthreads();
 const bool okay=dlt_cooperative(p,q,ids,n,H,A);
 if(lane==0){*success=okay?1:0;if(*success&&inverse_H&&!inverse3(H,inverse_H))*success=0;}
 __syncthreads();if(!*success)return;
 for(int i=lane;i<n;i+=blockDim.x){double u,v;native_registration_numeric::project(H,p[2*i],p[2*i+1],u,v);double dx=u-q[2*i],dy=v-q[2*i+1];residuals[i]=sqrt(fma(dy,dy,dx*dx));}
}
// Selectable registration solver arithmetic; FP64 uses the original body.
template<class Real>
__global__ void direct_homography_cooperative_r(const double* p,const double* q,int n,double* H,double* inverse_H,double* residuals,int*success,int*ids,double* A){
 if(blockIdx.x||blockDim.x!=128)return;const int lane=threadIdx.x;
 for(int i=lane;i<n;i+=blockDim.x)ids[i]=i;__syncthreads();
 const bool okay=dlt_cooperative_r<Real>(p,q,ids,n,H,A);
 if(lane==0){*success=okay?1:0;if(*success&&inverse_H&&!inverse3_r<Real>(H,inverse_H))*success=0;}
 __syncthreads();if(!*success)return;
 for(int i=lane;i<n;i+=blockDim.x){reg_real::Scalar<Real> u,v;native_registration_numeric::project_r<Real>(H,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i],reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1],u,v);reg_real::Scalar<Real> dx=u-reg_real::Buffer<Real>(const_cast<double*>(q))[2*i],dy=v-reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1];reg_real::Buffer<Real>(const_cast<double*>(residuals))[i]=reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(dy,dy,dx*dx));}
}


}  // namespace

void glass_wbpp_direct_homography(const double*p,const double*q,int n,double*H,double*inverse_H,double*residuals,int*success){
  WbppMeasurementVector<int> ids(n);WbppMeasurementVector<double>A(std::max(std::size_t(n)*18,std::size_t(81)));
  WBPP_REGISTRATION_LAUNCH(direct_homography_cooperative,direct_homography_cooperative_r,(1,128),(p,q,n,H,inverse_H,residuals,success,ptr(ids),ptr(A)));
  checked(cudaGetLastError());checked(wbpp_registration_synchronize());
}

void glass_wbpp_polygon_descriptors(const double* xy,int n,int per,float* descriptors,int* ids,int* scales){
  int k=per+3;WbppMeasurementVector<int> neighbors_buffer(std::size_t(n)*k);
  nearest<<<(n+127)/128,128>>>(xy,n,k,ptr(neighbors_buffer));
  polygons<<<(n*per+127)/128,128>>>(xy,n,per,k,ptr(neighbors_buffer),descriptors,ids,scales);
  checked(cudaGetLastError());checked(wbpp_registration_synchronize());
}

void glass_wbpp_fit_pairs(const double* reference,const double* source,int n,const WbppRegistrationOptions& o,
                         double* H,std::uint8_t* mask,double* residuals,WbppRegistrationSummary* summary){
  WbppMeasurementVector<int> work(registration_solver_work_ints(n));WbppMeasurementVector<double> A(std::max(std::size_t(n)*18,std::size_t(81))),errors(n);
  registration_solver(reference,source,nullptr,n,o,H,mask,residuals,summary,ptr(work),ptr(A),ptr(errors));
  checked(cudaGetLastError());checked(wbpp_registration_synchronize());
}

void glass_wbpp_unique_descriptors(const int* ids,int n,int* order,int* count){
  descriptor_unique_parallel(ids,n,order,count);checked(cudaGetLastError());checked(wbpp_registration_synchronize());
}

void glass_wbpp_resolve_registration_votes(const int* votes,int nr,int ns,int* records,int* count){
  auto begin=thrust::make_counting_iterator<int>(0),end=begin+nr*ns;
  int nonzero=static_cast<int>(thrust::count_if(wbpp_measurement_policy(),begin,end,PositiveVote{votes}));
  WbppMeasurementVector<int> indices(nonzero),scratch(std::size_t(nr)*3+ns);
  WbppMeasurementVector<native_vote_order::VoteRecord> sparse(nonzero);
  if(nonzero){
    thrust::copy_if(wbpp_measurement_policy(),begin,end,indices.begin(),PositiveVote{votes});
    vote_records<<<(nonzero+127)/128,128>>>(votes,ptr(indices),nonzero,ns,ptr(sparse));
  }
  resolve_votes_parallel(ptr(sparse),nonzero,nr,ns,ptr(scratch),records,count);
  checked(cudaGetLastError());checked(wbpp_registration_synchronize());
}

void glass_wbpp_match_triangles(const double* reference,int nr,const double* source,int ns,const WbppRegistrationOptions& o,
                              double* H,int* pair_indices,int* quality,std::uint8_t* mask,double* residuals,WbppRegistrationSummary* summary){
  int rp=native_triangles::per_star(nr,o.descriptors_per_star),sp=native_triangles::per_star(ns,o.descriptors_per_star);
  int rd=nr*rp,sd=ns*sp;
  WbppMeasurementVector<native_triangles::Descriptor> rdesc(rd),sdesc(sd);
  WbppMeasurementVector<native_triangles::Neighbor> rn(std::size_t(rd)*2),sn(std::size_t(sd)*2);
  WbppMeasurementVector<int> counts(2),votes(std::size_t(nr)*ns),records(std::size_t(nr)*4),nout(1),work(registration_solver_work_ints(nr));
  WbppMeasurementVector<double> p(std::size_t(nr)*2),q(std::size_t(nr)*2),A(std::max(std::size_t(nr)*18,std::size_t(81))),errors(nr);
  WBPP_REGISTRATION_LAUNCH(native_triangles::build_raw,native_triangles::build_raw_r,((nr+127)/128,128),(reference,nullptr,nr,o.descriptors_per_star,false,o.use_scale,ptr(rn),ptr(rdesc)));
  WBPP_REGISTRATION_LAUNCH(native_triangles::build_raw,native_triangles::build_raw_r,((ns+127)/128,128),(source,nullptr,ns,o.descriptors_per_star,false,o.use_scale,ptr(sn),ptr(sdesc)));
  native_triangles::sort_unique<<<1,1>>>(ptr(rdesc),rd,ptr(counts));
  native_triangles::sort_unique<<<1,1>>>(ptr(sdesc),sd,ptr(counts)+1);
  WBPP_REGISTRATION_LAUNCH(native_triangles::accumulate,native_triangles::accumulate_r,(256,256),(ptr(rdesc),ptr(counts),ptr(sdesc),ptr(counts)+1,ns,false,o.use_scale,o.scale_tolerance,ptr(votes)));
  glass_wbpp_resolve_registration_votes(ptr(votes),nr,ns,ptr(records),ptr(nout));
  gather_pairs<<<(nr+127)/128,128>>>(reference,source,ptr(records),ptr(nout),pair_indices,quality,ptr(p),ptr(q));
  registration_solver(ptr(p),ptr(q),ptr(nout),0,o,H,mask,residuals,summary,ptr(work),ptr(A),ptr(errors));
  checked(cudaGetLastError());checked(wbpp_registration_synchronize());
}
__global__ void unpack_triangles(const native_triangles::Descriptor* records,const int* count,double*d,int*ids,int*scales){
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=*count)return;
  for(int j=0;j<2;++j)d[2*i+j]=records[i].r[j];for(int j=0;j<3;++j)ids[3*i+j]=records[i].ids[j];scales[i]=records[i].perimeter;
}
__global__ void set_triangle_count(int* count,int n){*count=n;}
void glass_wbpp_triangle_descriptors(const double*xy,int n,int per,bool scale,bool unique,double*d,int*ids,int*scales,int*count){
  int k=n*native_triangles::per_star(n,per);
  WbppMeasurementVector<native_triangles::Descriptor> records(k);
  WbppMeasurementVector<native_triangles::Neighbor> scratch(std::size_t(k)*2);
  WBPP_REGISTRATION_LAUNCH(native_triangles::build_raw,native_triangles::build_raw_r,((n+127)/128,128),(xy,nullptr,n,per,false,scale,ptr(scratch),ptr(records)));
  if(unique)native_triangles::sort_unique<<<1,1>>>(ptr(records),k,count);else set_triangle_count<<<1,1>>>(count,k);
  unpack_triangles<<<(k+127)/128,128>>>(ptr(records),count,d,ids,scales);
  checked(cudaGetLastError());checked(wbpp_registration_synchronize());
}

void glass_wbpp_match_catalogs(const double* reference,int nr,const double* source,int ns,const WbppRegistrationOptions& o,
                              double* H,int* pair_indices,int* quality,std::uint8_t* mask,double* residuals,WbppRegistrationSummary* summary){
  if(o.use_triangles){glass_wbpp_match_triangles(reference,nr,source,ns,o,H,pair_indices,quality,mask,residuals,summary);return;}
  int rp=std::min(o.descriptors_per_star,nr-4),sp=std::min(o.descriptors_per_star,ns-4),rd=nr*rp,sd=ns*sp;
  WbppMeasurementVector<float> rdesc(std::size_t(rd)*6),sdesc(std::size_t(sd)*6),sx(sd);
  WbppMeasurementVector<int> ri(std::size_t(rd)*5),si(std::size_t(sd)*5),rs(rd),ss(sd),r_unique(rd),s_unique(sd),unique_counts(2),sort_order(sd),votes(std::size_t(nr)*ns),records(std::size_t(nr)*4),nout(1),work(registration_solver_work_ints(nr));
  WbppMeasurementVector<double> p(std::size_t(nr)*2),q(std::size_t(nr)*2),A(std::max(std::size_t(nr)*18,std::size_t(81))),errors(nr);
  glass_wbpp_polygon_descriptors(reference,nr,rp,ptr(rdesc),ptr(ri),ptr(rs));
  glass_wbpp_polygon_descriptors(source,ns,sp,ptr(sdesc),ptr(si),ptr(ss));
  descriptor_unique_parallel(ptr(ri),rd,ptr(r_unique),ptr(unique_counts));
  descriptor_unique_parallel(ptr(si),sd,ptr(s_unique),ptr(unique_counts)+1);
  int counts[2];checked(wbpp_registration_copy(counts,ptr(unique_counts),2*sizeof(int),cudaMemcpyDeviceToHost));
  rd=counts[0];sd=counts[1];
  first_coordinates<<<(sd+127)/128,128>>>(ptr(sdesc),ptr(s_unique),sd,ptr(sx),ptr(sort_order));
  thrust::stable_sort_by_key(wbpp_measurement_policy(),sx.begin(),sx.begin()+sd,sort_order.begin());
  descriptor_votes<<<(rd+127)/128,128>>>(ptr(rdesc),ptr(ri),ptr(rs),ptr(r_unique),rd,ptr(sdesc),ptr(si),ptr(ss),sd,ptr(sx),ptr(sort_order),o.descriptor_tolerance,o.use_scale,o.scale_tolerance,ns,ptr(votes));
  glass_wbpp_resolve_registration_votes(ptr(votes),nr,ns,ptr(records),ptr(nout));
  gather_pairs<<<(nr+127)/128,128>>>(reference,source,ptr(records),ptr(nout),pair_indices,quality,ptr(p),ptr(q));
  registration_solver(ptr(p),ptr(q),ptr(nout),0,o,H,mask,residuals,summary,ptr(work),ptr(A),ptr(errors));
  checked(cudaGetLastError());checked(wbpp_registration_synchronize());
}


// Independent distortion model construction and transport.
#include "wbpp_registration_outer_model.cuh"
#include "wbpp_registration_outer_cohort.cuh"
static WbppDistortionModel transport_distortion(native_distortion_outer::DistortionResult& generated){
  WbppDistortionModel result;result.status=generated.status;result.count=generated.count;
  result.tolerance=generated.tolerance;result.converged=generated.converged;
  for(const auto&i:generated.iterations)result.iterations.push_back({i.matches,i.retained,i.score,i.threshold});
  if(!result.status){
    std::copy(generated.H,generated.H+9,result.H);std::copy(generated.inverseH,generated.inverseH+9,result.inverse_H);
    auto transfer=[](const wbpp_distortion::OwnedSpline&src,WbppDistortionSpline&dst){
      dst.count=src.count;std::copy(src.norm,src.norm+3,dst.normalization);dst.values.resize(3*src.count+3);
      checked(wbpp_registration_copy(dst.values.data(),src.data.p,dst.values.size()*sizeof(double),cudaMemcpyDeviceToHost));
    };
    transfer(generated.x,result.x);transfer(generated.y,result.y);
    transfer(generated.inverse_x,result.inverse_x);transfer(generated.inverse_y,result.inverse_y);
  }
  return result;
}
WbppDistortionModel glass_wbpp_distortion(const double* reference,int nr,
    const double* source,int ns,const double* bounds,const double* H,int* pairs){
  auto generated=native_distortion_outer::solve_distortion(reference,nr,source,ns,bounds,H,pairs);
  checked(cudaGetLastError());checked(wbpp_registration_synchronize());return transport_distortion(generated);
}
std::vector<WbppDistortionModel> glass_wbpp_distortion_cohort(const double* reference,int nr,
    const std::vector<const double*>&sources,const std::vector<int>&counts,
    const std::vector<const double*>&bounds,const std::vector<const double*>&matrices,
    const std::vector<int*>&pairs,bool*cohort_used){
  std::vector<native_distortion_outer::DistortionRequest>requests;
  for(size_t i=0;i<sources.size();++i)requests.push_back({reference,nr,sources[i],counts[i],bounds[i],matrices[i],pairs[i]});
  auto generated=native_distortion_outer::solve_distortion_cohort(requests,cohort_used);
  checked(cudaGetLastError());checked(wbpp_registration_synchronize());std::vector<WbppDistortionModel>result;
  for(auto&model:generated)result.push_back(transport_distortion(model));return result;
}
void glass_wbpp_distortion_grid(const WbppDistortionModel&model,int width,int height,bool reverse,double*grid){
  const auto&sx=reverse?model.inverse_x:model.x;const auto&sy=reverse?model.inverse_y:model.y;
  WbppMeasurementVector<double>dx(sx.values.size()),dy(sy.values.size());
  checked(wbpp_registration_copy(ptr(dx),sx.values.data(),sx.values.size()*sizeof(double),cudaMemcpyHostToDevice));
  checked(wbpp_registration_copy(ptr(dy),sy.values.data(),sy.values.size()*sizeof(double),cudaMemcpyHostToDevice));
  glass_wbpp_distortion_grid_from_device(model,ptr(dx),ptr(dy),width,height,reverse,grid);
  checked(cudaStreamSynchronize(nullptr));
}
void glass_wbpp_distortion_grid_from_device(const WbppDistortionModel&model,
    const double*dx,const double*dy,int width,int height,bool reverse,double*grid){
  const auto&sx=reverse?model.inverse_x:model.x;const auto&sy=reverse?model.inverse_y:model.y;
  wbpp_distortion::ModelView view{};const double*H=reverse?model.inverse_H:model.H;std::copy(H,H+9,view.H);
  view.x={sx.count,dx,dx+sx.count,dx+2*sx.count,sx.normalization[0],sx.normalization[1],sx.normalization[2]};
  view.y={sy.count,dy,dy+sy.count,dy+2*sy.count,sy.normalization[0],sy.normalization[1],sy.normalization[2]};view.incremental=true;
  int nx=1+(width+7)/8,ny=1+(height+7)/8;
  WBPP_TPS_LAUNCH(wbpp_distortion::evaluate_grid,wbpp_distortion::evaluate_grid_r,((nx*ny+127)/128,128),(view,nx,ny,0,0,8,grid));
  checked(cudaGetLastError());
}
