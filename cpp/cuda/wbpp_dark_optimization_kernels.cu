#include "wbpp_dark_optimization.hpp"
#include "wbpp_calibration_extensions.hpp"
#include "wbpp_cuda_device_guard.hpp"
#include "wbpp_real.cuh"
#include <type_traits>
#include <cuda_runtime.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#include <xmmintrin.h>
#endif

namespace {
void check(cudaError_t e,const char* what) {
  if(e!=cudaSuccess)throw std::runtime_error(std::string(what)+": "+cudaGetErrorString(e));
}
template<class T> using Vec=thrust::device_vector<T>;
template<class T> T* ptr(Vec<T>& x){return thrust::raw_pointer_cast(x.data());}
template<class T> class Temporary {
  std::shared_ptr<WbppCalibrationWorkspace> workspace_;std::unique_ptr<Vec<T>> legacy_;
  T* pointer_;std::size_t count_;
public:
  Temporary(std::size_t n,const std::shared_ptr<WbppCalibrationWorkspace>& workspace,bool zero=false)
      :workspace_(workspace),count_(n) {
    if(workspace){pointer_=reinterpret_cast<T*>(workspace->allocate(n*sizeof(T)));if(zero&&n)check(cudaMemset(pointer_,0,n*sizeof(T)),"dark device initialize");}
    else{legacy_=std::make_unique<Vec<T>>(n);pointer_=ptr(*legacy_);}
  }
  ~Temporary(){if(workspace_)workspace_->deallocate(reinterpret_cast<char*>(pointer_),count_*sizeof(T));}
  T* data(){return pointer_;}
  auto begin(){return thrust::device_pointer_cast(pointer_);}auto end(){return begin()+count_;}
};
template<class T>T* ptr(Temporary<T>& x){return x.data();}
void scalar_copy(void* out,const void* in,std::size_t bytes,const char* label,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace = {}){
  check(cudaMemcpyAsync(out,in,bytes,cudaMemcpyDeviceToHost,nullptr),label);
  if(workspace)workspace->record_transfer(0,bytes,0);
  check(cudaStreamSynchronize(nullptr),label);
}
__global__ void finite_samples(const float* a,std::size_t n,int* bad){
  const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i<n&&!isfinite(a[i]))atomicAdd(bad,1);
}

// Double buffers and bit-rank keys are unchanged. The selected arithmetic is
// performed before conversion to the original storage type.
template<class Real> __device__ double midpoint_value(double a,double b){
 if constexpr(std::is_same<Real,double>::value)return (a+b)*.5;
 else return glass_real::to_double((Real(a)+Real(b))*Real(.5));
}
template<class Real> __device__ double deviation_value(float value,double center){
 if constexpr(std::is_same<Real,double>::value)return fabs(double(value)-center);
 else return glass_real::to_double(glass_real::abs_(Real(value)-Real(center)));
}
template<class Real> __host__ __device__ void accumulate_r(Real v,Real& sum,Real& error){
 const Real y=v-error,t=sum+y;error=(t-sum)-y;sum=t;
}

__device__ double median(const float* a,std::size_t n) {
  return n&1?double(a[n/2]):(double(a[n/2-1])+double(a[n/2]))*.5;
}
template<class Real>
__global__ void bin_image(const float* in,float* out,int w,int h,int bin,int channels) {
 if constexpr(std::is_same<Real,double>::value){
  int bw=w/bin,bh=h/bin;
  std::size_t n=std::size_t(bw)*bh,i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=n*channels)return;
  int c=int(i/n),y=int(i%n/bw),x=int(i%bw);double sum=0;
  for(int dy=0;dy<bin;++dy)for(int dx=0;dx<bin;++dx)
    sum+=double(in[std::size_t(c)*w*h+std::size_t(y*bin+dy)*w+x*bin+dx]);
  out[i]=__double2float_rn(sum/double(bin*bin));

 }else{
  int bw=w/bin,bh=h/bin;
  std::size_t n=std::size_t(bw)*bh,i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=n*channels)return;
  int c=int(i/n),y=int(i%n/bw),x=int(i%bw);Real sum(0);
  for(int dy=0;dy<bin;++dy)for(int dx=0;dx<bin;++dx)
    sum+=Real(in[std::size_t(c)*w*h+std::size_t(y*bin+dy)*w+x*bin+dx]);
  out[i]=glass_real::to_float(sum/Real(bin*bin));

 }
}
template<class Real>
__global__ void median_stat(const float* sorted,std::size_t n,double* stats) {
 if constexpr(std::is_same<Real,double>::value){
  stats[0]=median(sorted,n);

 }else{
  stats[0]=n&1?double(sorted[n/2]):midpoint_value<Real>(double(sorted[n/2-1]),double(sorted[n/2]));

 }
}
template<class Real> __global__ void deviations(const float* data,double* output,std::size_t n,const double* stats) {
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n)output[i]=deviation_value<Real>(data[i],stats[0]);
}
template<class Real>
__device__ void threshold_finish(double* stats,const double* first,float low,float threshold,int channel) {
 if constexpr(std::is_same<Real,double>::value){
  double scale=1.4826*stats[1];
  float effective_low=channel>0 && threshold>0 ? float(first[3]):low;
  double t=channel==0 && threshold>0 ? double(threshold) : __fma_rn(double(effective_low),scale,stats[0]);
  stats[2]=t<0?0:t>1?1:t;
  stats[3]=channel==0 && threshold>0 ? double(__double2float_rn((stats[2]-stats[0])/scale)):double(effective_low);

 }else{
  const Real scale=Real(1.4826)*Real(stats[1]);
  const float effective_low=channel>0 && threshold>0 ? float(first[3]):low;
  const Real t=channel==0 && threshold>0 ? Real(threshold) : glass_real::fma_rn(Real(effective_low),scale,Real(stats[0]));
  stats[2]=glass_real::to_double(t<Real(0)?Real(0):t>Real(1)?Real(1):t);
  stats[3]=channel==0 && threshold>0 ? double(glass_real::to_float((Real(stats[2])-Real(stats[0]))/scale)):double(effective_low);

 }
}
template<class Real> __global__ void threshold_stat(const double* sorted,std::size_t n,double* stats,
    const double* first,float low,float threshold,int channel) {
  stats[1]=n&1?sorted[n/2]:midpoint_value<Real>(sorted[n/2-1],sorted[n/2]);
  threshold_finish<Real>(stats,first,low,threshold,channel);
}
template<class Real> __global__ void threshold_selected(double* stats,const double* first,float low,float threshold,int channel) {
  threshold_finish<Real>(stats,first,low,threshold,channel);
}
// Exact median and MAD ranks without sorting. Binned darks are finite and
// sums start at +0, so no -0.0 arises; equal values then share bits and every
// rank of a radix-sorted copy has unique bits. Ranks are refined 8 bits per
// pass: samples through the radix-sort key transform, deviations through the
// nonnegative bits of fabs(double(v)-median) as deviations() computes them.
struct RankSelection { unsigned long long remaining[2],prefix[2];int count; };
constexpr std::size_t selection_words=2*256+8+2;
__device__ __forceinline__ unsigned long long sample_key(float v) {
  const unsigned bits=__float_as_uint(v);return (bits&0x80000000u)?~bits:(bits|0x80000000u);
}
__device__ __forceinline__ float sample_value(unsigned long long key) {
  const unsigned k=static_cast<unsigned>(key);return __uint_as_float((k&0x80000000u)?(k&0x7fffffffu):~k);
}
__global__ void minus_zero_count(const float* v,std::size_t n,unsigned long long* count) {
  unsigned long long local=0;
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x)
    local+=__float_as_uint(v[i])==0x80000000u;
  for(int o=16;o;o/=2)local+=__shfl_down_sync(0xffffffffu,local,o);
  if(!(threadIdx.x&31)&&local)atomicAdd(count,local);
}
template<class Real,bool deviation>__global__ void rank_histogram(const float* v,std::size_t n,const RankSelection* sel,
    const double* stats,int shift,unsigned long long* histogram) {
  __shared__ unsigned local[2*256];
  const int ranks=sel->count;
  for(int i=threadIdx.x;i<ranks*256;i+=blockDim.x)local[i]=0;
  __syncthreads();
  constexpr int width=deviation?64:32;
  const unsigned long long high=shift+8>=width?0ull:(~0ull<<(shift+8))&(deviation?~0ull:0xffffffffull);
  const unsigned long long p0=sel->prefix[0],p1=sel->prefix[1];const double center=deviation?stats[0]:0;
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x) {
    const unsigned long long key=deviation?static_cast<unsigned long long>(__double_as_longlong(deviation_value<Real>(v[i],center))):sample_key(v[i]);
    const unsigned bin=unsigned(key>>shift)&255u;
    if((key&high)==p0)atomicAdd(local+bin,1u);
    if(ranks>1&&(key&high)==p1)atomicAdd(local+256+bin,1u);
  }
  __syncthreads();
  for(int i=threadIdx.x;i<ranks*256;i+=blockDim.x)if(local[i])atomicAdd(histogram+i,static_cast<unsigned long long>(local[i]));
}
__global__ void rank_choose(RankSelection* sel,unsigned long long* histogram,int shift) {
  const int r=threadIdx.x;
  if(r<sel->count){unsigned long long below=0;
    for(int bin=0;bin<256;++bin){const unsigned long long next=below+histogram[r*256+bin];
      if(next>sel->remaining[r]){sel->remaining[r]-=below;sel->prefix[r]|=static_cast<unsigned long long>(bin)<<shift;break;}below=next;}}
  __syncthreads();
  for(int i=threadIdx.x;i<2*256;i+=blockDim.x)histogram[i]=0;
}
// median() for samples into stats[0]; the deviation median into stats[1].
template<class Real,bool deviation>__global__ void selected_middle(const RankSelection* sel,double* stats) {
  auto value=[&](int r){return deviation?__longlong_as_double(static_cast<long long>(sel->prefix[r])):double(sample_value(sel->prefix[r]));};
  stats[deviation?1:0]=sel->count==1?value(0):midpoint_value<Real>(value(0),value(1));
}
// Sets stats[0..3] like the sorted path, or returns false to keep it.
template<class Real> bool selected_dark_statistics_impl(const float* dark,std::size_t n,double* stats,const double* first,
    float low,float threshold,int channel,unsigned long long* scratch) {
  if(n<1)return false;
  auto* histogram=scratch;auto* selection=reinterpret_cast<RankSelection*>(scratch+2*256);auto* count=scratch+2*256+8;
  check(cudaMemsetAsync(scratch,0,selection_words*sizeof(unsigned long long),nullptr),"clear dark selection");
  int device=0,sms=0;check(cudaGetDevice(&device),"dark selection device");
  check(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device),"dark selection SM count");
  const unsigned grid=unsigned(std::max(1,sms*8));
  minus_zero_count<<<grid,256>>>(dark,n,count);
  unsigned long long minus_zero=0;
  check(cudaMemcpy(&minus_zero,count,sizeof(minus_zero),cudaMemcpyDeviceToHost),"dark selection screen");
  if(minus_zero)return false;
  RankSelection host{};host.count=n&1?1:2;
  if(n&1)host.remaining[0]=n/2;else{host.remaining[0]=n/2-1;host.remaining[1]=n/2;}
  check(cudaMemcpy(selection,&host,sizeof(host),cudaMemcpyHostToDevice),"dark median ranks");
  for(int shift=24;shift>=0;shift-=8){rank_histogram<Real,false><<<grid,256>>>(dark,n,selection,stats,shift,histogram);rank_choose<<<1,256>>>(selection,histogram,shift);}
  selected_middle<Real,false><<<1,1>>>(selection,stats);
  check(cudaMemcpy(selection,&host,sizeof(host),cudaMemcpyHostToDevice),"dark MAD ranks");
  for(int shift=56;shift>=0;shift-=8){rank_histogram<Real,true><<<grid,256>>>(dark,n,selection,stats,shift,histogram);rank_choose<<<1,256>>>(selection,histogram,shift);}
  selected_middle<Real,true><<<1,1>>>(selection,stats);
  threshold_selected<Real><<<1,1>>>(stats,first,low,threshold,channel);
  check(cudaGetLastError(),"dark exact selection");
  return true;
}
bool selected_dark_statistics(const float* dark,std::size_t n,double* stats,const double* first,
    float low,float threshold,int channel,unsigned long long* scratch) {
  return glass_real::dispatch(glass_real::Component::dark,[&](auto tag){
    return selected_dark_statistics_impl<decltype(tag)>(dark,n,stats,first,low,threshold,channel,scratch);
  });
}

__global__ void threshold_pixels(float* dark,std::size_t n,const double* stats,
    unsigned long long* retained) {
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n){bool take=!(double(dark[i])<stats[2]);if(take)atomicAdd(retained,1ULL);else dark[i]=0;}
}
__global__ void disable_flag(const unsigned long long* retained,int channels,int* disabled) {
  *disabled=0;for(int c=0;c<channels;++c)if(retained[c]<16)*disabled=1;
}

__device__ void accumulate(double v,double& sum,double& error) {
  double y=v-error,t=sum+y;error=(t-sum)-y;sum=t;
}
// One block owns one search. Its sixteen lanes reproduce the native per-row
// summation order, then compensated row aggregation. All objective samples and
// both variance passes remain on the device; no scalar search happens on CPU.
__device__ float objective(float factor,const float* target,const float* dark,
    int full_width,int x0,int y0,int width,int height,double* shared) {
  if(std::size_t(width)*height<2)return 0;
  int lane=int(threadIdx.x);double mean=0;
  for(int pass=0;pass<2;++pass) {
    double total[2]={},error[2]={};
    for(int y=0;y<height;++y) {
      double sums[2]={},eps[2]={};
      for(int x=lane;x<width;x+=16) {
        std::size_t i=std::size_t(y+y0)*full_width+x+x0;
        double v=double(__fmaf_rn(-factor,dark[i],target[i]))-mean;
        accumulate(v,sums[0],eps[0]);
        if(pass)accumulate(v*v,sums[1],eps[1]);
      }
      for(int j=0;j<2;++j){shared[j*16+lane]=sums[j];shared[32+j*16+lane]=eps[j];}
      __syncthreads();
      for(int stride=1;stride<16;stride*=2) {
        if(lane%(stride*2)==0)for(int j=0;j<4;++j)shared[j*16+lane]+=shared[j*16+lane+stride];
        __syncthreads();
      }
      if(lane==0)for(int j=0;j<2;++j)accumulate(shared[j*16]-shared[32+j*16],total[j],error[j]);
      __syncthreads();
    }
    if(lane==0) {
      double count=double(width)*height;
      if(!pass)shared[64]=(total[0]-error[0])/count;
      else {
        double s=total[1]-error[1],e=total[0]-error[0];
        shared[64]=sqrt((s-e*e/count)/(count-1));
      }
    }
    __syncthreads();
    mean=shared[64];
  }
  return __double2float_rn(mean);
}

template<class Real>
__device__ float objective_r(float factor,const float* target,const float* dark,
    int full_width,int x0,int y0,int width,int height,Real* shared) {
  if(std::size_t(width)*height<2)return 0;
  int lane=int(threadIdx.x);Real mean(0);
  for(int pass=0;pass<2;++pass) {
    Real total[2]={},error[2]={};
    for(int y=0;y<height;++y) {
      Real sums[2]={},eps[2]={};
      for(int x=lane;x<width;x+=16) {
        std::size_t i=std::size_t(y+y0)*full_width+x+x0;
        Real v=Real(__fmaf_rn(-factor,dark[i],target[i]))-mean;
        accumulate_r(v,sums[0],eps[0]);
        if(pass)accumulate_r(v*v,sums[1],eps[1]);
      }
      for(int j=0;j<2;++j){shared[j*16+lane]=sums[j];shared[32+j*16+lane]=eps[j];}
      __syncthreads();
      for(int stride=1;stride<16;stride*=2) {
        if(lane%(stride*2)==0)for(int j=0;j<4;++j)shared[j*16+lane]+=shared[j*16+lane+stride];
        __syncthreads();
      }
      if(lane==0)for(int j=0;j<2;++j)accumulate_r(shared[j*16]-shared[32+j*16],total[j],error[j]);
      __syncthreads();
    }
    if(lane==0) {
      Real count=Real(width)*height;
      if(!pass)shared[64]=(total[0]-error[0])/count;
      else {
        Real s=total[1]-error[1],e=total[0]-error[0];
        shared[64]=glass_real::sqrt_((s-e*e/count)/(count-1));
      }
    }
    __syncthreads();
    mean=shared[64];
  }
  return glass_real::to_float(mean);
}
__device__ float sign_of(float x,float s){return s<0?-fabsf(x):fabsf(x);}
__global__ void optimize(const float* targets,const float* darks,int full_width,int full_height,
    int x0,int y0,int width,int height,int dark_channels,const int* disabled,
    float* factors,int* evaluations,int* failed) {
  int channel=int(blockIdx.x);
  if(*disabled){if(!threadIdx.x){factors[channel]=1;evaluations[channel]=0;}return;}
  std::size_t n=std::size_t(full_width)*full_height;
  const float* target=targets+channel*n;
  const float* dark=darks+min(channel,dark_channels-1)*n;
  __shared__ double scratch[65];
  int calls=0;
#define TEST(k) (++calls,objective(k,target,dark,full_width,x0,y0,width,height,scratch))
  // Native constant folding forms C before rounding R: bits 0x3ec3910d.
  // Subtracting the already rounded float32 R would produce 0x3ec3910c.
  const float GOLD=1.618034F,R=0.61803399F,C=0.38196601F;
  float ax=.5F,bx=2.F,fa=TEST(ax),fb=TEST(bx);
  if(fb>fa){float z=ax;ax=bx;bx=z;z=fa;fa=fb;fb=z;}
  float cx=__fmaf_rn(GOLD,bx-ax,bx),fc=TEST(cx);
  int iterations=0;
  while(fb>fc && iterations++<128) {
    float r=(bx-ax)*(fb-fc),q=(bx-cx)*(fb-fa);
    float numerator=__fmaf_rn(bx-cx,q,-__fmul_rn(bx-ax,r));
    float step=(numerator*.5F)/sign_of(fmaxf(fabsf(q-r),1.e-20F),q-r);
    float u=bx-step;
    float ulim=__fmaf_rn(10.F,cx-bx,bx),fu;
    // The native binary reuses the quotient for bx-u in this sign test.
    if(step*(u-cx)>0) {
      fu=TEST(u);
      if(fu<fc){ax=bx;bx=u;break;}
      if(fu>fb){cx=u;break;}
      u=__fmaf_rn(GOLD,cx-bx,cx);fu=TEST(u);
    } else if((cx-u)*(u-ulim)>0) {
      fu=TEST(u);
      if(fu<fc) {
        float old_cx=cx;bx=cx;cx=u;u=__fmaf_rn(GOLD,u-old_cx,u);
        fb=fc;fc=fu;fu=TEST(u);
      }
    } else if((u-ulim)*(ulim-cx)>=0){u=ulim;fu=TEST(u);}
    else {u=__fmaf_rn(GOLD,cx-bx,cx);fu=TEST(u);}
    ax=bx;bx=cx;cx=u;fa=fb;fb=fc;fc=fu;
  }
  const bool failed_bracket=iterations>=128;
  float x0f=ax,x3=cx,x1,x2;
  if(fabsf(bx-ax)<fabsf(cx-bx)){x1=bx;x2=__fmaf_rn(C,cx-bx,bx);}
  else{x1=__fmaf_rn(-C,bx-ax,bx);x2=bx;}
  float f1=TEST(x1),f2=TEST(x2);
  while(fabsf(x3-x0f)>.0005F && iterations++<256) {
    if(f2<f1){x0f=x1;x1=x2;x2=R*x2+C*x3;f1=f2;f2=TEST(x2);}
    else{x3=x2;x2=x1;x1=R*x1+C*x0f;f2=f1;f1=TEST(x1);}
  }
  if(!threadIdx.x) {
    factors[channel]=fmaxf(0.F,f1<f2?x1:x2);evaluations[channel]=calls;
    failed[channel]=failed_bracket || iterations>=256 || !isfinite(factors[channel]) || !isfinite(f1) || !isfinite(f2);
  }
#undef TEST
}

template<class Real>
__global__ void optimize_r(const float* targets,const float* darks,int full_width,int full_height,
    int x0,int y0,int width,int height,int dark_channels,const int* disabled,
    float* factors,int* evaluations,int* failed) {
  int channel=int(blockIdx.x);
  if(*disabled){if(!threadIdx.x){factors[channel]=1;evaluations[channel]=0;}return;}
  std::size_t n=std::size_t(full_width)*full_height;
  const float* target=targets+channel*n;
  const float* dark=darks+min(channel,dark_channels-1)*n;
  __shared__ Real scratch[65];
  int calls=0;
#define TEST(k) (++calls,objective_r<Real>(k,target,dark,full_width,x0,y0,width,height,scratch))
  // Native constant folding forms C before rounding R: bits 0x3ec3910d.
  // Subtracting the already rounded float32 R would produce 0x3ec3910c.
  const float GOLD=1.618034F,R=0.61803399F,C=0.38196601F;
  float ax=.5F,bx=2.F,fa=TEST(ax),fb=TEST(bx);
  if(fb>fa){float z=ax;ax=bx;bx=z;z=fa;fa=fb;fb=z;}
  float cx=__fmaf_rn(GOLD,bx-ax,bx),fc=TEST(cx);
  int iterations=0;
  while(fb>fc && iterations++<128) {
    float r=(bx-ax)*(fb-fc),q=(bx-cx)*(fb-fa);
    float numerator=__fmaf_rn(bx-cx,q,-__fmul_rn(bx-ax,r));
    float step=(numerator*.5F)/sign_of(fmaxf(fabsf(q-r),1.e-20F),q-r);
    float u=bx-step;
    float ulim=__fmaf_rn(10.F,cx-bx,bx),fu;
    // The native binary reuses the quotient for bx-u in this sign test.
    if(step*(u-cx)>0) {
      fu=TEST(u);
      if(fu<fc){ax=bx;bx=u;break;}
      if(fu>fb){cx=u;break;}
      u=__fmaf_rn(GOLD,cx-bx,cx);fu=TEST(u);
    } else if((cx-u)*(u-ulim)>0) {
      fu=TEST(u);
      if(fu<fc) {
        float old_cx=cx;bx=cx;cx=u;u=__fmaf_rn(GOLD,u-old_cx,u);
        fb=fc;fc=fu;fu=TEST(u);
      }
    } else if((u-ulim)*(ulim-cx)>=0){u=ulim;fu=TEST(u);}
    else {u=__fmaf_rn(GOLD,cx-bx,cx);fu=TEST(u);}
    ax=bx;bx=cx;cx=u;fa=fb;fb=fc;fc=fu;
  }
  const bool failed_bracket=iterations>=128;
  float x0f=ax,x3=cx,x1,x2;
  if(fabsf(bx-ax)<fabsf(cx-bx)){x1=bx;x2=__fmaf_rn(C,cx-bx,bx);}
  else{x1=__fmaf_rn(-C,bx-ax,bx);x2=bx;}
  float f1=TEST(x1),f2=TEST(x2);
  while(fabsf(x3-x0f)>.0005F && iterations++<256) {
    if(f2<f1){x0f=x1;x1=x2;x2=R*x2+C*x3;f1=f2;f2=TEST(x2);}
    else{x3=x2;x2=x1;x1=R*x1+C*x0f;f2=f1;f1=TEST(x1);}
  }
  if(!threadIdx.x) {
    factors[channel]=fmaxf(0.F,f1<f2?x1:x2);evaluations[channel]=calls;
    failed[channel]=failed_bracket || iterations>=256 || !isfinite(factors[channel]) || !isfinite(f1) || !isfinite(f2);
  }
#undef TEST
}

// The serial implementation above is retained as an independent scheduling
// oracle. Parallelization changes only which rows execute simultaneously:
// each row keeps its sixteen native lanes, compensated sums and reduction
// tree, and rows are combined in their original order by one device thread.
enum class SearchPhase : int {
  FirstA, FirstB, FirstC, BracketInside, BracketBeyond,
  BracketAccept, GoldenFirst, GoldenSecond, GoldenRight, GoldenLeft
};
struct SearchState {
  float ax, bx, cx, fa, fb, fc;
  float u, ulim, fu;
  float x0, x1, x2, x3, f1, f2;
  float candidate, value, factor;
  double mean;
  int calls, iterations, done, failed;
  bool failed_bracket;
  SearchPhase phase;
};
__device__ void request_objective(SearchState& s,float factor,SearchPhase continuation) {
  s.candidate=factor;s.phase=continuation;++s.calls;
}
__device__ void advance_search(SearchState& s) {
  const float GOLD=1.618034F,R=0.61803399F,C=0.38196601F;
  switch(s.phase) {
    case SearchPhase::FirstA:
      s.fa=s.value;request_objective(s,s.bx,SearchPhase::FirstB);return;
    case SearchPhase::FirstB: {
      s.fb=s.value;
      if(s.fb>s.fa){float z=s.ax;s.ax=s.bx;s.bx=z;z=s.fa;s.fa=s.fb;s.fb=z;}
      s.cx=__fmaf_rn(GOLD,s.bx-s.ax,s.bx);
      request_objective(s,s.cx,SearchPhase::FirstC);return;
    }
    case SearchPhase::FirstC:s.fc=s.value;goto bracket_check;
    case SearchPhase::BracketInside:
      s.fu=s.value;
      if(s.fu<s.fc){s.ax=s.bx;s.bx=s.u;goto golden_begin;}
      if(s.fu>s.fb){s.cx=s.u;goto golden_begin;}
      s.u=__fmaf_rn(GOLD,s.cx-s.bx,s.cx);
      request_objective(s,s.u,SearchPhase::BracketAccept);return;
    case SearchPhase::BracketBeyond:
      s.fu=s.value;
      if(s.fu<s.fc) {
        const float old_cx=s.cx;s.bx=s.cx;s.cx=s.u;
        s.u=__fmaf_rn(GOLD,s.u-old_cx,s.u);s.fb=s.fc;s.fc=s.fu;
        request_objective(s,s.u,SearchPhase::BracketAccept);return;
      }
      goto bracket_accept;
    case SearchPhase::BracketAccept:s.fu=s.value;goto bracket_accept;
    case SearchPhase::GoldenFirst:
      s.f1=s.value;request_objective(s,s.x2,SearchPhase::GoldenSecond);return;
    case SearchPhase::GoldenSecond:s.f2=s.value;goto golden_check;
    case SearchPhase::GoldenRight:s.f2=s.value;goto golden_check;
    case SearchPhase::GoldenLeft:s.f1=s.value;goto golden_check;
  }
  s.failed=s.done=1;return;
bracket_accept:
  s.ax=s.bx;s.bx=s.cx;s.cx=s.u;s.fa=s.fb;s.fb=s.fc;s.fc=s.fu;
bracket_check:
  // Keep the short-circuit and post-increment behavior of the original loop,
  // including the iteration-limit failure boundary.
  if(s.fb>s.fc && s.iterations++<128) {
    const float r=(s.bx-s.ax)*(s.fb-s.fc),q=(s.bx-s.cx)*(s.fb-s.fa);
    const float numerator=__fmaf_rn(s.bx-s.cx,q,-__fmul_rn(s.bx-s.ax,r));
    const float step=(numerator*.5F)/sign_of(fmaxf(fabsf(q-r),1.e-20F),q-r);
    s.u=s.bx-step;s.ulim=__fmaf_rn(10.F,s.cx-s.bx,s.bx);
    if(step*(s.u-s.cx)>0) {
      request_objective(s,s.u,SearchPhase::BracketInside);return;
    }
    if((s.cx-s.u)*(s.u-s.ulim)>0) {
      request_objective(s,s.u,SearchPhase::BracketBeyond);return;
    }
    if((s.u-s.ulim)*(s.ulim-s.cx)>=0)s.u=s.ulim;
    else s.u=__fmaf_rn(GOLD,s.cx-s.bx,s.cx);
    request_objective(s,s.u,SearchPhase::BracketAccept);return;
  }
golden_begin:
  s.failed_bracket=s.iterations>=128;s.x0=s.ax;s.x3=s.cx;
  if(fabsf(s.bx-s.ax)<fabsf(s.cx-s.bx)){s.x1=s.bx;s.x2=__fmaf_rn(C,s.cx-s.bx,s.bx);}
  else{s.x1=__fmaf_rn(-C,s.bx-s.ax,s.bx);s.x2=s.bx;}
  request_objective(s,s.x1,SearchPhase::GoldenFirst);return;
golden_check:
  if(fabsf(s.x3-s.x0)>.0005F && s.iterations++<256) {
    if(s.f2<s.f1) {
      s.x0=s.x1;s.x1=s.x2;s.x2=R*s.x2+C*s.x3;s.f1=s.f2;
      request_objective(s,s.x2,SearchPhase::GoldenRight);
    } else {
      s.x3=s.x2;s.x2=s.x1;s.x1=R*s.x1+C*s.x0;s.f2=s.f1;
      request_objective(s,s.x1,SearchPhase::GoldenLeft);
    }
    return;
  }
  s.factor=fmaxf(0.F,s.f1<s.f2?s.x1:s.x2);
  s.failed=s.failed_bracket || s.iterations>=256 || !isfinite(s.factor) || !isfinite(s.f1) || !isfinite(s.f2);
  s.done=1;
}
// At most 16 channels: initialize_search and advance_objective use one block.
constexpr int max_search_channels=16;
struct ChannelDoubles { double value[max_search_channels]; };
struct ChannelFloats { float value[max_search_channels]; };
// status[0] counts finished searches; status[1+c] is channel c's done flag.
__device__ void publish_status(const SearchState* states,int channels,int* status) {
  __syncthreads();
  if(!threadIdx.x){int n=0;for(int i=0;i<channels;++i){n+=states[i].done;status[1+i]=states[i].done;}status[0]=n;}
}
__global__ void initialize_search(SearchState* states,int channels,const int* disabled,
    float* factors,int* evaluations,int* failures,int* status) {
  const int c=int(threadIdx.x);
  if(c<channels) {
    SearchState s{};
    if(*disabled){s.done=1;s.factor=1;factors[c]=1;evaluations[c]=0;failures[c]=0;}
    else{s.ax=.5F;s.bx=2.F;request_objective(s,s.ax,SearchPhase::FirstA);}
    states[c]=s;
  }
  publish_status(states,channels,status);
}
// Exact float -> double for normal values and zero from the bits, on the
// integer pipe; other values use the conversion instruction.
__device__ __forceinline__ double widen(float f) {
  const unsigned b=__float_as_uint(f),e=(b>>23)&255u;
  if(e-1u<254u)return __hiloint2double(int((b&0x80000000u)|((e+896u)<<20)|((b&0x7fffffu)>>3)),int(b<<29));
  return double(f);
}
// Each row keeps its own sixteen lanes, lane order, compensated sums and
// pairwise tree; a block holds several rows only to raise occupancy. The mean
// pass subtracts nothing: x-0.0 is x for every double, including -0.0.
constexpr int objective_rows_per_block=8;
template<class Real,bool variance>
__global__ void objective_rows(const float* targets,const float* darks,int full_width,int full_height,
    int x0,int y0,int width,int height,int dark_channels,const SearchState* states,
    ChannelDoubles means,bool device_mean,double* row_partials) {
 if constexpr(std::is_same<Real,double>::value){
  const int slot=int(threadIdx.y),y=int(blockIdx.x)*objective_rows_per_block+slot,channel=int(blockIdx.y),lane=int(threadIdx.x);
  const SearchState& state=states[channel];
  if(state.done || std::size_t(width)*height<2)return;
  const bool active=y<height;
  const std::size_t n=std::size_t(full_width)*full_height;
  const float* target=targets+channel*n;
  const float* dark=darks+min(channel,dark_channels-1)*n;
  const float factor=state.candidate;
  const double mean=device_mean?state.mean:means.value[channel];
  double sums[2]={},eps[2]={};
  if(active)for(int x=lane;x<width;x+=16) {
    const std::size_t i=std::size_t(y+y0)*full_width+x+x0;
    double v=widen(__fmaf_rn(-factor,dark[i],target[i]));
    if(variance)v-=mean;
    accumulate(v,sums[0],eps[0]);
    if(variance)accumulate(v*v,sums[1],eps[1]);
  }
  __shared__ double rows_shared[objective_rows_per_block][64];
  double* shared=rows_shared[slot];
  for(int j=0;j<2;++j){shared[j*16+lane]=sums[j];shared[32+j*16+lane]=eps[j];}
  __syncthreads();
  for(int stride=1;stride<16;stride*=2) {
    if(lane%(stride*2)==0)for(int j=0;j<4;++j)shared[j*16+lane]+=shared[j*16+lane+stride];
    __syncthreads();
  }
  if(!lane&&active)for(int j=0;j<2;++j)
    row_partials[(std::size_t(channel)*height+y)*2+j]=shared[j*16]-shared[32+j*16];

 }else{
  const int slot=int(threadIdx.y),y=int(blockIdx.x)*objective_rows_per_block+slot,channel=int(blockIdx.y),lane=int(threadIdx.x);
  const SearchState& state=states[channel];
  if(state.done || std::size_t(width)*height<2)return;
  const bool active=y<height;
  const std::size_t n=std::size_t(full_width)*full_height;
  const float* target=targets+channel*n;
  const float* dark=darks+min(channel,dark_channels-1)*n;
  const float factor=state.candidate;
  const Real mean(device_mean?state.mean:means.value[channel]);
  Real sums[2]={},eps[2]={};
  if(active)for(int x=lane;x<width;x+=16) {
    const std::size_t i=std::size_t(y+y0)*full_width+x+x0;
    Real v=Real(__fmaf_rn(-factor,dark[i],target[i]));
    if(variance)v-=mean;
    accumulate_r(v,sums[0],eps[0]);
    if(variance)accumulate_r(v*v,sums[1],eps[1]);
  }
  __shared__ Real rows_shared[objective_rows_per_block][64];
  Real* shared=rows_shared[slot];
  for(int j=0;j<2;++j){shared[j*16+lane]=sums[j];shared[32+j*16+lane]=eps[j];}
  __syncthreads();
  for(int stride=1;stride<16;stride*=2) {
    if(lane%(stride*2)==0)for(int j=0;j<4;++j)shared[j*16+lane]+=shared[j*16+lane+stride];
    __syncthreads();
  }
  if(!lane&&active)for(int j=0;j<2;++j)
    row_partials[(std::size_t(channel)*height+y)*2+j]=glass_real::to_double(shared[j*16]-shared[32+j*16]);

 }
}
__global__ void advance_objective(SearchState* states,ChannelFloats values,int channels,
    float* factors,int* evaluations,int* failures,int* status) {
  const int c=int(threadIdx.x);
  if(c<channels && !states[c].done) {
    SearchState& state=states[c];
    state.value=values.value[c];
    advance_search(state);
    if(state.done){factors[c]=state.factor;evaluations[c]=state.calls;failures[c]=state.failed;}
  }
  publish_status(states,channels,status);
}
// Device combination: one thread adds the rows in order (the reference).
template<class Real>
__global__ void combine_device_rows(SearchState* states,const double* row_partials,
    int channels,int width,int height,bool variance,float* factors,int* evaluations,
    int* failures,int* status) {
 if constexpr(std::is_same<Real,double>::value){
  const int c=int(threadIdx.x);
  if(c<channels && !states[c].done) {
    SearchState& state=states[c];
    const double count=double(width)*height;
    double total[2]={},error[2]={};
    if(count>=2)for(int y=0;y<height;++y)for(int j=0;j<2;++j)
      accumulate(row_partials[(std::size_t(c)*height+y)*2+j],total[j],error[j]);
    if(!variance)state.mean=count<2?0:(total[0]-error[0])/count;
    else {
      const double s=total[1]-error[1],e=total[0]-error[0];
      state.value=count<2?0:__double2float_rn(sqrt((s-e*e/count)/(count-1)));
      advance_search(state);
      if(state.done){factors[c]=state.factor;evaluations[c]=state.calls;failures[c]=state.failed;}
    }
  }
  if(variance)publish_status(states,channels,status);

 }else{
  const int c=int(threadIdx.x);
  if(c<channels && !states[c].done) {
    SearchState& state=states[c];
    const Real count=Real(width)*Real(height);
    Real total[2]={},error[2]={};
    if(count>=2)for(int y=0;y<height;++y)for(int j=0;j<2;++j)
      accumulate_r(Real(row_partials[(std::size_t(c)*height+y)*2+j]),total[j],error[j]);
    if(!variance)state.mean=count<Real(2)?0:glass_real::to_double((total[0]-error[0])/count);
    else {
      const Real s=total[1]-error[1],e=total[0]-error[0];
      state.value=count<2?0:glass_real::to_float(glass_real::sqrt_((s-e*e/count)/(count-1)));
      advance_search(state);
      if(state.done){factors[c]=state.factor;evaluations[c]=state.calls;failures[c]=state.failed;}
    }
  }
  if(variance)publish_status(states,channels,status);

 }
}
// Host combination: the same chain with the same IEEE double operations. The
// device thread spends most of an evaluation on FP64 latency here. No
// contraction is possible (the only product feeds a division); exactness
// also needs the calling thread's default environment, checked per search.
bool host_rounding_matches_device() {
#if defined(_M_X64) || defined(__x86_64__)
  return (_mm_getcsr()&0xE040u)==0;  // rounding control, flush-to-zero, denormals-are-zero
#else
  return false;
#endif
}
void accumulate_host(double v,double& sum,double& error) {
  const double y=v-error,t=sum+y;error=(t-sum)-y;sum=t;
}
template<class Real>
double combined_mean(const double* rows,int width,int height) {
 if constexpr(std::is_same<Real,double>::value){
  const double count=double(width)*height;
  if(count<2)return 0;
  double total=0,error=0;
  for(int y=0;y<height;++y)accumulate_host(rows[std::size_t(y)*2],total,error);
  return (total-error)/count;

 }else{
  const Real count=Real(width)*Real(height);
  if(count<2)return 0;
  Real total(0),error(0);
  for(int y=0;y<height;++y)accumulate_r(Real(rows[std::size_t(y)*2]),total,error);
  return glass_real::to_double((total-error)/count);

 }
}
template<class Real>
float combined_deviation(const double* rows,int width,int height) {
 if constexpr(std::is_same<Real,double>::value){
  const double count=double(width)*height;
  if(count<2)return 0;
  double total[2]={},error[2]={};
  for(int y=0;y<height;++y)for(int j=0;j<2;++j)accumulate_host(rows[std::size_t(y)*2+j],total[j],error[j]);
  const double s=total[1]-error[1],e=total[0]-error[0];
  return static_cast<float>(std::sqrt((s-e*e/count)/(count-1)));

 }else{
  const Real count=Real(width)*Real(height);
  if(count<2)return 0;
  Real total[2]={},error[2]={};
  for(int y=0;y<height;++y)for(int j=0;j<2;++j)accumulate_r(Real(rows[std::size_t(y)*2+j]),total[j],error[j]);
  const Real s=total[1]-error[1],e=total[0]-error[0];
  return glass_real::to_float(glass_real::sqrt_((s-e*e/count)/(count-1)));

 }
}
template<class Real> void optimize_parallel_impl(const float* targets,const float* darks,int full_width,int full_height,
    int x0,int y0,int width,int height,int target_channels,int dark_channels,
    const int* disabled,float* factors,int* evaluations,int* failures,WbppDarkOptimizationResult& audit,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace = {}) {
  if(target_channels<1||target_channels>max_search_channels)throw std::invalid_argument("dark optimization supports 1 to 16 channels");
  Temporary<SearchState> states(target_channels,workspace);
  Temporary<double> partials(std::size_t(target_channels)*height*2,workspace);
  Temporary<int> status(1+target_channels,workspace,true);
  std::vector<int> done(1+target_channels);
  const std::size_t status_bytes=done.size()*sizeof(int);
  const dim3 grid(unsigned((height+objective_rows_per_block-1)/objective_rows_per_block),unsigned(target_channels));
  const dim3 block(16,objective_rows_per_block);
  ChannelDoubles means{};ChannelFloats values{};
  const bool host=host_rounding_matches_device();
  audit.row_combination=host?"host":"device";
  int evaluated=0;
  auto read=[&](void* out,const void* in,std::size_t bytes,const char* label){
    check(cudaMemcpyAsync(out,in,bytes,cudaMemcpyDeviceToHost,nullptr),label);
    if(workspace)workspace->record_transfer(0,bytes,0);
    audit.readback_bytes+=bytes;
  };
  auto wait=[&](const char* label){check(cudaStreamSynchronize(nullptr),label);++audit.synchronizations;};
  initialize_search<<<1,max_search_channels>>>(ptr(states),target_channels,disabled,factors,evaluations,failures,ptr(status));
  if(!host) {
    for(int submitted=0;;++submitted) {
      read(done.data(),ptr(status),status_bytes,"parallel dark search status");wait("parallel dark search status");
      if(done[0]>=target_channels)break;
      // Native bracketing and minimization have tighter internal limits. This
      // guard protects only the host scheduler from an invalid device state.
      if(submitted>=1024)throw std::runtime_error("parallel dark optimization state did not terminate");
      ++evaluated;
      objective_rows<Real,false><<<grid,block>>>(targets,darks,full_width,full_height,x0,y0,width,height,dark_channels,ptr(states),means,true,ptr(partials));
      combine_device_rows<Real><<<1,max_search_channels>>>(ptr(states),ptr(partials),target_channels,width,height,false,factors,evaluations,failures,ptr(status));
      objective_rows<Real,true><<<grid,block>>>(targets,darks,full_width,full_height,x0,y0,width,height,dark_channels,ptr(states),means,true,ptr(partials));
      combine_device_rows<Real><<<1,max_search_channels>>>(ptr(states),ptr(partials),target_channels,width,height,true,factors,evaluations,failures,ptr(status));
      check(cudaGetLastError(),"parallel dark objective launch");
    }
  } else {
    std::vector<double> rows(std::size_t(target_channels)*height*2);
    audit.host_row_buffer_bytes=rows.capacity()*sizeof(double);
    objective_rows<Real,false><<<grid,block>>>(targets,darks,full_width,full_height,x0,y0,width,height,dark_channels,ptr(states),means,false,ptr(partials));
    for(int submitted=0;;++submitted) {
      // One synchronization returns which searches are still running and this
      // evaluation's mean-pass rows; finished channels launched no rows.
      read(done.data(),ptr(status),status_bytes,"parallel dark search status");
      read(rows.data(),ptr(partials),rows.size()*sizeof(double),"parallel dark mean rows");
      wait("parallel dark mean rows");
      if(done[0]>=target_channels)break;
      if(submitted>=1024)throw std::runtime_error("parallel dark optimization state did not terminate");
      ++evaluated;
      for(int c=0;c<target_channels;++c)if(!done[1+c])means.value[c]=combined_mean<Real>(rows.data()+std::size_t(c)*height*2,width,height);
      objective_rows<Real,true><<<grid,block>>>(targets,darks,full_width,full_height,x0,y0,width,height,dark_channels,ptr(states),means,false,ptr(partials));
      check(cudaGetLastError(),"parallel dark objective launch");
      read(rows.data(),ptr(partials),rows.size()*sizeof(double),"parallel dark deviation rows");
      wait("parallel dark deviation rows");
      for(int c=0;c<target_channels;++c)if(!done[1+c])values.value[c]=combined_deviation<Real>(rows.data()+std::size_t(c)*height*2,width,height);
      // Factors and every search decision remain on CUDA. The next mean pass is
      // queued behind them and skips searches that just finished.
      advance_objective<<<1,max_search_channels>>>(ptr(states),values,target_channels,factors,evaluations,failures,ptr(status));
      objective_rows<Real,false><<<grid,block>>>(targets,darks,full_width,full_height,x0,y0,width,height,dark_channels,ptr(states),means,false,ptr(partials));
      check(cudaGetLastError(),"parallel dark objective launch");
      audit.host_value_argument_bytes+=sizeof(means)+sizeof(values);
    }
  }
  if(!evaluated)audit.row_combination="none";
}
void optimize_parallel(const float* targets,const float* darks,int full_width,int full_height,
    int x0,int y0,int width,int height,int target_channels,int dark_channels,
    const int* disabled,float* factors,int* evaluations,int* failures,WbppDarkOptimizationResult& audit,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace = {}) {
  glass_real::dispatch(glass_real::Component::dark,[&](auto tag){
    optimize_parallel_impl<decltype(tag)>(targets,darks,full_width,full_height,x0,y0,width,height,target_channels,dark_channels,
      disabled,factors,evaluations,failures,audit,workspace);
  });
}

}

WbppDarkOptimizationResult glass_wbpp_dark_optimization(const float* target,const float* dark,
    int width,int height,int target_channels,int dark_channels,float low,float threshold,int window,int bin,
    bool parallel_objective) {
  std::size_t input_n=std::size_t(width)*height;
  int w=width/bin,h=height/bin;
  std::size_t n=std::size_t(w)*h;
  Vec<float> input_target(target,target+input_n*target_channels),input_dark(dark,dark+input_n*dark_channels);
  Vec<float> targets(n*target_channels),darks(n*dark_channels),factors(target_channels);
  Vec<double> stats(std::size_t(dark_channels)*4);
  Vec<unsigned long long> retained(dark_channels,0),selection(selection_words);
  Vec<int> disabled(1),evaluations(target_channels),failed(target_channels,0);
  glass_real::dispatch(glass_real::Component::dark,[&](auto tag){using Real=decltype(tag);
  bin_image<Real><<<unsigned((targets.size()+255)/256),256>>>(ptr(input_target),ptr(targets),width,height,bin,target_channels);});
  glass_real::dispatch(glass_real::Component::dark,[&](auto tag){using Real=decltype(tag);
  bin_image<Real><<<unsigned((darks.size()+255)/256),256>>>(ptr(input_dark),ptr(darks),width,height,bin,dark_channels);});
  for(int c=0;c<dark_channels;++c) {
    if(!selected_dark_statistics(ptr(darks)+c*n,n,ptr(stats)+4*c,ptr(stats),low,threshold,c,ptr(selection))) {
      Vec<float> sorted(n);Vec<double> dev(n);
      thrust::copy(darks.begin()+c*n,darks.begin()+(c+1)*n,sorted.begin());
      thrust::sort(sorted.begin(),sorted.end());
      glass_real::dispatch(glass_real::Component::dark,[&](auto tag){using Real=decltype(tag);
  median_stat<Real><<<1,1>>>(ptr(sorted),n,ptr(stats)+4*c);});
      glass_real::dispatch(glass_real::Component::dark,[&](auto tag){using Real=decltype(tag);
  deviations<Real><<<unsigned((n+255)/256),256>>>(ptr(darks)+c*n,ptr(dev),n,ptr(stats)+4*c);});
      thrust::sort(dev.begin(),dev.end());
      glass_real::dispatch(glass_real::Component::dark,[&](auto tag){using Real=decltype(tag);
  threshold_stat<Real><<<1,1>>>(ptr(dev),n,ptr(stats)+4*c,ptr(stats),low,threshold,c);});
    }
    threshold_pixels<<<unsigned((n+255)/256),256>>>(ptr(darks)+c*n,n,ptr(stats)+4*c,ptr(retained)+c);
  }
  disable_flag<<<1,1>>>(ptr(retained),dark_channels,ptr(disabled));
  int rw=window?std::min(window,w):w,rh=window?std::min(window,h):h;
  int x=(w-rw)/2,y=(h-rh)/2;
  WbppDarkOptimizationResult result;
  if(parallel_objective)optimize_parallel(ptr(targets),ptr(darks),w,h,x,y,rw,rh,target_channels,dark_channels,
      ptr(disabled),ptr(factors),ptr(evaluations),ptr(failed),result);
  else{glass_real::dispatch(glass_real::Component::dark,[&](auto tag){using Real=decltype(tag);
  if constexpr(std::is_same<Real,double>::value)optimize<<<target_channels,16>>>(ptr(targets),ptr(darks),w,h,x,y,rw,rh,dark_channels,ptr(disabled),ptr(factors),ptr(evaluations),ptr(failed));
  else optimize_r<Real><<<target_channels,16>>>(ptr(targets),ptr(darks),w,h,x,y,rw,rh,dark_channels,ptr(disabled),ptr(factors),ptr(evaluations),ptr(failed));});
    result.row_combination="device_serial";}
  check(cudaGetLastError(),"dark optimization launch");
  std::vector<int> failures(target_channels);
  check(cudaMemcpy(failures.data(),ptr(failed),sizeof(int)*target_channels,cudaMemcpyDeviceToHost),"dark optimization status");
  for(int f:failures)if(f)throw std::runtime_error("dark optimization did not converge to a finite factor");
  result.x=x;result.y=y;result.width=rw;result.height=rh;
  result.factors.resize(target_channels);result.evaluations.resize(target_channels);
  result.medians.resize(dark_channels);result.mads.resize(dark_channels);result.thresholds.resize(dark_channels);result.retained.resize(dark_channels);
  std::vector<double> host_stats(std::size_t(dark_channels)*4);int is_disabled=0;
  check(cudaMemcpy(result.factors.data(),ptr(factors),target_channels*sizeof(float),cudaMemcpyDeviceToHost),"dark factors");
  check(cudaMemcpy(result.evaluations.data(),ptr(evaluations),target_channels*sizeof(int),cudaMemcpyDeviceToHost),"dark evaluations");
  check(cudaMemcpy(result.retained.data(),ptr(retained),dark_channels*sizeof(std::uint64_t),cudaMemcpyDeviceToHost),"dark counts");
  check(cudaMemcpy(host_stats.data(),ptr(stats),host_stats.size()*sizeof(double),cudaMemcpyDeviceToHost),"dark thresholds");
  check(cudaMemcpy(&is_disabled,ptr(disabled),sizeof(int),cudaMemcpyDeviceToHost),"dark disabled");
  result.disabled=is_disabled!=0;
  for(int c=0;c<dark_channels;++c){result.medians[c]=host_stats[4*c];result.mads[c]=host_stats[4*c+1];result.thresholds[c]=host_stats[4*c+2];}
  return result;
}

WbppDarkOptimizationResult glass_wbpp_dark_optimization_device(const float* target,const float* dark,
    int width,int height,int target_channels,int dark_channels,float low,float threshold,int window,int bin,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace) {
  auto lock=workspace->acquire();WbppCudaDeviceGuard guard(workspace->device_id());
  WbppCalibrationAllocator allocator{workspace};auto policy=thrust::cuda::par(allocator).on(nullptr);
  const std::size_t input_n=std::size_t(width)*height;const int w=width/bin,h=height/bin;
  const std::size_t n=std::size_t(w)*h;
  Temporary<int> bad(1,workspace,true);
  finite_samples<<<unsigned((input_n*target_channels+255)/256),256>>>(target,input_n*target_channels,ptr(bad));
  finite_samples<<<unsigned((input_n*dark_channels+255)/256),256>>>(dark,input_n*dark_channels,ptr(bad));
  int invalid=0;scalar_copy(&invalid,ptr(bad),sizeof(invalid),"validate device dark inputs",workspace);
  if(invalid)throw std::invalid_argument("nonfinite dark optimization samples");
  Temporary<float> targets(n*target_channels,workspace),darks(n*dark_channels,workspace),factors(target_channels,workspace);
  Temporary<double> stats(std::size_t(dark_channels)*4,workspace);
  Temporary<unsigned long long> retained(dark_channels,workspace,true),selection(selection_words,workspace);
  Temporary<int> disabled(1,workspace),evaluations(target_channels,workspace),failed(target_channels,workspace,true);
  glass_real::dispatch(glass_real::Component::dark,[&](auto tag){using Real=decltype(tag);
  bin_image<Real><<<unsigned((n*target_channels+255)/256),256>>>(target,ptr(targets),width,height,bin,target_channels);});
  glass_real::dispatch(glass_real::Component::dark,[&](auto tag){using Real=decltype(tag);
  bin_image<Real><<<unsigned((n*dark_channels+255)/256),256>>>(dark,ptr(darks),width,height,bin,dark_channels);});
  for(int c=0;c<dark_channels;++c){
    // The sort buffers are needed only if exact selection declines.
    if(!selected_dark_statistics(ptr(darks)+c*n,n,ptr(stats)+4*c,ptr(stats),low,threshold,c,ptr(selection))){
      Temporary<float> sorted(n,workspace);Temporary<double> dev(n,workspace);
      thrust::copy(policy,darks.begin()+c*n,darks.begin()+(c+1)*n,sorted.begin());
      thrust::sort(policy,sorted.begin(),sorted.end());glass_real::dispatch(glass_real::Component::dark,[&](auto tag){using Real=decltype(tag);
  median_stat<Real><<<1,1>>>(ptr(sorted),n,ptr(stats)+4*c);});
      glass_real::dispatch(glass_real::Component::dark,[&](auto tag){using Real=decltype(tag);
  deviations<Real><<<unsigned((n+255)/256),256>>>(ptr(darks)+c*n,ptr(dev),n,ptr(stats)+4*c);});
      thrust::sort(policy,dev.begin(),dev.end());
      glass_real::dispatch(glass_real::Component::dark,[&](auto tag){using Real=decltype(tag);
  threshold_stat<Real><<<1,1>>>(ptr(dev),n,ptr(stats)+4*c,ptr(stats),low,threshold,c);});
    }
    threshold_pixels<<<unsigned((n+255)/256),256>>>(ptr(darks)+c*n,n,ptr(stats)+4*c,ptr(retained)+c);
  }
  disable_flag<<<1,1>>>(ptr(retained),dark_channels,ptr(disabled));
  const int rw=window?std::min(window,w):w,rh=window?std::min(window,h):h,x=(w-rw)/2,y=(h-rh)/2;
  WbppDarkOptimizationResult result;
  optimize_parallel(ptr(targets),ptr(darks),w,h,x,y,rw,rh,target_channels,dark_channels,
      ptr(disabled),ptr(factors),ptr(evaluations),ptr(failed),result,workspace);
  std::vector<int> failures(target_channels);scalar_copy(failures.data(),ptr(failed),sizeof(int)*target_channels,"device dark failures",workspace);
  for(int f:failures)if(f)throw std::runtime_error("dark optimization did not converge to a finite factor");
  result.x=x;result.y=y;result.width=rw;result.height=rh;
  result.factors.resize(target_channels);result.evaluations.resize(target_channels);
  result.medians.resize(dark_channels);result.mads.resize(dark_channels);result.thresholds.resize(dark_channels);result.retained.resize(dark_channels);
  std::vector<double> host_stats(std::size_t(dark_channels)*4);int is_disabled=0;
  scalar_copy(result.factors.data(),ptr(factors),target_channels*sizeof(float),"device dark factors",workspace);
  scalar_copy(result.evaluations.data(),ptr(evaluations),target_channels*sizeof(int),"device dark evaluations",workspace);
  scalar_copy(result.retained.data(),ptr(retained),dark_channels*sizeof(std::uint64_t),"device dark counts",workspace);
  scalar_copy(host_stats.data(),ptr(stats),host_stats.size()*sizeof(double),"device dark thresholds",workspace);
  scalar_copy(&is_disabled,ptr(disabled),sizeof(is_disabled),"device dark status",workspace);result.disabled=is_disabled!=0;
  for(int c=0;c<dark_channels;++c){result.medians[c]=host_stats[4*c];result.mads[c]=host_stats[4*c+1];result.thresholds[c]=host_stats[4*c+2];}
  return result;
}
