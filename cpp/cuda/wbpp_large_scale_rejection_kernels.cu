#include "wbpp_large_scale_rejection.hpp"
#include "wbpp_device_tensor.hpp"
#include "wbpp_cuda_device_guard.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace {
void check(cudaError_t s) {
  if (s != cudaSuccess) throw std::runtime_error(std::string("large-scale rejection: ") + cudaGetErrorString(s));
}
template<class T> struct Buffer {
  T* p = nullptr;
  std::shared_ptr<WbppDeviceTensor> tensor;
  explicit Buffer(std::size_t n, const WbppDeviceTensor* prototype = nullptr) {
    if (prototype) {
      tensor = prototype->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,
          {static_cast<std::int64_t>(n * sizeof(T))}), nullptr);
      p = static_cast<T*>(tensor->mutable_data(nullptr));
    } else check(cudaMalloc(reinterpret_cast<void**>(&p), n*sizeof(T)));
  }
  ~Buffer() { if (tensor) tensor.reset(); else if (p) cudaFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};
__device__ int mirror(int x, int n) {
  if(n==1) return 0;
  x = x < 0 ? -x-1 : x;
  return x >= n ? 2*n-1-x : x;
}
__device__ float select_middle(float* a, int n) {
  const int wanted=n/2;
  int lo=0, hi=n-1;
  while (lo < hi) {
    float pivot=a[(lo+hi)/2];
    int i=lo,j=hi;
    do {
      while(a[i]<pivot) ++i;
      while(a[j]>pivot) --j;
      if(i<=j) { float t=a[i]; a[i]=a[j]; a[j]=t; ++i; --j; }
    } while(i<=j);
    if(wanted<=j) hi=j;
    else if(wanted>=i) lo=i;
    else break;
  }
  return a[wanted];
}
__global__ void initialize(const std::uint8_t* in, float* out, std::size_t n) {
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) out[i]=in[i] ? 1.0f : 0.0f;
}
// Two concentric discrete disks provide the isotropic median: their radii
// are r+1/2 and r. The median of the two per-disk medians is their mean.
__global__ void median_disks(const float* in, float* out, int w, int h, int r) {
  std::size_t p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(p>=std::size_t(w)*h) return;
  if(w<2*r+1 || h<2*r+1) { out[p]=0; return; }
  int x=int(p%w),y=int(p/w),n0=0,n1=0;
  float a[81],b[81],minimum=1,maximum=0;
  for(int dy=-r;dy<=r;++dy) for(int dx=-r;dx<=r;++dx) {
    int d=dx*dx+dy*dy;
    if(4*d <= (2*r+1)*(2*r+1)) {
      float v=in[std::size_t(mirror(y+dy,h))*w+mirror(x+dx,w)];
      a[n0++]=v; minimum=fminf(minimum,v); maximum=fmaxf(maximum,v);
      if(d<=r*r) b[n1++]=v;
    }
  }
  out[p]=minimum==maximum ? minimum : float((double(select_middle(a,n0))+double(select_middle(b,n1)))*0.5);
}
__device__ double mitchell(double t) {
  t=fabs(t);
  // Mitchell-Netravali B=C=1/3, coefficients derived from the cubic basis.
  const double b=1.0/3.0,c=1.0/3.0;
  const double c0=(6-2*b)/6,c2=(-18+12*b+6*c)/6,c3=(12-9*b-6*c)/6;
  const double d0=(8*b+24*c)/6,d1=(-12*b-48*c)/6,d2=(6*b+30*c)/6,d3=(-b-6*c)/6;
  return t<1 ? c0+t*t*(c2+t*c3) : d0+t*(d1+t*(d2+t*d3));
}
__global__ void downsample(const float* in,float* out,int w,int h,int ow,int oh,int radius) {
  std::size_t p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(p>=std::size_t(ow)*oh) return;
  double x=int(p%ow)*(double(w)/ow),y=int(p/ow)*(double(h)/oh);
  int cx=min(w-1,__double2int_rn(x)),cy=min(h-1,__double2int_rn(y));
  int rx=min(radius,w),ry=min(radius,h);
  double wx[25],sumx=0,sumy=0,result=0;
  for(int dx=-rx;dx<=rx;++dx) sumx+=(wx[dx+rx]=mitchell((2.0/(rx+0.5))*(dx-(x-cx))));
  for(int dy=-ry;dy<=ry;++dy) {
    double row=0,ky=mitchell((2.0/(ry+0.5))*(dy-(y-cy)));
    for(int dx=-rx;dx<=rx;++dx)
      row+=double(in[std::size_t(mirror(cy+dy,h))*w+mirror(cx+dx,w)])*wx[dx+rx];
    result+=(row/sumx)*ky; sumy+=ky;
  }
  out[p]=float(fmin(1.0,fmax(0.0,result/sumy)));
}
__device__ void spline_weights(double t,double* c) {
  double t2=t*t,t3=t2*t;
  c[0]=t2-t3/2-t/2;
  c[1]=(t3+t3/2)-(t2+t2)-t2/2+1;
  c[2]=(t2+t2)-(t3+t3/2)+t/2;
  c[3]=t3/2-t2/2;
}
__device__ double spline_sum(const double* p,const double* c) {
  double center=p[1]*c[1]+p[2]*c[2],outer=p[0]*c[0]+p[3]*c[3];
  return -outer < center*double(0.3f) ? center+outer : center/(c[1]+c[2]);
}
__global__ void upsample(const float* in,float* out,int w,int h,int ow,int oh) {
  std::size_t p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(p>=std::size_t(ow)*oh) return;
  double x=int(p%ow)*(double(w)/ow),y=int(p/ow)*(double(h)/oh);
  int cx=int(x),cy=int(y);
  double cxw[4],cyw[4],rows[4];
  spline_weights(x-cx,cxw); spline_weights(y-cy,cyw);
  for(int j=0;j<4;++j) {
    double samples[4];
    // The spline's vertical border is clamped; its right-hand horizontal
    // border repeats the edge then mirrors the last-but-one sample.
    int yy=max(0,min(h-1,cy+j-1));
    for(int k=0;k<4;++k) {
      int xx=mirror(cx+k-1,w);
      samples[k]=in[std::size_t(yy)*w+xx];
    }
    rows[j]=spline_sum(samples,cxw);
  }
  out[p]=float(fmin(1.0,fmax(0.0,spline_sum(rows,cyw))));
}
__global__ void quantize(const float* in,std::uint8_t* out,std::size_t n) {
  std::size_t p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(p<n) out[p]=__float2int_rn(in[p]*255.0f)>0 ? 1 : 0;
}
__global__ void dilate(const std::uint8_t* in,std::uint8_t* out,int w,int h,int r) {
  std::size_t p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(p>=std::size_t(w)*h) return;
  if(w<2*r+1 || h<2*r+1) { out[p]=0; return; }
  int x=int(p%w),y=int(p/w);
  for(int dy=-r;dy<=r;++dy) for(int dx=-r;dx<=r;++dx)
    if(4*(dx*dx+dy*dy)<=(2*r+1)*(2*r+1) && in[std::size_t(mirror(y+dy,h))*w+mirror(x+dx,w)]) {
      out[p]=1; return;
    }
  out[p]=0;
}
unsigned grid(std::size_t n) { return unsigned((n+127)/128); }
__global__ void combine(const std::uint8_t* initial,const std::uint8_t* expansion,
                        std::uint8_t* combined,std::size_t n,std::uint64_t* counts) {
  std::size_t p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(p<n) {
    bool before=initial[p]!=0, after=before || expansion[p]!=0;
    combined[p]=after ? 1 : 0;
    if(before) atomicAdd(reinterpret_cast<unsigned long long*>(counts),1ULL);
    if(after) atomicAdd(reinterpret_cast<unsigned long long*>(counts+1),1ULL);
  }
}
}

void glass_wbpp_large_scale_union(const std::uint8_t* initial,const std::uint8_t* expansion,
                                 std::uint8_t* combined,std::size_t n,std::uint64_t* counts) {
  combine<<<grid(n),128>>>(initial,expansion,combined,n,counts);
  check(cudaGetLastError());
}

namespace {
void run_large_scale(const std::uint8_t* initial,std::uint8_t* expansion,
                    int w,int h,int layers,int growth,const WbppDeviceTensor* prototype) {
  if(w<1 || h<1 || layers<1 || layers>6 || growth<1 || growth>20)
    throw std::invalid_argument("large-scale rejection requires positive dimensions, 1..6 layers and 1..20 growth");
  std::size_t n=std::size_t(w)*h;
  Buffer<float> a(n,prototype),b(n,prototype);
  Buffer<std::uint8_t> binary(n,prototype);
  initialize<<<grid(n),128>>>(initial,a.p,n); check(cudaGetLastError());
  for(int layer=0;layer<layers;++layer) {
    int r=1<<layer;
    if(r<=4) {
      median_disks<<<grid(n),128>>>(a.p,b.p,w,h,r); check(cudaGetLastError());
    } else {
      double ratio=double(2*r+1)/9;
      int dw=int(std::nearbyint(w/ratio)),dh=int(std::nearbyint(h/ratio));
      if(dw<1 || dh<1) throw std::invalid_argument("image too small for requested multiscale layer");
      std::size_t dn=std::size_t(dw)*dh;
      Buffer<float> small(dn,prototype),filtered(dn,prototype);
      downsample<<<grid(dn),128>>>(a.p,small.p,w,h,dw,dh,int(1.5*ratio)); check(cudaGetLastError());
      median_disks<<<grid(dn),128>>>(small.p,filtered.p,dw,dh,4); check(cudaGetLastError());
      upsample<<<grid(n),128>>>(filtered.p,b.p,dw,dh,w,h); check(cudaGetLastError());
    }
    std::swap(a.p,b.p); std::swap(a.tensor,b.tensor);
  }
  quantize<<<grid(n),128>>>(a.p,binary.p,n); check(cudaGetLastError());
  dilate<<<grid(n),128>>>(binary.p,expansion,w,h,growth); check(cudaGetLastError());
  if (!prototype) check(cudaStreamSynchronize(nullptr));
}
}

std::size_t glass_wbpp_large_scale_workspace_bytes(int w,int h,int layers) {
  if(w<1 || h<1 || layers<1 || layers>6) throw std::invalid_argument("invalid large-scale workspace geometry");
  const std::size_t n=std::size_t(w)*h;
  std::size_t extra=0;
  for(int layer=3;layer<layers;++layer) {
    const double ratio=double(2*(1<<layer)+1)/9;
    const int dw=int(std::nearbyint(w/ratio)),dh=int(std::nearbyint(h/ratio));
    if(dw<1 || dh<1) throw std::invalid_argument("image too small for requested multiscale layer");
    extra=std::max(extra,std::size_t(dw)*dh*2*sizeof(float));
  }
  return n*(2*sizeof(float)+sizeof(std::uint8_t))+extra;
}
void glass_wbpp_large_scale_rejection(const std::uint8_t* initial,std::uint8_t* expansion,
                                     int w,int h,int layers,int growth) {
  run_large_scale(initial,expansion,w,h,layers,growth,nullptr);
}
void glass_wbpp_large_scale_rejection_device_workspace(const std::uint8_t* initial,std::uint8_t* expansion,
    int w,int h,int layers,int growth,const WbppDeviceTensor& prototype) {
  WbppCudaDeviceGuard guard(prototype.device_id());
  run_large_scale(initial,expansion,w,h,layers,growth,&prototype);
}
