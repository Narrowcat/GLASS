#include "wbpp_star_detector.hpp"
#include "wbpp_real.cuh"
#include <type_traits>

#include <cuda_runtime.h>
#include <cuda/barrier>
#include "wbpp_measurement_copy_accounting.cuh"
#include <thrust/copy.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include "wbpp_measurement_workspace.cuh"
#include <thrust/extrema.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <thrust/transform.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
template<class T> using Vec = WbppMeasurementVector<T>;
template<class T> T* ptr(Vec<T>& v) { return thrust::raw_pointer_cast(v.data()); }
template<class T> const T* ptr(const Vec<T>& v) { return thrust::raw_pointer_cast(v.data()); }
void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> void download(std::vector<T>& out, const Vec<T>& v) {
  out.resize(v.size());
  if (!out.empty()) check(cudaMemcpy(out.data(), ptr(v), out.size()*sizeof(T), cudaMemcpyDeviceToHost));
}
int blocks(int n) { return (n+255)/256; }
__device__ int mirror(int a, int n) {
  while (a < 0 || a >= n) a = a < 0 ? -a-1 : 2*n-1-a;
  return a;
}

// In-place rank selection; each candidate owns a disjoint device scratch slice.
template<class T> __device__ T select_rank(T* p, int n, int k) {
  int lo = 0, hi = n-1;
  while (lo < hi) {
    const T pivot = p[(lo+hi)/2];
    int a = lo, b = hi;
    while (a <= b) {
      while (p[a] < pivot) ++a;
      while (p[b] > pivot) --b;
      if (a <= b) { T t=p[a]; p[a++]=p[b]; p[b--]=t; }
    }
    if (k <= b) hi=b; else if (k >= a) lo=a; else break;
  }
  return p[k];
}
template<class T> __device__ double median(T* p, int n) {
  if (!n) return 0;
  T high=select_rank(p,n,n/2);
  return n&1 ? double(high) : .5*(double(high)+select_rank(p,n,n/2-1));
}
template<class Real,class T> __device__ double stdev(const T* a, int n) {
  if (n<2) return 0;
  Real sum(0), variance(0), correction(0);
  for(int i=0;i<n;++i) sum+=Real(a[i]);
  // Counts remain exact integers/Double denominators, even for n > 2^24.
  const Real mean(glass_real::to_double(sum)/n);
  for(int i=0;i<n;++i) {Real d=Real(a[i])-mean;variance+=d*d;correction+=d;}
  const Real adjusted=variance-Real(glass_real::to_double(correction*correction)/n);
  return glass_real::to_double(glass_real::sqrt_(glass_real::max_(Real(0),
      Real(glass_real::to_double(adjusted)/(n-1)))));
}

struct BadPixel { __host__ __device__ unsigned int operator()(float f) const {return !isfinite(f)||f<0||f>1;} };
struct Positive { __host__ __device__ bool operator()(float f) const { return f>0&&f<1; } };
struct AsDouble { __host__ __device__ double operator()(float f) const {return f;} };
struct Deviation {
  double center; __host__ __device__ double operator()(float f) const {double d=double(f)-center;return d*d;}
};
struct SignedDeviation {
  double center; __host__ __device__ double operator()(float f) const {return double(f)-center;}
};
struct ClipSigma {const double* stats; __host__ __device__ bool operator()(float f) const {return fabs(double(f))<3*stats[4];} };
template<class Real> struct AbsDeviation {
  const double* stats; __host__ __device__ double operator()(float f) const {return glass_real::to_double(glass_real::abs_(Real(f)-Real(stats[2])));}
};

// Noise statistics remain on device; the host reads only convergence/counts to
// schedule the next bounded iteration and final diagnostics for reporting.
template<class Real> __global__ void moment_blocks(const float* values,int n,double* partial,const double* stats,bool centered) {
  __shared__ Real sums[256],errors[256];
  Real a(0),b(0);
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x) {
    Real d=Real(values[i])-Real(centered?stats[5]:0.);
    a+=centered?d*d:d;b+=centered?d:Real(0.);
  }
  sums[threadIdx.x]=a;errors[threadIdx.x]=b;__syncthreads();
  for(int step=128;step;step/=2){if(threadIdx.x<step){sums[threadIdx.x]+=sums[threadIdx.x+step];errors[threadIdx.x]+=errors[threadIdx.x+step];}__syncthreads();}
  if(!threadIdx.x){partial[blockIdx.x*2]=glass_real::to_double(sums[0]);partial[blockIdx.x*2+1]=glass_real::to_double(errors[0]);}
}
__device__ void sort_descending(double* a,int n) {
  // Heap sorting preserves bounded scratch and avoids recursion/device malloc.
  for(int root=n/2-1;root>=0;--root) {
    int k=root;double value=a[k];
    while(2*k+1<n){int child=2*k+1;if(child+1<n&&a[child+1]>a[child])++child;
      if(a[child]<=value)break;a[k]=a[child];k=child;}a[k]=value;
  }
  for(int end=n-1;end>0;--end){double value=a[end];a[end]=a[0];int k=0;
    while(2*k+1<end){int child=2*k+1;if(child+1<end&&a[child+1]>a[child])++child;
      if(a[child]<=value)break;a[k]=a[child];k=child;}a[k]=value;
  }
  for(int k=0;k<n/2;++k){double value=a[k];a[k]=a[n-1-k];a[n-1-k]=value;}
}
template<class Real> __global__ void finish_moments(const double* partial,int nb,int n,double* stats,bool centered,int iteration) {
  if(threadIdx.x||blockIdx.x)return;Real a(0),b(0);
  for(int k=0;k<nb;++k){a+=Real(partial[k*2]);b+=Real(partial[k*2+1]);}
  if(!centered){stats[5]=n?glass_real::to_double(a)/n:0;return;}
  double sigma=0;
  if(n>=2){const Real corrected=a-Real(glass_real::to_double(b*b)/n);
    sigma=glass_real::to_double(glass_real::sqrt_(glass_real::max_(Real(0),
        Real(glass_real::to_double(corrected)/(n-1)))));}
  if(1+sigma==1)sigma=0;
  stats[6]=sigma==0||iteration==9||(iteration>0&&(stats[4]-sigma)/stats[4]<float(.01));
  stats[4]=sigma;
}
void estimate_noise_statistics(Vec<float>& values,Vec<float>& scratch,int n,double* output) {
  int count=n,nb=std::min(4096,blocks(n));Vec<double> statistics(9,0),partial(nb*2);
  for(int it=0;it<10;++it) {
    glass_real::dispatch(glass_real::Component::detection,[&](auto arithmetic){
      using Real=decltype(arithmetic);
      moment_blocks<Real><<<nb,256>>>(ptr(values),count,ptr(partial),ptr(statistics),false);
      finish_moments<Real><<<1,1>>>(ptr(partial),nb,count,ptr(statistics),false,it);
      moment_blocks<Real><<<nb,256>>>(ptr(values),count,ptr(partial),ptr(statistics),true);
      finish_moments<Real><<<1,1>>>(ptr(partial),nb,count,ptr(statistics),true,it);
    });
    if(double(statistics[6])!=0)break;
    auto end=thrust::copy_if(wbpp_measurement_policy(),values.begin(),values.begin()+count,scratch.begin(),ClipSigma{ptr(statistics)});
    count=int(end-scratch.begin());values.swap(scratch);
  }
  check(cudaMemcpy(output,ptr(statistics)+4,sizeof(double),cudaMemcpyDeviceToDevice));
}
__global__ void final_threshold(double* stats,bool synthetic) {
  if(threadIdx.x||blockIdx.x)return;
  if(synthetic)stats[7]=stats[2]+stats[3];
  else {stats[8]=float(stats[4]/double(float(.2007)));stats[7]=stats[2]+float(3*float(stats[8]));}
}

__global__ void invert(float* a,int n) {int p=blockIdx.x*blockDim.x+threadIdx.x;if(p<n)a[p]=1-a[p];}
__global__ void upper_limit(float* limit,const float* maximum,float threshold,bool relative) {
  if(!threadIdx.x&&!blockIdx.x)*limit=relative?threshold*(*maximum):threshold;
}
__global__ void median_filter(const float* a,float* b,int w,int h,int radius) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=w*h)return;
  if(2*radius+1>w||2*radius+1>h){b[p]=0;return;}
  int x=p%w,y=p/w,n=0;float values[49];
  for(int j=-radius;j<=radius;++j)for(int i=-radius;i<=radius;++i)
    if(radius==1||i*i+j*j<=(radius+.5f)*(radius+.5f))values[n++]=a[mirror(y+j,h)*w+mirror(x+i,w)];
  b[p]=float(median(values,n));
}
__global__ void make_gaussian(float* weights,int n,bool two_dimensional) {
  if(threadIdx.x||blockIdx.x)return;
  // Float32 log/sqrt in the fixed epsilon=0.01 Gaussian-size convention.
  // sqrt(float32(-2*log(float32(.01)))) is exactly bits 0x40423b0d.
  float sigma=float(n/2)/__int_as_float(0x40423b0d);
  double divisor=2.*sigma*sigma,sum=0;
  int size=two_dimensional?n*n:n;
  for(int k=0;k<size;++k) {
    int x=two_dimensional?k%n-n/2:k-n/2,y=two_dimensional?k/n-n/2:0;
    weights[k]=float(exp(-double(x*x+y*y)/divisor));sum+=weights[k];
  }
  for(int k=0;k<size;++k)weights[k]=float(double(weights[k])/sum);
}
__device__ float tap_sample(const float* a,int k,int p,int w,int h,int n,int axis,int spacing) {
  int x=p%w,y=p/w,d=(k-n/2)*spacing;
  return a[mirror(y+(axis?d:0),h)*w+mirror(x+(axis?0:d),w)];
}
__device__ float tap(const float* a,const float* c,int k,int p,int w,int h,int n,int axis,int spacing) {
  return c[k]*tap_sample(a,k,p,w,h,n,axis,spacing);
}
__global__ void convolve_axis(const float* a,float* b,const float* c,int w,int h,int n,int axis,int spacing) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=w*h)return;
  float s=tap(a,c,0,p,w,h,n,axis,spacing);int k=1;
  if(n<=9)for(;k<n;++k)s=__fmaf_rn(c[k],tap_sample(a,k,p,w,h,n,axis,spacing),s);
  else {
    s=__fmaf_rn(c[1],tap_sample(a,1,p,w,h,n,axis,spacing),s);
    s=p%w<(w/16)*16?s+tap(a,c,2,p,w,h,n,axis,spacing):__fmaf_rn(c[2],tap_sample(a,2,p,w,h,n,axis,spacing),s);k=3;
    for(int span=8;span>=1;span/=2)while(k+span<=n) {
      if(span==1){s=__fmaf_rn(c[k],tap_sample(a,k,p,w,h,n,axis,spacing),s);++k;continue;}
      float z=tap(a,c,k,p,w,h,n,axis,spacing);
      if(span>1)z=__fmaf_rn(c[k+1],tap_sample(a,k+1,p,w,h,n,axis,spacing),z);
      for(int j=2;j<span;++j)z=p%w<(w/8)*8?z+tap(a,c,k+j,p,w,h,n,axis,spacing):__fmaf_rn(c[k+j],tap_sample(a,k+j,p,w,h,n,axis,spacing),z);
      s+=z;k+=span;
    }
  }
  b[p]=s;
}
__global__ void convolve_2d(const float* a,float* b,const float* c,int w,int h,int n) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=w*h)return;
  int x=p%w,y=p/w;float s=c[0]*a[mirror(y-n/2,h)*w+mirror(x-n/2,w)];
  int count=n*n,k=1;
  if(count<=9)for(;k<count;++k)s=__fmaf_rn(c[k],a[mirror(y+k/n-n/2,h)*w+mirror(x+k%n-n/2,w)],s);
  else {
    s=__fmaf_rn(c[1],a[mirror(y-n/2,h)*w+mirror(x+1-n/2,w)],s);
    float third=a[mirror(y-n/2,h)*w+mirror(x+2-n/2,w)];
    s=x<(w/16)*16?s+c[2]*third:__fmaf_rn(c[2],third,s);k=3;
    for(int span=8;span>=1;span/=2)while(k+span<=count) {
      if(span==1){s=__fmaf_rn(c[k],a[mirror(y+k/n-n/2,h)*w+mirror(x+k%n-n/2,w)],s);++k;continue;}
      float z=c[k]*a[mirror(y+k/n-n/2,h)*w+mirror(x+k%n-n/2,w)];
      if(span>1)z=__fmaf_rn(c[k+1],a[mirror(y+(k+1)/n-n/2,h)*w+mirror(x+(k+1)%n-n/2,w)],z);
      for(int j=2;j<span;++j){float f=a[mirror(y+(k+j)/n-n/2,h)*w+mirror(x+(k+j)%n-n/2,w)];z=x<(w/8)*8?z+c[k+j]*f:__fmaf_rn(c[k+j],f,z);}
      s+=z;k+=span;
    }
  }
  b[p]=s;
}
void gaussian(Vec<float>& image,Vec<float>& tmp,Vec<float>& spare,int w,int h,int n,int crossover) {
  if(n>w||n>h){check(cudaMemset(ptr(image),0,size_t(w)*h*sizeof(float)));return;}
  bool two=n<crossover;Vec<float> weights(two?n*n:n);
  make_gaussian<<<1,1>>>(ptr(weights),n,two);
  if(two)convolve_2d<<<blocks(w*h),256>>>(ptr(image),ptr(tmp),ptr(weights),w,h,n);
  else {
    convolve_axis<<<blocks(w*h),256>>>(ptr(image),ptr(spare),ptr(weights),w,h,n,0,1);
    convolve_axis<<<blocks(w*h),256>>>(ptr(spare),ptr(tmp),ptr(weights),w,h,n,1,1);
  }
  image.swap(tmp);
}
__global__ void difference(const float* a,const float* b,float* c,int n,bool truncate) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;if(p<n){float d=a[p]-b[p];c[p]=truncate?fminf(1,fmaxf(0,d)):d;}
}
__global__ void extrema_device(const float* minimum,const float* maximum,double* stats,int slot) {
  if(threadIdx.x||blockIdx.x)return;
  stats[slot]=double(*minimum);stats[slot+1]=double(*maximum);
}
template<class Real> __global__ void rescale(float* a,int n,const double* stats) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=n)return;
  float lo=float(stats[0]),hi=float(stats[1]);
  a[p]=hi!=lo?glass_real::to_float(Real(a[p]-lo)*(Real(1.)/(Real(double(hi))-Real(lo)))):fminf(1,fmaxf(0,lo));
}
__global__ void morphology(const float* a,float* b,int w,int h,bool dilate) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=w*h)return;
  int x=p%w,y=p/w;float v=dilate?0:1;
  for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i){float f=a[mirror(y+j,h)*w+mirror(x+i,w)];v=dilate?fmaxf(v,f):fminf(v,f);}
  b[p]=v;
}
template<class T> __global__ void median_device(const T* sorted,double* stats,int n,int slot) {
  if(threadIdx.x||blockIdx.x)return;
  stats[slot]=n?((n&1)?double(sorted[n/2]):.5*(double(sorted[n/2-1])+sorted[n/2])):0;
}
__global__ void threshold_map(float* image,int n,const double* stats) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;if(p<n)image[p]=image[p]>=float(stats[7])?1:0;
}
__global__ void maxima(const float* a,float* b,int w,int h,int r,float limit) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=w*h)return;
  if(2*r+1>w||2*r+1>h){b[p]=a[p]>0&&a[p]<limit?1:0;return;}
  int x=p%w,y=p/w;float v=a[p];bool yes=v<limit;
  for(int j=-r;j<=r&&yes;++j)for(int i=-r;i<=r;++i)if(i||j)
    if(v<=a[mirror(y+j,h)*w+mirror(x+i,w)]){yes=false;break;}
  b[p]=yes?1:0;
}
__global__ void segment_starts(const float* map,int* start,int w,int n) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;
  if(p<n)start[p]=map[p]!=0&&(p%w==0||map[p-1]==0);
}
struct Segment {int left,right,row,next=-1,owner=-1,entry;};
struct Shape {int x0,y0,x1,y1,first,count;};
__global__ void make_segments(const float* map,const int* prefix,Segment* segments,int* rows,int w,int h) {
  int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=w*h)return;
  if(p%w==0)rows[p/w]=prefix[p];
  if(map[p]==0||(p%w&&map[p-1]!=0))return;
  int end=p+1;while(end<(p/w+1)*w&&map[end]!=0)++end;
  Segment s;s.left=p%w;s.right=end-p/w*w;s.row=p/w;s.entry=s.left;segments[prefix[p]]=s;
}
// Exact downward scan-line growth: a branching structure follows its leftmost
// overlapping run. This deliberately is not an 8-connected component labeler.
// Row/left/right fields are immutable during growth. Prepare only the static
// lower bound; greedy ownership and the leftmost available child stay serial.
__global__ void prepare_segment_children(const Segment* seg,const int* rows,int ns,int h,int* first_child) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=ns)return;
  const Segment a=seg[i];
  if(a.row+1>=h){first_child[i]=ns;return;}
  int lo=rows[a.row+1],hi=rows[a.row+2];
  while(lo<hi){int middle=lo+(hi-lo)/2;if(seg[middle].right<=a.left)lo=middle+1;else hi=middle;}
  first_child[i]=lo;
}
__global__ void grow_segments(Segment* seg,const int* rows,int ns,int w,int h,Shape* shapes,int* count,int cap,const int* first_child=nullptr) {
  if(threadIdx.x||blockIdx.x)return;int nc=0;
  for(int i=0;i<ns;++i) {
    if(seg[i].owner!=-1||seg[i].row>=h-1||seg[i].left>=w-1)continue;
    if(nc>=cap){*count=-1;return;}
    Shape s{seg[i].left,seg[i].row,seg[i].right,seg[i].row+1,i,0};
    int current=i;
    while(true) {
      Segment& a=seg[current];a.owner=nc;s.count+=a.right-a.left;
      s.x0=min(s.x0,a.left);s.x1=max(s.x1,a.right);
      if(a.row+1>=h)break;
      int child=-1;
      // Runs are disjoint and ordered left-to-right within a row. Skip the
      // prefix ending at/before this run; later nonoverlapping runs cannot
      // precede an overlapping child. Ownership and leftmost choice stay exact.
      int end=rows[a.row+2],lo;
      if(first_child)lo=first_child[current];
      else {
        lo=rows[a.row+1];int hi=end;
        while(lo<hi){int middle=lo+(hi-lo)/2;if(seg[middle].right<=a.left)lo=middle+1;else hi=middle;}
      }
      for(int j=lo;j<end&&seg[j].left<a.right;++j)
        if(seg[j].owner==-1){child=j;break;}
      if(child<0)break;
      s.y1=a.row+2;
      if(a.row+1==h-1)break;
      a.next=child;seg[child].entry=max(a.left,seg[child].left);current=child;
    }
    shapes[nc++]=s;
  }
  *count=nc;
}

__device__ int ring_values(double* buffer,int capacity,const float* image,int w,int h,const Shape& s,int delta) {
  int x0=max(0,s.x0-delta),y0=max(0,s.y0-delta),x1=min(w,s.x1+delta),y1=min(h,s.y1+delta),n=0;
  for(int y=y0;y<y1;++y)for(int x=x0;x<x1;++x)
    if(y<s.y0||y>=s.y1||x<s.x0||x>=s.x1){if(n==capacity)return -1;buffer[n++]=image[y*w+x];}
  return n;
}
__device__ void significant(float f,int x,int y,const float* lm,int w,float bkg,double* v,int& n,float& flux,int& nm) {
  if(f>bkg){v[n++]=f;flux+=f;if(lm[y*w+x]!=0)++nm;}
}
#include "wbpp_star_characterization_cooperative.cuh"
template<class Real> __device__ __noinline__ void characterize_candidate(const float* image,const float* lm,const unsigned char* mask,
    const Segment* segments,const Shape* shapes,double* catalog,int* status,unsigned char* valid,
    double* workspace,const float* effective_upper_limit,int base,int nc,int w,int h,GlassStarDetectorOptions o,CharRequest*request) {
  int local=blockIdx.x,idx=base+local;if(idx>=nc)return;
  double* values=workspace+size_t(local)*o.max_candidate_pixels;
  const Shape s=shapes[idx];double* row=catalog+size_t(idx)*GLASS_STAR_COLUMNS;
  row[2]=max(0,s.x0-2);row[3]=max(0,s.y0-2);row[4]=min(w,s.x1+2);row[5]=min(h,s.y1+2);
  row[10]=s.count;row[20]=idx;
  int sw=s.x1-s.x0,sh=s.y1-s.y0;
  if(sw<=1||sh<=1||s.x0<=0||s.y0<=0||s.x1>w-1||s.y1>h-1||s.count<o.min_structure_size){status[idx]=1;return;}
  if(s.count>o.max_candidate_pixels||size_t(sw)*sh>size_t(o.max_candidate_pixels)){status[idx]=9;return;}
  double prev=1;float background=0,sigma=0;bool converged=false;
  for(int it=0;it<=200;++it) {
    int delta=it+4,n=ring_request(request,values,o.max_candidate_pixels,image,w,h,s,delta);
    if(n<0){status[idx]=9;return;}
    double m=median_request(request,values,n);
    // Build 1706 uses VCOMISD/JB for the relative-change check. Its unordered
    // 0/0 case terminates the search at two consecutive zero medians; CUDA's
    // ordered '<' otherwise enlarges the ring and changes source selection.
    if(m>prev||(m==0&&prev==0)||(prev-m)/prev<.01) {
      background=float(m);
      for(int k=0;k<n;++k)values[k]=glass_real::to_double(glass_real::abs_(Real(values[k])-Real(m)));
      sigma=fmaxf(glass_real::to_float(Real(1.4826)*Real(median_request(request,values,n))),1.1920928955078125e-7f);
      row[6]=max(0,s.x0-delta);row[7]=max(0,s.y0-delta);row[8]=min(w,s.x1+delta);row[9]=min(h,s.y1+delta);
      converged=true;break;
    }
    prev=m;
  }
  if(!converged){status[idx]=2;return;}
  row[12]=background;row[13]=sigma;
  int n=0,nm=0;float flux=0;
  for(int r=s.first;r>=0;r=segments[r].next) {
    Segment a=segments[r];int x=a.entry,y=a.row;
    significant(image[y*w+x],x,y,lm,w,background,values,n,flux,nm);
    for(int k=x-1;k>=a.left;--k)significant(image[y*w+k],k,y,lm,w,background,values,n,flux,nm);
    for(int k=x+1;k<a.right;++k)significant(image[y*w+k],k,y,lm,w,background,values,n,flux,nm);
  }
  row[11]=flux;row[18]=n;row[19]=nm;
  if(!n){status[idx]=3;return;}
  if(nm>1&&!o.allow_clustered_sources){status[idx]=4;return;}
  sort_descending(values,n);
  double std=stdev<Real>(values,n);float maximum=float(values[0]),peak=0;
  int top=min(n,5);
  while(top<n&&values[top]==values[top-1])++top;
  for(int i=0;i<top;++i)peak+=float(values[i]);
  peak/=top;
  Real kurt(0);
  if(1+std!=1){const Real mean(double(flux)/n);for(int i=0;i<n;++i){Real d=(Real(values[i])-mean)/Real(std);d*=d;kurt+=d*d;}kurt=Real(glass_real::to_double(kurt)/n);}
  row[14]=peak;row[15]=maximum;row[17]=glass_real::to_float(kurt);
  // A centroid uses every pixel in the original, uninflated detection box.
  int zcount=0;
  for(int y=s.y0;y<s.y1;++y)for(int x=s.x0;x<s.x1;++x){float z=image[y*w+x];values[zcount++]=z<1.e-7f?0:z;}
  double deviation=stdev<Real>(values,zcount),mid=median_request(request,values,zcount);
  float floor=glass_real::to_float(glass_real::min_(Real(1.),glass_real::max_(Real(0.),Real(mid)+Real(1.5)*Real(deviation)))),low=1,high=0;
  for(int i=0;i<zcount;++i){float v=fminf(1,fmaxf(floor,values[i]));low=fminf(low,v);high=fmaxf(high,v);}
  Real sx(0),sy(0),sz(0);
  for(int y=s.y0;y<s.y1;++y)for(int x=s.x0;x<s.x1;++x) {
    float z=image[y*w+x];if(z<1.e-7f)z=0;z=fminf(1,fmaxf(floor,z));
    z=high!=low?glass_real::to_float(Real(z-low)*(Real(1.)/(Real(double(high))-Real(low)))):fminf(1,fmaxf(0,low));
    if(z>0){sx+=Real(float(z*x));sy+=Real(float(z*y));sz+=Real(z);}
  }
  if(1+glass_real::to_double(sz)==1){status[idx]=5;return;}
  // The native build shares the denominator reciprocal across x and y. These
  // products differ by one double ULP from two independent divisions.
  Real inverse_weight=Real(1.)/sz;
  row[0]=glass_real::to_double(sx*inverse_weight);row[1]=glass_real::to_double(sy*inverse_weight);
  int d=max(sw,sh);float coverage=float(n)/d/d;row[21]=coverage;
  float snr=(peak-background)/sigma;row[16]=snr;
  if(maximum>*effective_upper_limit){status[idx]=6;return;}
  if(coverage<float(.7853981633974483)*(1-o.max_distortion)){status[idx]=7;return;}
  int cx=int(row[0]+.5),cy=int(row[1]+.5);
  if(mask&&mask[cy*w+cx]==0){status[idx]=8;return;}
  if(snr<o.min_snr){status[idx]=10;return;}
  float threshold=float(.1+4.8*(1-o.sensitivity)),s1=snr/threshold;
  if(s1<1){status[idx]=11;return;}
  float kth=float(.1+9.8*(1-o.peak_response));
  if(!(s1>=o.bright_threshold||glass_real::to_float(kurt)==0||glass_real::to_float(kurt)/kth>=1)){status[idx]=12;return;}
  status[idx]=0;valid[idx]=1;
}

template<class Real> __global__ void characterize_cooperative(const float*image,const float*lm,const unsigned char*mask,const Segment*segments,const Shape*shapes,double*catalog,int*status,unsigned char*valid,double*workspace,const float*limit,int base,int nc,int w,int h,GlassStarDetectorOptions o){
 __shared__ CharRequest request;__shared__ CharBarrier gate;
 if(threadIdx.x==0){init(&gate,129);request.gate=&gate;}__syncthreads();
 if(threadIdx.x>0&&threadIdx.x<32)return;
 if(threadIdx.x==0){characterize_candidate<Real>(image,lm,mask,segments,shapes,catalog,status,valid,workspace,limit,base,nc,w,h,o,&request);request.command=3;gate.arrive_and_wait();}
 else char_workers(request);
}
template<class Real> __global__ void characterize(const float* image,const float* lm,const unsigned char* mask,
    const Segment* segments,const Shape* shapes,double* catalog,int* status,unsigned char* valid,
    double* workspace,const float* effective_upper_limit,int base,int nc,int w,int h,GlassStarDetectorOptions o) {
  int local=blockIdx.x*blockDim.x+threadIdx.x,idx=base+local;if(idx>=nc)return;
  double* values=workspace+size_t(local)*o.max_candidate_pixels;
  const Shape s=shapes[idx];double* row=catalog+size_t(idx)*GLASS_STAR_COLUMNS;
  row[2]=max(0,s.x0-2);row[3]=max(0,s.y0-2);row[4]=min(w,s.x1+2);row[5]=min(h,s.y1+2);
  row[10]=s.count;row[20]=idx;
  int sw=s.x1-s.x0,sh=s.y1-s.y0;
  if(sw<=1||sh<=1||s.x0<=0||s.y0<=0||s.x1>w-1||s.y1>h-1||s.count<o.min_structure_size){status[idx]=1;return;}
  if(s.count>o.max_candidate_pixels||size_t(sw)*sh>size_t(o.max_candidate_pixels)){status[idx]=9;return;}
  double prev=1;float background=0,sigma=0;bool converged=false;
  for(int it=0;it<=200;++it) {
    int delta=it+4,n=ring_values(values,o.max_candidate_pixels,image,w,h,s,delta);
    if(n<0){status[idx]=9;return;}
    double m=median(values,n);
    // Build 1706 uses VCOMISD/JB for the relative-change check. Its unordered
    // 0/0 case terminates the search at two consecutive zero medians; CUDA's
    // ordered '<' otherwise enlarges the ring and changes source selection.
    if(m>prev||(m==0&&prev==0)||(prev-m)/prev<.01) {
      background=float(m);
      for(int k=0;k<n;++k)values[k]=glass_real::to_double(glass_real::abs_(Real(values[k])-Real(m)));
      sigma=fmaxf(glass_real::to_float(Real(1.4826)*Real(median(values,n))),1.1920928955078125e-7f);
      row[6]=max(0,s.x0-delta);row[7]=max(0,s.y0-delta);row[8]=min(w,s.x1+delta);row[9]=min(h,s.y1+delta);
      converged=true;break;
    }
    prev=m;
  }
  if(!converged){status[idx]=2;return;}
  row[12]=background;row[13]=sigma;
  int n=0,nm=0;float flux=0;
  for(int r=s.first;r>=0;r=segments[r].next) {
    Segment a=segments[r];int x=a.entry,y=a.row;
    significant(image[y*w+x],x,y,lm,w,background,values,n,flux,nm);
    for(int k=x-1;k>=a.left;--k)significant(image[y*w+k],k,y,lm,w,background,values,n,flux,nm);
    for(int k=x+1;k<a.right;++k)significant(image[y*w+k],k,y,lm,w,background,values,n,flux,nm);
  }
  row[11]=flux;row[18]=n;row[19]=nm;
  if(!n){status[idx]=3;return;}
  if(nm>1&&!o.allow_clustered_sources){status[idx]=4;return;}
  sort_descending(values,n);
  double std=stdev<Real>(values,n);float maximum=float(values[0]),peak=0;
  int top=min(n,5);
  while(top<n&&values[top]==values[top-1])++top;
  for(int i=0;i<top;++i)peak+=float(values[i]);
  peak/=top;
  Real kurt(0);
  if(1+std!=1){const Real mean(double(flux)/n);for(int i=0;i<n;++i){Real d=(Real(values[i])-mean)/Real(std);d*=d;kurt+=d*d;}kurt=Real(glass_real::to_double(kurt)/n);}
  row[14]=peak;row[15]=maximum;row[17]=glass_real::to_float(kurt);
  // A centroid uses every pixel in the original, uninflated detection box.
  int zcount=0;
  for(int y=s.y0;y<s.y1;++y)for(int x=s.x0;x<s.x1;++x){float z=image[y*w+x];values[zcount++]=z<1.e-7f?0:z;}
  double deviation=stdev<Real>(values,zcount),mid=median(values,zcount);
  float floor=glass_real::to_float(glass_real::min_(Real(1.),glass_real::max_(Real(0.),Real(mid)+Real(1.5)*Real(deviation)))),low=1,high=0;
  for(int i=0;i<zcount;++i){float v=fminf(1,fmaxf(floor,values[i]));low=fminf(low,v);high=fmaxf(high,v);}
  Real sx(0),sy(0),sz(0);
  for(int y=s.y0;y<s.y1;++y)for(int x=s.x0;x<s.x1;++x) {
    float z=image[y*w+x];if(z<1.e-7f)z=0;z=fminf(1,fmaxf(floor,z));
    z=high!=low?glass_real::to_float(Real(z-low)*(Real(1.)/(Real(double(high))-Real(low)))):fminf(1,fmaxf(0,low));
    if(z>0){sx+=Real(float(z*x));sy+=Real(float(z*y));sz+=Real(z);}
  }
  if(1+glass_real::to_double(sz)==1){status[idx]=5;return;}
  // The native build shares the denominator reciprocal across x and y. These
  // products differ by one double ULP from two independent divisions.
  Real inverse_weight=Real(1.)/sz;
  row[0]=glass_real::to_double(sx*inverse_weight);row[1]=glass_real::to_double(sy*inverse_weight);
  int d=max(sw,sh);float coverage=float(n)/d/d;row[21]=coverage;
  float snr=(peak-background)/sigma;row[16]=snr;
  if(maximum>*effective_upper_limit){status[idx]=6;return;}
  if(coverage<float(.7853981633974483)*(1-o.max_distortion)){status[idx]=7;return;}
  int cx=int(row[0]+.5),cy=int(row[1]+.5);
  if(mask&&mask[cy*w+cx]==0){status[idx]=8;return;}
  if(snr<o.min_snr){status[idx]=10;return;}
  float threshold=float(.1+4.8*(1-o.sensitivity)),s1=snr/threshold;
  if(s1<1){status[idx]=11;return;}
  float kth=float(.1+9.8*(1-o.peak_response));
  if(!(s1>=o.bright_threshold||glass_real::to_float(kurt)==0||glass_real::to_float(kurt)/kth>=1)){status[idx]=12;return;}
  status[idx]=0;valid[idx]=1;
}
__global__ void size_values(const double* cat,const unsigned char* valid,int* sizes,int nc) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<nc)sizes[i]=valid[i]?int(cat[size_t(i)*GLASS_STAR_COLUMNS+10]):2147483647;
}
__global__ void auto_size(const int* sizes,int nc,int* deltas,int* minimum) {
  if(threadIdx.x||blockIdx.x)return;*minimum=0;
  int n=0;while(n<nc&&sizes[n]!=2147483647)++n;
  int nd=0,last=0;
  for(int i=1;i<n;++i){int d=sizes[i]-sizes[i-1];if(d>last){deltas[nd++]=d;last=d;}}
  if(!nd)return;
  // The recorded increments are strictly increasing, already sorted.
  int bandwidth=int(nearbyint(nd&1?double(deltas[nd/2]):.5*(double(deltas[nd/2-1])+deltas[nd/2])));
  int first_end=1;while(first_end<n&&sizes[first_end]<sizes[first_end-1]+bandwidth)++first_end;
  if(first_end==n){*minimum=max(1,sizes[0]);return;}
  int second_end=first_end+1;while(second_end<n&&sizes[second_end]<sizes[second_end-1]+bandwidth)++second_end;
  *minimum=first_end>=second_end-first_end?max(1,sizes[0]):sizes[first_end];
}
__global__ void reject_neighbors(const double* cat,const unsigned char* initial,unsigned char* valid,int* status,int nc,const int* minimum) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nc||!initial[i])return;
  const double* a=cat+size_t(i)*GLASS_STAR_COLUMNS;
  if(a[10]<*minimum){valid[i]=0;status[i]=13;return;}
  for(int j=0;j<nc;++j)if(j!=i&&initial[j]) {
    const double* b=cat+size_t(j)*GLASS_STAR_COLUMNS;
    if(fabs(a[0]-b[0])<=1&&fabs(a[1]-b[1])<=1){valid[i]=0;status[i]=14;return;}
  }
}
struct ValidIndex {const unsigned char* valid;__host__ __device__ bool operator()(int i)const{return valid[i]!=0;}};
__device__ bool brighter(const double* catalog,int a,int b) {
  return float(catalog[size_t(a)*GLASS_STAR_COLUMNS+11])>float(catalog[size_t(b)*GLASS_STAR_COLUMNS+11]);
}
__device__ void swap_index(int& a,int& b){int t=a;a=b;b=t;}
// The native flux sort is deliberately not stable. Reproduce its partition
// decisions on CUDA; introducing a source-ID tie break changes star prefixes
// and consequently the descriptors used by registration.
__global__ void native_flux_order(int* indices,int n,const double* catalog) {
  if(threadIdx.x||blockIdx.x||n<2)return;
  int lo=0,hi=n-1,pending_lo[32],pending_hi[32],pending=0;
  while(true) {
    if(hi-lo<11) {
      for(int p=lo+1;p<=hi;++p){int value=indices[p],q=p;
        while(q>lo&&brighter(catalog,value,indices[q-1])){indices[q]=indices[q-1];--q;}
        indices[q]=value;
      }
      if(!pending)return;--pending;lo=pending_lo[pending];hi=pending_hi[pending];continue;
    }
    swap_index(indices[lo+1],indices[(lo+hi)/2]);
    if(brighter(catalog,indices[hi],indices[lo]))swap_index(indices[hi],indices[lo]);
    if(brighter(catalog,indices[hi],indices[lo+1]))swap_index(indices[hi],indices[lo+1]);
    if(brighter(catalog,indices[lo+1],indices[lo]))swap_index(indices[lo+1],indices[lo]);
    int pivot=indices[lo+1],left=lo+1,right=hi;
    while(true) {
      do{++left;}while(brighter(catalog,indices[left],pivot));
      do{--right;}while(brighter(catalog,pivot,indices[right]));
      if(right<left)break;swap_index(indices[left],indices[right]);
    }
    indices[lo+1]=indices[right];indices[right]=pivot;
    if(hi-left+1>=right-lo){pending_lo[pending]=left;pending_hi[pending++]=hi;hi=right-1;}
    else{pending_lo[pending]=lo;pending_hi[pending++]=right-1;lo=left;}
  }
}
}

static GlassStarDetectorResult detect_stars_impl(const float* source,const std::uint8_t* source_mask,
    int w,int h,const GlassStarDetectorOptions& o,bool return_maps,bool device_input,
    std::size_t workspace_bytes,bool mask_on_device,WbppMeasurementWorkspace* admitted_workspace) {
  WbppMeasurementWorkspaceScope scope(admitted_workspace);
  const int n=w*h;GlassStarDetectorResult out;
  Vec<float> image,map(n),tmp(n),spare(n),sorted(n),lm(n,0);Vec<double> statistics(9,0);
  const bool modifies_image=o.invert||o.noise_reduction_filter_radius>0;
  if(!device_input||modifies_image){image.resize(n);
    check(cudaMemcpy(ptr(image),source,size_t(n)*sizeof(float),device_input?cudaMemcpyDeviceToDevice:cudaMemcpyHostToDevice));}
  const float* image_pixels=image.empty()?source:ptr(image);
  auto image_begin=thrust::device_pointer_cast(image_pixels);
  unsigned int bad=thrust::transform_reduce(wbpp_measurement_policy(),image_begin,image_begin+n,BadPixel{},0u,thrust::plus<unsigned int>());
  if(bad)throw std::invalid_argument("star detector requires finite normalized float32 samples in [0,1]");
  Vec<float> effective_limit(1);
  auto maximum=thrust::max_element(wbpp_measurement_policy(),image_begin,image_begin+n);
  upper_limit<<<1,1>>>(ptr(effective_limit),thrust::raw_pointer_cast(&*maximum),o.upper_limit,o.upper_limit_relative);
  out.effective_upper_limit=effective_limit[0];
  Vec<unsigned char> mask;
  const unsigned char* mask_pixels=source_mask;
  if(source_mask&&!mask_on_device){mask.resize(n);check(cudaMemcpy(ptr(mask),source_mask,n,cudaMemcpyHostToDevice));mask_pixels=ptr(mask);}
  if(o.invert)invert<<<blocks(n),256>>>(ptr(image),n);
  if(o.noise_reduction_filter_radius>0) {
    if(o.hot_pixel_filter_radius>0){median_filter<<<blocks(n),256>>>(ptr(image),ptr(tmp),w,h,o.hot_pixel_filter_radius);image.swap(tmp);}
    gaussian(image,tmp,spare,w,h,2*o.noise_reduction_filter_radius+1,o.separable_filter_size);
  }
  if(modifies_image)image_pixels=ptr(image);
  if(return_maps){out.detection_image.resize(n);check(cudaMemcpy(out.detection_image.data(),image_pixels,size_t(n)*sizeof(float),cudaMemcpyDeviceToHost));}
  check(cudaMemcpy(ptr(map),image_pixels,size_t(n)*sizeof(float),cudaMemcpyDeviceToDevice));
  if(o.noise_reduction_filter_radius==0&&o.hot_pixel_filter_radius>0){median_filter<<<blocks(n),256>>>(ptr(map),ptr(tmp),w,h,o.hot_pixel_filter_radius);map.swap(tmp);}
  if(o.noise_layers>0)gaussian(map,tmp,spare,w,h,1+(1<<o.noise_layers),o.separable_filter_size);
  if(return_maps)download(out.filtered_structure_image,map);
  sorted=map;gaussian(sorted,tmp,spare,w,h,1+(1<<o.structure_layers),o.separable_filter_size);
  if(return_maps)download(out.smoothed_background,sorted);
  difference<<<blocks(n),256>>>(ptr(map),ptr(sorted),ptr(map),n,true);
  // Only the endpoint values are used here. The preceding clamped difference
  // produces finite [0,1] samples with canonical positive zero, so min/max
  // selection is identical to sorting, including constant and signed-zero input.
  auto extrema=thrust::minmax_element(wbpp_measurement_policy(),map.begin(),map.end());
  extrema_device<<<1,1>>>(thrust::raw_pointer_cast(&*extrema.first),
    thrust::raw_pointer_cast(&*extrema.second),ptr(statistics),0);
  glass_real::dispatch(glass_real::Component::detection,[&](auto arithmetic){
    rescale<decltype(arithmetic)><<<blocks(n),256>>>(ptr(map),n,ptr(statistics));
  });
  morphology<<<blocks(n),256>>>(ptr(map),ptr(tmp),w,h,true);map.swap(tmp);
  if(return_maps)download(out.highpass_map,map);
  sorted=map;thrust::sort(wbpp_measurement_policy(),sorted.begin(),sorted.end());median_device<<<1,1>>>(ptr(sorted),ptr(statistics),n,2);
  out.structure_median=statistics[2];
  if(1+out.structure_median==1) {
    auto end=thrust::copy_if(wbpp_measurement_policy(),map.begin(),map.end(),sorted.begin(),Positive{});int count=int(end-sorted.begin());
    thrust::sort(wbpp_measurement_policy(),sorted.begin(),end);median_device<<<1,1>>>(ptr(sorted),ptr(statistics),count,2);
    Vec<double> deviations(count);
    glass_real::dispatch(glass_real::Component::detection,[&](auto arithmetic){
      thrust::transform(wbpp_measurement_policy(),sorted.begin(),end,deviations.begin(),AbsDeviation<decltype(arithmetic)>{ptr(statistics)});
    });thrust::sort(wbpp_measurement_policy(),deviations.begin(),deviations.end());
    median_device<<<1,1>>>(ptr(deviations),ptr(statistics),count,3);
    final_threshold<<<1,1>>>(ptr(statistics),true);
  } else {
    glass_wbpp_star_b3_noise(ptr(map),w,h,ptr(statistics)+4,1);
    final_threshold<<<1,1>>>(ptr(statistics),false);
  }
  out.threshold=statistics[7];out.noise=statistics[8];
  threshold_map<<<blocks(n),256>>>(ptr(map),n,ptr(statistics));
  morphology<<<blocks(n),256>>>(ptr(map),ptr(tmp),w,h,false);map.swap(tmp);
  if(!o.no_local_maxima_detection)maxima<<<blocks(n),256>>>(image_pixels,ptr(lm),w,h,o.local_detection_filter_radius,o.local_maxima_detection_limit);
  if(return_maps){download(out.structure_map,map);download(out.local_maxima_map,lm);}
  Vec<int> starts(n),prefix(n),rows(h+1),one(1,0);
  segment_starts<<<blocks(n),256>>>(ptr(map),ptr(starts),w,n);
  thrust::exclusive_scan(wbpp_measurement_policy(),starts.begin(),starts.end(),prefix.begin());
  int segments=int(prefix[n-1])+int(starts[n-1]);rows[h]=segments;
  if(!segments){check(cudaGetLastError());return out;}
  Vec<Segment> seg(segments);Vec<Shape> shapes(std::min(segments,o.max_candidates));
  make_segments<<<blocks(n),256>>>(ptr(map),ptr(prefix),ptr(seg),ptr(rows),w,h);
  // make_segments is the final consumer of the pixel prefix. Reuse its first
  // segments entries for static child bounds, with no allocation or image copy.
  const int* first_child=nullptr;
  if(segments>=128){prepare_segment_children<<<blocks(segments),256>>>(ptr(seg),ptr(rows),segments,h,ptr(prefix));first_child=ptr(prefix);}
  grow_segments<<<1,1>>>(ptr(seg),ptr(rows),segments,w,h,ptr(shapes),ptr(one),int(shapes.size()),first_child);
  int nc=one[0];if(nc<0)throw std::runtime_error("star detector max_candidates exceeded");out.structures=nc;
  if(!nc)return out;
  // Bound scratch independently of candidate count. A complete block belongs
  // to one candidate: its serial arithmetic and partition order are unchanged,
  // and long-running candidates no longer stall 31 unrelated warp lanes.
  starts.clear();starts.shrink_to_fit();prefix.clear();prefix.shrink_to_fit();
  Vec<double> catalog(size_t(nc)*GLASS_STAR_COLUMNS,0);Vec<unsigned char> valid(nc,0);Vec<int> status(nc,0);
  // Admitted scratch is drawn from the caller's reservation in the job arena.
  // Free driver memory is small whenever the arena holds the device, so it
  // bounds only unadmitted (driver-allocated) scratch. Batch size never
  // changes per-candidate arithmetic or the catalog.
  size_t budget=workspace_bytes?workspace_bytes:size_t(512)*1024*1024;
  if(!admitted_workspace){
    size_t free_bytes=0,total_bytes=0;
    check(cudaMemGetInfo(&free_bytes,&total_bytes));
    budget=std::min(budget,free_bytes/8);
  }
  const size_t per_candidate=size_t(o.max_candidate_pixels)*sizeof(double);
  if(workspace_bytes&&budget<per_candidate)throw std::runtime_error("star detector candidate workspace reservation cannot fit one candidate");
  const int batch=int(std::min(size_t(nc),std::max(size_t(1),budget/per_candidate)));
  Vec<double> workspace(size_t(batch)*o.max_candidate_pixels);
  out.candidate_batch_size=batch;out.candidate_batch_count=(nc+batch-1)/batch;
  out.candidate_workspace_bytes=size_t(batch)*per_candidate;
  for(int base=0;base<nc;base+=batch) {
    const int active=std::min(batch,nc-base);
    glass_real::dispatch(glass_real::Component::detection,[&](auto arithmetic){
      using Real=decltype(arithmetic);
      characterize_cooperative<Real><<<active,160>>>(image_pixels,ptr(lm),mask_pixels,ptr(seg),ptr(shapes),
          ptr(catalog),ptr(status),ptr(valid),ptr(workspace),ptr(effective_limit),base,nc,w,h,o);
    });
  }
  Vec<int> sizes(nc),deltas(nc),minimum(1,0);
  if(o.min_structure_size==0){size_values<<<blocks(nc),256>>>(ptr(catalog),ptr(valid),ptr(sizes),nc);
    thrust::sort(wbpp_measurement_policy(),sizes.begin(),sizes.end());auto_size<<<1,1>>>(ptr(sizes),nc,ptr(deltas),ptr(minimum));}
  Vec<unsigned char> initial=valid;
  reject_neighbors<<<blocks(nc),256>>>(ptr(catalog),ptr(initial),ptr(valid),ptr(status),nc,ptr(minimum));
  out.min_star_size=minimum[0];
  Vec<int> indices(nc);auto first=thrust::make_counting_iterator(0);
  auto end=thrust::copy_if(wbpp_measurement_policy(),first,first+nc,indices.begin(),ValidIndex{ptr(valid)});indices.resize(end-indices.begin());
  if(!indices.empty())native_flux_order<<<1,1>>>(ptr(indices),int(indices.size()),ptr(catalog));
  download(out.catalog,catalog);download(out.valid,valid);download(out.status,status);download(out.sorted_indices,indices);
  check(cudaGetLastError());return out;
}

GlassStarDetectorResult glass_wbpp_detect_stars(const float* source,const std::uint8_t* mask,
    int w,int h,const GlassStarDetectorOptions& o,bool return_maps){
  return detect_stars_impl(source,mask,w,h,o,return_maps,false,0,false,nullptr);
}
GlassStarDetectorResult glass_wbpp_detect_stars_device(const float* source,const std::uint8_t* mask,
    int w,int h,const GlassStarDetectorOptions& o,bool return_maps,std::size_t workspace_bytes,bool mask_on_device,WbppMeasurementWorkspace* workspace){
  return detect_stars_impl(source,mask,w,h,o,return_maps,true,workspace_bytes,mask_on_device,workspace);
}

void glass_wbpp_star_b3_noise(const float* image,int w,int h,double* output,int layer) {
  if(w<1||h<1||size_t(w)*h>size_t(std::numeric_limits<int>::max())||layer<0||layer>5)
    throw std::invalid_argument("invalid B3 noise geometry or layer");
  int n=w*h;Vec<float> values(n),tmp(n),low(n),coeff(5);
  static const float b3[5]={.0625f,.25f,.375f,.25f,.0625f};
  check(cudaMemcpy(ptr(coeff),b3,sizeof(b3),cudaMemcpyHostToDevice));
  check(cudaMemcpy(ptr(values),image,size_t(n)*sizeof(float),cudaMemcpyDeviceToDevice));
  for(int j=0;j<=layer;++j) {
    if(1+(4<<j)>w||1+(4<<j)>h)check(cudaMemset(ptr(low),0,size_t(n)*sizeof(float)));
    else {
      convolve_axis<<<blocks(n),256>>>(ptr(values),ptr(tmp),ptr(coeff),w,h,5,0,1<<j);
      convolve_axis<<<blocks(n),256>>>(ptr(tmp),ptr(low),ptr(coeff),w,h,5,1,1<<j);
    }
    if(j<layer)values.swap(low);
    else difference<<<blocks(n),256>>>(ptr(values),ptr(low),ptr(values),n,false);
  }
  estimate_noise_statistics(values,tmp,n,output);
  check(cudaGetLastError());
}

void glass_wbpp_star_noise_ksigma(const float* detail,int w,int h,double* output) {
  if(w<1||h<1||size_t(w)*h>size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("invalid k-sigma detail geometry");
  int n=w*h;Vec<float> values(n),scratch(n);
  check(cudaMemcpy(ptr(values),detail,size_t(n)*sizeof(float),cudaMemcpyDeviceToDevice));
  estimate_noise_statistics(values,scratch,n,output);
  check(cudaGetLastError());
}

void glass_wbpp_star_median_filter(const float* image,float* output,int w,int h,int radius) {
  if(w<1||h<1||size_t(w)*h>size_t(std::numeric_limits<int>::max())||radius<0||radius>3)
    throw std::invalid_argument("invalid hot-pixel filter geometry or radius");
  if(radius==0){if(output!=image)check(cudaMemcpy(output,image,size_t(w)*h*sizeof(float),cudaMemcpyDeviceToDevice));return;}
  if(output==image){Vec<float> tmp(size_t(w)*h);median_filter<<<blocks(w*h),256>>>(image,ptr(tmp),w,h,radius);
    check(cudaMemcpy(output,ptr(tmp),size_t(w)*h*sizeof(float),cudaMemcpyDeviceToDevice));}
  else median_filter<<<blocks(w*h),256>>>(image,output,w,h,radius);
  check(cudaGetLastError());
}

void glass_wbpp_star_gaussian_filter(const float* image,float* output,int w,int h,int size,int crossover) {
  if(w<1||h<1||size_t(w)*h>size_t(std::numeric_limits<int>::max())||size<3||size>257||!(size&1)||crossover<3||crossover>257)
    throw std::invalid_argument("invalid Gaussian filter geometry, size, or crossover");
  Vec<float> values(size_t(w)*h),tmp(size_t(w)*h),spare(size_t(w)*h);
  check(cudaMemcpy(ptr(values),image,size_t(w)*h*sizeof(float),cudaMemcpyDeviceToDevice));
  gaussian(values,tmp,spare,w,h,size,crossover);
  check(cudaMemcpy(output,ptr(values),size_t(w)*h*sizeof(float),cudaMemcpyDeviceToDevice));
  check(cudaGetLastError());
}
