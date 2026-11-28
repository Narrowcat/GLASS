#include "wbpp_fast_integration.hpp"

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/device_ptr.h>
#include <thrust/count.h>
#include <thrust/sort.h>
#include <thrust/extrema.h>
#include <cmath>
#include <stdexcept>

namespace {
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> T* ptr(thrust::device_vector<T>& x) {
  return thrust::raw_pointer_cast(x.data());
}
unsigned blocks(std::size_t n) { return static_cast<unsigned>((n + 127) / 128); }
struct Nonfinite {
  __host__ __device__ bool operator()(float x) const { return !isfinite(x); }
};
__global__ void drizzle_metadata(const double* statistics, const double* reference,
                                  const double* weights, int count,
                                  bool normalize_weights, double* output) {
  double maximum = 1.;
  if (normalize_weights) {
    maximum = weights[0];
    for (int i = 1; i < count; ++i) if (weights[i] > maximum) maximum = weights[i];
  }
  for (int i = 0; i < count; ++i) {
    output[4*i] = statistics[2*i];
    output[4*i+1] = reference[0];
    output[4*i+2] = __ddiv_rn(reference[1],statistics[2*i+1]);
    output[4*i+3] = __ddiv_rn(weights[i],maximum);
  }
}
template<class T> __device__ double median(const T* x, std::size_t n) {
  return n & 1 ? double(x[n / 2]) :
    __dmul_rn(__dadd_rn(double(x[n / 2 - 1]), double(x[n / 2])), .5);
}
__global__ void center(const float* x, std::size_t n, double* statistics) {
  statistics[0] = median(x, n);
}
__global__ void deviations(const float* x, double* d, std::size_t n, const double* s) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) d[i] = fabs(__dsub_rn(double(x[i]), s[0]));
}
__global__ void scale(const double* d, std::size_t n, double* s) {
  const double value = median(d, n);
  // FI replaces an exactly zero MAD by one, independently for each channel.
  s[1] = value == 0 ? 1. : value;
}
__global__ void project_catalog(const double* catalog, int count, int columns,
                                 const double* h, double* output) {
  const int i = int(blockIdx.x*blockDim.x+threadIdx.x);
  if (i >= count) return;
  const double* s = catalog + std::size_t(i)*columns;
  double* out = output + std::size_t(i)*columns;
  for (int j = 0; j < columns; ++j) out[j] = 0.;
  const double z = __ddiv_rn(1.,__fma_rn(h[6],s[0],__fma_rn(h[7],s[1],h[8])));
  out[0] = __dmul_rn(__fma_rn(h[0],s[0],__fma_rn(h[1],s[1],h[2])),z);
  out[1] = __dmul_rn(__fma_rn(h[3],s[0],__fma_rn(h[4],s[1],h[5])),z);
  for (int k = 2; k <= 6; k += 4) {
    const int radius = int(sqrt(double(abs(int(s[k+2]-s[k])*int(s[k+3]-s[k+1])))));
    out[k] = int(out[0])-radius; out[k+1] = int(out[1])-radius;
    out[k+2] = int(out[0])+radius; out[k+3] = int(out[1])+radius;
  }
  out[11] = s[11];
}
__global__ void alignment_statistics(const double* sorted, int count, float* result) {
  result[0] = float(median(sorted,count)); result[1] = float(sorted[count-1]);
}
__global__ void weight_rectangles(const double* catalog, int count, const double* h, int* rectangles) {
  const int i = int(blockIdx.x*blockDim.x+threadIdx.x);
  if (i >= count) return;
  const double* s = catalog+std::size_t(i)*24;
  const double x = int((int(s[2])+int(s[4]))/2), y = int((int(s[3])+int(s[5]))/2);
  const double z = __ddiv_rn(1.,__fma_rn(h[6],x,__fma_rn(h[7],y,h[8])));
  const int cx = int(__dmul_rn(__fma_rn(h[0],x,__fma_rn(h[1],y,h[2])),z));
  const int cy = int(__dmul_rn(__fma_rn(h[3],x,__fma_rn(h[4],y,h[5])),z));
  rectangles[4*i] = cx-20; rectangles[4*i+1] = cy-20;
  rectangles[4*i+2] = cx+20; rectangles[4*i+3] = cy+20;
}
// Same independently derived base-two reduction used by the Gaussian PSF.
__device__ double weight_exp(double x) {
  const double factorial[14]={1,1,2,6,24,120,720,5040,40320,362880,3628800,39916800,479001600,6227020800};
  const double exponent=nearbyint(x*1.4426950408889634074);
  double reduced=__fma_rn(exponent,-.693145751953125,x);
  reduced=__fma_rn(exponent,-1.42860682030941723212e-6,reduced);
  double polynomial=1/factorial[13];
  for(int degree=12;degree>=0;--degree)polynomial=__fma_rn(polynomial,reduced,1/factorial[degree]);
  const auto integer=__double_as_longlong(exponent+6755399441055744.)-__double_as_longlong(6755399441055744.);
  return polynomial*__longlong_as_double(static_cast<unsigned long long>(integer+1023)<<52);
}
__device__ void sort_floats(float* a,int n) {
  for(int root=n/2-1;root>=0;--root) {
    int k=root;const float value=a[k];
    while(2*k+1<n){int child=2*k+1;if(child+1<n&&a[child+1]>a[child])++child;
      if(a[child]<=value)break;a[k]=a[child];k=child;}a[k]=value;
  }
  for(int end=n-1;end>0;--end){const float value=a[end];a[end]=a[0];int k=0;
    while(2*k+1<end){int child=2*k+1;if(child+1<end&&a[child+1]>a[child])++child;
      if(a[child]<=value)break;a[k]=a[child];k=child;}a[k]=value;}
}
__device__ double float_median(float* values,int n) {
  if (!n) return 0.;sort_floats(values,n);
  return n&1?double(values[n/2]):double(__fadd_rn(values[n/2-1],values[n/2]))*.5;
}
__device__ double crop_median(const float* image,int w,int h,const int* rect,float* scratch) {
  int n=0;
  for(int y=max(0,rect[1]);y<min(h,rect[3]);++y)
    for(int x=max(0,rect[0]);x<min(w,rect[2]);++x)scratch[n++]=image[y*w+x];
  return float_median(scratch,n);
}
__global__ void weight_search(const float* crops,int count,int width,int height,
                               float* workspace,double* results) {
  const int i=int(blockIdx.x*blockDim.x+threadIdx.x);if(i>=count)return;
  const int pixels=width*height;const float* image=crops+std::size_t(i)*pixels;
  float* scaled=workspace+std::size_t(i)*pixels*2;float* scratch=scaled+pixels;
  double* output=results+std::size_t(i)*7;for(int j=0;j<7;++j)output[j]=0.;
  output[0]=5.;double cx=width/2,cy=height/2;int radius=width;
  for(int iteration=0;iteration<64;++iteration) {
    const int x0=max(0,int(cx)-radius),y0=max(0,int(cy)-radius);
    const int x1=min(width,int(cx)+radius+1),y1=min(height,int(cy)+radius+1);
    const int w=x1-x0,h=y1-y0,n=w*h;if(w<=0||h<=0){output[0]=4;return;}
    const double sigma=double(max(w,h)/2)*.32950511449113046;
    const double reciprocal=-1./((sigma+sigma)*sigma);
    for(int y=0;y<h;++y){const double dy=__fma_rn(-double(h),.5,double(y)),yy=dy*dy;
      for(int x=0;x<w;++x){const double dx=__fma_rn(-double(w),.5,double(x));
        scratch[y*w+x]=scaled[y*w+x]=float(weight_exp((dx*dx+yy)*reciprocal)*double(image[(y+y0)*width+x+x0]));}}
    const float threshold=float(fmin(1.,fmax(0.,float_median(scratch,n))));
    float lower=1.f,upper=0.f;int peak=0;
    for(int k=0;k<n;++k){scaled[k]=fminf(1.f,fmaxf(threshold,scaled[k]));
      lower=fminf(lower,scaled[k]);if(scaled[k]>upper){upper=scaled[k];peak=k;}}
    if(lower==upper){output[0]=2;return;}
    const double factor=1./(double(upper)-double(lower));
    for(int k=0;k<n;++k)scaled[k]=float(double(__fsub_rn(scaled[k],lower))*factor);
    const int px=peak%w,py=peak/w;int xmin=px,xmax=px,ymin=py,ymax=py;
    double xx=0.,yy=0.,total=0.;
    for(int pass=0;pass<2;++pass){const int direction=pass?1:-1,start=pass?py+1:py;
      if(!pass&&start==0)continue;
      for(int y=start;y>=0&&y<h;y+=direction){int left=px+1,right=px;
        while(left>0){const float sample=scaled[y*w+left-1];if(sample==0)break;--left;
          const double value=sample;xx+=(left+.5)*value;yy+=value*(y+.5);total+=value;}
        while(right<w-1){const float sample=scaled[y*w+right+1];if(sample==0)break;++right;
          const double value=sample;xx+=(right+.5)*value;yy+=value*(y+.5);total+=value;}
        xmin=min(xmin,left);xmax=max(xmax,right+1);if(pass)ymax=y+1;else ymin=y;
        const int next=y+direction;if(next<0||next>=h)break;
        bool nonzero=false;for(int x=left;x<=right;++x)if(scaled[next*w+x]!=0){nonzero=true;break;}
        if(!nonzero)break;
      }
    }
    if(total==0){output[0]=2;return;}
    const double nx=__fma_rn(1./total,xx,double(x0)),ny=__fma_rn(1./total,yy,double(y0));
    const int next_radius=min(255,max(5,max(xmax-xmin,ymax-ymin)));
    if(next_radius==radius&&fabs(nx-cx)<.005&&fabs(ny-cy)<.005){
      if(xmin<=0||ymin<=0||xmax>=w||ymax>=h){output[0]=3;return;}
      int rect[4]={__double2int_rn(nx-radius),__double2int_rn(ny-radius),__double2int_rn(nx+radius),__double2int_rn(ny+radius)};
      double previous=crop_median(image,width,height,rect,scratch);
      for(int growth=0;growth<200;++growth){int candidate[4]={rect[0]-1,rect[1]-1,rect[2]+1,rect[3]+1};
        const double current=crop_median(image,width,height,candidate,scratch);
        if(current>previous||(previous-current)/previous<.01){
          output[0]=1;output[1]=nx;output[2]=ny;for(int j=0;j<4;++j)output[j+3]=rect[j];return;}
        if(growth==199)return;for(int j=0;j<4;++j)rect[j]=candidate[j];previous=current;
      }
    }
    cx=nx;cy=ny;radius=next_radius;
  }
}
__global__ void reference_invalid(const double* stars, int count, int width, int height,
                                   float separation, float ratio, std::uint8_t* invalid) {
  const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= count) return;
  const double x = stars[3*i], y = stars[3*i+1];
  const int border = int(floor(double(float(min(width,height))) * .1));
  bool bad = x < border || y < border || width-x < border || height-y < border;
  const float threshold = __fmul_rn(separation,separation);
  for (int j = 0; j < count; ++j) if (i != j) {
    const float dx = float(x-stars[3*j]), dy = float(y-stars[3*j+1]);
    if (__fmul_rn(dx,dx) < threshold && __fmul_rn(dy,dy) < threshold &&
        (j < i || __fmul_rn(float(stars[3*i+2]),ratio) < float(stars[3*j+2]))) bad = true;
  }
  invalid[i] = bad;
}
__global__ void reference_order(const double* stars, const std::uint8_t* invalid,
                                 int count, int width, int height, int maximum,
                                 int* chosen, int* extra, int* output_count) {
  bool occupied[9] = {}; int n = 0, saved = 0, cells = 0;
  for (int i = 0; i < count && n < maximum; ++i) if (!invalid[i]) {
    const int gx = min(2,max(0,int(floor(__dmul_rn(__ddiv_rn(stars[3*i],double(float(width))),3.)))));
    const int gy = min(2,max(0,int(floor(__dmul_rn(__ddiv_rn(stars[3*i+1],double(float(height))),3.)))));
    const int cell = 3*gx+gy;
    if (!occupied[cell]) {
      occupied[cell] = true; chosen[n++] = i; ++cells;
      if (cells == 9) { for (int j = 0; j < saved; ++j) chosen[n++] = extra[j]; saved = 0; }
    } else if (cells == 9) chosen[n++] = i;
    else extra[saved++] = i;
  }
  for (int j = 0; j < saved; ++j) chosen[n++] = extra[j];
  *output_count = min(n,maximum);
}
struct Pair { double value; int frame; };
__device__ void swap_pair(Pair& a, Pair& b) { const Pair t = a; a = b; b = t; }
// PCL's median-of-three quicksort uses insertion sort below twelve elements.
// Its equal-value ordering matters when the corresponding weights differ.
__device__ void sort_pairs(Pair* values, int count) {
  if (count < 2) return;
  int pending[64], top = 0, lo = 0, hi = count - 1;
  for (;;) {
    if (hi - lo < 11) {
      for (int i = lo + 1; i <= hi; ++i) {
        const Pair value = values[i]; int j = i - 1;
        while (j >= lo && value.value < values[j].value) { values[j+1] = values[j]; --j; }
        values[j+1] = value;
      }
      if (!top) return;
      hi = pending[--top]; lo = pending[--top];
    } else {
      swap_pair(values[lo+1], values[(lo+hi)/2]);
      if (values[lo].value > values[hi].value) swap_pair(values[lo], values[hi]);
      if (values[lo+1].value > values[hi].value) swap_pair(values[lo+1], values[hi]);
      if (values[lo].value > values[lo+1].value) swap_pair(values[lo], values[lo+1]);
      const Pair pivot = values[lo+1]; int left = lo+1, right = hi;
      for (;;) {
        do { ++left; } while (pivot.value > values[left].value);
        do { --right; } while (pivot.value < values[right].value);
        if (right < left) break;
        swap_pair(values[left], values[right]);
      }
      values[lo+1] = values[right]; values[right] = pivot;
      if (hi-left+1 >= right-lo) {
        pending[top++] = left; pending[top++] = hi; hi = right-1;
      } else {
        pending[top++] = lo; pending[top++] = right-1; lo = left;
      }
    }
  }
}
__device__ void sort_values(double* values, int count) {
  for (int i = 1; i < count; ++i) {
    double v = values[i]; int j = i;
    while (j && values[j-1] > v) { values[j] = values[j-1]; --j; }
    values[j] = v;
  }
}
__device__ void moments(const double* values, int count, double center,
                        double& residual, double& squared) {
  double totals[2][16] = {}, errors[2][16] = {};
  for (int i = 0; i < count; ++i) {
    const double d = __dsub_rn(values[i], center), v[2] = {d, __dmul_rn(d,d)};
    const int lane = i & 15;
    for (int k = 0; k < 2; ++k) {
      const double y = __dsub_rn(v[k], errors[k][lane]);
      const double t = __dadd_rn(totals[k][lane], y);
      errors[k][lane] = __dsub_rn(__dsub_rn(t, totals[k][lane]), y);
      totals[k][lane] = t;
    }
  }
  for (int span = 1; span < 16; span *= 2) for (int lane = 0; lane < 16; lane += 2*span)
    for (int k = 0; k < 2; ++k) {
      totals[k][lane] = __dadd_rn(totals[k][lane], totals[k][lane+span]);
      errors[k][lane] = __dadd_rn(errors[k][lane], errors[k][lane+span]);
    }
  residual = __dsub_rn(totals[0][0], errors[0][0]);
  squared = __dsub_rn(totals[1][0], errors[1][0]);
}
__device__ double deviation(const double* values, int count, double& mean) {
  double sum, squared;
  moments(values, count, 0., sum, squared); mean = __ddiv_rn(sum, double(count));
  moments(values, count, mean, sum, squared);
  return sqrt(fmax(0., __ddiv_rn(__dsub_rn(squared,
    __ddiv_rn(__dmul_rn(sum,sum), double(count))), double(count-1))));
}
__device__ int weight_mirror(int value) {return value<0?-value-1:value>=40?79-value:value;}
__global__ void weight_b3(const float* input,float* output,int count,int axis) {
  const int p=int(blockIdx.x*blockDim.x+threadIdx.x);if(p>=count*1600)return;
  const int frame=p/1600,k=p%1600,x=k%40,y=k/40;
  const float coefficients[5]={.0625f,.25f,.375f,.25f,.0625f};
  float sum=0;
  for(int j=0;j<5;++j){const int sx=weight_mirror(x+(axis?0:j-2)),sy=weight_mirror(y+(axis?j-2:0));
    const float sample=input[frame*1600+sy*40+sx];
    sum=j?__fmaf_rn(coefficients[j],sample,sum):__fmul_rn(coefficients[j],sample);}
  output[p]=sum;
}
__global__ void weight_noise(const float* input,const float* lowpass,int count,double* work,double* output) {
  const int i=int(blockIdx.x*blockDim.x+threadIdx.x);if(i>=count)return;
  double* values=work+std::size_t(i)*1600;
  for(int k=0;k<1600;++k)values[k]=double(__fsub_rn(input[i*1600+k],lowpass[i*1600+k]));
  int n=1600;double previous=0.,sigma=0.;
  for(int iteration=0;iteration<4;++iteration){
    if(n<2){sigma=0;break;}double mean;sigma=deviation(values,n,mean);
    if(sigma==0||iteration==3||(iteration&&(previous-sigma)/previous<double(float(.01))))break;
    previous=sigma;int kept=0;for(int k=0;k<n;++k)if(fabs(values[k])<3.*sigma)values[kept++]=values[k];n=kept;
  }
  output[2*i]=sigma;output[2*i+1]=n;
}
__global__ void weight_select(const double* candidates,int count,double* result) {
  const int i=int(blockIdx.x*blockDim.x+threadIdx.x);if(i>=count)return;
  // Candidate order: Gaussian, variable Moffat, M10, M8, M6, M4, M2.5, M1.5, Lorentzian.
  const double* stars=candidates+std::size_t(i)*9*29;
  int selected=stars[0]==0?0:-1;
  const bool variable_ok=stars[29]==0;
  const int limit=variable_ok?2:9;
  for(int model=1;model<limit;++model)if(stars[model*29]==0&&
      (selected<0||stars[model*29+10]<stars[selected*29+10]))selected=model;
  for(int k=0;k<29;++k)result[std::size_t(i)*29+k]=selected<0?0.:stars[selected*29+k];
  if(selected<0)result[std::size_t(i)*29]=4.;
}
__global__ void weight_reduce(const double* psfs,int count,double noise,int algorithm,double* output) {
  double sum=0;int accepted=0;noise*=1.1227124952136271;
  for(int i=0;i<count;++i){const double* s=psfs+std::size_t(i)*29;if(s[0]!=0)continue;++accepted;
    if(algorithm==0){if(noise>0){const double inverse=1./noise;sum=__fma_rn(inverse,inverse*s[12],sum);}}
    else{const double q=s[12]/(s[23]*s[22]);const double square=q*q,cube=square*q;sum=__fma_rn(q,cube,sum);}
  }
  *output=accepted?sum/accepted:0.;
}
__device__ double sn(const double* sorted, int count) {
  double distances[100]; const int half = count/2;
  for (int i = 0; i < count; ++i) {
    int lo = max(0,i-half), hi = min(i,count-half-1);
    while (lo < hi) {
      int middle = (lo+hi)/2;
      if (sorted[middle+half+1]-sorted[i] <= sorted[i]-sorted[middle]) lo=middle+1;
      else hi=middle;
    }
    distances[i] = fmax(sorted[i]-sorted[lo],sorted[lo+half]-sorted[i]);
  }
  sort_values(distances,count);
  const double finite_corrections[10] = {0,0,.743,1.851,.954,1.351,.993,1.198,1.005,1.131};
  const double correction = count < 10 ? finite_corrections[count] :
    ((count & 1) ? __ddiv_rn(double(count), __dsub_rn(double(count),.9)) : 1.);
  return __dmul_rn(__dmul_rn(distances[(count-1)/2],correction),1.1926);
}
__device__ bool reject(Pair* sorted, int count, int mode, float sigma_low,
                       float sigma_high, int& lower, int& upper) {
  lower = 0; upper = count;
  if (count < 5) return true;
  sort_pairs(sorted,count);
  if (mode == 0) return true;
  double work[100];
  for (int pass = 0; pass <= count; ++pass) {
    const int remaining = upper-lower;
    if (remaining < 2) return true;
    for (int i = 0; i < remaining; ++i) work[i] = sorted[lower+i].value;
    double center = median(work,remaining), sigma;
    if (mode == 1) { double ignored; sigma = deviation(work,remaining,ignored); }
    else {
      sigma = sn(work,remaining); bool converged = false;
      for (int iteration = 0; iteration < 10000; ++iteration) {
        if (sigma == 0) { converged = true; break; }
        const double lo = __fma_rn(-1.5,sigma,center), hi = __fma_rn(1.5,sigma,center);
        const double clo = __fma_rn(-5.,sigma,center), chi = __fma_rn(5.,sigma,center);
        for (int i = 0; i < remaining; ++i) {
          if (work[i] < lo) work[i] = pass == 0 && work[i] <= clo ? center : lo;
          else if (work[i] > hi) work[i] = pass == 0 && work[i] >= chi ? center : hi;
        }
        const double previous = sigma;
        sigma = __dmul_rn(deviation(work,remaining,center),1.134);
        if (iteration >= 1 && __ddiv_rn(fabs(__dsub_rn(previous,sigma)),previous) < .0005) {
          converged = true; break;
        }
      }
      if (!converged) return false;
    }
    if (sigma == 0 || remaining < 3) return true;
    const int old_lower = lower, old_upper = upper;
    while (lower < upper && __ddiv_rn(__dsub_rn(center,sorted[lower].value),sigma) > double(sigma_low)) ++lower;
    while (lower < upper && __ddiv_rn(__dsub_rn(sorted[upper-1].value,center),sigma) > double(sigma_high)) --upper;
    if (lower == old_lower && upper == old_upper) return true;
  }
  return false;
}
__global__ void accumulate(const float* images, const double* statistics,
                            const double* reference, const double* weights,
                            int frames, std::size_t pixels, int rejection,
                            float sigma_low, float sigma_high, double* sums,
                            double* denominators, std::uint32_t* coverage,
                            float* low, float* high, std::uint8_t* masks,
                            std::uint64_t* failures) {
  const auto pixel = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= pixels) return;
  Pair values[100]; int count = 0;
  for (int f = 0; f < frames; ++f) {
    const auto k = std::size_t(f) * pixels + pixel;
    const double value = double(images[k]); masks[k] = value > 0 ? 0 : 8;
    if (!isfinite(value)) { atomicAdd(reinterpret_cast<unsigned long long*>(failures),1ULL); return; }
    if (value > 0) {
      const double normalized = __fma_rn(__dsub_rn(value,statistics[2*f]),
        __ddiv_rn(reference[1],statistics[2*f+1]),reference[0]);
      if (!isfinite(normalized)) { atomicAdd(reinterpret_cast<unsigned long long*>(failures),1ULL); return; }
      values[count++] = Pair{normalized,f};
    }
  }
  int lower, upper;
  if (!reject(values,count,rejection,sigma_low,sigma_high,lower,upper)) {
    atomicAdd(reinterpret_cast<unsigned long long*>(failures),1ULL); return;
  }
  low[pixel] = __fadd_rn(low[pixel], float(lower));
  high[pixel] = __fadd_rn(high[pixel], float(count-upper));
  for (int i = 0; i < lower; ++i) masks[std::size_t(values[i].frame)*pixels+pixel] = 2;
  for (int i = upper; i < count; ++i) masks[std::size_t(values[i].frame)*pixels+pixel] = 1;
  for (int rank = lower; rank < upper; ++rank) {
    sums[pixel] = __fma_rn(values[rank].value, weights[values[rank].frame], sums[pixel]);
    denominators[pixel] = __dadd_rn(denominators[pixel], weights[values[rank].frame]);
    ++coverage[pixel];
  }
}
__global__ void finish(double* values, const double* denominator, float* low,
                        float* high, std::size_t n, int frames) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (denominator[i] == 0) { values[i] = 0; low[i] = high[i] = 0; }
  else {
    values[i] = __ddiv_rn(values[i], denominator[i]);
    low[i] = __fdiv_rn(low[i], float(frames));
    high[i] = __fdiv_rn(high[i], float(frames));
  }
}
__global__ void reject_samples(const double* samples, int frames, std::size_t pixels,
                                int method, float sigma_low, float sigma_high,
                                std::uint8_t* masks, double* sorted, int* indices,
                                std::uint64_t* failures) {
  const auto pixel = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pixel >= pixels) return;
  Pair values[100];
  for (int f = 0; f < frames; ++f) values[f] = Pair{samples[std::size_t(f)*pixels+pixel],f};
  int low, high;
  if (!reject(values,frames,method,sigma_low,sigma_high,low,high)) {
    atomicAdd(reinterpret_cast<unsigned long long*>(failures),1ULL); return;
  }
  for (int i = 0; i < frames; ++i) {
    const auto k = std::size_t(i)*pixels+pixel;
    sorted[k] = values[i].value; indices[k] = values[i].frame;
    masks[std::size_t(values[i].frame)*pixels+pixel] = i < low ? 2 : i >= high ? 1 : 0;
  }
}
__global__ void rescale(double* values, std::size_t n, double minimum, double maximum) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  if (minimum < 0 || maximum > 1) {
    if (minimum == maximum) values[i] = fmin(1., fmax(0., minimum));
    else values[i] = __dmul_rn(__dsub_rn(values[i], minimum),
                              __ddiv_rn(1., __dsub_rn(maximum, minimum)));
  }
}
}

void glass_wbpp_fast_project_catalog(const double* catalog, int count, int columns,
                                     const double* matrix, double* output) {
  if (!count) return;
  const auto n = std::size_t(count)*columns;
  thrust::device_vector<double> input(n), h(9), result(n);
  check(cudaMemcpy(ptr(input),catalog,n*sizeof(double),cudaMemcpyHostToDevice));
  check(cudaMemcpy(ptr(h),matrix,9*sizeof(double),cudaMemcpyHostToDevice));
  project_catalog<<<blocks(count),128>>>(ptr(input),count,columns,ptr(h),ptr(result));
  check(cudaGetLastError());
  check(cudaMemcpy(output,ptr(result),n*sizeof(double),cudaMemcpyDeviceToHost));
}
void glass_wbpp_fast_weight_rectangles(const double* catalog,int count,const double* matrix,int* rectangles) {
  if(!count)return;
  thrust::device_vector<double> input(std::size_t(count)*24),h(9);thrust::device_vector<int> output(std::size_t(count)*4);
  check(cudaMemcpy(ptr(input),catalog,std::size_t(count)*24*sizeof(double),cudaMemcpyHostToDevice));
  check(cudaMemcpy(ptr(h),matrix,9*sizeof(double),cudaMemcpyHostToDevice));
  weight_rectangles<<<blocks(count),128>>>(ptr(input),count,ptr(h),ptr(output));check(cudaGetLastError());
  check(cudaMemcpy(rectangles,ptr(output),std::size_t(count)*4*sizeof(int),cudaMemcpyDeviceToHost));
}
void glass_wbpp_fast_weight_search(const float* crops,int count,int width,int height,double* result) {
  if(!count)return;const auto n=std::size_t(count)*width*height;
  thrust::device_vector<float> input(n),workspace(n*2);thrust::device_vector<double> output(std::size_t(count)*7);
  check(cudaMemcpy(ptr(input),crops,n*sizeof(float),cudaMemcpyHostToDevice));
  weight_search<<<blocks(count),128>>>(ptr(input),count,width,height,ptr(workspace),ptr(output));check(cudaGetLastError());
  check(cudaMemcpy(result,ptr(output),std::size_t(count)*7*sizeof(double),cudaMemcpyDeviceToHost));
}
void glass_wbpp_fast_weight_noise(const float* crops,int count,double* result) {
  if(!count)return;const auto n=std::size_t(count)*1600;
  thrust::device_vector<float> input(n),horizontal(n),lowpass(n);thrust::device_vector<double> work(n),output(std::size_t(count)*2);
  check(cudaMemcpy(ptr(input),crops,n*sizeof(float),cudaMemcpyHostToDevice));
  weight_b3<<<blocks(n),128>>>(ptr(input),ptr(horizontal),count,0);
  weight_b3<<<blocks(n),128>>>(ptr(horizontal),ptr(lowpass),count,1);
  weight_noise<<<blocks(count),128>>>(ptr(input),ptr(lowpass),count,ptr(work),ptr(output));check(cudaGetLastError());
  check(cudaMemcpy(result,ptr(output),std::size_t(count)*2*sizeof(double),cudaMemcpyDeviceToHost));
}
void glass_wbpp_fast_weight_select(const double* candidates,int count,double* result) {
  if(!count)return;const auto n=std::size_t(count)*29;
  thrust::device_vector<double> input(n*9),output(n);check(cudaMemcpy(ptr(input),candidates,n*9*sizeof(double),cudaMemcpyHostToDevice));
  weight_select<<<blocks(count),128>>>(ptr(input),count,ptr(output));check(cudaGetLastError());
  check(cudaMemcpy(result,ptr(output),n*sizeof(double),cudaMemcpyDeviceToHost));
}
double glass_wbpp_fast_weight_reduce(const double* psfs,int count,double noise,int algorithm) {
  if(!count)return 0.;const auto n=std::size_t(count)*29;
  thrust::device_vector<double> input(n),output(1);check(cudaMemcpy(ptr(input),psfs,n*sizeof(double),cudaMemcpyHostToDevice));
  weight_reduce<<<1,1>>>(ptr(input),count,noise,algorithm,ptr(output));check(cudaGetLastError());return output[0];
}
void glass_wbpp_fast_alignment_statistics(const double* residuals, int count, float* result) {
  thrust::device_vector<double> sorted(count);
  thrust::device_vector<float> output(2);
  check(cudaMemcpy(ptr(sorted),residuals,std::size_t(count)*sizeof(double),cudaMemcpyHostToDevice));
  thrust::sort(sorted.begin(),sorted.end());
  alignment_statistics<<<1,1>>>(ptr(sorted),count,ptr(output));
  check(cudaGetLastError());
  check(cudaMemcpy(result,ptr(output),2*sizeof(float),cudaMemcpyDeviceToHost));
}

int glass_wbpp_fast_reference_stars(const double* stars, int count, int width, int height,
                                    int maximum, float separation, float ratio, int* indices) {
  if (count == 0) return 0;
  thrust::device_vector<double> data(std::size_t(count)*3);
  thrust::device_vector<std::uint8_t> invalid(count);
  thrust::device_vector<int> chosen(count), extra(count), selected(1);
  check(cudaMemcpy(ptr(data),stars,std::size_t(count)*3*sizeof(double),cudaMemcpyHostToDevice));
  reference_invalid<<<blocks(count),128>>>(ptr(data),count,width,height,separation,ratio,ptr(invalid));
  reference_order<<<1,1>>>(ptr(data),ptr(invalid),count,width,height,maximum,ptr(chosen),ptr(extra),ptr(selected));
  check(cudaGetLastError());
  const int result = selected[0];
  if (result) check(cudaMemcpy(indices,ptr(chosen),std::size_t(result)*sizeof(int),cudaMemcpyDeviceToHost));
  return result;
}

void glass_wbpp_fast_statistics(const float* image, std::size_t pixels, double* output) {
  thrust::device_vector<float> sorted(pixels);
  check(cudaMemcpy(ptr(sorted), image, pixels * sizeof(float), cudaMemcpyHostToDevice));
  if (thrust::count_if(sorted.begin(), sorted.end(), Nonfinite{}))
    throw std::invalid_argument("FastIntegration input contains nonfinite samples");
  thrust::sort(sorted.begin(), sorted.end());
  thrust::device_vector<double> d(pixels), s(2);
  center<<<1, 1>>>(ptr(sorted), pixels, ptr(s));
  deviations<<<blocks(pixels), 128>>>(ptr(sorted), ptr(d), pixels, ptr(s));
  thrust::sort(d.begin(), d.end());
  scale<<<1, 1>>>(ptr(d), pixels, ptr(s));
  check(cudaGetLastError());
  check(cudaMemcpy(output, ptr(s), 2 * sizeof(double), cudaMemcpyDeviceToHost));
}

void glass_wbpp_fast_reject_samples(const double* samples, int frames, std::size_t pixels,
                                    int method, float sigma_low, float sigma_high,
                                    std::uint8_t* masks, double* sorted, int* indices) {
  const auto n = std::size_t(frames)*pixels;
  thrust::device_vector<double> input(n), output(n);
  thrust::device_vector<int> order(n);
  thrust::device_vector<std::uint8_t> flags(n);
  thrust::device_vector<std::uint64_t> failures(1,0);
  check(cudaMemcpy(ptr(input),samples,n*sizeof(double),cudaMemcpyHostToDevice));
  reject_samples<<<blocks(pixels),128>>>(ptr(input),frames,pixels,method,sigma_low,sigma_high,
    ptr(flags),ptr(output),ptr(order),ptr(failures));
  check(cudaGetLastError());
  if (failures[0]) throw std::runtime_error("FastIntegration rejection did not converge");
  check(cudaMemcpy(masks,ptr(flags),n,cudaMemcpyDeviceToHost));
  check(cudaMemcpy(sorted,ptr(output),n*sizeof(double),cudaMemcpyDeviceToHost));
  check(cudaMemcpy(indices,ptr(order),n*sizeof(int),cudaMemcpyDeviceToHost));
}

void glass_wbpp_fast_batch(const float* images, const double* statistics,
                           const double* reference, const double* weights,
                           int frames, std::size_t pixels, int rejection_method,
                           float sigma_low, float sigma_high,
                           double* sums, double* weight_sums,
                           std::uint32_t* coverage, float* low, float* high,
                           std::uint8_t* masks) {
  thrust::device_vector<std::uint64_t> failures(1, 0);
  accumulate<<<blocks(pixels), 128>>>(images, statistics, reference, weights, frames,
    pixels, rejection_method, sigma_low, sigma_high, sums, weight_sums, coverage,
    low, high, masks, ptr(failures));
  check(cudaGetLastError());
  if (failures[0]) throw std::runtime_error("FastIntegration nonfinite input or nonconvergent rejection");
}

void glass_wbpp_fast_finalize(double* sums, const double* weight_sums,
                              float* low, float* high, std::size_t pixels, int frames) {
  finish<<<blocks(pixels), 128>>>(sums, weight_sums, low, high, pixels, frames);
  check(cudaGetLastError());
  const auto begin = thrust::device_pointer_cast(sums);
  const auto extremes = thrust::minmax_element(begin, begin + pixels);
  const double minimum = *extremes.first, maximum = *extremes.second;
  rescale<<<blocks(pixels), 128>>>(sums, pixels, minimum, maximum);
  check(cudaGetLastError());
}

void glass_wbpp_fast_drizzle_metadata(const double* statistics, const double* reference,
                                      const double* weights, int count,
                                      bool normalize_weights, double* output) {
  if (!count) return;
  thrust::device_vector<double> s(std::size_t(count)*2), r(2), w(count), out(std::size_t(count)*4);
  check(cudaMemcpy(ptr(s),statistics,std::size_t(count)*2*sizeof(double),cudaMemcpyHostToDevice));
  check(cudaMemcpy(ptr(r),reference,2*sizeof(double),cudaMemcpyHostToDevice));
  check(cudaMemcpy(ptr(w),weights,std::size_t(count)*sizeof(double),cudaMemcpyHostToDevice));
  drizzle_metadata<<<1,1>>>(ptr(s),ptr(r),ptr(w),count,normalize_weights,ptr(out));
  check(cudaGetLastError());
  check(cudaMemcpy(output,ptr(out),std::size_t(count)*4*sizeof(double),cudaMemcpyDeviceToHost));
}
