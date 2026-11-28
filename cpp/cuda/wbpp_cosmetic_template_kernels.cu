// Independent CUDA implementation of the CosmeticCorrection mathematical process.
// Algorithm reference and third-party acknowledgment: docs/wbpp_cosmetic_template.md.
#include "wbpp_cosmetic_template.hpp"
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <thrust/sort.h>
#include <thrust/iterator/counting_iterator.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <algorithm>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>

namespace glass_wbpp {
namespace {
void check(cudaError_t e, const char* s) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(s)+": "+cudaGetErrorString(e));
}
template<class T> T* ptr(thrust::device_vector<T>& v) { return thrust::raw_pointer_cast(v.data()); }
__device__ int mirror(int x,int n) { return x<0 ? -x-1 : x>=n ? 2*n-1-x : x; }
__device__ void insert(float* a,int n,float v) {
  int j=n; while(j && a[j-1]>v) {a[j]=a[j-1];--j;} a[j]=v;
}
__device__ float mid(const float* a,int n) {
  return !n ? 0 : n&1 ? a[n/2] : float((double(a[n/2-1])+double(a[n/2]))*0.5);
}
__device__ float mix(float original,float replacement,float amount) {
  return __fmaf_rn(replacement,amount,__fmul_rn(original,__fsub_rn(1.0f,amount)));
}
__global__ void read_normalized(float* image,std::size_t n,unsigned long long* counts) {
  auto p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(p>=n)return;
  if(image[p]<0){image[p]=0;atomicAdd(counts,1ULL);}
  else if(image[p]>1){image[p]=1;atomicAdd(counts+1,1ULL);}
}
// Auto-detection filters are snapshots taken BEFORE any dark or list correction.
__global__ void filters(const float* image,float* average,float* median,float* background,
                        int w,int h,int step) {
  std::size_t p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(p>=std::size_t(w)*h)return;
  int x=int(p%w),y=int(p/w),n=0; float values[40];
  for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx)if(dx || dy) {
    insert(values,n,image[std::size_t(mirror(y+step*dy,h))*w+mirror(x+step*dx,w)]);++n;
  }
  double sum=0;for(int j=0;j<n;++j)sum+=double(values[j]);
  average[p]=float(sum/n);median[p]=mid(values,n);n=0;
  for(int dy=-3;dy<=3;++dy)for(int dx=-3;dx<=3;++dx)if(abs(dx)>1 || abs(dy)>1) {
    insert(values,n,image[std::size_t(mirror(y+step*dy,h))*w+mirror(x+step*dx,w)]);++n;
  }
  background[p]=mid(values,n);
}
struct DarkPredicate {
  const float* dark; float level; bool hot; bool nonzero_only;
  __device__ bool operator()(std::size_t p) const {
    int threshold=__double2int_rn(double(level)*65535.0);
    int v=__float2int_rn(__fmul_rn(fminf(1.0f,fmaxf(0.0f,dark[p])),65535.0f));
    return (!nonzero_only || v>0) && (hot ? v>=threshold : v<=threshold);
  }
};
// These target-based neighborhoods intentionally exclude the entire central row
// AND column, unlike the 8-neighbor automatic filter above.
__device__ float replacement(const float* image,int x,int y,int w,int h,int step,bool hot) {
  int r=hot ? 1:2,n=0;float values[16],sum=0;
  for(int dx=-r;dx<=r;++dx)for(int dy=-r;dy<=r;++dy)if(dx && dy) {
    int xx=x+dx*step,yy=y+dy*step;
    if(xx>=0 && xx<w && yy>=0 && yy<h) {
      float v=image[std::size_t(yy)*w+xx];
      if(hot)sum=__fadd_rn(sum,v);else insert(values,n,v);
      ++n;
    }
  }
  return hot ? __fdiv_rn(sum,float(n)) : mid(values,n);
}
// The native row-list call exchanges neighborhood bounds, but not the actual
// image stride. Preserve its deterministic values, and never follow a source
// address outside the image allocation (the native implementation lacks this
// guard). The host reports this native undefined-geometry case explicitly.
__device__ float row_replacement(const float* image,int x,int y,int w,int h,int step,
                                 bool* undefined) {
  float values[16];int n=0;
  for(int dx=-2;dx<=2;++dx)for(int dy=-2;dy<=2;++dy)if(dx && dy) {
    int xx=x+dx*step,yy=y+dy*step;
    if(xx>=0 && xx<h && yy>=0 && yy<w) {
      auto address=std::size_t(yy)*w+xx;
      if(address>=std::size_t(w)*h){*undefined=true;return 0;}
      insert(values,n,image[address]);++n;
    }
  }
  return mid(values,n);
}
__global__ void dark_correct(float* image,const std::size_t* coordinates,std::size_t count,
                              int w,int h,int step,bool hot,float amount) {
  for(std::size_t i=0;i<count;++i) {
    std::size_t p=coordinates[i];int x=int(p%w),y=int(p/w);
    image[p]=mix(image[p],replacement(image,x,y,w,h,step,hot),amount);
  }
}
__device__ std::size_t bound(const float* a,std::size_t n,float value,bool upper) {
  std::size_t lo=0,hi=n;
  while(lo<hi) {auto m=(lo+hi)/2;if(upper ? a[m]<=value : a[m]<value)lo=m+1;else hi=m;}
  return lo;
}
__global__ void center(const float* sorted,std::size_t n,double* s) {
  double low=double(sorted[0]),high=double(sorted[n-1]);
  float lower=float(low+1.0/65535.0),upper=float(high-1.0/65535.0);
  if(lower>upper){float t=lower;lower=upper;upper=t;}
  auto a=bound(sorted,n,lower,true),b=bound(sorted,n,upper,false);
  double m=0;if(b>a) {auto count=b-a;m=count&1 ? double(sorted[a+count/2]):
      (double(sorted[a+count/2-1])+double(sorted[a+count/2]))*0.5;}
  s[0]=m;s[1]=double(float(__fma_rn(-0.9,m-low,m)));
  s[2]=double(float(__fma_rn(0.9,high-m,m)));
}
__global__ void deviation_rows(const float* image,int w,int h,const double* s,double* rows) {
  int y=int(blockIdx.x),lane=int(threadIdx.x);if(y>=h || lane>=16)return;
  __shared__ double sums[16],errors[16];__shared__ unsigned long long counts[16];
  double sum=0,e=0;unsigned long long count=0;
  for(int x=lane;x<w;x+=16) {
    double v=double(image[std::size_t(y)*w+x]);
    double d=(v>s[1] && v<s[2]) ? fabs(v-s[0]):0;
    count+=(v>s[1] && v<s[2]);
    double a=d-e,t=sum+a;e=(t-sum)-a;sum=t;
  }
  sums[lane]=sum;errors[lane]=e;counts[lane]=count;__syncthreads();
  for(int stride=1;stride<16;stride*=2) {
    if(lane%(2*stride)==0) {sums[lane]+=sums[lane+stride];errors[lane]+=errors[lane+stride];counts[lane]+=counts[lane+stride];}
    __syncthreads();
  }
  if(!lane){rows[std::size_t(y)*2]=sums[0]-errors[0];rows[std::size_t(y)*2+1]=double(counts[0]);}
}
__global__ void deviation_finish(const double* rows,int h,double* s) {
  double sum=0,e=0,count=0;
  for(int y=0;y<h;++y){double a=rows[std::size_t(y)*2]-e,t=sum+a;e=(t-sum)-a;sum=t;count+=rows[std::size_t(y)*2+1];}
  s[3]=count ? (sum-e)/count:0;
}
__global__ void auto_correct(float* image,const float* average,const float* median,const float* bkg,
                             std::size_t n,const double* s,bool hot,bool cold,float hs,float cs,
                             float amount,unsigned long long* counts) {
  auto p=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(p>=n)return;
  float v=image[p];double d=s[3];
  if(hot && double(average[p])<double(bkg[p])+d*0.5 && double(v)>double(bkg[p])+d &&
     double(v)>double(median[p])+double(hs)*d) {
    v=mix(v,average[p],amount);atomicAdd(counts,1ULL);
  }
  if(cold) {double t=double(v)+d*double(cs);
    if(t<double(bkg[p]) && t<double(median[p])){v=mix(v,bkg[p],amount);atomicAdd(counts+1,1ULL);}}
  image[p]=v;
}
__global__ void list_correct(float* image,int w,int h,int step,float amount,
                             const CosmeticTemplateDefect* defects,std::size_t count,
                             unsigned long long* changed) {
  unsigned long long total=0;
  for(std::size_t j=0;j<count;++j) {
    auto d=defects[j];if(!d.enabled)continue;
    int extent=d.is_row?w:h,limit=d.is_row?h:w;if(d.address>=limit)continue;
    int first=d.is_range?min(d.begin,d.end):0,last=d.is_range?min(max(d.begin,d.end),extent-1):extent-1;
    for(int v=first;v<=last;++v) {
      int x=d.is_row?v:d.address,y=d.is_row?d.address:v;auto p=std::size_t(y)*w+x;
      bool undefined=false;
      float value=d.is_row?row_replacement(image,x,y,w,h,step,&undefined):replacement(image,x,y,w,h,step,false);
      if(undefined){changed[1]=1;return;}
      image[p]=mix(image[p],value,amount);++total;
    }
  }
  *changed=total;
}
}
CosmeticTemplateResult cosmetic_template_cuda(const float* image,const float* dark,
    float* output,int w,int h,const CosmeticTemplateOptions& o) {
  const std::size_t n=std::size_t(w)*h;const int blocks=int((n+255)/256),step=o.cfa?2:1;
  thrust::device_vector<float> target(image,image+n),average,median,background;
  thrust::device_vector<double> statistics(4,0);CosmeticTemplateResult result;
  thrust::device_vector<unsigned long long> counts(6,0);
  read_normalized<<<blocks,256>>>(ptr(target),n,ptr(counts)+4);
  if(o.automatic && (o.hot_auto || o.cold_auto)) {
    average.resize(n);median.resize(n);background.resize(n);
    filters<<<blocks,256>>>(ptr(target),ptr(average),ptr(median),ptr(background),w,h,step);
  }
  if(o.master && (o.hot_dark || o.cold_dark)) {
    thrust::device_vector<float> md(dark,dark+n);thrust::device_vector<std::size_t> coords(n);
    for(int mode=0;mode<2;++mode)if(mode ? o.cold_dark:o.hot_dark) {
      bool hot=!mode;
      auto first=thrust::make_counting_iterator<std::size_t>(0);
      auto end=thrust::copy_if(first,first+n,coords.begin(),DarkPredicate{ptr(md),hot?o.hot_level:o.cold_level,hot,o.master_nonzero_only});
      auto count=std::size_t(end-coords.begin());if(hot)result.dark_hot=count;else result.dark_cold=count;
      if(count)dark_correct<<<1,1>>>(ptr(target),ptr(coords),count,w,h,step,hot,o.amount);
    }
  }
  if(o.automatic && (o.hot_auto || o.cold_auto)) {
    thrust::device_vector<float> sorted(target);thrust::sort(sorted.begin(),sorted.end());
    center<<<1,1>>>(ptr(sorted),n,ptr(statistics));thrust::device_vector<double> rows(std::size_t(h)*2);
    deviation_rows<<<h,16>>>(ptr(target),w,h,ptr(statistics),ptr(rows));
    deviation_finish<<<1,1>>>(ptr(rows),h,ptr(statistics));
    auto_correct<<<blocks,256>>>(ptr(target),ptr(average),ptr(median),ptr(background),n,ptr(statistics),
                                o.hot_auto,o.cold_auto,o.hot_sigma,o.cold_sigma,o.amount,ptr(counts));
  }
  if(o.list && !o.defects.empty()) {
    thrust::device_vector<CosmeticTemplateDefect> defects(o.defects.begin(),o.defects.end());
    list_correct<<<1,1>>>(ptr(target),w,h,step,o.amount,ptr(defects),o.defects.size(),ptr(counts)+2);
  }
  check(cudaGetLastError(),"CosmeticCorrection template kernels");
  check(cudaMemcpy(output,ptr(target),n*sizeof(float),cudaMemcpyDeviceToHost),"copy cosmetic output");
  double st[4];unsigned long long ct[6];
  check(cudaMemcpy(st,ptr(statistics),sizeof(st),cudaMemcpyDeviceToHost),"copy cosmetic statistics");
  check(cudaMemcpy(ct,ptr(counts),sizeof(ct),cudaMemcpyDeviceToHost),"copy cosmetic counts");
  result.center=st[0];result.deviation=st[3];result.auto_hot=ct[0];result.auto_cold=ct[1];result.listed=ct[2];
  result.undefined_row_geometry=ct[3]!=0;
  result.input_clipped_low=ct[4];result.input_clipped_high=ct[5];
  return result;
}

namespace {
using Tensor = std::shared_ptr<WbppDeviceTensor>;
struct DeviceGuard {
  int previous = -1;
  explicit DeviceGuard(int device) {
    check(cudaGetDevice(&previous), "CC get current device");
    if (previous != device) check(cudaSetDevice(device), "CC select device");
  }
  ~DeviceGuard() { if (previous >= 0) cudaSetDevice(previous); }
};
struct DeviceLayout { int w, h, channels; std::size_t n; };
DeviceLayout device_layout(const WbppDeviceTensor& tensor) {
  const auto& s = tensor.spec();
  if (s.dtype != WbppDeviceDType::F32 ||
      (s.shape.size() != 2 && (s.shape.size() != 3 || s.shape[0] != 3)))
    throw std::invalid_argument("CC device tensor must be float32 HW or CHW with three channels");
  const auto h = s.shape[s.shape.size()-2], w = s.shape.back();
  if (h < 13 || w < 13 || h > std::numeric_limits<int>::max() || w > std::numeric_limits<int>::max())
    throw std::invalid_argument("CC device spatial dimensions must be in [13,INT_MAX]");
  const auto n = std::size_t(h)*std::size_t(w);
  if ((s.elements+255)/256 > std::size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("CC device image exceeds CUDA grid capacity");
  return {int(w), int(h), s.shape.size() == 3 ? 3 : 1, n};
}
bool needs_master(const CosmeticTemplateOptions& o) { return o.master && (o.hot_dark || o.cold_dark); }
bool needs_auto(const CosmeticTemplateOptions& o) { return o.automatic && (o.hot_auto || o.cold_auto); }
std::size_t add_bytes(std::size_t a, std::size_t b) {
  if (b > std::numeric_limits<std::size_t>::max()-a) throw std::overflow_error("CC device byte estimate overflow");
  return a+b;
}
std::size_t multiply_bytes(std::size_t a, std::size_t b) {
  if (a && b > std::numeric_limits<std::size_t>::max()/a) throw std::overflow_error("CC device byte estimate overflow");
  return a*b;
}
Tensor allocate_bytes(const WbppDeviceTensor& anchor, std::size_t bytes) {
  if (!bytes) return {};
  if (bytes > std::size_t(std::numeric_limits<std::int64_t>::max()))
    throw std::overflow_error("CC workspace exceeds tensor dimension limit");
  return anchor.allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,
      {static_cast<std::int64_t>(bytes)}), nullptr);
}
template<class T> T* work_ptr(const Tensor& tensor) {
  return tensor ? static_cast<T*>(tensor->mutable_data(nullptr)) : nullptr;
}
void scalar_download(void* host, const void* device, std::size_t bytes,
                     const WbppDeviceTensor& ledger, std::size_t& audit_bytes) {
  check(cudaMemcpyAsync(host, device, bytes, cudaMemcpyDeviceToHost, nullptr), "CC audit copy");
  ledger.record_transfer_bytes(0,bytes,0);audit_bytes+=bytes;
  check(cudaStreamSynchronize(nullptr), "CC audit stream completion");
}
__global__ void validate_finite_device(const float* image, std::size_t n, unsigned long long* invalid) {
  const auto p = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if (p<n && !isfinite(image[p])) atomicExch(invalid, 1ULL);
}
void check_finite_device(const float* image, std::size_t n, const Tensor& flag,
                         std::size_t& audit_bytes) {
  auto* invalid = work_ptr<unsigned long long>(flag);
  check(cudaMemsetAsync(invalid, 0, sizeof(unsigned long long), nullptr), "CC finite flag reset");
  validate_finite_device<<<int((n+255)/256),256>>>(image,n,invalid);
  check(cudaGetLastError(), "CC finite validation");
  unsigned long long bad = 0;
  scalar_download(&bad, invalid, sizeof(bad),*flag,audit_bytes);
  if (bad) throw std::invalid_argument("CosmeticCorrection requires finite image samples");
}
int validate_master_layout(const WbppDeviceTensor& anchor, const DeviceLayout& layout,
                          const CosmeticTemplateOptions& o, const WbppDeviceTensor* master) {
  if (!needs_master(o)) return 0;
  if (!master) throw std::invalid_argument("master_dark DeviceTensor is required");
  const auto m = device_layout(*master);
  if (master->device_id()!=anchor.device_id() || m.w!=layout.w || m.h!=layout.h)
    throw std::invalid_argument("CC master DeviceTensor shape/device mismatch");
  if(!anchor.shares_accounting_domain(*master))
    throw std::invalid_argument("CC master DeviceTensor belongs to a different job accounting domain");
  return m.channels;
}
}

CosmeticTemplateDeviceMemory cosmetic_template_device_requirements(
    const WbppDeviceTensor& anchor, const CosmeticTemplateOptions& o, const WbppDeviceTensor* master) {
  const auto layout = device_layout(anchor);
  const int master_channels = validate_master_layout(anchor,layout,o,master);
  DeviceGuard device(anchor.device_id());
  CosmeticTemplateDeviceMemory r;
  r.output_bytes = anchor.spec().nbytes;
  // Four double statistics, six UInt64 counters, and one finite-validation flag.
  r.workspace_bytes = 4*sizeof(double)+7*sizeof(unsigned long long);
  if (needs_auto(o)) {
    cub::DoubleBuffer<float> buffers(static_cast<float*>(nullptr), static_cast<float*>(nullptr));
    check(cub::DeviceRadixSort::SortKeys(nullptr, r.radix_scratch_bytes, buffers,
          layout.n, 0, 32, nullptr), "CC radix scratch query");
    // Same CUB float radix-sort backend as the established Thrust host API.
    r.workspace_bytes = add_bytes(r.workspace_bytes, multiply_bytes(layout.n, 5*sizeof(float)));
    r.workspace_bytes = add_bytes(r.workspace_bytes, multiply_bytes(std::size_t(layout.h), 2*sizeof(double)));
    r.workspace_bytes = add_bytes(r.workspace_bytes, r.radix_scratch_bytes);
  }
  if (needs_master(o)) {
    auto first = thrust::make_counting_iterator<std::size_t>(0);
    DarkPredicate predicate{nullptr,o.hot_level,true,o.cfa && master_channels==3};
    check(cub::DeviceSelect::If(nullptr, r.selection_scratch_bytes, first,
          static_cast<std::size_t*>(nullptr), static_cast<std::size_t*>(nullptr),
          layout.n, predicate, nullptr), "CC selection scratch query");
    const auto map_count = std::size_t(std::min(master_channels,layout.channels))*(int(o.hot_dark)+int(o.cold_dark));
    r.template_upper_bound_bytes = multiply_bytes(multiply_bytes(layout.n,sizeof(std::size_t)),map_count);
    r.construction_workspace_bytes = add_bytes(multiply_bytes(layout.n,sizeof(std::size_t)),sizeof(std::size_t));
    r.construction_workspace_bytes = add_bytes(r.construction_workspace_bytes,r.selection_scratch_bytes);
  }
  if (o.list) r.template_upper_bound_bytes = add_bytes(r.template_upper_bound_bytes,
      multiply_bytes(o.defects.size(),sizeof(CosmeticTemplateDefect)));
  r.persistent_upper_bound_bytes = add_bytes(r.workspace_bytes,r.template_upper_bound_bytes);
  r.peak_construction_upper_bound_bytes = add_bytes(r.persistent_upper_bound_bytes,r.construction_workspace_bytes);
  r.peak_process_upper_bound_bytes=add_bytes(r.persistent_upper_bound_bytes,r.output_bytes);
  r.audit_d2h_bytes_per_frame=sizeof(unsigned long long)+std::size_t(layout.channels)*(4*sizeof(double)+6*sizeof(unsigned long long));
  return r;
}

struct CosmeticTemplateDeviceContext::Impl {
  mutable std::mutex mutex;
  CosmeticTemplateOptions options;
  DeviceLayout layout;
  CosmeticTemplateDeviceInfo state;
  Tensor statistics, counts, invalid, average, median, background, sorted, alternate, rows, radix_temp, defects;
  std::vector<Tensor> hot_coordinates, cold_coordinates;
  std::vector<std::size_t> hot_counts, cold_counts;

  Impl(const WbppDeviceTensor& anchor,const CosmeticTemplateOptions& o,const WbppDeviceTensor* master)
      : options(o), layout(device_layout(anchor)) {
    state.device_id=anchor.device_id();state.channels=layout.channels;state.shape=anchor.spec().shape;
    state.master_channels=validate_master_layout(anchor,layout,o,master);
    options.master_nonzero_only=options.cfa && state.master_channels==3;
    state.requirements=cosmetic_template_device_requirements(anchor,options,master);
    DeviceGuard device(state.device_id);
    auto own=[&](std::size_t bytes) {
      auto result=allocate_bytes(anchor,bytes);
      state.persistent_device_bytes=add_bytes(state.persistent_device_bytes,bytes);
      return result;
    };
    statistics=own(4*sizeof(double));counts=own(6*sizeof(unsigned long long));invalid=own(sizeof(unsigned long long));
    if(needs_auto(options)) {
      const auto plane_bytes=multiply_bytes(layout.n,sizeof(float));
      average=own(plane_bytes);median=own(plane_bytes);background=own(plane_bytes);
      sorted=own(plane_bytes);alternate=own(plane_bytes);
      rows=own(multiply_bytes(std::size_t(layout.h),2*sizeof(double)));
      radix_temp=own(state.requirements.radix_scratch_bytes);
    }
    if(options.list && !options.defects.empty()) {
      const auto bytes=multiply_bytes(options.defects.size(),sizeof(CosmeticTemplateDefect));
      defects=own(bytes);
      check(cudaMemcpyAsync(work_ptr<void>(defects),options.defects.data(),bytes,
          cudaMemcpyHostToDevice,nullptr),"CC persistent defect metadata upload");
      defects->record_transfer_bytes(bytes,0,0);state.construction_metadata_h2d_bytes=bytes;
      // Small copied configuration belongs to this context; no image upload.
      check(cudaStreamSynchronize(nullptr),"CC defect metadata completion");
    }
    if(needs_master(options)) {
      auto master_lease=master->read(nullptr);
      const auto* source=static_cast<const float*>(master_lease.data());
      check_finite_device(source,master->spec().elements,invalid,state.audit_d2h_bytes);
      const int used=std::min(layout.channels,state.master_channels);
      hot_coordinates.resize(used);cold_coordinates.resize(used);hot_counts.resize(used);cold_counts.resize(used);
      auto selected=allocate_bytes(anchor,multiply_bytes(layout.n,sizeof(std::size_t)));
      auto selected_count=allocate_bytes(anchor,sizeof(std::size_t));
      auto select_temp=allocate_bytes(anchor,state.requirements.selection_scratch_bytes);
      auto first=thrust::make_counting_iterator<std::size_t>(0);
      for(int c=0;c<used;++c)for(int mode=0;mode<2;++mode)if(mode?options.cold_dark:options.hot_dark) {
        const bool hot=mode==0;
        auto scratch_bytes=state.requirements.selection_scratch_bytes;
        DarkPredicate predicate{source+std::size_t(c)*layout.n,hot?options.hot_level:options.cold_level,
                                hot,options.master_nonzero_only};
        check(cub::DeviceSelect::If(work_ptr<void>(select_temp),scratch_bytes,first,
            work_ptr<std::size_t>(selected),work_ptr<std::size_t>(selected_count),layout.n,predicate,nullptr),
            "CC persistent dark map compaction");
        std::size_t count=0;
        scalar_download(&count,work_ptr<void>(selected_count),sizeof(count),*selected_count,state.audit_d2h_bytes);
        auto& target=hot?hot_coordinates[c]:cold_coordinates[c];
        (hot?hot_counts[c]:cold_counts[c])=count;
        if(count) {
          const auto bytes=multiply_bytes(count,sizeof(std::size_t));target=own(bytes);
          check(cudaMemcpyAsync(work_ptr<void>(target),work_ptr<void>(selected),bytes,
              cudaMemcpyDeviceToDevice,nullptr),"CC persist compact coordinates");
          target->record_transfer_bytes(0,0,bytes);
          state.d2d_bytes+=bytes;
        }
      }
      // Finish this compute stream before releasing construction temporaries.
      check(cudaStreamSynchronize(nullptr),"CC template construction completion");
    }
    state.template_device_bytes=state.persistent_device_bytes-state.requirements.workspace_bytes;
  }
};

CosmeticTemplateDeviceContext::CosmeticTemplateDeviceContext(const WbppDeviceTensor& anchor,
    const CosmeticTemplateOptions& options,const WbppDeviceTensor* master)
    : impl_(std::make_unique<Impl>(anchor,options,master)) {}
CosmeticTemplateDeviceContext::~CosmeticTemplateDeviceContext() { try { close(); } catch(...) {} }

CosmeticTemplateDeviceResult CosmeticTemplateDeviceContext::process(const WbppDeviceTensor& input) {
  auto& p=*impl_;std::lock_guard<std::mutex> lock(p.mutex);
  if(p.state.closed)throw std::runtime_error("CosmeticCorrection device context is closed");
  if(input.device_id()!=p.state.device_id || input.spec().dtype!=WbppDeviceDType::F32 || input.spec().shape!=p.state.shape)
    throw std::invalid_argument("CC input DeviceTensor shape/dtype/device differs from its context");
  if(!p.statistics->shares_accounting_domain(input))
    throw std::invalid_argument("CC input DeviceTensor belongs to a different job accounting domain");
  DeviceGuard device(p.state.device_id);
  auto lease=input.read(nullptr);
  const auto* source=static_cast<const float*>(lease.data());
  check_finite_device(source,input.spec().elements,p.invalid,p.state.audit_d2h_bytes);
  auto output=input.allocate_like(input.spec(),nullptr);
  auto* destination=static_cast<float*>(output->mutable_data(nullptr));
  check(cudaMemcpyAsync(destination,source,input.spec().nbytes,cudaMemcpyDeviceToDevice,nullptr),"CC immutable output copy");
  output->record_transfer_bytes(0,0,input.spec().nbytes);
  p.state.d2d_bytes+=input.spec().nbytes;
  CosmeticTemplateDeviceResult result;result.channels.reserve(p.layout.channels);
  const int blocks=int((p.layout.n+255)/256),step=p.options.cfa?2:1;
  for(int c=0;c<p.layout.channels;++c) {
    auto* target=destination+std::size_t(c)*p.layout.n;
    auto* count=work_ptr<unsigned long long>(p.counts);auto* stats=work_ptr<double>(p.statistics);
    check(cudaMemsetAsync(count,0,6*sizeof(unsigned long long),nullptr),"CC reset counters");
    check(cudaMemsetAsync(stats,0,4*sizeof(double),nullptr),"CC reset statistics");
    // Required CC-internal file-reader boundary: LPS inputs reach this kernel
    // unclipped, so both correction science and native clip counts are retained.
    read_normalized<<<blocks,256>>>(target,p.layout.n,count+4);
    if(needs_auto(p.options))filters<<<blocks,256>>>(target,work_ptr<float>(p.average),
        work_ptr<float>(p.median),work_ptr<float>(p.background),p.layout.w,p.layout.h,step);
    CosmeticTemplateResult r;
    if(needs_master(p.options)) {
      const int dc=std::min(c,p.state.master_channels-1);
      r.dark_hot=p.hot_counts[dc];r.dark_cold=p.cold_counts[dc];
      if(r.dark_hot)dark_correct<<<1,1>>>(target,work_ptr<std::size_t>(p.hot_coordinates[dc]),
          r.dark_hot,p.layout.w,p.layout.h,step,true,p.options.amount);
      if(r.dark_cold)dark_correct<<<1,1>>>(target,work_ptr<std::size_t>(p.cold_coordinates[dc]),
          r.dark_cold,p.layout.w,p.layout.h,step,false,p.options.amount);
    }
    if(needs_auto(p.options)) {
      const auto bytes=multiply_bytes(p.layout.n,sizeof(float));
      check(cudaMemcpyAsync(work_ptr<void>(p.sorted),target,bytes,cudaMemcpyDeviceToDevice,nullptr),"CC sort input copy");
      p.sorted->record_transfer_bytes(0,0,bytes);
      p.state.d2d_bytes+=bytes;
      cub::DoubleBuffer<float> sorted(work_ptr<float>(p.sorted),work_ptr<float>(p.alternate));
      auto scratch_bytes=p.state.requirements.radix_scratch_bytes;
      check(cub::DeviceRadixSort::SortKeys(work_ptr<void>(p.radix_temp),scratch_bytes,sorted,
          p.layout.n,0,32,nullptr),"CC float radix sort");
      center<<<1,1>>>(sorted.Current(),p.layout.n,stats);
      deviation_rows<<<p.layout.h,16>>>(target,p.layout.w,p.layout.h,stats,work_ptr<double>(p.rows));
      deviation_finish<<<1,1>>>(work_ptr<double>(p.rows),p.layout.h,stats);
      auto_correct<<<blocks,256>>>(target,work_ptr<float>(p.average),work_ptr<float>(p.median),
          work_ptr<float>(p.background),p.layout.n,stats,p.options.hot_auto,p.options.cold_auto,
          p.options.hot_sigma,p.options.cold_sigma,p.options.amount,count);
    }
    if(p.options.list && !p.options.defects.empty())list_correct<<<1,1>>>(target,p.layout.w,p.layout.h,
        step,p.options.amount,work_ptr<CosmeticTemplateDefect>(p.defects),p.options.defects.size(),count+2);
    check(cudaGetLastError(),"CC device process kernels");
    double st[4];unsigned long long ct[6];
    check(cudaMemcpyAsync(st,stats,sizeof(st),cudaMemcpyDeviceToHost,nullptr),"CC statistics audit copy");
    p.statistics->record_transfer_bytes(0,sizeof(st),0);p.state.audit_d2h_bytes+=sizeof(st);
    check(cudaMemcpyAsync(ct,count,sizeof(ct),cudaMemcpyDeviceToHost,nullptr),"CC counters audit copy");
    p.counts->record_transfer_bytes(0,sizeof(ct),0);p.state.audit_d2h_bytes+=sizeof(ct);
    check(cudaStreamSynchronize(nullptr),"CC audit stream completion");
    if(ct[3])throw std::invalid_argument("native_cosmetic_undefined_geometry: native row-defect stencil reads beyond the image allocation");
    r.center=st[0];r.deviation=st[3];r.auto_hot=ct[0];r.auto_cold=ct[1];r.listed=ct[2];
    r.input_clipped_low=ct[4];r.input_clipped_high=ct[5];result.channels.push_back(r);
  }
  output->publish(nullptr);
  result.pixels=std::move(output);++p.state.frames_processed;
  return result;
}
CosmeticTemplateDeviceInfo CosmeticTemplateDeviceContext::info() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);return impl_->state;
}
void CosmeticTemplateDeviceContext::close() {
  auto& p=*impl_;std::lock_guard<std::mutex> lock(p.mutex);
  if(p.state.closed)return;
  DeviceGuard device(p.state.device_id);
  p.statistics.reset();p.counts.reset();p.invalid.reset();p.average.reset();p.median.reset();p.background.reset();
  p.sorted.reset();p.alternate.reset();p.rows.reset();p.radix_temp.reset();p.defects.reset();
  p.hot_coordinates.clear();p.cold_coordinates.clear();p.hot_counts.clear();p.cold_counts.clear();
  p.state.persistent_device_bytes=0;p.state.template_device_bytes=0;p.state.closed=true;
}
}
