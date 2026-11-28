#include "wbpp_cosmetic.hpp"
#include "wbpp_cuda_device_guard.hpp"
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <thrust/sort.h>
#include <thrust/iterator/counting_iterator.h>
#include <cmath>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <limits>
#include <mutex>

namespace glass_wbpp {
namespace {
void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
template <class T> T* ptr(thrust::device_vector<T>& a) { return thrust::raw_pointer_cast(a.data()); }
__device__ int mirror(int i, int n) { return i < 0 ? -i-1 : i >= n ? 2*n-1-i : i; }
__device__ void insert(float* values, int n, float v) {
  int j = n;
  while (j > 0 && values[j-1] > v) { values[j] = values[j-1]; --j; }
  values[j] = v;
}
__global__ void high_pass(const float* dark, float* result, int w, int h) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x)*blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(w)*h) return;
  const int x = static_cast<int>(i % w), y = static_cast<int>(i/w);
  float values[37]; int n = 0;
  for (int dy = -3; dy <= 3; ++dy)
    for (int dx = -3; dx <= 3; ++dx)
      if (dx*dx + dy*dy <= 12) {
        insert(values, n, dark[static_cast<std::size_t>(mirror(y+dy,h))*w+mirror(x+dx,w)]); ++n;
      }
  result[i] = __fsub_rn(dark[i], values[18]);
}
// The sorted samples supply the ordinary median and the two independently
// partitioned MADs without constructing another N-element deviation buffer.
__device__ double median(const float* a, std::size_t n) {
  if (!n) return 0;
  return n & 1 ? double(a[n/2]) : (double(a[n/2-1])+double(a[n/2]))*0.5;
}
__global__ void centers(const float* sorted, std::size_t n, double* stats) {
  const double c = median(sorted,n);
  std::size_t a=0,b=n;
  while(a < b) { const std::size_t m=(a+b)/2; if(double(sorted[m])<=c) a=m+1; else b=m; }
  stats[0]=c;
  stats[1]=a ? c-median(sorted,a) : 0;
  stats[2]=a<n ? median(sorted+a,n-a)-c : 0;
}
// Match PCL's sixteen interleaved lanes per image row, balanced lane reduction,
// then compensated row-order reduction. No atomics or nondeterministic sum tree.
__global__ void row_terms(const float* data, int w, int h, const double* stats, double* rows) {
  const int y=static_cast<int>(blockIdx.x), lane=static_cast<int>(threadIdx.x);
  if (y >= h || lane >= 16) return;
  __shared__ double sums[6][16];
  double s[6]={0,0,0,0,0,0};
  const double c=stats[0], kl=9.0*stats[1], kh=9.0*stats[2];
  // The installed IC wrapper tests positivity/zero (RVA 0x2f865..0x2f88b),
  // unlike the source-level 1+kd==1 expression in current Image.h.
  const bool usable=kl>0 && kh>0;
  const double rl=usable ? 1.0/kl : 0, rh=usable ? 1.0/kh : 0;
  for(int x=lane;x<w;x+=16) {
    const double d=double(data[static_cast<std::size_t>(y)*w+x])-c;
    const int side=d<=0 ? 0:1;
    s[4+side]+=1.0;
    const double z=d*(side ? rh:rl);
    if(usable && fabs(z)<1.0) {
      const double q=__fma_rn(-z,z,1.0), q2=q*q, t=d*q2;
      s[2*side]+=t*t;
      s[2*side+1]+=q*__fma_rn(5.0,q,-4.0);
    }
  }
  for(int j=0;j<6;++j)sums[j][lane]=s[j];
  __syncthreads();
  for(int stride=1;stride<16;stride*=2) {
    if(lane%(2*stride)==0) for(int j=0;j<6;++j)sums[j][lane]+=sums[j][lane+stride];
    __syncthreads();
  }
  if(lane==0)for(int j=0;j<6;++j)rows[static_cast<std::size_t>(y)*6+j]=sums[j][0];
}
__global__ void finish_stats(const double* rows,int h,double* stats,int low_sigma,int high_sigma) {
  double s[6]={},e[6]={};
  for(int y=0;y<h;++y)for(int j=0;j<6;++j) {
    const double v=rows[static_cast<std::size_t>(y)*6+j]-e[j], t=s[j]+v;
    e[j]=(t-s[j])-v; s[j]=t;
  }
  for(int j=0;j<6;++j)s[j]-=e[j];
  for(int side=0;side<2;++side) {
    const double den=s[2*side+1]*s[2*side+1];
    stats[3+side]=(s[4+side]>=2 && 1.0+den!=1.0) ? sqrt(s[4+side]*s[2*side]/den):0;
  }
  stats[5]=double(__double2float_rn(__fma_rn(-double(low_sigma),stats[3],stats[0])));
  stats[6]=double(__double2float_rn(__fma_rn(double(high_sigma),stats[4],stats[0])));
}
__global__ void classify(const float* residual,std::uint8_t* mask,std::size_t n,
                         const double* stats,bool low,bool high) {
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n) mask[i]=(high && residual[i]>=float(stats[6])) ? 2 :
                 (low && residual[i]<=float(stats[5])) ? 1:0;
}
struct IsDefect { __device__ bool operator()(std::uint8_t value) const { return value!=0; } };
__global__ void validate_samples(const float* image,const std::uint8_t* mask,
                                std::size_t n,std::uint64_t* counts) {
  const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=n)return;
  if(image && !isfinite(image[i]))atomicAdd(reinterpret_cast<unsigned long long*>(counts),1ULL);
  if(mask && mask[i]>2)atomicAdd(reinterpret_cast<unsigned long long*>(counts),1ULL);
}
__global__ void count_mask(const std::uint8_t* mask,std::size_t n,std::uint64_t* counts) {
  const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n && mask[i])atomicAdd(reinterpret_cast<unsigned long long*>(counts+mask[i]-1),1ULL);
}
// IC updates corrected samples in row-major order. Adjacent defects therefore
// depend on preceding corrections; an unordered parallel median is not equal.
// Only the compact GPU-selected defect list is visited by this ordered kernel.
__global__ void correct_ordered(float* image,const std::size_t* indices,std::size_t n,
                               int w,int h,int radius,int step) {
  float neighbors[440];
  for(std::size_t k=0;k<n;++k) {
    const std::size_t i=indices[k];
    const int x=static_cast<int>(i%w),y=static_cast<int>(i/w);
    int count=0;
    for(int yy=y-radius*step;yy<=y+radius*step;yy+=step)
      for(int xx=x-radius*step;xx<=x+radius*step;xx+=step) {
        if(yy<0||yy>=h||xx<0||xx>=w)continue;
        const std::size_t j=static_cast<std::size_t>(yy)*w+xx;
        if(j!=i) { insert(neighbors,count,image[j]);++count; }
      }
    if(count)image[i]=__double2float_rn(median(neighbors,static_cast<std::size_t>(count)));
  }
}
CosmeticMapResult map_device(const float* dark,thrust::device_vector<std::uint8_t>& mask,
                            int width,int height,bool low,bool high,int low_sigma,int high_sigma) {
  const std::size_t n=static_cast<std::size_t>(width)*height;
  thrust::device_vector<float> residual(n),sorted(n);
  thrust::device_vector<double> stats(7),rows(static_cast<std::size_t>(height)*6);
  high_pass<<<static_cast<unsigned>((n+255)/256),256>>>(dark,ptr(residual),width,height);
  check(cudaGetLastError(),"cosmetic high pass");
  thrust::copy(residual.begin(),residual.end(),sorted.begin());
  thrust::sort(sorted.begin(),sorted.end());
  centers<<<1,1>>>(ptr(sorted),n,ptr(stats));
  row_terms<<<height,16>>>(ptr(residual),width,height,ptr(stats),ptr(rows));
  finish_stats<<<1,1>>>(ptr(rows),height,ptr(stats),low_sigma,high_sigma);
  classify<<<static_cast<unsigned>((n+255)/256),256>>>(ptr(residual),ptr(mask),n,ptr(stats),low,high);
  check(cudaGetLastError(),"cosmetic statistics and classification");
  double s[7];
  CosmeticMapResult out;
  out.mask.resize(n);
  check(cudaMemcpy(out.mask.data(),ptr(mask),n,cudaMemcpyDeviceToHost),"cosmetic map download");
  check(cudaMemcpy(s,ptr(stats),sizeof(s),cudaMemcpyDeviceToHost),"cosmetic statistics download");
  out.center=s[0];out.mad_low=s[1];out.mad_high=s[2];out.sigma_low=s[3];out.sigma_high=s[4];
  out.threshold_low=static_cast<float>(s[5]);out.threshold_high=static_cast<float>(s[6]);
  return out;
}
void apply_device(float* data,thrust::device_vector<std::uint8_t>& flags,
                  int width,int height,int radius,int step=1) {
  const std::size_t n=static_cast<std::size_t>(width)*height;
  thrust::device_vector<std::size_t> indices(n);
  const auto start=thrust::make_counting_iterator<std::size_t>(0);
  const auto end=thrust::copy_if(start,start+n,flags.begin(),indices.begin(),IsDefect{});
  const std::size_t count=static_cast<std::size_t>(end-indices.begin());
  if(count) correct_ordered<<<1,1>>>(data,ptr(indices),count,width,height,radius,step);
  check(cudaGetLastError(),"ordered cosmetic replacement");
}
}

namespace {
std::size_t checked_add(std::size_t a,std::size_t b) {
  if(a>std::numeric_limits<std::size_t>::max()-b)throw std::overflow_error("cosmetic byte count overflow");
  return a+b;
}
std::size_t checked_mul(std::size_t a,std::size_t b) {
  if(b && a>std::numeric_limits<std::size_t>::max()/b)throw std::overflow_error("cosmetic byte count overflow");
  return a*b;
}
std::size_t geometry(int width,int height,bool map) {
  if(width<(map?7:1)||height<(map?7:1))throw std::invalid_argument("invalid cosmetic device geometry");
  const auto n=checked_mul(std::size_t(width),std::size_t(height));
  if(n<2||n>std::size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("cosmetic device pixel count must be in [2,INT_MAX]");
  return n;
}
void controls(int low,int high) {
  if(low<1||low>100||high<1||high>100)throw std::invalid_argument("cosmetic sigma must be in [1,100]");
}
void radius_control(int radius,int step) {
  if(radius<1||radius>10||step<1||step>3)throw std::invalid_argument("invalid cosmetic radius or sampling step");
}
std::uint64_t small_count(const std::uint64_t* pointer,const char* operation,const WbppDeviceTensor* accounting) {
  std::uint64_t value=0;
  check(cudaMemcpyAsync(&value,pointer,sizeof(value),cudaMemcpyDeviceToHost,nullptr),operation);
  if(accounting)accounting->record_transfer_bytes(0,sizeof(value),0);
  check(cudaStreamSynchronize(nullptr),"wait for cosmetic scalar");
  return value;
}
void validate_device_samples(const float* image,const std::uint8_t* mask,std::size_t n,
    std::uint64_t* counter,const WbppDeviceTensor* accounting) {
  if(!counter)throw std::invalid_argument("cosmetic validation requires a caller-owned device counter");
  check(cudaMemsetAsync(counter,0,sizeof(*counter),nullptr),"reset cosmetic validation counter");
  validate_samples<<<unsigned((n+255)/256),256>>>(image,mask,n,counter);
  check(cudaGetLastError(),"validate cosmetic device samples");
  if(small_count(counter,"cosmetic validation scalar",accounting)!=0)
    throw std::invalid_argument("nonfinite cosmetic samples or invalid mask codes");
}
}
std::size_t cosmetic_algorithm_scratch_bound(std::size_t n) {
  if(n<2||n>std::size_t(std::numeric_limits<int>::max()))
    throw std::invalid_argument("cosmetic pixel count must be in [2,INT_MAX]");
  return checked_add(checked_mul(n,16),1024*1024);
}
std::size_t cosmetic_algorithm_scratch_bytes(std::size_t n) {
  const auto bound=cosmetic_algorithm_scratch_bound(n);
  std::size_t sort_bytes=0,select_bytes=0;
  check(cub::DeviceRadixSort::SortKeys(nullptr,sort_bytes,
      static_cast<const float*>(nullptr),static_cast<float*>(nullptr),int(n),0,32,nullptr),
      "query cosmetic sort workspace");
  const auto first=thrust::make_counting_iterator<std::size_t>(0);
  check(cub::DeviceSelect::Flagged(nullptr,select_bytes,first,
      static_cast<const std::uint8_t*>(nullptr),static_cast<std::size_t*>(nullptr),
      static_cast<std::uint64_t*>(nullptr),int(n),nullptr),"query cosmetic selection workspace");
  const auto bytes=std::max<std::size_t>(1,std::max(sort_bytes,select_bytes));
  if(bytes>bound)throw std::runtime_error("CUB cosmetic workspace exceeds the admitted conservative bound");
  return bytes;
}
CosmeticDeviceEstimate cosmetic_device_estimate(int width,int height) {
  const auto n=geometry(width,height,true),arena=cosmetic_algorithm_scratch_bound(n);
  const auto map_workspace=checked_add(checked_add(checked_mul(n,8),checked_mul(std::size_t(height),48)),80);
  // Preparation phases do not overlap: map residual/sort/row buffers are
  // retired before sparse-index generation. Index compaction can temporarily
  // retain both the full output capacity and the compact persistent allocation.
  const auto map_peak=checked_add(checked_add(n,map_workspace),arena);
  const auto index_peak=checked_add(checked_add(checked_mul(n,17),arena),8);
  return {n,arena,map_workspace,std::max(map_peak,index_peak),checked_add(checked_mul(n,9),8),checked_mul(n,4)};
}
CosmeticDeviceStatistics cosmetic_map_device(const float* dark,std::uint8_t* mask,
    int width,int height,bool low,bool high,int low_sigma,int high_sigma,
    const CosmeticDeviceWorkspace& work) {
  const auto n=geometry(width,height,true);controls(low_sigma,high_sigma);
  if(!dark||!mask||!work.residual||!work.sorted||!work.stats||!work.rows||!work.counters||!work.algorithm_scratch)
    throw std::invalid_argument("cosmetic map requires complete caller-owned device workspace");
  const auto needed=cosmetic_algorithm_scratch_bytes(n);
  if(work.algorithm_scratch_bytes<needed)throw std::invalid_argument("cosmetic algorithm workspace is too small");
  validate_device_samples(dark,nullptr,n,work.counters+2,work.accounting);
  high_pass<<<unsigned((n+255)/256),256>>>(dark,work.residual,width,height);
  check(cudaGetLastError(),"cosmetic device high pass");
  auto available=work.algorithm_scratch_bytes;
  check(cub::DeviceRadixSort::SortKeys(work.algorithm_scratch,available,
      work.residual,work.sorted,int(n),0,32,nullptr),"cosmetic device sort");
  centers<<<1,1>>>(work.sorted,n,work.stats);
  row_terms<<<height,16>>>(work.residual,width,height,work.stats,work.rows);
  finish_stats<<<1,1>>>(work.rows,height,work.stats,low_sigma,high_sigma);
  classify<<<unsigned((n+255)/256),256>>>(work.residual,mask,n,work.stats,low,high);
  check(cudaMemsetAsync(work.counters,0,2*sizeof(std::uint64_t),nullptr),"reset cosmetic counts");
  count_mask<<<unsigned((n+255)/256),256>>>(mask,n,work.counters);
  check(cudaGetLastError(),"cosmetic device statistics and classification");
  double stats[7];std::uint64_t counts[2];
  check(cudaMemcpyAsync(stats,work.stats,sizeof(stats),cudaMemcpyDeviceToHost,nullptr),"cosmetic statistics scalars");
  if(work.accounting)work.accounting->record_transfer_bytes(0,sizeof(stats),0);
  check(cudaMemcpyAsync(counts,work.counters,sizeof(counts),cudaMemcpyDeviceToHost,nullptr),"cosmetic defect count scalars");
  if(work.accounting)work.accounting->record_transfer_bytes(0,sizeof(counts),0);
  check(cudaStreamSynchronize(nullptr),"wait for cosmetic statistics scalars");
  return {stats[0],stats[1],stats[2],stats[3],stats[4],float(stats[5]),float(stats[6]),counts[0],counts[1]};
}
std::size_t cosmetic_compact_indices_device(const std::uint8_t* mask,std::size_t* indices,
    std::size_t n,std::uint64_t* count,void* arena,std::size_t arena_bytes,const WbppDeviceTensor* accounting) {
  if(!mask||!indices||!count||!arena)throw std::invalid_argument("cosmetic index selection requires caller-owned workspace");
  const auto needed=cosmetic_algorithm_scratch_bytes(n);
  if(arena_bytes<needed)throw std::invalid_argument("cosmetic selection workspace is too small");
  const auto first=thrust::make_counting_iterator<std::size_t>(0);
  check(cub::DeviceSelect::Flagged(arena,arena_bytes,first,mask,indices,count,int(n),nullptr),
      "compact ordered cosmetic indices");
  const auto selected=small_count(count,"cosmetic selected count scalar",accounting);
  if(selected>n)throw std::runtime_error("invalid cosmetic selected count");
  return static_cast<std::size_t>(selected);
}
void cosmetic_apply_indices_device(const float* image,const std::size_t* indices,std::size_t count,
    float* output,int width,int height,int radius,int step,std::uint64_t* validation,
    const WbppDeviceTensor* accounting) {
  const auto n=geometry(width,height,false);radius_control(radius,step);
  if(!image||!output||image==output||(!indices&&count)||count>n)
    throw std::invalid_argument("cosmetic device output must be a distinct caller-owned buffer");
  validate_device_samples(image,nullptr,n,validation,accounting);
  check(cudaMemcpyAsync(output,image,n*sizeof(float),cudaMemcpyDeviceToDevice,nullptr),"copy cosmetic device input");
  if(accounting)accounting->record_transfer_bytes(0,0,n*sizeof(float));
  if(count)correct_ordered<<<1,1>>>(output,indices,count,width,height,radius,step);
  check(cudaGetLastError(),"apply persistent ordered cosmetic indices");
}
std::size_t cosmetic_apply_device(const float* image,const std::uint8_t* mask,float* output,
    int width,int height,int radius,int step,std::size_t* indices,std::uint64_t* counters,
    void* arena,std::size_t arena_bytes,const WbppDeviceTensor* accounting) {
  const auto n=geometry(width,height,false);
  if(!mask)throw std::invalid_argument("cosmetic device mask is required");
  validate_device_samples(nullptr,mask,n,counters,accounting);
  const auto count=cosmetic_compact_indices_device(mask,indices,n,counters,arena,arena_bytes,accounting);
  cosmetic_apply_indices_device(image,indices,count,output,width,height,radius,step,counters,accounting);
  return count;
}

struct CosmeticDeviceContext::Impl {
  mutable std::mutex mutex;
  CosmeticDeviceContextInfo state{};
  std::shared_ptr<WbppDeviceTensor> mask,indices,validation;
};
namespace {
std::shared_ptr<WbppDeviceTensor> bytes_like(const WbppDeviceTensor& anchor,std::size_t bytes) {
  if(bytes>std::size_t(std::numeric_limits<std::int64_t>::max()))throw std::overflow_error("cosmetic allocation too large");
  return anchor.allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,{std::int64_t(std::max<std::size_t>(1,bytes))}),nullptr);
}
void tensor_geometry(const WbppDeviceTensor& input,int& width,int& height) {
  const auto& spec=input.spec();
  if(spec.dtype!=WbppDeviceDType::F32||spec.shape.size()!=2||
      spec.shape[0]>std::numeric_limits<int>::max()||spec.shape[1]>std::numeric_limits<int>::max())
    throw std::invalid_argument("cosmetic device input must be an HW float32 tensor");
  height=int(spec.shape[0]);width=int(spec.shape[1]);
  geometry(width,height,true);
}
}
CosmeticDeviceContext::CosmeticDeviceContext(const WbppDeviceTensor& dark,
    bool low,bool high,int low_sigma,int high_sigma):impl_(std::make_unique<Impl>()) {
  auto& p=*impl_;tensor_geometry(dark,p.state.width,p.state.height);controls(low_sigma,high_sigma);
  p.state.device_id=dark.device_id();p.state.low=low;p.state.high=high;
  p.state.low_sigma=low_sigma;p.state.high_sigma=high_sigma;
  WbppCudaDeviceGuard guard(p.state.device_id);
  auto source=dark.read(nullptr);
  const auto n=dark.spec().elements,arena_size=cosmetic_algorithm_scratch_bytes(n);
  auto arena=bytes_like(dark,arena_size);
  p.mask=dark.allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,dark.spec().shape),nullptr);
  {
    auto residual=bytes_like(dark,n*sizeof(float)),sorted=bytes_like(dark,n*sizeof(float));
    auto stats=bytes_like(dark,7*sizeof(double)),rows=bytes_like(dark,std::size_t(p.state.height)*6*sizeof(double));
    auto counts=bytes_like(dark,3*sizeof(std::uint64_t));
    CosmeticDeviceWorkspace work{static_cast<float*>(residual->mutable_data(nullptr)),
      static_cast<float*>(sorted->mutable_data(nullptr)),static_cast<double*>(stats->mutable_data(nullptr)),
      static_cast<double*>(rows->mutable_data(nullptr)),static_cast<std::uint64_t*>(counts->mutable_data(nullptr)),
      arena->mutable_data(nullptr),arena_size,p.mask.get()};
    p.state.statistics=cosmetic_map_device(static_cast<const float*>(source.data()),
        static_cast<std::uint8_t*>(p.mask->mutable_data(nullptr)),p.state.width,p.state.height,
        low,high,low_sigma,high_sigma,work);
    p.state.prepare_workspace_bytes=2*n*sizeof(float)+7*sizeof(double)+std::size_t(p.state.height)*6*sizeof(double)+3*sizeof(std::uint64_t)+arena_size;
    p.state.prepare_peak_extra_bytes=n+p.state.prepare_workspace_bytes;
  }
  p.mask->publish(nullptr);
  {
    auto mask_read=p.mask->read(nullptr);
    auto full_indices=bytes_like(dark,n*sizeof(std::size_t)),count=bytes_like(dark,sizeof(std::uint64_t));
    p.state.defect_count=cosmetic_compact_indices_device(static_cast<const std::uint8_t*>(mask_read.data()),
        static_cast<std::size_t*>(full_indices->mutable_data(nullptr)),n,
        static_cast<std::uint64_t*>(count->mutable_data(nullptr)),arena->mutable_data(nullptr),arena_size,p.mask.get());
    const auto compact_bytes=std::max<std::size_t>(1,p.state.defect_count)*sizeof(std::size_t);
    p.indices=bytes_like(dark,compact_bytes);
    if(p.state.defect_count) {
      const auto bytes=p.state.defect_count*sizeof(std::size_t);
      check(cudaMemcpyAsync(p.indices->mutable_data(nullptr),full_indices->mutable_data(nullptr),
          bytes,cudaMemcpyDeviceToDevice,nullptr),"persist cosmetic sparse indices");
      p.mask->record_transfer_bytes(0,0,bytes);
    }
    p.indices->publish(nullptr);
    p.state.device_copy_bytes=p.state.defect_count*sizeof(std::size_t);
    p.state.prepare_workspace_bytes=std::max(p.state.prepare_workspace_bytes,n*sizeof(std::size_t)+sizeof(std::uint64_t)+arena_size);
    p.state.prepare_peak_extra_bytes=std::max(p.state.prepare_peak_extra_bytes,
        n+n*sizeof(std::size_t)+sizeof(std::uint64_t)+arena_size+compact_bytes);
  }
  p.validation=bytes_like(dark,sizeof(std::uint64_t));
  p.state.persistent_bytes=p.mask->spec().nbytes+p.indices->spec().nbytes+p.validation->spec().nbytes;
  p.state.scalar_download_bytes=8+7*8+2*8+8;
}
CosmeticDeviceContext::~CosmeticDeviceContext()=default;
std::shared_ptr<WbppDeviceTensor> CosmeticDeviceContext::apply(const WbppDeviceTensor& input,int radius,int step) {
  auto& p=*impl_;std::lock_guard<std::mutex> lock(p.mutex);
  if(p.state.closed)throw std::runtime_error("cosmetic device context is closed");
  int w,h;tensor_geometry(input,w,h);radius_control(radius,step);
  if(w!=p.state.width||h!=p.state.height)throw std::invalid_argument("cosmetic device geometry mismatch");
  if(input.device_id()!=p.state.device_id)throw std::invalid_argument("cosmetic tensor belongs to another GPU");
  if(!p.mask->shares_accounting_domain(input))
    throw std::invalid_argument("cosmetic tensor belongs to another job accounting domain");
  WbppCudaDeviceGuard guard(p.state.device_id);
  auto source=input.read(nullptr),indices=p.indices->read(nullptr);
  auto output=input.allocate_like(input.spec(),nullptr);
  cosmetic_apply_indices_device(static_cast<const float*>(source.data()),
      static_cast<const std::size_t*>(indices.data()),p.state.defect_count,
      static_cast<float*>(output->mutable_data(nullptr)),w,h,radius,step,
      static_cast<std::uint64_t*>(p.validation->mutable_data(nullptr)),p.mask.get());
  output->publish(nullptr);
  ++p.state.apply_count;p.state.device_copy_bytes+=input.spec().nbytes;p.state.scalar_download_bytes+=8;
  return output;
}
std::shared_ptr<WbppDeviceTensor> CosmeticDeviceContext::mask() const {
  auto& p=*impl_;std::lock_guard<std::mutex> lock(p.mutex);
  if(p.state.closed)throw std::runtime_error("cosmetic device context is closed");
  return p.mask;
}
CosmeticDeviceContextInfo CosmeticDeviceContext::info() const {
  auto& p=*impl_;std::lock_guard<std::mutex> lock(p.mutex);return p.state;
}
void CosmeticDeviceContext::close() {
  auto& p=*impl_;std::lock_guard<std::mutex> lock(p.mutex);
  p.mask.reset();p.indices.reset();p.validation.reset();p.state.closed=true;p.state.persistent_bytes=0;
}

CosmeticMapResult cosmetic_map_cuda(const float* dark,int width,int height,
                                   bool low,bool high,int low_sigma,int high_sigma) {
  const std::size_t n=static_cast<std::size_t>(width)*height;
  thrust::device_vector<float> source(n);
  thrust::device_vector<std::uint8_t> mask(n);
  check(cudaMemcpy(ptr(source),dark,n*sizeof(float),cudaMemcpyHostToDevice),"cosmetic dark upload");
  return map_device(ptr(source),mask,width,height,low,high,low_sigma,high_sigma);
}
void cosmetic_apply_cuda(const float* image,const std::uint8_t* mask,float* output,
                         int width,int height,int radius,int sampling_step) {
  const std::size_t n=static_cast<std::size_t>(width)*height;
  thrust::device_vector<float> data(n);
  thrust::device_vector<std::uint8_t> flags(n);
  check(cudaMemcpy(ptr(data),image,n*sizeof(float),cudaMemcpyHostToDevice),"cosmetic image upload");
  check(cudaMemcpy(ptr(flags),mask,n,cudaMemcpyHostToDevice),"cosmetic map upload");
  apply_device(ptr(data),flags,width,height,radius,sampling_step);
  check(cudaMemcpy(output,ptr(data),n*sizeof(float),cudaMemcpyDeviceToHost),"cosmetic corrected image download");
}
CosmeticCalibrationResult calibrate_cosmetic_cuda(
    const float* image,const float* bias,const float* dark,const float* flat,
    float* output,int width,int height,const WbppCalibrationOptions& options,
    bool low,bool high,int low_sigma,int high_sigma,int radius) {
  const std::size_t n=static_cast<std::size_t>(width)*height;
  thrust::device_vector<float> target(n),db(bias?n:0),dd(n),df(flat?n:0);
  thrust::device_vector<std::uint8_t> mask(n);
  check(cudaMemcpy(ptr(target),image,n*sizeof(float),cudaMemcpyHostToDevice),"calibration target upload");
  if(bias)check(cudaMemcpy(ptr(db),bias,n*sizeof(float),cudaMemcpyHostToDevice),"calibration bias upload");
  check(cudaMemcpy(ptr(dd),dark,n*sizeof(float),cudaMemcpyHostToDevice),"calibration dark upload");
  if(flat)check(cudaMemcpy(ptr(df),flat,n*sizeof(float),cudaMemcpyHostToDevice),"calibration flat upload");
  auto stats=glass_wbpp_calibrate_pre_output(ptr(target),bias?ptr(db):nullptr,ptr(dd),flat?ptr(df):nullptr,n,options);
  auto map=map_device(ptr(dd),mask,width,height,low,high,low_sigma,high_sigma);
  apply_device(ptr(target),mask,width,height,radius);
  stats=glass_wbpp_calibrate_finish(ptr(target),n,options,stats);
  check(cudaMemcpy(output,ptr(target),n*sizeof(float),cudaMemcpyDeviceToHost),"calibration with cosmetic download");
  return {stats,std::move(map)};
}
}
