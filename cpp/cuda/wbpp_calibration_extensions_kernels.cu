#include "wbpp_calibration_extensions.hpp"
#include "wbpp_cuda_device_guard.hpp"
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/copy.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/system/cuda/execution_policy.h>
#include <cuda/std/functional>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <limits>

struct WbppCalibrationWorkspace::Impl {
  struct Block { std::shared_ptr<WbppDeviceTensor> tensor; char* pointer; std::size_t bytes; bool used; };
  std::shared_ptr<WbppDeviceTensor> anchor;
  int device = -1;
  std::vector<Block> blocks;
  mutable std::mutex mutex;
  std::size_t used = 0, peak = 0;
  std::size_t budget = 0;
  bool closed = false;
};
WbppCalibrationWorkspace::WbppCalibrationWorkspace(std::shared_ptr<WbppDeviceTensor> anchor,std::size_t budget)
    : impl_(std::make_unique<Impl>()) {
  if (!anchor) throw std::invalid_argument("calibration workspace requires a job tensor anchor");
  if(!budget)throw std::invalid_argument("calibration workspace budget must be positive");
  impl_->budget=budget;impl_->device=anchor->device_id();WbppCudaDeviceGuard guard(impl_->device);
  // Retain the accounting domain without secretly pinning a full source image.
  impl_->anchor=anchor->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,{1}),nullptr);
  impl_->anchor->publish(nullptr);
}
WbppCalibrationWorkspace::~WbppCalibrationWorkspace() { try { close(); } catch (...) {} }
std::unique_lock<std::mutex> WbppCalibrationWorkspace::acquire() {
  std::unique_lock<std::mutex> result(impl_->mutex);
  if (impl_->closed) throw std::runtime_error("calibration workspace is closed");
  return result;
}
char* WbppCalibrationWorkspace::allocate(std::size_t bytes) {
  if (!bytes) return nullptr;
  if (impl_->closed || bytes > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
    throw std::runtime_error("invalid calibration workspace allocation");
  auto selected = impl_->blocks.end();
  for (auto b=impl_->blocks.begin(); b!=impl_->blocks.end(); ++b)
    if (!b->used && b->bytes>=bytes && (selected==impl_->blocks.end() || b->bytes<selected->bytes)) selected=b;
  if (selected==impl_->blocks.end()) {
    std::size_t reserved=1;for(const auto& b:impl_->blocks)reserved+=b.bytes;
    if(bytes>impl_->budget || reserved>impl_->budget-bytes){
      for(auto& b:impl_->blocks)if(!b.used&&!b.tensor->published())b.tensor->publish(nullptr);
      impl_->blocks.erase(std::remove_if(impl_->blocks.begin(),impl_->blocks.end(),
          [](const Impl::Block& b){return !b.used;}),impl_->blocks.end());
      reserved=1;for(const auto& b:impl_->blocks)reserved+=b.bytes;
      if(bytes>impl_->budget || reserved>impl_->budget-bytes)
        throw std::runtime_error("calibration workspace budget exceeded");
    }
    auto tensor=impl_->anchor->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,
        {static_cast<std::int64_t>(bytes)}),nullptr);
    auto* pointer=static_cast<char*>(tensor->mutable_data(nullptr));
    impl_->blocks.push_back({std::move(tensor),pointer,bytes,false}); selected=impl_->blocks.end()-1;
  }
  selected->used=true; impl_->used+=selected->bytes; impl_->peak=std::max(impl_->peak,impl_->used);
  return selected->pointer;
}
void WbppCalibrationWorkspace::deallocate(char* pointer,std::size_t) noexcept {
  if (!pointer) return;
  for(auto& b:impl_->blocks) if(b.pointer==pointer && b.used){b.used=false;impl_->used-=b.bytes;return;}
}
std::size_t WbppCalibrationWorkspace::reserved_bytes() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);std::size_t n=impl_->anchor?1:0;for(const auto& b:impl_->blocks)n+=b.bytes;return n;
}
std::size_t WbppCalibrationWorkspace::peak_used_bytes() const {
  std::lock_guard<std::mutex> lock(impl_->mutex);return impl_->peak;
}
std::size_t WbppCalibrationWorkspace::budget_bytes() const {return impl_->budget;}
int WbppCalibrationWorkspace::device_id() const { return impl_->device; }
bool WbppCalibrationWorkspace::shares_domain(const WbppDeviceTensor& tensor) const {
  std::lock_guard<std::mutex> lock(impl_->mutex);
  return impl_->anchor && impl_->anchor->shares_accounting_domain(tensor);
}
void WbppCalibrationWorkspace::record_transfer(std::size_t h,std::size_t d,std::size_t copy) const {
  if(impl_->anchor)impl_->anchor->record_transfer_bytes(h,d,copy);
}
void WbppCalibrationWorkspace::trim() {
  auto lock=acquire();WbppCudaDeviceGuard guard(device_id());
  for(auto& b:impl_->blocks) if(!b.used && !b.tensor->published())b.tensor->publish(nullptr);
  impl_->blocks.erase(std::remove_if(impl_->blocks.begin(),impl_->blocks.end(),
      [](const Impl::Block& b){return !b.used;}),impl_->blocks.end());
}
void WbppCalibrationWorkspace::close() {
  std::lock_guard<std::mutex> lock(impl_->mutex);if(impl_->closed)return;
  WbppCudaDeviceGuard guard(device_id());
  if(impl_->used)throw std::runtime_error("calibration workspace still has active scratch");
  for(auto& b:impl_->blocks)if(!b.tensor->published())b.tensor->publish(nullptr);
  impl_->blocks.clear();impl_->anchor.reset();impl_->closed=true;
}

namespace glass_wbpp {
namespace {
template<class T>T* ptr(thrust::device_vector<T>& v){return thrust::raw_pointer_cast(v.data());}
template<class T>class Scratch {
  std::shared_ptr<WbppCalibrationWorkspace> workspace_;T* pointer_;std::size_t size_;
 public:
  Scratch(const std::shared_ptr<WbppCalibrationWorkspace>& workspace,std::size_t count,bool zero=false)
      :workspace_(workspace),pointer_(reinterpret_cast<T*>(workspace->allocate(count*sizeof(T)))),size_(count){
    if(zero&&count)cudaMemset(pointer_,0,count*sizeof(T));
  }
  ~Scratch(){workspace_->deallocate(reinterpret_cast<char*>(pointer_),size_*sizeof(T));}
  T* data()const{return pointer_;}
  auto begin()const{return thrust::device_pointer_cast(pointer_);}
  auto end()const{return begin()+size_;}
};
void checked(cudaError_t s,const char* op){if(s!=cudaSuccess)throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(s));}
__global__ void decode_u16(const std::uint16_t* input,float* output,std::size_t n){
  const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n)output[i]=__double2float_rn(double(input[i])/65535.0);
}
void read_device_scalars(void* host,const void* device,std::size_t bytes,const char* label,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace){
  checked(cudaMemcpyAsync(host,device,bytes,cudaMemcpyDeviceToHost,nullptr),label);
  workspace->record_transfer(0,bytes,0);
  checked(cudaStreamSynchronize(nullptr),label);
}
__global__ void subtract_pedestal(float* image,std::size_t n,float pedestal,unsigned int* invalid){
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n){float v=image[i];if(!isfinite(v))atomicAdd(invalid,1U);v=__fsub_rn(v,pedestal);image[i]=v;if(!isfinite(v))atomicAdd(invalid,1U);}
}
__global__ void rectangle_samples(const float* image,float* samples,int w,CalibrationRect r){
  const int rw=r.x1-r.x0;const std::size_t n=static_cast<std::size_t>(rw)*(r.y1-r.y0);
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n)samples[i]=image[static_cast<std::size_t>(r.y0+i/rw)*w+r.x0+i%rw];
}
struct Included {__device__ bool operator()(float v)const{return v>float(0.00002)&&v<float(0.99998);}};
__global__ void add_median(float* level,const float* samples,std::size_t n){
  const double med=n? (n&1?double(samples[n/2]):(double(samples[n/2-1])+double(samples[n/2]))*0.5):0.0;
  *level=__double2float_rn(double(*level)+med);
}
__global__ void divide_level(float* level,int n){*level=__fdiv_rn(*level,float(n));}
__global__ void subtract_region(float* image,int w,CalibrationRect r,const float* level){
  const int rw=r.x1-r.x0;const std::size_t n=static_cast<std::size_t>(rw)*(r.y1-r.y0);
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n && *level!=0){const std::size_t j=static_cast<std::size_t>(r.y0+i/rw)*w+r.x0+i%rw;image[j]=__fsub_rn(image[j],*level);}
}
__global__ void crop_image(const float* image,float* output,int w,int h,int channels,CalibrationRect r){
  const int rw=r.x1-r.x0,rh=r.y1-r.y0;const std::size_t n=static_cast<std::size_t>(rw)*rh;
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n*channels){const std::size_t local=i%n;output[i]=image[(i/n)*w*h+static_cast<std::size_t>(r.y0+local/rw)*w+r.x0+local%rw];}
}
bool equal(CalibrationRect a,CalibrationRect b){return a.x0==b.x0&&a.x1==b.x1&&a.y0==b.y0&&a.y1==b.y1;}

struct SelectColor {const int* pattern;int width,side,color;__device__ bool operator()(std::size_t i)const{
  return pattern[(i/width%side)*side+(i%width%side)]==color;}};
struct FlatSum {const float* sorted;std::size_t lo,hi;__device__ double operator()(float x)const{
  return x>=sorted[lo]&&x<=sorted[hi]?double(x):0.0;}};
__device__ float reciprocal_model(float value){
  const unsigned int bits=__float_as_uint(value),ex=(bits>>23)&255,bin=(bits&0x7fffffU)>>12;
  const unsigned int divisor=4097U+2U*bin,q=(33554432U+divisor/2U)/divisor;
  const float seed=__uint_as_float(((253U-ex)<<23)|((q-4096U)<<11));
  return __fmaf_rn(-__fmul_rn(seed,seed),value,__fadd_rn(seed,seed));
}
__global__ void normalize_flat_samples(float* values,std::size_t n,int w,const int* pattern,
                                      int side,int color,double scale){
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=n)return;
  if(pattern){if(pattern[(i/w%side)*side+(i%w%side)]==color)values[i]=__double2float_rn(double(values[i])/scale);}
  else {const float s=__double2float_rn(scale);const float r=i<(n/16)*16?reciprocal_model(s):__fdiv_rn(1.0f,s);values[i]=__fmul_rn(values[i],r);}
}
__global__ void prepared_samples(float* target,std::size_t n,int channels,const float* bias,int nb,
                                 const float* dark,int nd,const float* flat,int nf,const float* factors){
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=n*channels)return;const int ch=int(i/n);const std::size_t p=i%n;
  float v=target[i],b=bias?bias[std::size_t(min(ch,nb-1))*n+p]:0,
    d=dark?dark[std::size_t(min(ch,nd-1))*n+p]:0,k=factors[ch];
  if(flat){if(bias)v=__fsub_rn(v,b);if(dark)v=k==1?__fsub_rn(v,d):__fmaf_rn(-k,d,v);
    v=__fdiv_rn(v,fmaxf(flat[std::size_t(min(ch,nf-1))*n+p],1e-15f));}
  else if(bias&&dark)v=__fsub_rn(v,k==1?__fadd_rn(b,d):__fmaf_rn(k,d,b));
  else if(bias)v=__fsub_rn(v,b);
  else if(dark)v=k==1?__fsub_rn(v,d):__fmaf_rn(-k,d,v);
  target[i]=v;
}
struct TailSample {__device__ bool operator()(float x)const{return x<2.0f*1.1920928955078125e-7f;}};
struct FinalStats {int pedestal;unsigned long long low,high;};
__global__ void choose_pedestal(FinalStats* state,const float* tail,std::size_t count,std::size_t rank,bool automatic,int literal){
  int p=literal;if(automatic){p=0;if(rank&&count>=rank){float x=__fmul_rn(fabsf(tail[rank-1]),65535.0f);
    p=x>=2147483648.0f?1:x>=1000.0f?1000:max(1,__float2int_rn(x));}}
  state->pedestal=p;state->low=state->high=0;
}
__global__ void finish_samples(float* image,std::size_t n,FinalStats* state){
  const std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n){const float v=__fadd_rn(image[i],float(double(state->pedestal)/65535.0));
    if(v<0)atomicAdd(&state->low,1ULL);if(v>1)atomicAdd(&state->high,1ULL);image[i]=fminf(1.0f,fmaxf(0.0f,v));}
}
void validate_device(thrust::device_vector<float>& image){
  thrust::device_vector<unsigned int> bad(1,0);const auto n=image.size();
  subtract_pedestal<<<static_cast<unsigned>((n+255)/256),256>>>(ptr(image),n,0,ptr(bad));
  unsigned int invalid=0;checked(cudaMemcpy(&invalid,ptr(bad),sizeof(invalid),cudaMemcpyDeviceToHost),"calibration extension validation");
  if(invalid)throw std::invalid_argument("nonfinite calibration samples");
}
__global__ void validate_const_samples(const float* image,std::size_t n,unsigned int* invalid){
  const std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n&&!isfinite(image[i]))atomicAdd(invalid,1U);
}
void validate_const(const float* image,std::size_t n,const std::shared_ptr<WbppCalibrationWorkspace>& workspace){
  Scratch<unsigned int> bad(workspace,1,true);
  validate_const_samples<<<static_cast<unsigned>((n+255)/256),256>>>(image,n,bad.data());
  unsigned int count=0;read_device_scalars(&count,bad.data(),sizeof(count),"calibration device validation",workspace);
  if(count)throw std::invalid_argument("nonfinite calibration samples");
}
}
void calibration_decode_u16_device(const std::uint16_t* input,float* output,std::size_t samples){
  decode_u16<<<static_cast<unsigned>((samples+255)/256),256>>>(input,output,samples);
  checked(cudaGetLastError(),"calibration uint16 normalization");
}
OverscanResult overscan_cuda(const float* input,int width,int height,int channels,
                            const std::vector<OverscanRegion>& regions,
                            CalibrationRect crop,double pedestal){
  const std::size_t plane=static_cast<std::size_t>(width)*height,n=plane*channels;
  std::vector<std::vector<OverscanRegion>> groups;
  for(const auto& r:regions){auto g=std::find_if(groups.begin(),groups.end(),[&](const auto& v){return equal(v[0].target,r.target);});
    if(g==groups.end())groups.push_back({r});else g->push_back(r);}
  thrust::device_vector<float> image(n),levels(groups.size()*channels);
  thrust::device_vector<unsigned int> invalid(1,0);
  checked(cudaMemcpy(ptr(image),input,n*sizeof(float),cudaMemcpyHostToDevice),"overscan upload");
  subtract_pedestal<<<static_cast<unsigned>((n+255)/256),256>>>(ptr(image),n,float(pedestal/65535.0),ptr(invalid));
  unsigned int bad=0;checked(cudaMemcpy(&bad,ptr(invalid),sizeof(bad),cudaMemcpyDeviceToHost),"overscan validation");
  if(bad)throw std::invalid_argument("nonfinite overscan samples");
  for(std::size_t gi=0;gi<groups.size();++gi)for(int ch=0;ch<channels;++ch){
    const auto& group=groups[gi];float* data=ptr(image)+ch*plane;float* level=ptr(levels)+gi*channels+ch;
    for(const auto& r:group){
      const std::size_t count=static_cast<std::size_t>(r.source.x1-r.source.x0)*(r.source.y1-r.source.y0);
      thrust::device_vector<float> samples(count),selected(count);
      rectangle_samples<<<static_cast<unsigned>((count+255)/256),256>>>(data,ptr(samples),width,r.source);
      const auto end=thrust::copy_if(samples.begin(),samples.end(),selected.begin(),Included{});
      const std::size_t valid=static_cast<std::size_t>(end-selected.begin());thrust::sort(selected.begin(),end);
      add_median<<<1,1>>>(level,ptr(selected),valid);
    }
    divide_level<<<1,1>>>(level,static_cast<int>(group.size()));
    const auto tr=group[0].target;const std::size_t count=static_cast<std::size_t>(tr.x1-tr.x0)*(tr.y1-tr.y0);
    subtract_region<<<static_cast<unsigned>((count+255)/256),256>>>(data,width,tr,level);
  }
  OverscanResult out;out.width=crop.x1-crop.x0;out.height=crop.y1-crop.y0;out.channels=channels;
  const std::size_t count=static_cast<std::size_t>(out.width)*out.height*channels;
  thrust::device_vector<float> output(count);crop_image<<<static_cast<unsigned>((count+255)/256),256>>>(ptr(image),ptr(output),width,height,channels,crop);
  checked(cudaGetLastError(),"overscan processing");out.pixels.resize(count);out.levels.resize(groups.size()*channels);
  checked(cudaMemcpy(out.pixels.data(),ptr(output),count*sizeof(float),cudaMemcpyDeviceToHost),"overscan crop download");
  if(!out.levels.empty())checked(cudaMemcpy(out.levels.data(),ptr(levels),out.levels.size()*sizeof(float),cudaMemcpyDeviceToHost),"overscan statistics download");return out;
}
FlatNormalizationResult normalize_flat_cuda(const float* input,int width,int height,int channels,
                                            double clipping,const std::vector<int>& cfa_pattern){
  const std::size_t n=static_cast<std::size_t>(width)*height,total=n*channels;
  thrust::device_vector<float> flat(total),selected(n),ordered(n);
  checked(cudaMemcpy(ptr(flat),input,total*sizeof(float),cudaMemcpyHostToDevice),"flat upload");validate_device(flat);
  thrust::device_vector<int> pattern(cfa_pattern);const bool cfa=!cfa_pattern.empty();
  const int side=cfa?int(std::sqrt(double(cfa_pattern.size()))):0,count=cfa?3:channels;
  FlatNormalizationResult result;result.scales.reserve(count);
  for(int c=0;c<count;++c){
    auto begin=flat.begin()+(cfa?0:std::size_t(c)*n);std::size_t size=n;
    if(cfa){const auto positions=thrust::make_counting_iterator<std::size_t>(0);
      const auto end=thrust::copy_if(begin,begin+n,positions,selected.begin(),SelectColor{ptr(pattern),width,side,c});size=end-selected.begin();}
    else thrust::copy(begin,begin+n,selected.begin());
    const std::size_t trim=std::max<std::size_t>(1,std::size_t(float(size)*float(clipping)));
    if(size<=2*trim)throw std::invalid_argument("too few flat samples for trimming");
    thrust::copy(selected.begin(),selected.begin()+size,ordered.begin());thrust::sort(ordered.begin(),ordered.begin()+size);
    const double sum=thrust::transform_reduce(selected.begin(),selected.begin()+size,FlatSum{ptr(ordered),trim,size-trim-1},0.0,cuda::std::plus<double>());
    const double scale=sum/double(size-2*trim);
    if(!std::isfinite(scale)||scale<=2.2204460492503131e-16)throw std::invalid_argument("flat scale is insignificant or nonpositive");
    if(!cfa){const float sf=float(scale);unsigned int bits=0;std::memcpy(&bits,&sf,sizeof(bits));
      const auto ex=(bits>>23)&255;if(!ex||ex>=190)throw std::invalid_argument("flat scale outside validated reciprocal range");}
    result.scales.push_back(scale);
    normalize_flat_samples<<<static_cast<unsigned>((n+255)/256),256>>>(ptr(flat)+(cfa?0:std::size_t(c)*n),n,width,cfa?ptr(pattern):nullptr,side,c,scale);
  }
  checked(cudaGetLastError(),"flat normalization");result.pixels.resize(total);
  checked(cudaMemcpy(result.pixels.data(),ptr(flat),total*sizeof(float),cudaMemcpyDeviceToHost),"normalized flat download");return result;
}
std::vector<float> calibrate_prepared_cuda(const float* target,int width,int height,int channels,
    const float* bias,int bias_channels,const float* dark,int dark_channels,
    const float* normalized_flat,int flat_channels,const std::vector<float>& factors){
  const std::size_t n=static_cast<std::size_t>(width)*height,total=n*channels;
  thrust::device_vector<float> image(total),b(bias?n*bias_channels:0),d(dark?n*dark_channels:0),f(normalized_flat?n*flat_channels:0),k(factors);
  checked(cudaMemcpy(ptr(image),target,total*sizeof(float),cudaMemcpyHostToDevice),"prepared target upload");validate_device(image);
  for(auto pair:{std::make_pair(&b,bias),std::make_pair(&d,dark),std::make_pair(&f,normalized_flat)})if(pair.second){
    checked(cudaMemcpy(ptr(*pair.first),pair.second,pair.first->size()*sizeof(float),cudaMemcpyHostToDevice),"prepared master upload");validate_device(*pair.first);}
  prepared_samples<<<static_cast<unsigned>((total+255)/256),256>>>(ptr(image),n,channels,bias?ptr(b):nullptr,bias_channels,dark?ptr(d):nullptr,dark_channels,normalized_flat?ptr(f):nullptr,flat_channels,ptr(k));
  checked(cudaGetLastError(),"prepared calibration");validate_device(image);std::vector<float> result(total);
  checked(cudaMemcpy(result.data(),ptr(image),total*sizeof(float),cudaMemcpyDeviceToHost),"prepared calibration download");return result;
}
FinalizedCalibration finish_calibration_cuda(const float* input,int width,int height,int channels,
                                            bool automatic,int literal,double limit){
  const std::size_t n=static_cast<std::size_t>(width)*height,total=n*channels;
  thrust::device_vector<float> image(total),tail(automatic?total:0);thrust::device_vector<FinalStats> state(1);
  checked(cudaMemcpy(ptr(image),input,total*sizeof(float),cudaMemcpyHostToDevice),"finalization upload");validate_device(image);
  const std::size_t rank=std::size_t(double(float(limit))*n);std::size_t count=0;
  if(automatic){const auto end=thrust::copy_if(image.begin(),image.end(),tail.begin(),TailSample{});count=end-tail.begin();
    if(count&&!rank)throw std::invalid_argument("auto pedestal tail rank is zero; native behavior is unsupported");
    if(rank&&count>=rank)thrust::sort(tail.begin(),end);}
  choose_pedestal<<<1,1>>>(ptr(state),ptr(tail),count,rank,automatic,literal);
  finish_samples<<<static_cast<unsigned>((total+255)/256),256>>>(ptr(image),total,ptr(state));checked(cudaGetLastError(),"calibration finalization");
  FinalStats stats{};checked(cudaMemcpy(&stats,ptr(state),sizeof(stats),cudaMemcpyDeviceToHost),"finalized counters");
  FinalizedCalibration out;out.pixels.resize(total);out.pedestal=stats.pedestal;out.low=stats.low;out.high=stats.high;out.tail=count;
  checked(cudaMemcpy(out.pixels.data(),ptr(image),total*sizeof(float),cudaMemcpyDeviceToHost),"finalized output");return out;
}

std::vector<float> overscan_device(const float* input,float* output,int width,int height,int channels,
    const std::vector<OverscanRegion>& regions,CalibrationRect crop,double pedestal,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace){
  auto lock=workspace->acquire();WbppCudaDeviceGuard guard(workspace->device_id());
  WbppCalibrationAllocator allocator{workspace};auto policy=thrust::cuda::par(allocator).on(nullptr);
  const std::size_t plane=std::size_t(width)*height,n=plane*channels;
  std::vector<std::vector<OverscanRegion>> groups;
  for(const auto& r:regions){auto g=std::find_if(groups.begin(),groups.end(),[&](const auto& v){return equal(v[0].target,r.target);});
    if(g==groups.end())groups.push_back({r});else g->push_back(r);}
  Scratch<float> image(workspace,n),levels(workspace,groups.size()*channels,true);
  Scratch<unsigned int> invalid(workspace,1,true);
  checked(cudaMemcpyAsync(image.data(),input,n*sizeof(float),cudaMemcpyDeviceToDevice,nullptr),"device overscan source copy");
  workspace->record_transfer(0,0,n*sizeof(float));
  subtract_pedestal<<<static_cast<unsigned>((n+255)/256),256>>>(image.data(),n,float(pedestal/65535.0),invalid.data());
  unsigned int bad=0;read_device_scalars(&bad,invalid.data(),sizeof(bad),"device overscan validation",workspace);
  if(bad)throw std::invalid_argument("nonfinite overscan samples");
  for(std::size_t gi=0;gi<groups.size();++gi)for(int ch=0;ch<channels;++ch){
    const auto& group=groups[gi];float* data=image.data()+ch*plane;float* level=levels.data()+gi*channels+ch;
    for(const auto& r:group){
      const std::size_t count=std::size_t(r.source.x1-r.source.x0)*(r.source.y1-r.source.y0);
      Scratch<float> samples(workspace,count),selected(workspace,count);
      rectangle_samples<<<static_cast<unsigned>((count+255)/256),256>>>(data,samples.data(),width,r.source);
      const auto end=thrust::copy_if(policy,samples.begin(),samples.end(),selected.begin(),Included{});
      const std::size_t valid=end-selected.begin();thrust::sort(policy,selected.begin(),end);
      add_median<<<1,1>>>(level,selected.data(),valid);
    }
    divide_level<<<1,1>>>(level,static_cast<int>(group.size()));
    const auto tr=group[0].target;const std::size_t count=std::size_t(tr.x1-tr.x0)*(tr.y1-tr.y0);
    subtract_region<<<static_cast<unsigned>((count+255)/256),256>>>(data,width,tr,level);
  }
  const std::size_t count=std::size_t(crop.x1-crop.x0)*(crop.y1-crop.y0)*channels;
  crop_image<<<static_cast<unsigned>((count+255)/256),256>>>(image.data(),output,width,height,channels,crop);
  checked(cudaGetLastError(),"device overscan processing");
  std::vector<float> out(groups.size()*channels);
  if(!out.empty())read_device_scalars(out.data(),levels.data(),out.size()*sizeof(float),"device overscan levels",workspace);
  return out;
}
std::vector<double> normalize_flat_device(const float* input,float* output,int width,int height,int channels,
    double clipping,const std::vector<int>& cfa_pattern,const std::shared_ptr<WbppCalibrationWorkspace>& workspace){
  auto lock=workspace->acquire();WbppCudaDeviceGuard guard(workspace->device_id());
  WbppCalibrationAllocator allocator{workspace};auto policy=thrust::cuda::par(allocator).on(nullptr);
  const std::size_t n=std::size_t(width)*height,total=n*channels;
  checked(cudaMemcpyAsync(output,input,total*sizeof(float),cudaMemcpyDeviceToDevice,nullptr),"device flat copy");
  workspace->record_transfer(0,0,total*sizeof(float));
  validate_const(output,total,workspace);
  Scratch<float> selected(workspace,n),ordered(workspace,n);Scratch<int> pattern(workspace,cfa_pattern.size());
  if(!cfa_pattern.empty()){checked(cudaMemcpyAsync(pattern.data(),cfa_pattern.data(),cfa_pattern.size()*sizeof(int),cudaMemcpyHostToDevice,nullptr),"device CFA controls");workspace->record_transfer(cfa_pattern.size()*sizeof(int),0,0);}
  const bool cfa=!cfa_pattern.empty();const int side=cfa?int(std::sqrt(double(cfa_pattern.size()))):0,count=cfa?3:channels;
  std::vector<double> scales;scales.reserve(count);
  for(int c=0;c<count;++c){
    auto begin=thrust::device_pointer_cast(output)+(cfa?0:std::size_t(c)*n);std::size_t size=n;
    if(cfa){const auto positions=thrust::make_counting_iterator<std::size_t>(0);
      const auto end=thrust::copy_if(policy,begin,begin+n,positions,selected.begin(),SelectColor{pattern.data(),width,side,c});size=end-selected.begin();}
    else thrust::copy(policy,begin,begin+n,selected.begin());
    const std::size_t trim=std::max<std::size_t>(1,std::size_t(float(size)*float(clipping)));
    if(size<=2*trim)throw std::invalid_argument("too few flat samples for trimming");
    thrust::copy(policy,selected.begin(),selected.begin()+size,ordered.begin());thrust::sort(policy,ordered.begin(),ordered.begin()+size);
    const double sum=thrust::transform_reduce(policy,selected.begin(),selected.begin()+size,FlatSum{ordered.data(),trim,size-trim-1},0.0,cuda::std::plus<double>());
    const double scale=sum/double(size-2*trim);
    if(!std::isfinite(scale)||scale<=2.2204460492503131e-16)throw std::invalid_argument("flat scale is insignificant or nonpositive");
    if(!cfa){const float sf=float(scale);unsigned int bits=0;std::memcpy(&bits,&sf,sizeof(bits));
      const auto ex=(bits>>23)&255;if(!ex||ex>=190)throw std::invalid_argument("flat scale outside validated reciprocal range");}
    scales.push_back(scale);
    normalize_flat_samples<<<static_cast<unsigned>((n+255)/256),256>>>(output+(cfa?0:std::size_t(c)*n),n,width,cfa?pattern.data():nullptr,side,c,scale);
  }
  checked(cudaGetLastError(),"device flat normalization");return scales;
}
void calibrate_prepared_device(const float* target,float* output,int width,int height,int channels,
    const float* bias,int bias_channels,const float* dark,int dark_channels,
    const float* normalized_flat,int flat_channels,const std::vector<float>& factors,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace){
  auto lock=workspace->acquire();WbppCudaDeviceGuard guard(workspace->device_id());
  const std::size_t n=std::size_t(width)*height,total=n*channels;
  validate_const(target,total,workspace);
  for(auto pair:{std::make_pair(bias,bias_channels),std::make_pair(dark,dark_channels),std::make_pair(normalized_flat,flat_channels)})
    if(pair.first)validate_const(pair.first,n*pair.second,workspace);
  checked(cudaMemcpyAsync(output,target,total*sizeof(float),cudaMemcpyDeviceToDevice,nullptr),"device calibration source copy");
  workspace->record_transfer(0,0,total*sizeof(float));
  Scratch<float> k(workspace,factors.size());checked(cudaMemcpyAsync(k.data(),factors.data(),factors.size()*sizeof(float),cudaMemcpyHostToDevice,nullptr),"device calibration factors");
  workspace->record_transfer(factors.size()*sizeof(float),0,0);
  prepared_samples<<<static_cast<unsigned>((total+255)/256),256>>>(output,n,channels,bias,bias_channels,dark,dark_channels,normalized_flat,flat_channels,k.data());
  checked(cudaGetLastError(),"device prepared calibration");validate_const(output,total,workspace);
}
FinalizedCalibration finish_calibration_device(const float* input,float* output,int width,int height,int channels,
    bool automatic,int literal,double limit,const std::shared_ptr<WbppCalibrationWorkspace>& workspace){
  auto lock=workspace->acquire();WbppCudaDeviceGuard guard(workspace->device_id());
  WbppCalibrationAllocator allocator{workspace};auto policy=thrust::cuda::par(allocator).on(nullptr);
  const std::size_t n=std::size_t(width)*height,total=n*channels;
  checked(cudaMemcpyAsync(output,input,total*sizeof(float),cudaMemcpyDeviceToDevice,nullptr),"device finalization copy");
  workspace->record_transfer(0,0,total*sizeof(float));
  validate_const(output,total,workspace);Scratch<float> tail(workspace,automatic?total:0);Scratch<FinalStats> state(workspace,1);
  const std::size_t rank=std::size_t(double(float(limit))*n);std::size_t count=0;
  if(automatic){auto begin=thrust::device_pointer_cast(output);const auto end=thrust::copy_if(policy,begin,begin+total,tail.begin(),TailSample{});count=end-tail.begin();
    if(count&&!rank)throw std::invalid_argument("auto pedestal tail rank is zero; native behavior is unsupported");
    if(rank&&count>=rank)thrust::sort(policy,tail.begin(),end);}
  choose_pedestal<<<1,1>>>(state.data(),tail.data(),count,rank,automatic,literal);
  finish_samples<<<static_cast<unsigned>((total+255)/256),256>>>(output,total,state.data());checked(cudaGetLastError(),"device finalization");
  FinalStats stats{};read_device_scalars(&stats,state.data(),sizeof(stats),"device finalization counters",workspace);
  FinalizedCalibration out;out.pedestal=stats.pedestal;out.low=stats.low;out.high=stats.high;out.tail=count;return out;
}
}
