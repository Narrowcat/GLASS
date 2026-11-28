#pragma once
// Opt-in measurement-only count LUT. No image storage is retained.
#include "wbpp_device_tensor.hpp"
#include "wbpp_ln_estimator.hpp"
#include <mutex>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <limits>

struct WbppMeasurementRcrLutView {
  const double* values=nullptr;
  const std::uint64_t* offsets=nullptr;
  int max_count=0;
};
struct WbppMeasurementRcrBatchTask {
  const double* values; int n; double threshold; int large_sample;
  double* scratch; unsigned char* take; GlassLNRobustResult* output;
  int* selection_left=nullptr; int* selection_right=nullptr;
};
inline std::vector<std::uint64_t> glass_wbpp_measurement_rcr_offsets(int max_count){
  if(max_count<12||max_count>8192)throw std::invalid_argument("RCR LUT max_count must be in [12,8192]");
  std::vector<std::uint64_t> offsets(std::size_t(max_count)+2,0);
  for(int n=12;n<=max_count;++n)
    offsets[std::size_t(n)+1]=offsets[n]+static_cast<int>(0.683*n+0.317);
  return offsets;
}
// Exact owned buffers before opaque Thrust temporary allocations. The actual
// Thrust peak is reported and rejected against the explicit operation cap.
inline std::size_t glass_wbpp_measurement_rcr_fixed_workspace_bytes(std::size_t n){
  constexpr std::size_t constant=48+3*sizeof(GlassLNRobustResult)+3*sizeof(WbppMeasurementRcrBatchTask);
  if(n>(std::numeric_limits<std::size_t>::max()-constant)/143)
    throw std::overflow_error("RCR triplet workspace overflow");
  return 143*n+constant;
}
void glass_wbpp_measurement_rcr_generate(double*,const std::uint64_t*,int);
void glass_wbpp_measurement_rcr_quantile_probe(const WbppMeasurementRcrLutView&,int,double*,double*);
void glass_wbpp_measurement_robust_triplet(double*,int*,int,double*,
    const WbppMeasurementRcrLutView&,GlassLNRobustResult*,bool*);
void glass_wbpp_measurement_robust_batch(double*,int*,const std::vector<int>&,double*,
    const WbppMeasurementRcrLutView&,GlassLNRobustResult*,unsigned char*);

class WbppMeasurementRcrContext {
public:
  explicit WbppMeasurementRcrContext(const WbppDeviceTensor& anchor,int max_count)
      : max_count_(max_count),device_id_(anchor.device_id()){
    auto offsets=glass_wbpp_measurement_rcr_offsets(max_count);
    int active=-1;check(cudaGetDevice(&active));
    if(active!=device_id_)throw std::invalid_argument("RCR context anchor belongs to a different active GPU");
    quantiles_=anchor.allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::F64,
        {std::int64_t(offsets.back())}),nullptr);
    offsets_=anchor.allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U64,
        {std::int64_t(offsets.size())}),nullptr);
    // Only 64 KiB of caller-owned host metadata is staged. No full pinned LUT.
    check(cudaMemcpyAsync(offsets_->mutable_data(nullptr),offsets.data(),
        offsets.size()*sizeof(std::uint64_t),cudaMemcpyHostToDevice,nullptr));
    offsets_->record_transfer_bytes(offsets.size()*sizeof(std::uint64_t),0,0);
    check(cudaStreamSynchronize(nullptr)); // CPU offsets can now be destroyed.
    offsets_->publish(nullptr);
    auto source=offsets_->read(nullptr);
    glass_wbpp_measurement_rcr_generate(static_cast<double*>(quantiles_->mutable_data(nullptr)),
        static_cast<const std::uint64_t*>(source.data()),max_count_);
    quantiles_->publish(nullptr); // LUT generation can remain in flight.
  }
  ~WbppMeasurementRcrContext(){try{close();}catch(...){}}
  WbppMeasurementRcrContext(const WbppMeasurementRcrContext&)=delete;
  WbppMeasurementRcrContext& operator=(const WbppMeasurementRcrContext&)=delete;
  int max_count()const noexcept{return max_count_;}
  int device_id()const noexcept{return device_id_;}
  std::unique_lock<std::mutex> lock(const WbppDeviceTensor& anchor){
    std::unique_lock<std::mutex> guard(mutex_);
    if(closed_)throw std::runtime_error("RCR context is closed");
    if(anchor.device_id()!=device_id_||!quantiles_->shares_accounting_domain(anchor))
      throw std::invalid_argument("RCR context and anchor must share GPU and job accounting domain");
    int active=-1;check(cudaGetDevice(&active));
    if(active!=device_id_)throw std::invalid_argument("RCR context belongs to a different active GPU");
    return guard;
  }
  std::vector<std::shared_ptr<WbppDeviceTensor>> device_tensors()const{
    std::lock_guard<std::mutex> guard(mutex_);
    if(closed_)return {};return {quantiles_,offsets_};
  }
  bool closed()const{std::lock_guard<std::mutex> guard(mutex_);return closed_;}
  void synchronize()const{
    std::lock_guard<std::mutex> guard(mutex_);
    if(closed_)return;quantiles_->synchronize();offsets_->synchronize();
  }
  void close(){
    std::lock_guard<std::mutex> guard(mutex_);
    if(closed_)return;
    // Each tensor waits for its producer AND every recorded/active consumer.
    // Their owners may outlive this context; close never invalidates a tensor.
    quantiles_->synchronize();offsets_->synchronize();
    quantiles_.reset();offsets_.reset();closed_=true;
  }
  // Call only while holding lock(anchor). These are LUTs, never input images.
  const WbppDeviceTensor& quantiles()const{return *quantiles_;}
  const WbppDeviceTensor& offsets()const{return *offsets_;}
private:
  static void check(cudaError_t status){if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));}
  const int max_count_,device_id_;
  mutable std::mutex mutex_;
  bool closed_=false;
  std::shared_ptr<WbppDeviceTensor> quantiles_,offsets_;
};
