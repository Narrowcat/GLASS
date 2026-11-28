#pragma once
// Included only after the serial robust helpers in LN's private namespace.
// This is a measurement-only alternative, not the general LN/II default.
#include "wbpp_measurement_rcr_selection.cuh"
namespace measurement_rcr_cooperative {
constexpr int threads = 128;
constexpr int maximum_count = 8192;
constexpr int retry_serial_status = 4;
struct RobustState { double location,scale;int begin,end,iterations,status; };
struct State {
  exact_rcr_select::State selection;
  int *selection_left, *selection_right;
  RobustState robust;
  double a, b, denominator, slope_variance, step_scale;
  double first, second, ffirst, fsecond, step, derivative, result;
  double stage_terms[threads];
  unsigned char stage_take[threads];
  int unsafe, loop, action, count, fit_count;
};
__device__ void store_result(const State& state,GlassLNRobustResult* output) {
  GlassLNRobustResult result;
  result.location=state.robust.location;result.scale=state.robust.scale;
  result.begin=state.robust.begin;result.end=state.robust.end;
  result.iterations=state.robust.iterations;result.status=state.robust.status;*output=result;
}

// Only canonical, finite, nonnegative absolute deviations enter this network.
// Equal keys therefore have equal bits; the sorted values are the same values
// as the old heap sort, independent of its permutation among equal keys.
__device__ void sort_deviations(double* values,int count,int padded) {
  for(int span=2;span<=padded;span*=2) {
    for(int distance=span/2;distance;distance/=2) {
      for(int index=threadIdx.x;index<padded;index+=blockDim.x) {
        const int other=index^distance;
        if(other>index) {
          const double a=values[index],b=values[other];
          const bool ascending=(index&span)==0;
          if(ascending?(a>b):(a<b)){values[index]=b;values[other]=a;}
        }
      }
      __syncthreads();
    }
  }
}

__device__ double objective(const double* x,const double* y,int count,double slope,
                            double* work,unsigned char* take,State& state) {
  for(int k=threadIdx.x;k<count;k+=blockDim.x) {
    work[k]=fma(-slope,x[k],y[k]);
    if(!isfinite(work[k]))atomicExch(&state.unsafe,1);
  }
  __syncthreads();
  if(state.unsafe)return CUDART_NAN;
  // Keep the exact original selection/partition sequence, including signed
  // zero behavior of the L1 work vector. Only absolute deviations are sorted.
  if(state.selection_left){
    const double median=exact_rcr_select::median(work,count,state.selection_left,state.selection_right,state.selection);
    if(threadIdx.x==0){state.a=median;state.derivative=0;}
  }else if(threadIdx.x==0){state.a=median_work(work,count);state.derivative=0;}
  __syncthreads();
  for(int k=threadIdx.x;k<count;k+=blockDim.x) {
    double residual=fma(-slope,x[k],y[k]-state.a);
    if(y[k]!=0)residual/=fabs(y[k]);
    if(!isfinite(residual))atomicExch(&state.unsafe,1);
    take[k]=fabs(residual)>2.5e-16;
    work[k]=residual>=0?x[k]:-x[k];
  }
  __syncthreads();
  if(state.unsafe)return CUDART_NAN;
  // Coalesced staging removes serial global-memory latency; thread zero still
  // performs EXACTLY the original k-ordered additions and skips. No reduction
  // tree or reassociation is introduced.
  for(int base=0;base<count;base+=threads) {
    const int k=base+threadIdx.x;
    if(k<count){state.stage_terms[threadIdx.x]=work[k];state.stage_take[threadIdx.x]=take[k];}
    __syncthreads();
    if(threadIdx.x==0)for(int lane=0;lane<min(threads,count-base);++lane)
      if(state.stage_take[lane])state.derivative+=state.stage_terms[lane];
    __syncthreads();
  }
  return state.derivative;
}

__device__ double at_one(const double* x,const double* y,int n,double* work,
                         unsigned char* take,State& state) {
  if(threadIdx.x==0) {
    // Original four-lane sums, pair grouping, tails, and explicit FMAs.
    double sx[4]={},sy[4]={},sxy[4]={},sxx[4]={};int k=0;
    for(;k+4<=n;k+=4)for(int lane=0;lane<4;++lane){
      const double xx=x[k+lane],yy=y[k+lane];sx[lane]+=xx;sy[lane]+=yy;
      sxy[lane]=fma(xx,yy,sxy[lane]);sxx[lane]=fma(xx,xx,sxx[lane]);}
    double px[2]={sx[0]+sx[2],sx[1]+sx[3]},py[2]={sy[0]+sy[2],sy[1]+sy[3]};
    double pxy[2]={sxy[0]+sxy[2],sxy[1]+sxy[3]},pxx[2]={sxx[0]+sxx[2],sxx[1]+sxx[3]};
    if(n-k==3){for(int lane=0;lane<2;++lane){const double xx=x[k+lane],yy=y[k+lane];
      px[lane]+=xx;py[lane]+=yy;pxy[lane]=fma(xx,yy,pxy[lane]);pxx[lane]=fma(xx,xx,pxx[lane]);}k+=2;}
    double sumx=px[0]+px[1],sumy=py[0]+py[1],sumxy=pxy[0]+pxy[1],sumxx=pxx[0]+pxx[1];
    for(;k<n;++k){sumx+=x[k];sumy+=y[k];sumxy+=x[k]*y[k];sumxx=fma(x[k],x[k],sumxx);}
    state.denominator=fma(sumxx,static_cast<double>(n),-(sumx*sumx));
    state.loop=state.denominator>0;
    if(state.loop){
      state.a=fma(-sumx,sumxy,sumxx*sumy)/state.denominator;
      state.b=fma(-sumx,sumy,n*sumxy)/state.denominator;
      double squares[4]={};k=0;
      for(;k+4<=n;k+=4)for(int lane=0;lane<4;++lane){
        const double r=fma(-state.b,x[k+lane],y[k+lane]-state.a);squares[lane]=fma(r,r,squares[lane]);}
      double sq[2]={squares[0]+squares[2],squares[1]+squares[3]};
      if(n-k>=2){for(int lane=0;lane<2;++lane){const double r=fma(-state.b,x[k+lane],y[k+lane]-state.a);sq[lane]=fma(r,r,sq[lane]);}k+=2;}
      double residual_square=sq[0]+sq[1];
      for(;k<n;++k){const double r=fma(-state.b,x[k],y[k]-state.a);residual_square=fma(r,r,residual_square);}
      state.slope_variance=residual_square*(1.0/state.denominator);
      if(!isfinite(state.a)||!isfinite(state.b)||!isfinite(state.slope_variance))state.unsafe=1;
    }
  }
  __syncthreads();
  if(state.unsafe||!state.loop)return CUDART_NAN;
  if(!(state.slope_variance>0))return state.a+state.b;
  if(threadIdx.x==0){state.step_scale=sqrt(state.slope_variance);state.first=state.b;}
  __syncthreads();
  const double ffirst=objective(x,y,n,state.b,work,take,state);
  if(threadIdx.x==0){state.ffirst=ffirst;state.second=state.b+(ffirst>=0?3*state.step_scale:-3*state.step_scale);}
  __syncthreads();
  if(state.unsafe)return CUDART_NAN;
  if(state.second==state.b)return state.a+state.b;
  const double fsecond=objective(x,y,n,state.second,work,take,state);
  if(threadIdx.x==0){state.fsecond=fsecond;state.step=state.second-state.first;}
  __syncthreads();
  if(state.unsafe)return CUDART_NAN;
  for(int expand=0;expand<256;++expand) {
    if(threadIdx.x==0)state.loop=state.ffirst*state.fsecond>0;
    __syncthreads();if(!state.loop)break;
    if(threadIdx.x==0){state.step=(state.second-state.first)*1.6;state.b=state.second+state.step;
      state.first=state.second;state.ffirst=state.fsecond;state.second=state.b;}
    __syncthreads();
    const double derivative=objective(x,y,n,state.b,work,take,state);
    if(threadIdx.x==0)state.fsecond=derivative;
    __syncthreads();if(state.unsafe)return CUDART_NAN;
  }
  // Every thread must leave the bracket expansion before loop is rewritten.
  __syncthreads();
  if(state.ffirst*state.fsecond>0)return CUDART_NAN;
  for(int iteration=0;iteration<256;++iteration) {
    if(threadIdx.x==0){state.loop=fabs(state.step)>state.step_scale*0.01;
      if(state.loop){state.b=fma(state.step,0.5,state.first);state.loop=state.b!=state.first&&state.b!=state.second;}}
    __syncthreads();if(!state.loop)break;
    const double derivative=objective(x,y,n,state.b,work,take,state);
    if(threadIdx.x==0){if(derivative*state.ffirst>=0){state.first=state.b;state.ffirst=derivative;}
      else state.second=state.b;state.step=state.second-state.first;}
    __syncthreads();if(state.unsafe)return CUDART_NAN;
  }
  return state.a+state.b;
}

__device__ double deviation(const double* values,int n,double center,int phase,
                            double* scratch,int original_n,unsigned char* take,State& state,
                            WbppMeasurementRcrLutView table={}) {
  if(n<2)return 0;
  int padded=1;while(padded<n)padded*=2;
  // Padding occupies the unused beginning of the quantile slice while sorting.
  // padded < 2*n, so the original three-n work allocation remains sufficient.
  double* deviations=scratch;double* quantiles=scratch+original_n;double* work=scratch+2*original_n;
  for(int k=threadIdx.x;k<padded;k+=blockDim.x){
    const double d=k<n?fabs(values[k]-center):CUDART_INF;
    deviations[k]=d;
    if(k<n&&(!isfinite(d)||(d!=0&&(d<1e-100||d>1e100))))atomicExch(&state.unsafe,1);
  }
  __syncthreads();if(state.unsafe)return CUDART_NAN;
  const int fit_count=static_cast<int>(0.683*n+0.317);
  if(phase!=0||fit_count<8){
    if(threadIdx.x==0)state.result=correction(n)*select_k(deviations,n,static_cast<int>(0.683*n));
    __syncthreads();return state.result;
  }
  sort_deviations(deviations,n,padded);
  const double* cached=table.values&&n>=12&&n<=table.max_count?table.values+table.offsets[n]:nullptr;
  for(int k=threadIdx.x;k<fit_count;k+=blockDim.x)
    quantiles[k]=cached?cached[k]:1.4142135623730950488*erfinv((k+1.0-0.317)/n);
  __syncthreads();
  const double value=at_one(quantiles,deviations,fit_count,work,take,state);
  if(threadIdx.x==0)state.result=isfinite(value)?correction(n)*value:
    correction(n)*deviations[static_cast<int>(0.683*n)];
  __syncthreads();return state.result;
}

__global__ void kernel(const double* values,int n,double threshold,int large_sample,
                       double* scratch,unsigned char* take,GlassLNRobustResult* output,
                       int* selection_left=nullptr,int* selection_right=nullptr) {
  __shared__ State state;
  if(threadIdx.x==0){state.robust=RobustState{0,0,0,n,0,0};state.unsafe=0;state.action=0;
    state.selection_left=selection_left;state.selection_right=selection_right;}
  __syncthreads();
  // Extreme source magnitudes keep the COMPLETE original GPU implementation.
  for(int k=threadIdx.x;k<n;k+=blockDim.x){const double magnitude=fabs(values[k]);
    if(!isfinite(magnitude)||(magnitude!=0&&(magnitude<1e-100||magnitude>1e100)))atomicExch(&state.unsafe,1);}
  __syncthreads();
  if(state.unsafe){if(threadIdx.x==0){state.robust.status=retry_serial_status;store_result(state,output);}return;}
  for(int phase=0;phase<3;++phase)for(;;) {
    // Slower threads may still read the previous iteration's action.
    __syncthreads();
    if(threadIdx.x==0){state.count=state.robust.end-state.robust.begin;state.action=0;
      if(state.count<=0){state.robust.status=2;state.action=2;}
      else{++state.robust.iterations;if(phase<2)state.robust.location=sorted_median(values+state.robust.begin,state.count);}}
    __syncthreads();if(state.action==2){if(threadIdx.x==0)store_result(state,output);return;}
    const double* active=values+state.robust.begin;
    if(phase<2){const double scale=deviation(active,state.count,state.robust.location,phase,scratch,n,take,state);
      if(threadIdx.x==0)state.robust.scale=scale;
    }else if(threadIdx.x==0){
      // Preserve the original sequential and sixteen-lane compensated moments.
      double sum=0;for(int k=0;k<state.count;++k)sum+=active[k];
      if(large_sample!=0){double unused=0;vector_moments(active,state.count,0,sum,unused);}
      state.robust.location=sum/state.count;double squares=0,residuals=0;
      for(int k=0;k<state.count;++k){const double d=active[k]-state.robust.location;squares+=d*d;residuals+=d;}
      if(large_sample!=0)vector_moments(active,state.count,state.robust.location,residuals,squares);
      state.robust.scale=state.count>1?sqrt(fmax(0.0,(squares-residuals*residuals/state.count)/(state.count-1))):0;
    }
    __syncthreads();
    if(threadIdx.x==0){
      auto& r=state.robust;const int count=state.count;
      if(state.unsafe){r.status=retry_serial_status;state.action=2;}
      else if(!isfinite(r.location)||!isfinite(r.scale)){r.status=retry_serial_status;state.action=2;}
      else if(1.0+r.scale==1.0||count<3)state.action=2;
      else if(large_sample==0||count<=large_sample+(large_sample>>1)){
        const double p_low=count*probability((r.location-values[r.begin])/r.scale);
        const double p_high=count*probability((values[r.end-1]-r.location)/r.scale);
        if(p_low>=threshold&&p_high>=threshold)state.action=1;
        else if(p_high<p_low)--r.end;else ++r.begin;
      }else{
        const int limit=static_cast<int>(nearbyint(static_cast<double>(count)/large_sample));int removed=0;
        for(int k=0;k<limit&&r.begin<r.end&&count*probability((r.location-values[r.begin])/r.scale)<threshold;++k){++r.begin;++removed;}
        for(int k=0;k<limit&&r.begin<r.end&&count*probability((values[r.end-1]-r.location)/r.scale)<threshold;++k){--r.end;++removed;}
        if(!removed)state.action=1;
      }
    }
    __syncthreads();
    if(state.action==2){if(threadIdx.x==0)store_result(state,output);return;}
    if(state.action==1)break;
  }
  if(threadIdx.x==0)store_result(state,output);
}

__global__ void kernel_batch3(const WbppMeasurementRcrBatchTask* tasks,
                             WbppMeasurementRcrLutView table) {
  const auto task=tasks[blockIdx.x];
  const double* values=task.values;const int n=task.n;
  const double threshold=task.threshold;const int large_sample=task.large_sample;
  double* scratch=task.scratch;unsigned char* take=task.take;
  GlassLNRobustResult* output=task.output;
  __shared__ State state;
  if(threadIdx.x==0){state.robust=RobustState{0,0,0,n,0,0};state.unsafe=0;state.action=0;
    state.selection_left=task.selection_left;state.selection_right=task.selection_right;}
  __syncthreads();
  // Extreme source magnitudes keep the COMPLETE original GPU implementation.
  for(int k=threadIdx.x;k<n;k+=blockDim.x){const double magnitude=fabs(values[k]);
    if(!isfinite(magnitude)||(magnitude!=0&&(magnitude<1e-100||magnitude>1e100)))atomicExch(&state.unsafe,1);}
  __syncthreads();
  if(state.unsafe){if(threadIdx.x==0){state.robust.status=retry_serial_status;store_result(state,output);}return;}
  for(int phase=0;phase<3;++phase)for(;;) {
    // Slower threads may still read the previous iteration's action.
    __syncthreads();
    if(threadIdx.x==0){state.count=state.robust.end-state.robust.begin;state.action=0;
      if(state.count<=0){state.robust.status=2;state.action=2;}
      else{++state.robust.iterations;if(phase<2)state.robust.location=sorted_median(values+state.robust.begin,state.count);}}
    __syncthreads();if(state.action==2){if(threadIdx.x==0)store_result(state,output);return;}
    const double* active=values+state.robust.begin;
    if(phase<2){const double scale=deviation(active,state.count,state.robust.location,phase,scratch,n,take,state,table);
      if(threadIdx.x==0)state.robust.scale=scale;
    }else if(threadIdx.x==0){
      // Preserve the original sequential and sixteen-lane compensated moments.
      double sum=0;for(int k=0;k<state.count;++k)sum+=active[k];
      if(large_sample!=0){double unused=0;vector_moments(active,state.count,0,sum,unused);}
      state.robust.location=sum/state.count;double squares=0,residuals=0;
      for(int k=0;k<state.count;++k){const double d=active[k]-state.robust.location;squares+=d*d;residuals+=d;}
      if(large_sample!=0)vector_moments(active,state.count,state.robust.location,residuals,squares);
      state.robust.scale=state.count>1?sqrt(fmax(0.0,(squares-residuals*residuals/state.count)/(state.count-1))):0;
    }
    __syncthreads();
    if(threadIdx.x==0){
      auto& r=state.robust;const int count=state.count;
      if(state.unsafe){r.status=retry_serial_status;state.action=2;}
      else if(!isfinite(r.location)||!isfinite(r.scale)){r.status=retry_serial_status;state.action=2;}
      else if(1.0+r.scale==1.0||count<3)state.action=2;
      else if(large_sample==0||count<=large_sample+(large_sample>>1)){
        const double p_low=count*probability((r.location-values[r.begin])/r.scale);
        const double p_high=count*probability((values[r.end-1]-r.location)/r.scale);
        if(p_low>=threshold&&p_high>=threshold)state.action=1;
        else if(p_high<p_low)--r.end;else ++r.begin;
      }else{
        const int limit=static_cast<int>(nearbyint(static_cast<double>(count)/large_sample));int removed=0;
        for(int k=0;k<limit&&r.begin<r.end&&count*probability((r.location-values[r.begin])/r.scale)<threshold;++k){++r.begin;++removed;}
        for(int k=0;k<limit&&r.begin<r.end&&count*probability((values[r.end-1]-r.location)/r.scale)<threshold;++k){--r.end;++removed;}
        if(!removed)state.action=1;
      }
    }
    __syncthreads();
    if(state.action==2){if(threadIdx.x==0)store_result(state,output);return;}
    if(state.action==1)break;
  }
  if(threadIdx.x==0)store_result(state,output);
}
} // namespace measurement_rcr_cooperative

// wbpp_real.cuh must be included at translation-unit scope before this private
// namespace include. Reference kernels above remain unchanged for fp64.
#include "wbpp_measurement_rcr_precision.cuh"
