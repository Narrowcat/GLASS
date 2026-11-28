#pragma once
// Measurement RCR arithmetic experiments. The caller dispatches Component::rcr
// and keeps fp64 on the unchanged measurement_rcr_cooperative/robust kernels.
// Input, scratch, LUT, selector values, and result interfaces remain Float64.
// Nonreference failures are status 3 and never request an FP64 retry.
namespace measurement_rcr_precision {
using glass_real::abs_;
using glass_real::add_rn;
using glass_real::fma_rn;
using glass_real::isfinite_;
using glass_real::max_;
using glass_real::mul_rn;
using glass_real::pow_;
using glass_real::sqrt_;
using glass_real::sub_rn;
using glass_real::to_double;
constexpr int threads=measurement_rcr_cooperative::threads;

template<class Real> struct RobustState {
  Real location,scale;int begin,end,iterations,status;
};
template<class Real> struct State {
  exact_rcr_select::State selection;
  int *selection_left,*selection_right;
  RobustState<Real> robust;
  Real a,b,denominator,slope_variance,step_scale;
  Real first,second,ffirst,fsecond,step,derivative,result;
  Real stage_terms[threads];
  unsigned char stage_take[threads];
  int unsafe,loop,action,count;
};
template<class Real>
__device__ void store_result(const RobustState<Real>& state,GlassLNRobustResult* output){
  GlassLNRobustResult result;
  result.location=to_double(state.location);result.scale=to_double(state.scale);
  result.begin=state.begin;result.end=state.end;
  result.iterations=state.iterations;result.status=state.status;*output=result;
}
template<class Real>
__device__ Real sorted_median_real(const double* values,int n){
  return n&1?Real(values[n/2]):Real(0.5)*(Real(values[n/2-1])+Real(values[n/2]));
}
template<class Real>
__device__ Real median_work_real(double* values,int n){
  const Real upper(select_k(values,n,n/2));
  return n&1?upper:Real(0.5)*(upper+Real(select_k(values,n,n/2-1)));
}
// df64 has no native erf/erfinv implementation in the shared Real interface.
// Its transcendental evaluations use FP64 and immediately round back to df64;
// all surrounding argument, probability, and correction arithmetic uses Real.
__device__ double erf_real(double value){return erf(value);}
__device__ float erf_real(float value){return erff(value);}
__device__ glass_real::df64 erf_real(glass_real::df64 value){
  return glass_real::df64(erf(to_double(value)));
}
__device__ double erfinv_real(double value){return erfinv(value);}
__device__ float erfinv_real(float value){return erfinvf(value);}
__device__ glass_real::df64 erfinv_real(glass_real::df64 value){
  return glass_real::df64(erfinv(to_double(value)));
}
template<class Real>
__device__ Real correction_real(int n){
  return Real(1)/(Real(1)-Real(2.9442)*pow_(Real(n),Real(-1.073)));
}
template<class Real>
__device__ Real probability_real(Real z){
  return Real(0.5)*(Real(1)-erf_real(z*Real(0.7071067811865475244)));
}
template<class Real>
__device__ Real quantile_real(int k,int n){
  return Real(1.4142135623730950488)*erfinv_real((Real(k)+Real(1)-Real(0.317))/Real(n));
}

// Original 16-lane compensated moments: lane assignment, separate sum/error
// trees, compensated block finish, and explicit rounding operations are kept.
template<class Real>
__device__ void vector_moments_real(const double* values,int count,Real center,
                                  Real& sum,Real& squares){
  Real total[2]={},errors[2]={};
  for(int start=0;start<count;start+=65536){
    Real lane_sum[2][16]={},lane_error[2][16]={};
    const int end=min(count,start+65536);
    for(int i=start;i<end;++i){
      const int lane=(i-start)%16;
      const Real d=sub_rn(Real(values[i]),center),term[2]={d,mul_rn(d,d)};
      for(int k=0;k<2;++k){
        const Real y=sub_rn(term[k],lane_error[k][lane]);
        const Real t=add_rn(lane_sum[k][lane],y);
        lane_error[k][lane]=sub_rn(sub_rn(t,lane_sum[k][lane]),y);
        lane_sum[k][lane]=t;
      }
    }
    for(int span=1;span<16;span*=2)for(int lane=0;lane<16;lane+=2*span)
      for(int k=0;k<2;++k){
        lane_sum[k][lane]=add_rn(lane_sum[k][lane],lane_sum[k][lane+span]);
        lane_error[k][lane]=add_rn(lane_error[k][lane],lane_error[k][lane+span]);
      }
    for(int k=0;k<2;++k){
      const Real block=sub_rn(lane_sum[k][0],lane_error[k][0]);
      const Real y=sub_rn(block,errors[k]),t=add_rn(total[k],y);
      errors[k]=sub_rn(sub_rn(t,total[k]),y);total[k]=t;
    }
  }
  sum=sub_rn(total[0],errors[0]);squares=sub_rn(total[1],errors[1]);
}
template<class Real>
__device__ void final_moments(const double* active,int count,int large_sample,
                             RobustState<Real>& r){
  Real sum(0);for(int k=0;k<count;++k)sum+=Real(active[k]);
  if(large_sample!=0){Real unused(0);vector_moments_real(active,count,Real(0),sum,unused);}
  r.location=sum/Real(count);Real squares(0),residuals(0);
  for(int k=0;k<count;++k){const Real d=Real(active[k])-r.location;squares+=d*d;residuals+=d;}
  if(large_sample!=0)vector_moments_real(active,count,r.location,residuals,squares);
  r.scale=count>1?sqrt_(max_(Real(0),(squares-residuals*residuals/Real(count))/Real(count-1))):Real(0);
}

template<class Real>
__device__ Real objective(const double* x,const double* y,int count,Real slope,
                          double* work,unsigned char* take,State<Real>& state){
  for(int k=threadIdx.x;k<count;k+=blockDim.x){
    const Real value=fma_rn(-slope,Real(x[k]),Real(y[k]));
    work[k]=to_double(value);if(!isfinite_(value))atomicExch(&state.unsafe,1);
  }
  __syncthreads();if(state.unsafe)return Real(CUDART_NAN);
  if(state.selection_left){
    const Real median=exact_rcr_select::median_real<Real>(work,count,state.selection_left,state.selection_right,state.selection);
    if(threadIdx.x==0){state.a=median;state.derivative=Real(0);}
  }else if(threadIdx.x==0){state.a=median_work_real<Real>(work,count);state.derivative=Real(0);}
  __syncthreads();
  for(int k=threadIdx.x;k<count;k+=blockDim.x){
    Real residual=fma_rn(-slope,Real(x[k]),Real(y[k])-state.a);
    if(y[k]!=0)residual/=abs_(Real(y[k]));
    if(!isfinite_(residual))atomicExch(&state.unsafe,1);
    take[k]=abs_(residual)>Real(2.5e-16);
    work[k]=to_double(residual>=Real(0)?Real(x[k]):-Real(x[k]));
  }
  __syncthreads();if(state.unsafe)return Real(CUDART_NAN);
  // Preserve ascending k/lane additions and skips, with the same barriers.
  for(int base=0;base<count;base+=threads){
    const int k=base+threadIdx.x;
    if(k<count){state.stage_terms[threadIdx.x]=Real(work[k]);state.stage_take[threadIdx.x]=take[k];}
    __syncthreads();
    if(threadIdx.x==0)for(int lane=0;lane<min(threads,count-base);++lane)
      if(state.stage_take[lane])state.derivative+=state.stage_terms[lane];
    __syncthreads();
  }
  return state.derivative;
}

// Shared ordered fit setup for cooperative and single-thread routes.
template<class Real>
__device__ void fit_setup(const double* x,const double* y,int n,State<Real>& state){
  Real sx[4]={},sy[4]={},sxy[4]={},sxx[4]={};int k=0;
  for(;k+4<=n;k+=4)for(int lane=0;lane<4;++lane){
    const Real xx(x[k+lane]),yy(y[k+lane]);sx[lane]+=xx;sy[lane]+=yy;
    sxy[lane]=fma_rn(xx,yy,sxy[lane]);sxx[lane]=fma_rn(xx,xx,sxx[lane]);
  }
  Real px[2]={sx[0]+sx[2],sx[1]+sx[3]},py[2]={sy[0]+sy[2],sy[1]+sy[3]};
  Real pxy[2]={sxy[0]+sxy[2],sxy[1]+sxy[3]},pxx[2]={sxx[0]+sxx[2],sxx[1]+sxx[3]};
  if(n-k==3){for(int lane=0;lane<2;++lane){const Real xx(x[k+lane]),yy(y[k+lane]);
    px[lane]+=xx;py[lane]+=yy;pxy[lane]=fma_rn(xx,yy,pxy[lane]);pxx[lane]=fma_rn(xx,xx,pxx[lane]);}k+=2;}
  Real sumx=px[0]+px[1],sumy=py[0]+py[1],sumxy=pxy[0]+pxy[1],sumxx=pxx[0]+pxx[1];
  for(;k<n;++k){const Real xx(x[k]),yy(y[k]);sumx+=xx;sumy+=yy;sumxy+=xx*yy;sumxx=fma_rn(xx,xx,sumxx);}
  state.denominator=fma_rn(sumxx,Real(n),-(sumx*sumx));state.loop=state.denominator>Real(0);
  if(state.loop){
    state.a=fma_rn(-sumx,sumxy,sumxx*sumy)/state.denominator;
    state.b=fma_rn(-sumx,sumy,Real(n)*sumxy)/state.denominator;
    Real squares[4]={};k=0;
    for(;k+4<=n;k+=4)for(int lane=0;lane<4;++lane){
      const Real r=fma_rn(-state.b,Real(x[k+lane]),Real(y[k+lane])-state.a);squares[lane]=fma_rn(r,r,squares[lane]);}
    Real sq[2]={squares[0]+squares[2],squares[1]+squares[3]};
    if(n-k>=2){for(int lane=0;lane<2;++lane){const Real r=fma_rn(-state.b,Real(x[k+lane]),Real(y[k+lane])-state.a);sq[lane]=fma_rn(r,r,sq[lane]);}k+=2;}
    Real residual_square=sq[0]+sq[1];
    for(;k<n;++k){const Real r=fma_rn(-state.b,Real(x[k]),Real(y[k])-state.a);residual_square=fma_rn(r,r,residual_square);}
    state.slope_variance=residual_square*(Real(1)/state.denominator);
    if(!isfinite_(state.a)||!isfinite_(state.b)||!isfinite_(state.slope_variance))state.unsafe=1;
  }
}
template<class Real>
__device__ Real at_one(const double* x,const double* y,int n,double* work,
                       unsigned char* take,State<Real>& state){
  if(threadIdx.x==0)fit_setup(x,y,n,state);
  __syncthreads();if(state.unsafe||!state.loop)return Real(CUDART_NAN);
  if(!(state.slope_variance>Real(0)))return state.a+state.b;
  if(threadIdx.x==0){state.step_scale=sqrt_(state.slope_variance);state.first=state.b;}
  __syncthreads();
  const Real ffirst=objective(x,y,n,state.b,work,take,state);
  if(threadIdx.x==0){state.ffirst=ffirst;state.second=state.b+(ffirst>=Real(0)?Real(3)*state.step_scale:Real(-3)*state.step_scale);}
  __syncthreads();if(state.unsafe)return Real(CUDART_NAN);
  if(state.second==state.b)return state.a+state.b;
  const Real fsecond=objective(x,y,n,state.second,work,take,state);
  if(threadIdx.x==0){state.fsecond=fsecond;state.step=state.second-state.first;}
  __syncthreads();if(state.unsafe)return Real(CUDART_NAN);
  for(int expand=0;expand<256;++expand){
    if(threadIdx.x==0)state.loop=state.ffirst*state.fsecond>Real(0);
    __syncthreads();if(!state.loop)break;
    if(threadIdx.x==0){state.step=(state.second-state.first)*Real(1.6);state.b=state.second+state.step;
      state.first=state.second;state.ffirst=state.fsecond;state.second=state.b;}
    __syncthreads();const Real derivative=objective(x,y,n,state.b,work,take,state);
    if(threadIdx.x==0)state.fsecond=derivative;
    __syncthreads();if(state.unsafe)return Real(CUDART_NAN);
  }
  // Every thread must leave the bracket expansion before loop is rewritten.
  __syncthreads();
  if(state.ffirst*state.fsecond>Real(0))return Real(CUDART_NAN);
  for(int iteration=0;iteration<256;++iteration){
    if(threadIdx.x==0){state.loop=abs_(state.step)>state.step_scale*Real(0.01);
      if(state.loop){state.b=fma_rn(state.step,Real(0.5),state.first);state.loop=state.b!=state.first&&state.b!=state.second;}}
    __syncthreads();if(!state.loop)break;
    const Real derivative=objective(x,y,n,state.b,work,take,state);
    if(threadIdx.x==0){if(derivative*state.ffirst>=Real(0)){state.first=state.b;state.ffirst=derivative;}
      else state.second=state.b;state.step=state.second-state.first;}
    __syncthreads();if(state.unsafe)return Real(CUDART_NAN);
  }
  return state.a+state.b;
}
template<class Real>
__device__ Real deviation(const double* values,int n,Real center,int phase,
                          double* scratch,int original_n,unsigned char* take,State<Real>& state,
                          WbppMeasurementRcrLutView table={}){
  if(n<2)return Real(0);
  int padded=1;while(padded<n)padded*=2;
  double* deviations=scratch;double* quantiles=scratch+original_n;double* work=scratch+2*original_n;
  for(int k=threadIdx.x;k<padded;k+=blockDim.x){
    if(k<n){
      const Real d=abs_(Real(values[k])-center);
      deviations[k]=to_double(d);if(!isfinite_(d))atomicExch(&state.unsafe,1);
    }else{
      // Padding is a sentinel for the unchanged Double sort, not an arithmetic
      // operand. Converting +inf through df64 can make its low part NaN.
      deviations[k]=CUDART_INF;
    }
  }
  __syncthreads();if(state.unsafe)return Real(CUDART_NAN);
  // Rank and fit cutoffs are unchanged integer selection rules.
  const int fit_count=static_cast<int>(0.683*n+0.317);
  if(phase!=0||fit_count<8){
    if(threadIdx.x==0)state.result=correction_real<Real>(n)*Real(select_k(deviations,n,static_cast<int>(0.683*n)));
    __syncthreads();return state.result;
  }
  measurement_rcr_cooperative::sort_deviations(deviations,n,padded);
  const double* cached=table.values&&n>=12&&n<=table.max_count?table.values+table.offsets[n]:nullptr;
  for(int k=threadIdx.x;k<fit_count;k+=blockDim.x){
    // Preserve the once-generated FP64 LUT and original lookup organization;
    // cached values enter selected arithmetic at the same storage boundary.
    quantiles[k]=to_double(cached?Real(cached[k]):quantile_real<Real>(k,n));
  }
  __syncthreads();const Real value=at_one(quantiles,deviations,fit_count,work,take,state);
  if(threadIdx.x==0)state.result=isfinite_(value)?correction_real<Real>(n)*value:
    correction_real<Real>(n)*Real(deviations[static_cast<int>(0.683*n)]);
  __syncthreads();return state.result;
}

// Original rejection decisions, limits, and branch priority. Arithmetic uses
// Real; integer count/limit computations retain their reference expressions.
template<class Real>
__device__ int rejection_action(const double* values,int count,Real threshold,
                                int large_sample,RobustState<Real>& r){
  if(!isfinite_(r.location)||!isfinite_(r.scale)){r.status=3;return 2;}
  if(Real(1)+r.scale==Real(1)||count<3)return 2;
  if(large_sample==0||count<=large_sample+(large_sample>>1)){
    const Real p_low=Real(count)*probability_real((r.location-Real(values[r.begin]))/r.scale);
    const Real p_high=Real(count)*probability_real((Real(values[r.end-1])-r.location)/r.scale);
    if(p_low>=threshold&&p_high>=threshold)return 1;
    if(p_high<p_low)--r.end;else ++r.begin;
  }else{
    const int limit=static_cast<int>(nearbyint(static_cast<double>(count)/large_sample));int removed=0;
    for(int k=0;k<limit&&r.begin<r.end&&Real(count)*probability_real((r.location-Real(values[r.begin]))/r.scale)<threshold;++k){++r.begin;++removed;}
    for(int k=0;k<limit&&r.begin<r.end&&Real(count)*probability_real((Real(values[r.end-1])-r.location)/r.scale)<threshold;++k){--r.end;++removed;}
    if(!removed)return 1;
  }
  return 0;
}
template<class Real>
__device__ void run(const double* values,int n,Real threshold,int large_sample,
                    double* scratch,unsigned char* take,GlassLNRobustResult* output,
                    State<Real>& state,WbppMeasurementRcrLutView table){
  for(int phase=0;phase<3;++phase)for(;;){
    // Slower threads may still read the previous iteration's action.
    __syncthreads();
    if(threadIdx.x==0){state.count=state.robust.end-state.robust.begin;state.action=0;
      if(state.count<=0){state.robust.status=2;state.action=2;}
      else{++state.robust.iterations;if(phase<2)state.robust.location=sorted_median_real<Real>(values+state.robust.begin,state.count);}}
    __syncthreads();if(state.action==2){if(threadIdx.x==0)store_result(state.robust,output);return;}
    const double* active=values+state.robust.begin;
    if(phase<2){const Real scale=deviation(active,state.count,state.robust.location,phase,scratch,n,take,state,table);
      if(threadIdx.x==0)state.robust.scale=scale;
    }else if(threadIdx.x==0)final_moments(active,state.count,large_sample,state.robust);
    __syncthreads();
    if(threadIdx.x==0){
      if(state.unsafe){state.robust.status=3;state.action=2;}
      else state.action=rejection_action(values,state.count,threshold,large_sample,state.robust);
    }
    __syncthreads();
    if(state.action==2){if(threadIdx.x==0)store_result(state.robust,output);return;}
    if(state.action==1)break;
  }
  if(threadIdx.x==0)store_result(state.robust,output);
}
template<class Real>
__global__ void kernel(const double* values,int n,double threshold,int large_sample,
                       double* scratch,unsigned char* take,GlassLNRobustResult* output,
                       int* selection_left=nullptr,int* selection_right=nullptr){
  __shared__ State<Real> state;
  if(threadIdx.x==0){state.robust=RobustState<Real>{Real(0),Real(0),0,n,0,0};state.unsafe=0;state.action=0;
    state.selection_left=selection_left;state.selection_right=selection_right;}
  __syncthreads();
  for(int k=threadIdx.x;k<n;k+=blockDim.x)
    if(!isfinite_(Real(values[k])))atomicExch(&state.unsafe,1);
  __syncthreads();
  if(state.unsafe){if(threadIdx.x==0){state.robust.status=3;store_result(state.robust,output);}return;}
  run(values,n,Real(threshold),large_sample,scratch,take,output,state,{});
}
template<class Real>
__global__ void kernel_batch3(const WbppMeasurementRcrBatchTask* tasks,WbppMeasurementRcrLutView table){
  const auto task=tasks[blockIdx.x];
  __shared__ State<Real> state;
  if(threadIdx.x==0){state.robust=RobustState<Real>{Real(0),Real(0),0,task.n,0,0};state.unsafe=0;state.action=0;
    state.selection_left=task.selection_left;state.selection_right=task.selection_right;}
  __syncthreads();
  for(int k=threadIdx.x;k<task.n;k+=blockDim.x)
    if(!isfinite_(Real(task.values[k])))atomicExch(&state.unsafe,1);
  __syncthreads();
  if(state.unsafe){if(threadIdx.x==0){state.robust.status=3;store_result(state.robust,task.output);}return;}
  run(task.values,task.n,Real(task.threshold),task.large_sample,task.scratch,task.take,task.output,state,table);
}

// Unsupported scheduling counts retain the original one-thread algorithm and
// heap-sort order, using selected arithmetic throughout rather than FP64.
template<class Real>
__device__ Real serial_objective(const double* x,const double* y,int n,Real slope,
                                 double* work,Real& a){
  for(int k=0;k<n;++k)work[k]=to_double(fma_rn(-slope,Real(x[k]),Real(y[k])));
  a=median_work_real<Real>(work,n);Real derivative(0);
  for(int k=0;k<n;++k){
    Real residual=fma_rn(-slope,Real(x[k]),Real(y[k])-a);
    if(y[k]!=0)residual/=abs_(Real(y[k]));
    if(abs_(residual)>Real(2.5e-16))derivative+=residual>=Real(0)?Real(x[k]):-Real(x[k]);
  }
  return derivative;
}
template<class Real>
__device__ Real serial_at_one(const double* x,const double* y,int n,double* work){
  State<Real> state;state.unsafe=0;fit_setup(x,y,n,state);
  if(!state.loop)return Real(CUDART_NAN);
  Real a=state.a,b=state.b;
  if(state.slope_variance>Real(0)){
    const Real step_scale=sqrt_(state.slope_variance);Real first=b;
    Real ffirst=serial_objective(x,y,n,b,work,a);
    Real second=b+(ffirst>=Real(0)?Real(3)*step_scale:Real(-3)*step_scale);
    if(second!=b){
      Real fsecond=serial_objective(x,y,n,second,work,a),step=second-first;
      for(int expand=0;ffirst*fsecond>Real(0)&&expand<256;++expand){
        step=(second-first)*Real(1.6);b=second+step;first=second;ffirst=fsecond;second=b;
        fsecond=serial_objective(x,y,n,second,work,a);
      }
      if(ffirst*fsecond>Real(0))return Real(CUDART_NAN);
      for(int iteration=0;abs_(step)>step_scale*Real(0.01)&&iteration<256;++iteration){
        b=fma_rn(step,Real(0.5),first);if(b==first||b==second)break;
        const Real derivative=serial_objective(x,y,n,b,work,a);
        if(derivative*ffirst>=Real(0)){first=b;ffirst=derivative;}else second=b;
        step=second-first;
      }
    }
  }
  return a+b;
}
template<class Real>
__device__ Real serial_deviation(const double* values,int n,Real center,int phase,
                                 double* deviations,double* quantiles,double* work){
  if(n<2)return Real(0);
  for(int k=0;k<n;++k)deviations[k]=to_double(abs_(Real(values[k])-center));
  const int fit_count=static_cast<int>(0.683*n+0.317);
  if(phase!=0||fit_count<8)return correction_real<Real>(n)*Real(select_k(deviations,n,static_cast<int>(0.683*n)));
  heap_sort(deviations,n);
  for(int k=0;k<fit_count;++k)quantiles[k]=to_double(quantile_real<Real>(k,n));
  const Real value=serial_at_one<Real>(quantiles,deviations,fit_count,work);
  return isfinite_(value)?correction_real<Real>(n)*value:correction_real<Real>(n)*Real(deviations[static_cast<int>(0.683*n)]);
}
template<class Real>
__global__ void serial_kernel(const double* values,int n,double threshold,int large_sample,
                              double* scratch,GlassLNRobustResult* output){
  if(threadIdx.x||blockIdx.x)return;
  RobustState<Real> r{Real(0),Real(0),0,n,0,0};
  if(n<=0){r.status=1;store_result(r,output);return;}
  for(int phase=0;phase<3;++phase)for(;;){
    const int count=r.end-r.begin;if(count<=0){r.status=2;store_result(r,output);return;}
    ++r.iterations;const double* active=values+r.begin;
    if(phase<2){r.location=sorted_median_real<Real>(active,count);
      r.scale=serial_deviation(active,count,r.location,phase,scratch,scratch+n,scratch+2*n);
    }else final_moments(active,count,large_sample,r);
    const int action=rejection_action(values,count,Real(threshold),large_sample,r);
    if(action==2){store_result(r,output);return;}if(action==1)break;
  }
  store_result(r,output);
}
} // namespace measurement_rcr_precision
