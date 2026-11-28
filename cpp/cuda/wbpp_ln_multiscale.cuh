#pragma once

// Included after wbpp_ln_estimator_kernels.cu's private CUDA primitives.
// Independently expressed multiscale signal selection: iterative wavelet
// residual removal, median smoothing, a binary opening, and robust ratios.
namespace glass_ln_multiscale {

__global__ void difference(const float* a, const float* b, float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __fsub_rn(a[i], b[i]);
}

__global__ void truncate(float* a, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = fminf(1.0f, fmaxf(0.0f, a[i]));
}

__global__ void capture_extrema(const float* minimum, const float* maximum,
                               float* bounds) {
  if (!threadIdx.x && !blockIdx.x) {
    bounds[0] = *minimum;
    bounds[1] = *maximum;
  }
}

__global__ void rescale(float* a, const float* bounds, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float low = bounds[0], high = bounds[1];
  if (low == 0.0f && high == 1.0f) return;
  if (low == high) { a[i] = low; return; }
  const double factor = __ddiv_rn(1.0, __dsub_rn(double(high), double(low)));
  // Native rescaling rounds x-min in Float32 before its Double product.
  a[i] = static_cast<float>(__dmul_rn(factor, double(__fsub_rn(a[i], low))));
}

template<class Real>
__global__ void rescale_r(float* a, const float* bounds, int n) {
  using namespace glass_real;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float low = bounds[0], high = bounds[1];
  if (low == 0.0f && high == 1.0f) return;
  if (low == high) { a[i] = low; return; }
  const Real factor = div_rn(Real(1.0), sub_rn(Real(high), Real(low)));
  // Native rescaling rounds x-min in Float32 before its Double product.
  a[i] = to_float(mul_rn(factor, Real(__fsub_rn(a[i], low))));
}

inline void truncate_rescale(float* image, float* bounds, int count) {
  truncate<<<(count + 255) / 256, 256>>>(image, count);
  const auto begin = thrust::device_pointer_cast(image);
  const auto extrema = thrust::minmax_element(glass_ln_policy(), begin, begin + count);
  capture_extrema<<<1, 1>>>(thrust::raw_pointer_cast(extrema.first),
                          thrust::raw_pointer_cast(extrema.second), bounds);
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      rescale<<<(count + 255) / 256, 256>>>(image, bounds, count);
    else
      rescale_r<Real><<<(count + 255) / 256, 256>>>(image, bounds, count);
  });
}

__global__ void threshold(const float* image, const float* original_maximum,
    std::uint8_t* mask, int count, float saturation, bool relative) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float upper = relative ? __fmul_rn(saturation, *original_maximum) : saturation;
  const float value = image[i];
  mask[i] = double(value) > 1.0e-6 && value <= upper ? 255 : 0;
}

__global__ void opening_pass(const std::uint8_t* input, std::uint8_t* output,
    int width, int height, bool dilation) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= width * height) return;
  const int x = i % width, y = i / width;
  bool result = !dilation;
  for (int dy = -2; dy <= 2; ++dy)
    for (int dx = -2; dx <= 2; ++dx) {
      if (dx * dx + dy * dy > 6) continue;
      const int sx = glass_ln_background::detail::mirror(x + dx, width);
      const int sy = glass_ln_background::detail::mirror(y + dy, height);
      const bool value = input[sy * width + sx] != 0;
      result = dilation ? result || value : result && value;
    }
  output[i] = result ? 255 : 0;
}

__global__ void clear_invalid(const float* restored, std::uint8_t* mask, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && restored[i] == 0.0f) mask[i] = 0;
}

__global__ void ratios(const float* reference, const float* target,
    const float* reference_background, const float* target_background,
    const std::uint8_t* reference_mask, const std::uint8_t* target_mask,
    double* values, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  double value = 0;
  if (reference_mask[i] && target_mask[i] &&
      reference[i] > reference_background[i] && target[i] > target_background[i]) {
    const float denominator = __fsub_rn(target[i], target_background[i]);
    if (denominator != 0)
      value = __ddiv_rn(double(__fsub_rn(reference[i], reference_background[i])),
                       double(denominator));
  }
  values[i] = value;
}

template<class Real>
__global__ void ratios_r(const float* reference, const float* target,
    const float* reference_background, const float* target_background,
    const std::uint8_t* reference_mask, const std::uint8_t* target_mask,
    double* values, int count) {
  using namespace glass_real;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  Real value = 0;
  if (reference_mask[i] && target_mask[i] &&
      reference[i] > reference_background[i] && target[i] > target_background[i]) {
    const float denominator = __fsub_rn(target[i], target_background[i]);
    if (denominator != 0)
      value = div_rn(Real(__fsub_rn(reference[i], reference_background[i])),
                       Real(denominator));
  }
  values[i] = to_double(Real(value));
}

// Ratio-vector RCR has a distinct batch schedule and probability arithmetic
// from PSF sample-object RCR. Keep the named kernel isolated from that path.
__device__ double multiscale_probability(double deviation, double inverse_sigma,
                                         int count) {
  const double normalized = __dmul_rn(deviation, inverse_sigma);
  const double argument = __dmul_rn(normalized, 0.7071067811865476);
  return __dmul_rn(double(count), fma(-0.5, erf(argument), 0.5));
}

// Cooperative RCR preserves the native four-lane fit and ordered L1 sum.
// Exact radix selection finds both median ranks without sorting every fit.
// Launches are bounded to eight outer iterations; only completion is read
// by the host between launches, while numerical state remains on the GPU.

struct FitControl {
  double a, b, slope, first, second, ffirst, fsecond, step, step_scale;
  int mode, expansions, bisections, failed;
};

__device__ void advance_l1_bisection(FitControl& s) {
  if(fabs(s.step)>s.step_scale*0.01&&s.bisections<256) {
    s.b=fma(s.step,0.5,s.first);
    if(s.b!=s.first&&s.b!=s.second) {
      ++s.bisections;s.slope=s.b;s.mode=4;return;
    }
  }
  s.mode=0;
}

__device__ void advance_l1_bracket(FitControl& s) {
  if(s.ffirst*s.fsecond>0) {
    if(s.expansions<256) {
      ++s.expansions;s.step=(s.second-s.first)*1.6;s.b=s.second+s.step;
      s.first=s.second;s.ffirst=s.fsecond;s.second=s.b;s.slope=s.b;s.mode=3;
    } else {s.failed=1;s.mode=0;}
  } else advance_l1_bisection(s);
}

__device__ __noinline__ void begin_robust_iteration(const double* values,
    GlassLNRobustResult* result, int phase) {
  
  auto& r = *result;
  ++r.iterations;
  const int count = r.end-r.begin;
  const double* active = values+r.begin;
  if (phase < 2) r.location = sorted_median(active,count);
  else {
    double sum=0,unused=0,residuals=0,squares=0;
    vector_moments(active,count,0,sum,unused);
    r.location=__ddiv_rn(sum,double(count));
    vector_moments(active,count,r.location,residuals,squares);
    const double corrected=__dsub_rn(squares,__ddiv_rn(__dmul_rn(residuals,residuals),double(count)));
    r.scale=count>1?sqrt(fmax(0.0,__ddiv_rn(corrected,double(count-1)))):0;
  }
}

__device__ __noinline__ void advance_l1_objective(double derivative,FitControl* state,int* mode) {
  

  // Do not replace this dependency chain with a different reduction tree.

  auto& s=*state;
  if(s.mode==1) {
    s.ffirst=derivative;
    s.second=s.b+(s.ffirst>=0?3*s.step_scale:-3*s.step_scale);
    if(s.second==s.b) s.mode=0;
    else {s.slope=s.second;s.mode=2;}
  } else if(s.mode==2) {
    s.fsecond=derivative;s.step=s.second-s.first;advance_l1_bracket(s);
  } else if(s.mode==3) {
    s.fsecond=derivative;advance_l1_bracket(s);
  } else if(s.mode==4) {
    if(derivative*s.ffirst>=0) {s.first=s.b;s.ffirst=derivative;}
    else s.second=s.b;
    s.step=s.second-s.first;advance_l1_bisection(s);
  }
  *mode=s.mode;
}

__device__ __noinline__ void reject_robust_tails(const double* values,double threshold,
                                GlassLNRobustResult* result,int* progress) {
  
  auto& r=*result;
  const int count=r.end-r.begin;
  int action=0;
  if(count<=0) {r.status=2;action=2;}
  else if(!isfinite(r.location)||!isfinite(r.scale)) {r.status=3;action=2;}
  else if(r.scale==0||count<3) action=2;
  else {
    const double inverse_sigma=__ddiv_rn(1.0,r.scale);
    if(count<=30000) {
      const double low=multiscale_probability(__dsub_rn(r.location,values[r.begin]),inverse_sigma,count);
      const double high=multiscale_probability(__dsub_rn(values[r.end-1],r.location),inverse_sigma,count);
      if(low>=threshold&&high>=threshold) action=1;
      else if(high<low) --r.end;
      else ++r.begin;
    } else {
      const int limit=__double2int_rn(__dmul_rn(double(count),0.00005));
      int removed=0;
      for(int k=0;k<limit&&r.begin<r.end&&multiscale_probability(
          __dsub_rn(r.location,values[r.begin]),inverse_sigma,count)<threshold;++k) {
        ++r.begin;++removed;
      }
      for(int k=0;k<limit&&r.begin<r.end&&multiscale_probability(
          __dsub_rn(values[r.end-1],r.location),inverse_sigma,count)<threshold;++k) {
        --r.end;++removed;
      }
      if(!removed) action=1;
    }
  }
  progress[0]=r.begin;progress[1]=r.end;progress[2]=action;
  progress[3]=static_cast<int>(0.683*(r.end-r.begin)+0.317);
}

struct MedianScratch {
  unsigned int bins[256];
  unsigned long long prefix,lower;
  int rank,unique;
  double value;
};

__device__ unsigned long long ordered_key(double value) {
  const auto bits=static_cast<unsigned long long>(__double_as_longlong(value));
  return bits&0x8000000000000000ULL?~bits:bits^0x8000000000000000ULL;
}
__device__ double ordered_value(unsigned long long key) {
  const auto bits=key&0x8000000000000000ULL?key^0x8000000000000000ULL:~key;
  return __longlong_as_double(static_cast<long long>(bits));
}

// Exact radix selection, never a binned approximation. At the eighth pass the
// complete 64-bit selected key is known. Warp aggregation bounds contention.
__device__ double cooperative_median(const unsigned long long* keys,int n,MedianScratch& s) {
  const int lane=threadIdx.x;
  if(!lane) {s.prefix=0;s.rank=n/2;s.lower=0;}
  __syncthreads();
  for(int pass=0;pass<8;++pass) {
    for(int i=lane;i<256;i+=blockDim.x) s.bins[i]=0;
    __syncthreads();
    const int shift=56-8*pass;
    const unsigned long long mask=pass?~0ULL<<(shift+8):0;
    for(int base=0;base<n;base+=blockDim.x) {
      const int i=base+lane;
      unsigned int bucket=256;
      if(i<n) {
        const auto key=keys[i];
        if((key&mask)==s.prefix) bucket=static_cast<unsigned int>((key>>shift)&255);
      }
      const unsigned int peers=__match_any_sync(0xffffffffu,bucket);
      if(bucket<256&&(lane&31)==__ffs(peers)-1) atomicAdd(s.bins+bucket,__popc(peers));
    }
    __syncthreads();
    if(!lane) {
      int bucket=0;
      while(bucket<255&&s.rank>=static_cast<int>(s.bins[bucket])) {
        s.rank-=static_cast<int>(s.bins[bucket]);++bucket;
      }
      s.prefix|=static_cast<unsigned long long>(bucket)<<shift;
      s.unique=s.bins[bucket]==1;
    }
    __syncthreads();
    if(s.unique&&shift) {
      const unsigned long long prefix=s.prefix;
      const unsigned long long selected_mask=~0ULL<<shift;
      for(int i=lane;i<n;i+=blockDim.x) {
        const auto key=keys[i];
        if((key&selected_mask)==prefix) atomicOr(&s.prefix,key);
      }
      __syncthreads();
      break;
    }
  }
  if(!(n&1)&&s.rank==0) {
    unsigned long long lower=0;
    for(int i=lane;i<n;i+=blockDim.x) {
      const auto key=keys[i];
      if(key<s.prefix&&key>lower) lower=key;
    }
    atomicMax(&s.lower,lower);
  }
  __syncthreads();
  if(!lane) {
    const double upper=ordered_value(s.prefix);
    s.value=(n&1)?upper:0.5*(upper+ordered_value(s.rank?s.prefix:s.lower));
  }
  __syncthreads();
  return s.value;
}

// abs(sorted_samples-median) consists of two monotone arms. Merge them
// exactly, with lower/upper-bound tie handling giving distinct output ranks.
__device__ void cooperative_deviations(const double* values,const GlassLNRobustResult& r,
    int n,double* arms,double* sorted) {
  const int left=(n+1)/2;
  for(int i=threadIdx.x;i<n;i+=blockDim.x) {
    const int index=i<left?left-1-i:i;
    arms[i]=fabs(__dsub_rn(values[r.begin+index],r.location));
  }
  __syncthreads();
  for(int i=threadIdx.x;i<n;i+=blockDim.x) {
    const double value=arms[i];
    const bool first=i<left;
    const int base=first?left:0,end=first?n:left;
    int low=base,high=end;
    while(low<high) {
      const int middle=low+(high-low)/2;
      const bool precedes=first?arms[middle]<value:arms[middle]<=value;
      if(precedes) low=middle+1;else high=middle;
    }
    sorted[(first?i:i-left)+(low-base)]=value;
  }
  __syncthreads();
}

__device__ double cooperative_ordered_sum(const double* input,int n,double* tile) {
  double sum=0;
  for(int base=0;base<n;base+=1024) {
    const int count=min(1024,n-base);
    for(int i=threadIdx.x;i<count;i+=blockDim.x) tile[i]=input[base+i];
    __syncthreads();
    if(!threadIdx.x)
      for(int i=0;i<count;++i) if(tile[i]!=0) sum+=tile[i];
    __syncthreads();
  }
  return sum;
}

// Four independent native accumulation lanes run on four CUDA threads; only
// their specified collapse and scalar remainder operations run on thread zero.
__device__ void cooperative_fit_initial(const double* x,const double* y,int n,
    FitControl& s,int& mode,double* lanes,double& denominator) {
  const int lane=threadIdx.x,k4=(n/4)*4;
  if(!lane) {s=FitControl{};mode=0;}
  if(lane<4) {
    double sx=0,sy=0,sxy=0,sxx=0;
    for(int i=lane;i<k4;i+=4) {
      const double xx=x[i],yy=y[i];
      sx+=xx;sy+=yy;sxy=fma(xx,yy,sxy);sxx=fma(xx,xx,sxx);
    }
    lanes[lane]=sx;lanes[4+lane]=sy;lanes[8+lane]=sxy;lanes[12+lane]=sxx;
  }
  __syncthreads();
  if(!lane) {
    double sx[2]={lanes[0]+lanes[2],lanes[1]+lanes[3]};
    double sy[2]={lanes[4]+lanes[6],lanes[5]+lanes[7]};
    double sxy[2]={lanes[8]+lanes[10],lanes[9]+lanes[11]};
    double sxx[2]={lanes[12]+lanes[14],lanes[13]+lanes[15]};
    int k=k4;
    if(n-k==3) {
      for(int j=0;j<2;++j) {
        const double xx=x[k+j],yy=y[k+j];
        sx[j]+=xx;sy[j]+=yy;sxy[j]=fma(xx,yy,sxy[j]);sxx[j]=fma(xx,xx,sxx[j]);
      }
      k+=2;
    }
    double sumx=sx[0]+sx[1],sumy=sy[0]+sy[1],sumxy=sxy[0]+sxy[1],sumxx=sxx[0]+sxx[1];
    for(;k<n;++k) {sumx+=x[k];sumy+=y[k];sumxy+=x[k]*y[k];sumxx=fma(x[k],x[k],sumxx);}
    denominator=fma(sumxx,double(n),-(sumx*sumx));
    if(!(denominator>0)) s.failed=1;
    else {
      s.a=fma(-sumx,sumxy,sumxx*sumy)/denominator;
      s.b=fma(-sumx,sumy,n*sumxy)/denominator;
    }
  }
  __syncthreads();
  if(s.failed) return;
  if(lane<4) {
    double squares=0;
    for(int i=lane;i<k4;i+=4) {
      const double r=fma(-s.b,x[i],y[i]-s.a);squares=fma(r,r,squares);
    }
    lanes[lane]=squares;
  }
  __syncthreads();
  if(!lane) {
    double sq[2]={lanes[0]+lanes[2],lanes[1]+lanes[3]};
    int k=k4;
    if(n-k>=2) {
      for(int j=0;j<2;++j) {const double r=fma(-s.b,x[k+j],y[k+j]-s.a);sq[j]=fma(r,r,sq[j]);}
      k+=2;
    }
    double sum=sq[0]+sq[1];
    for(;k<n;++k) {const double r=fma(-s.b,x[k],y[k]-s.a);sum=fma(r,r,sum);}
    const double variance=sum*(1.0/denominator);
    if(variance>0) {s.step_scale=sqrt(variance);s.first=s.b;s.slope=s.b;s.mode=1;}
    mode=s.mode;
  }
  __syncthreads();
}

struct CooperativeState {
  GlassLNRobustResult result;
  int phase,done;
};

__global__ void cooperative_initialize(CooperativeState* state,int n) {
  if(threadIdx.x||blockIdx.x) return;
  *state=CooperativeState{};state->result.end=n;
}

// Bound each launch to eight complete RCR iterations. All mathematical state
// stays on the GPU; the host reads only completion for the next launch.
__global__ void cooperative_robust_kernel(const double* values,double threshold,
    double* arms,double* deviations,double* quantiles,double* terms,
    unsigned long long* keys,CooperativeState* state) {
  __shared__ GlassLNRobustResult result;
  __shared__ FitControl fit;
  __shared__ MedianScratch median;
  __shared__ int progress[4],mode,phase,done;
  __shared__ double lanes[16],denominator;
  __shared__ double sum_tile[1024];
  const int lane=threadIdx.x;
  if(!lane) {
    result=state->result;phase=state->phase;done=state->done;
    progress[0]=result.begin;progress[1]=result.end;progress[2]=0;
    progress[3]=static_cast<int>(0.683*(result.end-result.begin)+0.317);
  }
  __syncthreads();
  for(int iteration=0;iteration<8&&!done;++iteration) {
      const int count=progress[1]-progress[0],fit_count=progress[3];
      if(!lane) begin_robust_iteration(values,&result,phase);
      __syncthreads();
      if(phase<2) {
        cooperative_deviations(values,result,count,arms,deviations);
        if(phase==1||fit_count<8) {
          if(!lane) result.scale=count<2?0:correction(count)*deviations[static_cast<int>(0.683*count)];
        } else {
          for(int i=lane;i<fit_count;i+=blockDim.x)
            quantiles[i]=1.4142135623730950488*erfinv((i+1.0-0.317)/count);
          __syncthreads();
          cooperative_fit_initial(quantiles,deviations,fit_count,fit,mode,lanes,denominator);
          while(mode) {
            for(int i=lane;i<fit_count;i+=blockDim.x) keys[i]=ordered_key(fma(-fit.slope,quantiles[i],deviations[i]));
            __syncthreads();
            const double intercept=cooperative_median(keys,fit_count,median);
            if(!lane) fit.a=intercept;
            __syncthreads();
            for(int i=lane;i<fit_count;i+=blockDim.x) {
              double residual=fma(-fit.slope,quantiles[i],deviations[i]-fit.a);
              if(deviations[i]!=0) residual/=fabs(deviations[i]);
              terms[i]=fabs(residual)>2.5e-16?(residual>=0?quantiles[i]:-quantiles[i]):0;
            }
            __syncthreads();
            const double derivative=cooperative_ordered_sum(terms,fit_count,sum_tile);
            if(!lane) advance_l1_objective(derivative,&fit,&mode);
            __syncthreads();
          }
          if(!lane) {
            const double at_one=fit.a+fit.b;
            result.scale=correction(count)*(!fit.failed&&isfinite(at_one)?at_one:deviations[static_cast<int>(0.683*count)]);
          }
        }
      }
      __syncthreads();
      if(!lane) reject_robust_tails(values,threshold,&result,progress);
      __syncthreads();
      if(!lane) {
        if(progress[2]==2) done=1;
        else if(progress[2]==1) {++phase;if(phase==3)done=1;}
      }
      __syncthreads();
  }
  if(!lane) {state->result=result;state->phase=phase;state->done=done;}
}

template<class Real> struct FitControlR {
  Real a, b, slope, first, second, ffirst, fsecond, step, step_scale;
  int mode, expansions, bisections, failed;
};

template<class Real>
__device__ Real multiscale_probability_r(Real deviation, Real inverse_sigma,
                                         int count) {
  using namespace glass_real;
  const Real normalized = mul_rn(deviation, inverse_sigma);
  const Real argument = mul_rn(normalized, Real(0.7071067811865476));
  return mul_rn(Real(count), fma_rn(-Real(0.5), ln_erf(argument), Real(0.5)));
}

template<class Real>
__device__ void advance_l1_bisection_r(FitControlR<Real>& s) {
  using namespace glass_real;
  if(abs_(s.step)>s.step_scale*Real(0.01)&&s.bisections<256) {
    s.b=fma_rn(s.step,Real(0.5),s.first);
    if(s.b!=s.first&&s.b!=s.second) {
      ++s.bisections;s.slope=s.b;s.mode=4;return;
    }
  }
  s.mode=0;
}

template<class Real>
__device__ void advance_l1_bracket_r(FitControlR<Real>& s) {
  using namespace glass_real;
  if(s.ffirst*s.fsecond>0) {
    if(s.expansions<256) {
      ++s.expansions;s.step=(s.second-s.first)*Real(1.6);s.b=s.second+s.step;
      s.first=s.second;s.ffirst=s.fsecond;s.second=s.b;s.slope=s.b;s.mode=3;
    } else {s.failed=1;s.mode=0;}
  } else advance_l1_bisection_r<Real>(s);
}

template<class Real>
__device__ __noinline__ void begin_robust_iteration_r(const double* values,
    LNArithmeticResult<Real>* result, int phase) {
  using namespace glass_real;

  auto& r = *result;
  ++r.iterations;
  const int count = r.end-r.begin;
  const double* active = values+r.begin;
  if (phase < 2) r.location = sorted_median_r<Real>(active,count);
  else {
    Real sum=0,unused=0,residuals=0,squares=0;
    vector_moments_r<Real>(active,count,0,sum,unused);
    r.location=div_rn(sum,Real(count));
    vector_moments_r<Real>(active,count,r.location,residuals,squares);
    const Real corrected=sub_rn(squares,div_rn(mul_rn(residuals,residuals),Real(count)));
    r.scale=count>1?sqrt_(max_(Real(0.0),div_rn(corrected,Real(count-1)))):0;
  }
}

template<class Real>
__device__ __noinline__ void advance_l1_objective_r(Real derivative,FitControlR<Real>* state,int* mode) {
  using namespace glass_real;


  // Do not replace this dependency chain with a different reduction tree.

  auto& s=*state;
  if(s.mode==1) {
    s.ffirst=derivative;
    s.second=s.b+(s.ffirst>=0?3*s.step_scale:-3*s.step_scale);
    if(s.second==s.b) s.mode=0;
    else {s.slope=s.second;s.mode=2;}
  } else if(s.mode==2) {
    s.fsecond=derivative;s.step=s.second-s.first;advance_l1_bracket_r<Real>(s);
  } else if(s.mode==3) {
    s.fsecond=derivative;advance_l1_bracket_r<Real>(s);
  } else if(s.mode==4) {
    if(derivative*s.ffirst>=0) {s.first=s.b;s.ffirst=derivative;}
    else s.second=s.b;
    s.step=s.second-s.first;advance_l1_bisection_r<Real>(s);
  }
  *mode=s.mode;
}

template<class Real>
__device__ __noinline__ void reject_robust_tails_r(const double* values,Real threshold,
                                LNArithmeticResult<Real>* result,int* progress) {
  using namespace glass_real;

  auto& r=*result;
  const int count=r.end-r.begin;
  int action=0;
  if(count<=0) {r.status=2;action=2;}
  else if(!isfinite_(r.location)||!isfinite_(r.scale)) {r.status=3;action=2;}
  else if(r.scale==0||count<3) action=2;
  else {
    const Real inverse_sigma=div_rn(Real(1.0),r.scale);
    if(count<=30000) {
      const Real low=multiscale_probability_r<Real>(sub_rn(r.location,Real(values[r.begin])),inverse_sigma,count);
      const Real high=multiscale_probability_r<Real>(sub_rn(Real(values[r.end-1]),r.location),inverse_sigma,count);
      if(low>=threshold&&high>=threshold) action=1;
      else if(high<low) --r.end;
      else ++r.begin;
    } else {
      const int limit=__double2int_rn(__dmul_rn(double(count),0.00005));
      int removed=0;
      for(int k=0;k<limit&&r.begin<r.end&&multiscale_probability_r<Real>(
          sub_rn(r.location,Real(values[r.begin])),inverse_sigma,count)<threshold;++k) {
        ++r.begin;++removed;
      }
      for(int k=0;k<limit&&r.begin<r.end&&multiscale_probability_r<Real>(
          sub_rn(Real(values[r.end-1]),r.location),inverse_sigma,count)<threshold;++k) {
        --r.end;++removed;
      }
      if(!removed) action=1;
    }
  }
  progress[0]=r.begin;progress[1]=r.end;progress[2]=action;
  progress[3]=ln_cast_int(0.683*(r.end-r.begin)+0.317);
}

template<class Real>
__device__ Real cooperative_median_r(const unsigned long long* keys,int n,MedianScratch& s) {
  using namespace glass_real;
  const int lane=threadIdx.x;
  if(!lane) {s.prefix=0;s.rank=n/2;s.lower=0;}
  __syncthreads();
  for(int pass=0;pass<8;++pass) {
    for(int i=lane;i<256;i+=blockDim.x) s.bins[i]=0;
    __syncthreads();
    const int shift=56-8*pass;
    const unsigned long long mask=pass?~0ULL<<(shift+8):0;
    for(int base=0;base<n;base+=blockDim.x) {
      const int i=base+lane;
      unsigned int bucket=256;
      if(i<n) {
        const auto key=keys[i];
        if((key&mask)==s.prefix) bucket=static_cast<unsigned int>((key>>shift)&255);
      }
      const unsigned int peers=__match_any_sync(0xffffffffu,bucket);
      if(bucket<256&&(lane&31)==__ffs(peers)-1) atomicAdd(s.bins+bucket,__popc(peers));
    }
    __syncthreads();
    if(!lane) {
      int bucket=0;
      while(bucket<255&&s.rank>=ln_cast_int(s.bins[bucket])) {
        s.rank-=ln_cast_int(s.bins[bucket]);++bucket;
      }
      s.prefix|=static_cast<unsigned long long>(bucket)<<shift;
      s.unique=s.bins[bucket]==1;
    }
    __syncthreads();
    if(s.unique&&shift) {
      const unsigned long long prefix=s.prefix;
      const unsigned long long selected_mask=~0ULL<<shift;
      for(int i=lane;i<n;i+=blockDim.x) {
        const auto key=keys[i];
        if((key&selected_mask)==prefix) atomicOr(&s.prefix,key);
      }
      __syncthreads();
      break;
    }
  }
  if(!(n&1)&&s.rank==0) {
    unsigned long long lower=0;
    for(int i=lane;i<n;i+=blockDim.x) {
      const auto key=keys[i];
      if(key<s.prefix&&key>lower) lower=key;
    }
    atomicMax(&s.lower,lower);
  }
  __syncthreads();
  if(!lane) {
    const Real upper=ordered_value(s.prefix);
    s.value=to_double((n&1)?upper:Real(0.5)*(upper+Real(ordered_value(s.rank?s.prefix:s.lower))));
  }
  __syncthreads();
  return Real(s.value);
}

template<class Real>
__device__ void cooperative_deviations_r(const double* values,const LNArithmeticResult<Real>& r,
    int n,double* arms,double* sorted) {
  using namespace glass_real;
  const int left=(n+1)/2;
  for(int i=threadIdx.x;i<n;i+=blockDim.x) {
    const int index=i<left?left-1-i:i;
    arms[i] = to_double(Real(abs_(sub_rn(Real(values[r.begin+index]),r.location))));
  }
  __syncthreads();
  for(int i=threadIdx.x;i<n;i+=blockDim.x) {
    const Real value=Real(arms[i]);
    const bool first=i<left;
    const int base=first?left:0,end=first?n:left;
    int low=base,high=end;
    while(low<high) {
      const int middle=low+(high-low)/2;
      const bool precedes=first?Real(arms[middle])<value:Real(arms[middle])<=value;
      if(precedes) low=middle+1;else high=middle;
    }
    sorted[(first?i:i-left)+(low-base)] = to_double(Real(value));
  }
  __syncthreads();
}

template<class Real>
__device__ Real cooperative_ordered_sum_r(const double* input,int n,Real* tile) {
  using namespace glass_real;
  Real sum=0;
  for(int base=0;base<n;base+=1024) {
    const int count=min(1024,n-base);
    for(int i=threadIdx.x;i<count;i+=blockDim.x) tile[i]=Real(input[base+i]);
    __syncthreads();
    if(!threadIdx.x)
      for(int i=0;i<count;++i) if(tile[i]!=0) sum+=tile[i];
    __syncthreads();
  }
  return sum;
}

template<class Real>
__device__ void cooperative_fit_initial_r(const double* x,const double* y,int n,
    FitControlR<Real>& s,int& mode,Real* lanes,Real& denominator) {
  using namespace glass_real;
  const int lane=threadIdx.x,k4=(n/4)*4;
  if(!lane) {s=FitControlR<Real>{};mode=0;}
  if(lane<4) {
    Real sx=0,sy=0,sxy=0,sxx=0;
    for(int i=lane;i<k4;i+=4) {
      const Real xx=Real(x[i]),yy=Real(y[i]);
      sx+=xx;sy+=yy;sxy=fma_rn(xx,yy,sxy);sxx=fma_rn(xx,xx,sxx);
    }
    lanes[lane]=sx;lanes[4+lane]=sy;lanes[8+lane]=sxy;lanes[12+lane]=sxx;
  }
  __syncthreads();
  if(!lane) {
    Real sx[2]={lanes[0]+lanes[2],lanes[1]+lanes[3]};
    Real sy[2]={lanes[4]+lanes[6],lanes[5]+lanes[7]};
    Real sxy[2]={lanes[8]+lanes[10],lanes[9]+lanes[11]};
    Real sxx[2]={lanes[12]+lanes[14],lanes[13]+lanes[15]};
    int k=k4;
    if(n-k==3) {
      for(int j=0;j<2;++j) {
        const Real xx=Real(x[k+j]),yy=Real(y[k+j]);
        sx[j]+=xx;sy[j]+=yy;sxy[j]=fma_rn(xx,yy,sxy[j]);sxx[j]=fma_rn(xx,xx,sxx[j]);
      }
      k+=2;
    }
    Real sumx=sx[0]+sx[1],sumy=sy[0]+sy[1],sumxy=sxy[0]+sxy[1],sumxx=sxx[0]+sxx[1];
    for(;k<n;++k) {sumx+=Real(x[k]);sumy+=Real(y[k]);sumxy+=Real(x[k])*Real(y[k]);sumxx=fma_rn(Real(x[k]),Real(x[k]),sumxx);}
    denominator=fma_rn(sumxx,Real(n),-(sumx*sumx));
    if(!(denominator>0)) s.failed=1;
    else {
      s.a=fma_rn(-sumx,sumxy,sumxx*sumy)/denominator;
      s.b=fma_rn(-sumx,sumy,n*sumxy)/denominator;
    }
  }
  __syncthreads();
  if(s.failed) return;
  if(lane<4) {
    Real squares=0;
    for(int i=lane;i<k4;i+=4) {
      const Real r=fma_rn(-s.b,Real(x[i]),Real(y[i])-s.a);squares=fma_rn(r,r,squares);
    }
    lanes[lane]=squares;
  }
  __syncthreads();
  if(!lane) {
    Real sq[2]={lanes[0]+lanes[2],lanes[1]+lanes[3]};
    int k=k4;
    if(n-k>=2) {
      for(int j=0;j<2;++j) {const Real r=fma_rn(-s.b,Real(x[k+j]),Real(y[k+j])-s.a);sq[j]=fma_rn(r,r,sq[j]);}
      k+=2;
    }
    Real sum=sq[0]+sq[1];
    for(;k<n;++k) {const Real r=fma_rn(-s.b,Real(x[k]),Real(y[k])-s.a);sum=fma_rn(r,r,sum);}
    const Real variance=sum*(Real(1.0)/denominator);
    if(variance>0) {s.step_scale=sqrt_(variance);s.first=s.b;s.slope=s.b;s.mode=1;}
    mode=s.mode;
  }
  __syncthreads();
}

template<class Real>
__global__ void cooperative_robust_kernel_r(const double* values,double threshold_value,
    double* arms,double* deviations,double* quantiles,double* terms,
    unsigned long long* keys,CooperativeState* state) {
  using namespace glass_real;
  const Real threshold(threshold_value);
  __shared__ __align__(8) unsigned char result_bytes[sizeof(LNArithmeticResult<Real>)];
  auto& result=*reinterpret_cast<LNArithmeticResult<Real>*>(result_bytes);
  __shared__ __align__(8) unsigned char fit_bytes[sizeof(FitControlR<Real>)];
  auto& fit=*reinterpret_cast<FitControlR<Real>*>(fit_bytes);
  __shared__ MedianScratch median;
  __shared__ int progress[4],mode,phase,done;
  __shared__ __align__(8) unsigned char arithmetic[sizeof(Real)*(16+1+1024)];
  Real* lanes=reinterpret_cast<Real*>(arithmetic);
  Real& denominator=lanes[16]; Real* sum_tile=lanes+17;
  const int lane=threadIdx.x;
  if(!lane) {
    result=state->result;phase=state->phase;done=state->done;
    progress[0]=result.begin;progress[1]=result.end;progress[2]=0;
    progress[3]=ln_cast_int(0.683*(result.end-result.begin)+0.317);
  }
  __syncthreads();
  for(int iteration=0;iteration<8&&!done;++iteration) {
      const int count=progress[1]-progress[0],fit_count=progress[3];
      if(!lane) begin_robust_iteration_r<Real>(values,&result,phase);
      __syncthreads();
      if(phase<2) {
        cooperative_deviations_r<Real>(values,result,count,arms,deviations);
        if(phase==1||fit_count<8) {
          if(!lane) result.scale=count<2?0:correction_r<Real>(count)*Real(deviations[ln_cast_int(0.683*count)]);
        } else {
          for(int i=lane;i<fit_count;i+=blockDim.x)
            quantiles[i] = to_double(Real(Real(1.4142135623730950488)*ln_erfinv((i+Real(1.0)-Real(0.317))/count)));
          __syncthreads();
          cooperative_fit_initial_r<Real>(quantiles,deviations,fit_count,fit,mode,lanes,denominator);
          while(mode) {
            for(int i=lane;i<fit_count;i+=blockDim.x) keys[i]=ordered_key(to_double(fma_rn(-fit.slope,Real(quantiles[i]),Real(deviations[i]))));
            __syncthreads();
            const Real intercept=cooperative_median_r<Real>(keys,fit_count,median);
            if(!lane) fit.a=intercept;
            __syncthreads();
            for(int i=lane;i<fit_count;i+=blockDim.x) {
              Real residual=fma_rn(-fit.slope,Real(quantiles[i]),Real(deviations[i])-fit.a);
              if(Real(deviations[i])!=0) residual/=abs_(Real(deviations[i]));
              terms[i] = to_double(Real(abs_(residual)>Real(2.5e-16)?(residual>=0?Real(quantiles[i]):-Real(quantiles[i])):0));
            }
            __syncthreads();
            const Real derivative=cooperative_ordered_sum_r<Real>(terms,fit_count,sum_tile);
            if(!lane) advance_l1_objective_r<Real>(derivative,&fit,&mode);
            __syncthreads();
          }
          if(!lane) {
            const Real at_one=fit.a+fit.b;
            result.scale=correction_r<Real>(count)*(!fit.failed&&isfinite_(at_one)?at_one:Real(deviations[ln_cast_int(0.683*count)]));
          }
        }
      }
      __syncthreads();
      if(!lane) reject_robust_tails_r<Real>(values,threshold,&result,progress);
      __syncthreads();
      if(!lane) {
        if(progress[2]==2) done=1;
        else if(progress[2]==1) {++phase;if(phase==3)done=1;}
      }
      __syncthreads();
  }
  if(!lane) {state->result=result;state->phase=phase;state->done=done;}
}

inline GlassLNRobustResult cooperative_robust_estimate(const double* values,int n,double threshold) {
  GlassLNVector<double> scratch(5*std::size_t(n));
  GlassLNVector<CooperativeState> output(1);
  double* arms=thrust::raw_pointer_cast(scratch.data());
  double* deviations=arms+n;double* quantiles=deviations+n;double* terms=quantiles+n;
  auto* keys=reinterpret_cast<unsigned long long*>(terms+n);
  auto* result=thrust::raw_pointer_cast(output.data());
  cooperative_initialize<<<1,1>>>(result,n);
  int done=0;
  while(!done) {
    glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
      using Real = decltype(tag);
      if constexpr (std::is_same<Real, double>::value)
        cooperative_robust_kernel<<<1,256>>>(values,threshold,arms,deviations,quantiles,terms,keys,result);
      else
        cooperative_robust_kernel_r<Real><<<1,256>>>(values,threshold,arms,deviations,quantiles,terms,keys,result);
    });
    check(cudaGetLastError(),"MSA cooperative robust launch");
    check(glass_ln_copy(&done,&result->done,sizeof(done),cudaMemcpyDeviceToHost),"MSA cooperative robust progress");
  }
  GlassLNRobustResult answer;
  check(glass_ln_copy(&answer,&result->result,sizeof(answer),cudaMemcpyDeviceToHost),"MSA cooperative robust result");
  return answer;
}

}  // namespace glass_ln_multiscale

void glass_wbpp_ln_multiscale_mask(const float* structure_input, const float* background,
    const float* restored_ratio_input, std::uint8_t* mask, int width, int height,
    int layers, float saturation, bool relative) {
  using namespace glass_ln_multiscale;
  if (!structure_input || !background || !restored_ratio_input || !mask ||
      width < 9 || height < 9 || layers < 1 || layers > 16 ||
      2 * (1 << (layers - 1)) >= std::min(width, height))
    throw std::invalid_argument("LN multiscale structure geometry/layers unsupported");
  const int count = width * height, blocks = (count + 255) / 256;
  GlassLNVector<float> work_storage(count), first(count), second(count),
      weight_storage(25), bound_storage(2);
  GlassLNVector<std::uint8_t> binary_storage(count);
  float* work = thrust::raw_pointer_cast(work_storage.data());
  float* a0 = thrust::raw_pointer_cast(first.data());
  float* b0 = thrust::raw_pointer_cast(second.data());
  float* weights = thrust::raw_pointer_cast(weight_storage.data());
  float* bounds = thrust::raw_pointer_cast(bound_storage.data());
  auto* binary = thrust::raw_pointer_cast(binary_storage.data());
  ln_noise_weights<<<1, 1>>>(weights);
  difference<<<blocks, 256>>>(structure_input, background, work, count);
  for (int iteration = 0; iteration < 3; ++iteration) {
    const float* source = work;
    float* destination = a0;
    for (int layer = 0; layer < layers; ++layer) {
      glass_ln_background::detail::gaussian_matrix_pass_kernel<<<blocks, 256>>>(
          source, destination, width, height, 1, weights, 5, 1 << layer);
      source = destination;
      destination = destination == a0 ? b0 : a0;
    }
    difference<<<blocks, 256>>>(work, source, work, count);
    truncate_rescale(work, bounds, count);
  }
  for (int iteration = 0; iteration < 2; ++iteration) {
    const float* source = work;
    float* destination = a0;
    for (int size : {3, 5, 9}) {
      glass_ln_background::detail::multiway_median_kernel<<<blocks, 256>>>(
          source, destination, width, height, 1, size);
      source = destination;
      destination = destination == a0 ? b0 : a0;
    }
    check(glass_ln_copy(work, source, std::size_t(count) * sizeof(float),
                     cudaMemcpyDeviceToDevice), "LN multiscale median copy");
    truncate_rescale(work, bounds, count);
  }
  const auto input = thrust::device_pointer_cast(structure_input);
  const auto maximum = thrust::max_element(glass_ln_policy(), input, input + count);
  threshold<<<blocks, 256>>>(work, thrust::raw_pointer_cast(maximum),
                             mask, count, saturation, relative);
  opening_pass<<<blocks, 256>>>(mask, binary, width, height, false);
  opening_pass<<<blocks, 256>>>(binary, mask, width, height, true);
  clear_invalid<<<blocks, 256>>>(restored_ratio_input, mask, count);
  check(cudaGetLastError(), "LN multiscale structure mask");
}

GlassLNRobustResult glass_wbpp_ln_multiscale_scale(const float* reference_ratio,
    const float* target_ratio, const float* reference_background, const float* target_background,
    const std::uint8_t* reference_mask, const std::uint8_t* target_mask,
    int width, int height, float rejection_limit, int& measured) {
  if (width <= 0 || height <= 0)
    throw std::invalid_argument("LN multiscale ratio geometry must be positive");
  const int count = width * height;
  GlassLNVector<double> value_storage(count);
  GlassLNVector<int> identity_storage(count);
  double* values = thrust::raw_pointer_cast(value_storage.data());
  int* identities = thrust::raw_pointer_cast(identity_storage.data());
  glass_real::dispatch(glass_real::Component::ln, [&](auto tag) {
    using Real = decltype(tag);
    if constexpr (std::is_same<Real, double>::value)
      glass_ln_multiscale::ratios<<<(count + 255) / 256, 256>>>(
      reference_ratio, target_ratio, reference_background, target_background,
      reference_mask, target_mask, values, count);
    else
      glass_ln_multiscale::ratios_r<Real><<<(count + 255) / 256, 256>>>(
      reference_ratio, target_ratio, reference_background, target_background,
      reference_mask, target_mask, values, count);
  });
  check(cudaGetLastError(), "LN multiscale ratios");
  measured = glass_wbpp_ln_compact_ratios(values, identities, count);
  if (measured < 64) {
    GlassLNRobustResult result;
    result.end = measured;
    result.status = 3;
    return result;
  }
  thrust::stable_sort_by_key(glass_ln_policy(), thrust::device_pointer_cast(values),
      thrust::device_pointer_cast(values + measured), thrust::device_pointer_cast(identities));
  return glass_ln_multiscale::cooperative_robust_estimate(
      values, measured, double(rejection_limit));
}
