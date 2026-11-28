// Cooperative fixed-family PSF fitting. Included inside the private PSF namespace.
// One complete block belongs to one star. All synchronization decisions use
// shared state written by lane zero, so different stars never share barriers.
namespace cooperative_fixed {
constexpr int SAMPLE_WINDOW=64;
struct SamplingScratch {
  unsigned int histogram[256];
  unsigned long long prefix;
  int median_rank, exceptional, kept;
  double median_value, previous;
  bool region_done;
};
template<class Real> struct State {
  Real J[SAMPLE_WINDOW][7], residuals[SAMPLE_WINDOW], sums[4];double reduced;
  // Parameters are uniform across a star's block. Construct once in lane zero
  // before the existing barrier; every lane consumes the exact same bits.
  OrderedPSFData<Real> prepared_model;
  double h[49], g[7], r[49], q[7], diagonal[7], col[7];
  double step[7], trial[7], temp[7], p[8];
  double fnorm, lambda, radius, xnorm, gradient, stepnorm, next;
  double rectwidth, background, rcx, rcy;
  int perm[7], evaluations, iterations, accepted, done;
  int x0, y0, x1, y1, sx0, sy0, sx1, sy1, n;
  bool ready, trial_valid, step_accepted;
  unsigned int histogram[256];
  unsigned long long prefix;
  int median_rank, exceptional, kept;
  double median_value, previous;
  bool region_done;
};

// Sampling preserves row order. Rank selection is read-only: preparation uses
// only the median value, never the temporary partition produced by quickselect.
// Exceptional IEEE values and small regions keep the original scalar path.
template<class SamplingState>
__device__ int sample_cooperative(const float* image,int width,int height,
    int x0,int y0,int x1,int y1,double* samples,int capacity,SamplingState& s) {
  x0=max(0,x0);y0=max(0,y0);x1=min(width,x1);y1=min(height,y1);
  if(x0>=x1 || y0>=y1)return 0;
  long long size=(long long)(x1-x0)*(y1-y0);
  if(size>capacity)return -1;
  if(threadIdx.x==0)s.exceptional=0;
  __syncthreads();
  for(int i=threadIdx.x;i<int(size);i+=blockDim.x) {
    double value=image[(std::size_t)(y0+i/(x1-x0))*width+x0+i%(x1-x0)];
    samples[i]=value;
    if(!isfinite(value))atomicOr(&s.exceptional,1);
  }
  __syncthreads();
  return s.exceptional?-2:int(size);
}

template<class SamplingState>
__device__ unsigned long long rank_cooperative(const double* values,int n,
    int rank,SamplingState& s) {
  const int lane=threadIdx.x;
  if(lane==0){s.prefix=0;s.median_rank=rank;}
  __syncthreads();
  for(int shift=56;shift>=0;shift-=8) {
    for(int i=lane;i<256;i+=blockDim.x)s.histogram[i]=0;
    __syncthreads();
    for(int first=0;first<n;first+=blockDim.x) {
      int i=first+lane;unsigned long long bits=0;bool included=false;
      if(i<n) {
        bits=__double_as_longlong(values[i]);
        included=shift==56 || (bits>>(shift+8))==(s.prefix>>(shift+8));
      }
      if(included) {
        unsigned bin=unsigned((bits>>shift)&255);
        atomicAdd(s.histogram+bin,1U);
      }
    }
    __syncthreads();
    if(lane==0) {
      unsigned sum=0;
      for(int bin=0;bin<256;++bin) {
        unsigned next=sum+s.histogram[bin];
        if(next>unsigned(s.median_rank)) {
          s.median_rank-=sum;
          s.prefix|=static_cast<unsigned long long>(bin)<<shift;
          break;
        }
        sum=next;
      }
    }
    __syncthreads();
  }
  return s.prefix;
}

template<class SamplingState>
__device__ double median_cooperative(double* values,int n,SamplingState& s) {
  const int lane=threadIdx.x;
  if(n<1024) {
    if(lane==0)s.median_value=median(values,n);
    __syncthreads();
    return s.median_value;
  }
  if(lane==0)s.exceptional=0;
  __syncthreads();
  for(int i=lane;i<n;i+=blockDim.x) {
    auto bits=static_cast<unsigned long long>(__double_as_longlong(values[i]));
    if((bits>>63) || !isfinite(values[i]))atomicOr(&s.exceptional,1);
  }
  __syncthreads();
  if(s.exceptional) {
    if(lane==0)s.median_value=median(values,n);
    __syncthreads();
    return s.median_value;
  }
  auto high=rank_cooperative(values,n,n/2,s);
  double upper=__longlong_as_double(high);
  __syncthreads(); // All readers finish before the even-count rank resets prefix.
  if(n&1) {
    if(lane==0)s.median_value=upper;
  } else {
    auto low=rank_cooperative(values,n,n/2-1,s);
    if(lane==0)s.median_value=(__longlong_as_double(low)+upper)/2;
  }
  __syncthreads();
  return s.median_value;
}

template<int stride_a,int stride_b,class Real>
__device__ Real ordered_dot_strided(const Real* a,const Real* b,int n){
  Real lane[8]={};int k=0;
  for(;k+7<n;k+=8)for(int i=0;i<8;++i)
    lane[i]=glass_real::fma_rn(a[(k+i)*stride_a],b[(k+i)*stride_b],lane[i]);
  Real q[4];for(int i=0;i<4;++i)q[i]=lane[i]+lane[i+4];
  Real sum=(q[0]+q[1])+(q[2]+q[3]);
  for(;k<n;++k)sum+=a[k*stride_a]*b[k*stride_b];return sum;
}

template<class Real>
__device__ double residual_norm_cooperative(const double* samples,int width,int height,
    const double* p,int model,State<Real>& s) {
  int lane=threadIdx.x,n=width*height,n4=n&~3;
  if(lane==0)s.prepared_model=OrderedPSF<Real>(p,model);
  if(lane<4)s.sums[lane]=0;
  __syncthreads();
  OrderedPSF<Real> f(s.prepared_model);
  for(int start=0;start<n;start+=SAMPLE_WINDOW) {
    int count=min(SAMPLE_WINDOW,n-start),k=start+lane;
    if(lane<count) {
      Real dx=Real(k%width)-(Real(.5)*Real(width-1)+Real(p[2]));
      Real dy=Real(k/width)-(Real(.5)*Real(height-1)+Real(p[3]));
      Real v=glass_real::fma_rn(-Real(p[1]),f.kernel(dx,dy,k>=n4),Real(samples[k])-Real(p[0]));
      s.residuals[lane]=v*v;
    }
    __syncthreads();
    int bulk=min(count,max(0,n4-start));
    // These are the original four accumulation chains, not a tree reduction.
    if(lane<4)for(int i=lane;i<bulk;i+=4)s.sums[lane]+=s.residuals[i];
    if(lane==0)for(int i=bulk;i<count;++i)s.sums[0]+=s.residuals[i];
    __syncthreads();
  }
  if(lane==0)s.reduced=glass_real::to_double(glass_real::sqrt_((s.sums[0]+s.sums[1])+(s.sums[2]+s.sums[3])));
  __syncthreads();
  return s.reduced;
}

template<class Real>
__device__ void normal_cooperative(const double* samples,int width,int height,
    const double* p,int model,State<Real>& s) {
  int lane=threadIdx.x,n=width*height;
  if(lane==0)s.prepared_model=OrderedPSF<Real>(p,model);
  if(lane<49)s.h[lane]=0;
  if(lane<7)s.g[lane]=0;
  Real entry_sum(0);
  __syncthreads();
  OrderedPSF<Real> m(s.prepared_model);
  for(int start=0;start<n;start+=SAMPLE_WINDOW) {
    int count=min(SAMPLE_WINDOW,n-start),k=start+lane;
    if(lane<count) {
      Real dx=Real(k%width)-(Real(.5)*Real(width-1)+Real(p[2]));
      Real dy=Real(k/width)-(Real(.5)*Real(height-1)+Real(p[3]));
      Real K=m.kernel(dx,dy,k>=(n&~3)),j[7];
      const int tile_start=(lane/64)*64,tile_count=min(64,count-tile_start);
      m.jac(dx,dy,(lane%64)>=(tile_count&~3),K,j);
      for(int c=0;c<7;++c)s.J[lane][c]=j[c];
      s.residuals[lane]=glass_real::fma_rn(-Real(p[1]),K,Real(samples[k])-Real(p[0]));
    }
    __syncthreads();
    // Each independent matrix entry retains ordered_dot's eight FMA chains,
    // fixed merge tree, scalar tail, and sequential 64-sample tile accumulation.
    for(int tile=0;tile<count;tile+=64) {
      const int tile_count=min(64,count-tile);
      if(lane<7){
        if constexpr(std::is_same<Real,double>::value)s.g[lane]+=ordered_dot_strided<7,1>(&s.J[tile][lane],s.residuals+tile,tile_count);
        else entry_sum+=ordered_dot_strided<7,1>(&s.J[tile][lane],s.residuals+tile,tile_count);
      }
      else if(lane<35) {
        int j=0,l=lane-7;
        while(l>=7-j){l-=7-j;++j;}
        l+=j;
        if constexpr(std::is_same<Real,double>::value)s.h[j*7+l]+=ordered_dot_strided<7,7>(&s.J[tile][j],&s.J[tile][l],tile_count);
        else entry_sum+=ordered_dot_strided<7,7>(&s.J[tile][j],&s.J[tile][l],tile_count);
      }
    }
    __syncthreads();
  }
  if constexpr(!std::is_same<Real,double>::value){
    if(lane<7)s.g[lane]=glass_real::to_double(entry_sum);
    else if(lane<35){
      int j=0,l=lane-7;while(l>=7-j){l-=7-j;++j;}l+=j;
      s.h[j*7+l]=glass_real::to_double(entry_sum);
    }
    __syncthreads(); // Finish the Real-to-Double handoff before matrix mirroring.
  }
  if(lane<49) {
    int j=lane/7,l=lane%7;
    if(l<j)s.h[lane]=s.h[l*7+j];
  }
  __syncthreads();
}

template<class Real>
__device__ int fit_cooperative(const double* samples,int width,int height,
    int model,double tolerance,State<Real>& s) {
  int lane=threadIdx.x;
  if(lane==0) {
    s.lambda=0;s.radius=0;s.xnorm=0;s.evaluations=1;s.iterations=0;
    s.accepted=0;s.done=0;
  }
  __syncthreads();
  double initial=residual_norm_cooperative(samples,width,height,s.p,model,s);
  if(lane==0)s.fnorm=initial;
  __syncthreads();
  while(s.evaluations<800) {
    normal_cooperative(samples,width,height,s.p,model,s);
    if(lane==0) {
      ++s.iterations;
      for(int k=0;k<7;++k)s.col[k]=sqrt(s.h[k*7+k]);
      int rank=factor(s.h,s.r,s.perm);
      for(int k=0;k<7;++k) {
        double sum=s.g[s.perm[k]];
        for(int j=0;j<k;++j)sum-=s.r[j*7+k]*s.q[j];
        s.q[k]=k<rank?sum/s.r[k*7+k]:0;
      }
      if(s.accepted==0) {
        for(int k=0;k<7;++k){s.diagonal[k]=s.col[k]!=0?s.col[k]:1;s.temp[k]=s.diagonal[k]*s.p[k];}
        s.xnorm=norm(s.temp,7);s.radius=s.xnorm!=0?100*s.xnorm:100;
      }
      s.gradient=0;
      if(s.fnorm!=0)for(int k=0;k<7;++k)if(s.col[k]!=0)
        s.gradient=fmax(s.gradient,fabs(s.g[k]/(s.col[k]*s.fnorm)));
      if(s.gradient<=0)s.done=4;
      else for(int k=0;k<7;++k)s.diagonal[k]=fmax(s.diagonal[k],s.col[k]);
    }
    __syncthreads();
    if(s.done)return s.done;
    while(s.evaluations<800) {
      if(lane==0) {
        trust_step(s.r,s.perm,s.diagonal,s.q,s.radius,s.lambda,s.step);
        for(int k=0;k<7;++k){s.step[k]=-s.step[k];s.trial[k]=s.p[k]+s.step[k];s.temp[k]=s.diagonal[k]*s.step[k];}
        s.stepnorm=norm(s.temp,7);if(s.accepted==0)s.radius=fmin(s.radius,s.stepnorm);
        s.trial_valid=s.trial[1]>=0 && fabs(s.trial[5]/s.trial[4])>=2*DBL_EPSILON;
      }
      __syncthreads();
      if(s.trial_valid) {
        double next=residual_norm_cooperative(samples,width,height,s.trial,model,s);
        if(lane==0)s.next=next;
      } else if(lane==0)s.next=1e150;
      __syncthreads();
      if(lane==0) {
        ++s.evaluations;
        double actual=-1;
        if(.1*s.next<s.fnorm){double t=s.next/s.fnorm;actual=__fma_rn(-t,t,1.0);}
        for(int k=0;k<7;++k)s.temp[k]=0;
        for(int k=0;k<7;++k)for(int j=0;j<=k;++j)
          s.temp[j]=__fma_rn(s.r[j*7+k],s.step[s.perm[k]],s.temp[j]);
        double inverse_fnorm=1/s.fnorm;
        double a=norm(s.temp,7)*inverse_fnorm,b=(sqrt(s.lambda)*s.stepnorm)*inverse_fnorm;
        double predicted=__fma_rn(b,b+b,a*a),directional=-__fma_rn(b,b,a*a);
        double ratio=predicted!=0?actual/predicted:0;
        if(ratio<=.25) {
          double scale=actual>=0?.5:(-.5/__fma_rn(.5,actual,directional))*(-directional);
          if(.1*s.next>=s.fnorm || scale<.1)scale=.1;
          s.radius=scale*fmin(s.radius,s.stepnorm*10.0);s.lambda/=scale;
        } else if(s.lambda==0 || ratio>=.75){s.radius=s.stepnorm/.5;s.lambda*=.5;}
        s.step_accepted=ratio>=1e-4;
        if(s.step_accepted) {
          for(int k=0;k<7;++k){s.p[k]=s.trial[k];s.temp[k]=s.diagonal[k]*s.p[k];}
          s.fnorm=s.next;s.xnorm=norm(s.temp,7);++s.accepted;
        }
        bool smallfunction=fabs(actual)<=tolerance && predicted<=tolerance && .5*ratio<=1;
        bool smallstep=s.radius<=tolerance*s.xnorm;
        if(smallfunction||smallstep)s.done=smallfunction?(smallstep?3:1):2;
        else {
          int stringent=0;
          if(s.evaluations>=800)stringent=5;
          if(fabs(actual)<=DBL_EPSILON && predicted<=DBL_EPSILON && .5*ratio<=1)stringent=6;
          if(s.radius<=DBL_EPSILON*s.xnorm)stringent=7;
          if(s.gradient<=DBL_EPSILON)stringent=8;
          s.done=stringent;
        }
      }
      __syncthreads();
      if(s.done)return s.done;
      if(s.step_accepted)break;
    }
  }
  return 5;
}

template<class Real>
__device__ bool prepare(const float* image,int width,int height,const double* star,
    int id,double* out,double* samples,int capacity,int model,bool adaptive,
    double center_offset,State<Real>& s) {
  const int lane=threadIdx.x;
  if(lane==0) {
    for(int k=0;k<GLASS_PSF_COLUMNS;++k)out[k]=0;
    out[26]=id;out[28]=model;out[14]=star[0]+center_offset;out[15]=star[1]+center_offset;
  }
  double* scratch=samples+capacity;
  int& x0=s.x0;int& y0=s.y0;int& x1=s.x1;int& y1=s.y1;
  if(adaptive) {
    if(lane==0) {
      int extent=max(int(star[4]-star[2]),int(star[5]-star[3]));
      x0=int(star[0]+.5-extent);y0=int(star[1]+.5-extent);
      x1=int(star[0]+.5+extent);y1=int(star[1]+.5+extent);
      s.previous=1;
    }
    __syncthreads();
    while(true) {
      int n=sample_cooperative(image,width,height,x0,y0,x1,y1,scratch,capacity,s);
      if(n<=0){if(lane==0)out[0]=n==-1?2:(n==-2?3:1);return false;}
      double level=median_cooperative(scratch,n,s);
      if(lane==0) {
        s.region_done=s.previous<=level || (s.previous-level)/s.previous<.01;
        if(!s.region_done){s.previous=level;--x0;--y0;++x1;++y1;}
      }
      __syncthreads();
      if(s.region_done)break;
    }
  } else {
    if(lane==0){x0=int(star[2]);y0=int(star[3]);x1=int(star[4]);y1=int(star[5]);}
    __syncthreads();
  }
  if(lane==0) {
    s.rectwidth=x1-x0;
    s.sx0=max(0,x0);s.sy0=max(0,y0);s.sx1=min(width,x1+1);s.sy1=min(height,y1+1);
  }
  __syncthreads();
  int n=sample_cooperative(image,width,height,s.sx0,s.sy0,s.sx1,s.sy1,samples,capacity,s);
  if(lane==0)s.n=n;
  if(n<7){if(lane==0)out[0]=n==-1?2:(n==-2?3:1);return false;}
  for(int k=lane;k<n;k+=blockDim.x)scratch[k]=samples[k];
  __syncthreads();
  double background=median_cooperative(scratch,n,s);
  for(int k=lane;k<n;k+=blockDim.x)scratch[k]=fabs(samples[k]-background);
  __syncthreads();
  double sigma=2*1.4826*median_cooperative(scratch,n,s);
  if(lane==0) {
    s.kept=0;
    for(int k=0;k<n;++k)if(samples[k]-background<sigma)scratch[s.kept++]=samples[k];
  }
  __syncthreads();
  if(s.kept>=3)background=median_cooperative(scratch,s.kept,s);
  if(lane==0) {
    out[16]=s.sx0;out[17]=s.sy0;out[18]=s.sx1;out[19]=s.sy1;
    double maximum=-DBL_MAX;
    for(int k=0;k<n;++k)maximum=fmax(maximum,samples[k]);
    out[27]=s.background=background;
    s.rcx=.5*(s.sx0+s.sx1);s.rcy=.5*(s.sy0+s.sy1);
    double p[8]={background,maximum-background,star[0]+center_offset-s.rcx,
      star[1]+center_offset-s.rcy,.15*s.rectwidth,.15*s.rectwidth,0,3};
    for(int k=0;k<8;++k)s.p[k]=p[k];
  }
  __syncthreads();
  return true;
}

template<class Real>
__device__ void finish(const double* samples,int capacity,int model,bool adaptive,
    double growth,double centroid_limit,double background_variation,bool centroid_filter,
    int code,State<Real>& s,double* out) {
  out[1]=code;out[20]=s.evaluations;out[21]=s.iterations;
  if(code<1||code>3){out[0]=4;return;}
  double* p=s.p;
  for(int k=0;k<7;++k)if(!isfinite(p[k])){out[0]=5;return;}
  if(p[1]<0||1+p[1]==1||1+p[4]==1||1+p[5]==1){out[0]=5;return;}
  OrderedPSF<Real> fitted(p,model);double fitB=p[0];
  double axisx=fabs(p[4]),axisy=fabs(p[5]);bool swapped=axisx<axisy;
  if(swapped)swapd(axisx,axisy);
  if(half_width(model)*axisx>s.rectwidth){out[0]=6;return;}
  double background_out=fmax(0.0,fitB);
  if(s.background>0 && fabs(background_out-s.background)/s.background>background_variation)
    background_out=fitB=s.background;
  double theta=p[6]+(swapped?PI/2:0);
  double sine,cosine;glass_wbpp_psf_sincos(theta,sine,cosine);theta=glass_wbpp_psf_atan2(sine,cosine);
  if(theta<0)theta+=PI;if(theta>=PI)theta-=PI;
  if(fabs(axisx-axisy)<.01)theta=0;
  double radius=aperture_radius(model)*growth;
  double rx=radius*axisx+1,ry=radius*axisy+1;Real flux(0),signal(0);int signal_count=0;
  double* scratch=const_cast<double*>(samples)+capacity;
  for(int k=0;k<s.n;++k) {
    Real dx=Real(k%(s.sx1-s.sx0))-(Real(.5)*Real(s.sx1-s.sx0-1)+Real(p[2]));
    Real dy=Real(k/(s.sx1-s.sx0))-(Real(.5)*Real(s.sy1-s.sy0-1)+Real(p[3]));
    Real v=Real(samples[k])-Real(fitB);
    scratch[k]=glass_real::to_double(glass_real::abs_(glass_real::fma_rn(-Real(p[1]),fitted.kernel(dx,dy,k>=(s.n&~3)),v)));
    if(v>0){flux+=v;if(dx*dx/(Real(rx)*Real(rx))+dy*dy/(Real(ry)*Real(ry))<=Real(1)){signal+=v;++signal_count;}}
  }
  double deviation=ordered_mad<Real>(scratch,s.n);
  out[2]=background_out;out[3]=p[1];out[4]=p[2]+s.rcx;out[5]=p[3]+s.rcy;
  out[6]=axisx;out[7]=axisy;out[8]=57.29577951308232087679815481410517*theta;out[9]=beta_for(model);
  out[10]=deviation;out[11]=glass_real::to_double(flux);out[12]=glass_real::to_double(signal);out[13]=signal_count;
  out[22]=half_width(model)*axisx;out[23]=half_width(model)*axisy;
  out[24]=tenth_width(model)*axisx;out[25]=tenth_width(model)*axisy;
  if(1+glass_real::to_double(signal)==1){out[0]=7;return;}
  if(adaptive&&centroid_filter) {
    double margin=.15*s.rectwidth,dx=out[4]-out[14],dy=out[5]-out[15];
    if(out[4]<s.x0+margin||out[4]>s.x1-margin||out[5]<s.y0+margin||out[5]>s.y1-margin||
        sqrt(dx*dx+dy*dy)>=centroid_limit)out[0]=8;
  }
}

template<class Real>
__device__ void fit_catalog_one(const float* image,int width,int height,const double* stars,
    int id,double* output,double* samples,int capacity,int model,bool adaptive,double growth,
    double tolerance,double centroid_limit,double background_variation,double center_offset,
    bool centroid_filter,State<Real>& state) {
  double* out=output+std::size_t(id)*GLASS_PSF_COLUMNS;
  if(model<0) {
    // Preparation depends only on the image, source and sampling controls;
    // model only labels its output row. Samples and geometry are immutable
    // during fitting. Restore the complete initial output/parameter snapshots
    // before each of the five ordered fits, including failed-fit output fields.
    __shared__ double candidate[GLASS_PSF_COLUMNS];
    __shared__ double prepared[GLASS_PSF_COLUMNS], initial_parameters[8];
    const int candidates[5]={1,2,3,5,0};
    bool ready=prepare(image,width,height,stars+std::size_t(id)*6,
      id,prepared,samples,capacity,candidates[0],adaptive,center_offset,state);
    if(threadIdx.x==0)state.ready=ready;
    __syncthreads();
    if(!state.ready) {
      for(int j=threadIdx.x;j<GLASS_PSF_COLUMNS;j+=blockDim.x)out[j]=prepared[j];
      return; // Every model would fail the identical preparation, without a fit.
    }
    if(threadIdx.x<8)initial_parameters[threadIdx.x]=state.p[threadIdx.x];
    __syncthreads();
    bool found=false; // Only lane zero uses the selection state.
    for(int k=0;k<5;++k) {
      int selected=candidates[k];
      for(int j=threadIdx.x;j<GLASS_PSF_COLUMNS;j+=blockDim.x)
        if(j!=28)candidate[j]=prepared[j]; // The model label has a single writer.
      if(threadIdx.x<8)state.p[threadIdx.x]=initial_parameters[threadIdx.x];
      if(threadIdx.x==0)candidate[28]=selected;
      __syncthreads();
      int code=fit_cooperative(samples,state.sx1-state.sx0,state.sy1-state.sy0,
        selected,tolerance,state);
      if(threadIdx.x==0)finish(samples,capacity,selected,adaptive,growth,centroid_limit,
        background_variation,centroid_filter,code,state,candidate);
      __syncthreads();
      if(threadIdx.x==0) {
        bool acceptable=candidate[0]==0;
        if(k==0 || (acceptable && (!found || candidate[10]<out[10]))) {
          for(int j=0;j<GLASS_PSF_COLUMNS;++j)out[j]=candidate[j];
          if(acceptable)found=true;
        }
      }
      __syncthreads();
    }
    return;
  }
  bool ready=prepare(image,width,height,stars+std::size_t(id)*6,
    id,out,samples,capacity,model,adaptive,center_offset,state);
  if(threadIdx.x==0)state.ready=ready;
  __syncthreads();
  if(!state.ready)return;
  int code=fit_cooperative(samples,state.sx1-state.sx0,state.sy1-state.sy0,model,tolerance,state);
  if(threadIdx.x==0)finish(samples,capacity,model,adaptive,growth,centroid_limit,
    background_variation,centroid_filter,code,state,out);
}
template<class Real>
__global__ void fit_catalog(const float* image,int width,int height,const double* stars,
    int count,double* output,double* work,int capacity,int model,bool adaptive,double growth,
    double tolerance,double centroid_limit,double background_variation,double center_offset,bool centroid_filter){
  int id=blockIdx.x;if(id>=count)return;__shared__ State<Real> state;
  fit_catalog_one(image,width,height,stars,id,output,work+std::size_t(id)*capacity*2,capacity,
    model,adaptive,growth,tolerance,centroid_limit,background_variation,center_offset,centroid_filter,state);
}
template<class Real>
__global__ void fit_cohort(const WbppFixedPsfFrame* frames,const WbppSaPsfTask* tasks,int count,
    int* next_task,double* work,int capacity,int model,bool adaptive,double growth,
    double tolerance,double centroid_limit,double background_variation,double center_offset,bool centroid_filter){
  __shared__ State<Real> state;__shared__ unsigned int task_index;
  double* samples=work+std::size_t(blockIdx.x)*capacity*2;
  for(;;){
    if(threadIdx.x==0)task_index=atomicAdd(reinterpret_cast<unsigned int*>(next_task),1U);
    __syncthreads();if(task_index>=unsigned(count))return;
    const auto task=tasks[task_index];const auto frame=frames[task.frame];
    fit_catalog_one(frame.image,frame.width,frame.height,frame.stars,task.source,frame.output,samples,capacity,
      model,adaptive,growth,tolerance,centroid_limit,background_variation,center_offset,centroid_filter,state);
    __syncthreads();
  }
}
}
