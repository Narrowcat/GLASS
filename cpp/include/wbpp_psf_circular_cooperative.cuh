// Circular-Gaussian SA cooperation with its original five-parameter solver.
// Each source owns one complete 256-lane block and its existing two max_samples
// scratch planes. Pixels span four tiles in parallel; numerical reductions
// retain the serial chains/merge/tails and sequential 64-sample tile order.
// Requires the unchanged production --fmad=false compile option.
namespace cooperative_circular {
constexpr int SAMPLE_WINDOW=256;
template<class Real> struct State {
  Real J[5][SAMPLE_WINDOW],residuals[SAMPLE_WINDOW],sums[4];double reduced;
  double h[25],g[5],r[25],q[5],diagonal[5],col[5];
  double step[5],trial[5],temp[5],p[8];
  double fnorm,lambda,radius,xnorm,gradient,stepnorm,next;
  double rectwidth,background,rcx,rcy;
  int perm[5],evaluations,iterations,accepted,done;
  int x0,y0,x1,y1,sx0,sy0,sx1,sy1,n;
  bool ready,trial_valid,step_accepted;
};
static_assert(sizeof(State<double>)==13240,"Unexpected circular cooperative shared-state layout");

template<class Real>
__device__ double residual_norm_cooperative(const double* samples,int width,int height,
    const double* p,int,State<Real>& s) {
  int lane=threadIdx.x,n=width*height,n4=n&~3;
  circular_gaussian::Model<Real> m(p);
  if(lane<4)s.sums[lane]=0;
  __syncthreads();
  for(int start=0;start<n;start+=SAMPLE_WINDOW){
    int count=min(SAMPLE_WINDOW,n-start),k=start+lane;
    if(lane<count){
      Real dx=Real(k%width)-(Real(.5)*Real(width-1)+Real(p[2])),dy=Real(k/width)-(Real(.5)*Real(height-1)+Real(p[3]));
      Real v=glass_real::fma_rn(-Real(p[1]),m.kernel(dx,dy),Real(samples[k])-Real(p[0]));
      s.residuals[lane]=v*v;
    }
    __syncthreads();
    int bulk=min(count,max(0,n4-start));
    // Keep each original k%4 chain; every global scalar tail goes to chain0.
    if(lane<4)for(int i=lane;i<bulk;i+=4)s.sums[lane]+=s.residuals[i];
    if(lane==0)for(int i=bulk;i<count;++i)s.sums[0]+=s.residuals[i];
    __syncthreads();
  }
  if(lane==0)s.reduced=glass_real::to_double(glass_real::sqrt_((s.sums[0]+s.sums[1])+(s.sums[2]+s.sums[3])));
  __syncthreads();return s.reduced;
}

template<class Real>
__device__ void normal_cooperative(const double* samples,int width,int height,
    const double* p,int,State<Real>& s) {
  int lane=threadIdx.x,n=width*height;circular_gaussian::Model<Real> m(p);
  if(lane<25)s.h[lane]=0;
  if(lane<5)s.g[lane]=0;
  Real entry_sum(0);
  __syncthreads();
  for(int start=0;start<n;start+=SAMPLE_WINDOW){
    int count=min(SAMPLE_WINDOW,n-start),k=start+lane;
    if(lane<count){
      Real dx=Real(k%width)-(Real(.5)*Real(width-1)+Real(p[2])),dy=Real(k/width)-(Real(.5)*Real(height-1)+Real(p[3]));
      Real K=m.kernel(dx,dy),j[5];
      // Parallelize pixels across four tiles, retaining each original tile's
      // bulk/tail Jacobian flag and the subsequent ordered 64-sample dots.
      int tile_begin=lane&~63,tile_count=min(64,count-tile_begin);
      m.jac(dx,dy,K,(lane&63)>=(tile_count&~3),j);
      for(int c=0;c<5;++c)s.J[c][lane]=j[c];
      s.residuals[lane]=glass_real::fma_rn(-Real(p[1]),K,Real(samples[k])-Real(p[0]));
    }
    __syncthreads();
    // Matrix entries consume the same eight FMA chains and merge/tails for
    // each 64-pixel tile, then add tiles in their original ascending order.
    for(int tile=0;tile<count;tile+=64) {
      int tile_count=min(64,count-tile);
      if(lane<5){
        if constexpr(std::is_same<Real,double>::value)s.g[lane]+=ordered_dot(s.J[lane]+tile,s.residuals+tile,tile_count);
        else entry_sum+=ordered_dot(s.J[lane]+tile,s.residuals+tile,tile_count);
      }
      else if(lane<20){
        int j=0,l=lane-5;while(l>=5-j){l-=5-j;++j;}l+=j;
        if constexpr(std::is_same<Real,double>::value)s.h[j*5+l]+=ordered_dot(s.J[j]+tile,s.J[l]+tile,tile_count);
        else entry_sum+=ordered_dot(s.J[j]+tile,s.J[l]+tile,tile_count);
      }
    }
    __syncthreads();
  }
  if constexpr(!std::is_same<Real,double>::value){
    if(lane<5)s.g[lane]=glass_real::to_double(entry_sum);
    else if(lane<20){
      int j=0,l=lane-5;while(l>=5-j){l-=5-j;++j;}l+=j;
      s.h[j*5+l]=glass_real::to_double(entry_sum);
    }
    __syncthreads(); // Finish the Real-to-Double handoff before matrix mirroring.
  }
  if(lane<25){int j=lane/5,l=lane%5;if(l<j)s.h[lane]=s.h[l*5+j];}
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
  while(s.evaluations<600) {
    normal_cooperative(samples,width,height,s.p,model,s);
    if(lane==0) {
      ++s.iterations;
      for(int k=0;k<5;++k)s.col[k]=sqrt(s.h[k*5+k]);
      int rank=circular_gaussian::factor(s.h,s.r,s.perm);
      for(int k=0;k<5;++k) {
        double sum=s.g[s.perm[k]];
        for(int j=0;j<k;++j)sum-=s.r[j*5+k]*s.q[j];
        s.q[k]=k<rank?sum/s.r[k*5+k]:0;
      }
      if(s.accepted==0) {
        for(int k=0;k<5;++k){s.diagonal[k]=s.col[k]!=0?s.col[k]:1;s.temp[k]=s.diagonal[k]*s.p[k];}
        s.xnorm=norm(s.temp,5);s.radius=s.xnorm!=0?100*s.xnorm:100;
      }
      s.gradient=0;
      if(s.fnorm!=0)for(int k=0;k<5;++k)if(s.col[k]!=0)
        s.gradient=fmax(s.gradient,fabs(s.g[k]/(s.col[k]*s.fnorm)));
      if(s.gradient<=0)s.done=4;
      else for(int k=0;k<5;++k)s.diagonal[k]=fmax(s.diagonal[k],s.col[k]);
    }
    __syncthreads();
    if(s.done)return s.done;
    while(s.evaluations<600) {
      if(lane==0) {
        circular_gaussian::trust_step(s.r,s.perm,s.diagonal,s.q,s.radius,s.lambda,s.step);
        for(int k=0;k<5;++k){s.step[k]=-s.step[k];s.trial[k]=s.p[k]+s.step[k];s.temp[k]=s.diagonal[k]*s.step[k];}
        s.stepnorm=norm(s.temp,5);if(s.accepted==0)s.radius=fmin(s.radius,s.stepnorm);
        s.trial_valid=s.trial[1]>=0;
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
        for(int k=0;k<5;++k)s.temp[k]=0;
        for(int k=0;k<5;++k)for(int j=0;j<=k;++j)
          s.temp[j]=__fma_rn(s.r[j*5+k],s.step[s.perm[k]],s.temp[j]);
        double inverse_fnorm=1/s.fnorm;
        double a=norm(s.temp,5)*inverse_fnorm,b=(sqrt(s.lambda)*s.stepnorm)*inverse_fnorm;
        double predicted=__fma_rn(b,b+b,a*a),directional=-__fma_rn(b,b,a*a);
        double ratio=predicted!=0?actual/predicted:0;
        if(ratio<=.25) {
          double scale=actual>=0?.5:(-.5/__fma_rn(.5,actual,directional))*(-directional);
          if(.1*s.next>=s.fnorm || scale<.1)scale=.1;
          s.radius=scale*fmin(s.radius,s.stepnorm*10.0);s.lambda/=scale;
        } else if(s.lambda==0 || ratio>=.75){s.radius=s.stepnorm/.5;s.lambda*=.5;}
        s.step_accepted=ratio>=1e-4;
        if(s.step_accepted) {
          for(int k=0;k<5;++k){s.p[k]=s.trial[k];s.temp[k]=s.diagonal[k]*s.p[k];}
          s.fnorm=s.next;s.xnorm=norm(s.temp,5);++s.accepted;
        }
        bool smallfunction=fabs(actual)<=tolerance && predicted<=tolerance && .5*ratio<=1;
        bool smallstep=s.radius<=tolerance*s.xnorm;
        if(smallfunction||smallstep)s.done=smallfunction?(smallstep?3:1):2;
        else {
          int stringent=0;
          if(s.evaluations>=600)stringent=5;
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
__device__ bool prepare(const float* image,int width,int height,const double* star,int id,
    double* out,double* samples,int capacity,State<Real>& s,int* requested_region) {
  const int model=0;const bool adaptive=true,circular=true;const double center_offset=.5;
  __shared__ cooperative_fixed::SamplingScratch sampling;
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
      sampling.previous=1;
    }
    __syncthreads();
    while(true) {
      int n=cooperative_fixed::sample_cooperative(image,width,height,x0,y0,x1,y1,scratch,capacity,sampling);
      if(lane==0)s.n=n;
      if(n<=0){if(lane==0)out[0]=n==-1?2:(n==-2?3:1);return false;}
      double level=cooperative_fixed::median_cooperative(scratch,n,sampling);
      if(lane==0) {
        sampling.region_done=sampling.previous<=level || (sampling.previous-level)/sampling.previous<.01;
        if(!sampling.region_done){sampling.previous=level;--x0;--y0;++x1;++y1;}
      }
      __syncthreads();
      if(sampling.region_done)break;
    }
  } else {
    if(lane==0){x0=int(star[2]);y0=int(star[3]);x1=int(star[4]);y1=int(star[5]);}
    __syncthreads();
  }
  // Preserve the requested (unclipped) rectangle even if final sampling fails.
  if(lane==0) {
    if(requested_region){requested_region[0]=x0;requested_region[1]=y0;requested_region[2]=x1;requested_region[3]=y1;}
    s.rectwidth=x1-x0;
    s.sx0=max(0,x0);s.sy0=max(0,y0);s.sx1=min(width,x1+1);s.sy1=min(height,y1+1);
  }
  __syncthreads();
  int& sx0=s.sx0;int& sy0=s.sy0;int& sx1=s.sx1;int& sy1=s.sy1;
  int n=cooperative_fixed::sample_cooperative(image,width,height,sx0,sy0,sx1,sy1,samples,capacity,sampling);
  if(lane==0)s.n=n;
  if(n<5){if(lane==0)out[0]=n==-1?2:(n==-2?3:1);return false;}
  for(int k=lane;k<n;k+=blockDim.x)scratch[k]=samples[k];
  __syncthreads();
  double background=cooperative_fixed::median_cooperative(scratch,n,sampling);
  for(int k=lane;k<n;k+=blockDim.x)scratch[k]=fabs(samples[k]-background);
  __syncthreads();
  double sigma=2*1.4826*cooperative_fixed::median_cooperative(scratch,n,sampling);
  if(lane==0) {
    sampling.kept=0;
    for(int k=0;k<n;++k)if(samples[k]-background<sigma)scratch[sampling.kept++]=samples[k];
  }
  __syncthreads();
  if(sampling.kept>=3)background=cooperative_fixed::median_cooperative(scratch,sampling.kept,sampling);
  if(lane==0) {
    out[16]=sx0;out[17]=sy0;out[18]=sx1;out[19]=sy1;
    double maximum=-DBL_MAX;
    for(int k=0;k<n;++k)maximum=fmax(maximum,samples[k]);
    out[27]=s.background=background;
    s.rcx=.5*(sx0+sx1);s.rcy=.5*(sy0+sy1);
    double p[8]={background,maximum-background,star[0]+center_offset-s.rcx,
      star[1]+center_offset-s.rcy,.15*s.rectwidth,.15*s.rectwidth,0,3};
    for(int k=0;k<8;++k)s.p[k]=p[k];
  }
  __syncthreads();
  return true;
 }
template<class Real>
__device__ void finish(const double* samples,int capacity,State<Real>& s,int code,double* out) {
  const int model=0;const bool adaptive=true,circular=true,centroid_filter=false;
  const double growth=1.0,background_variation=double(.1f),centroid_limit=0;
  int n=s.n,sx0=s.sx0,sy0=s.sy0,sx1=s.sx1,sy1=s.sy1,x0=s.x0,y0=s.y0,x1=s.x1,y1=s.y1;
  double* p=s.p;double* scratch=const_cast<double*>(samples)+capacity;
  double background=s.background,rectwidth=s.rectwidth,rcx=s.rcx,rcy=s.rcy;
  out[1]=code;out[20]=s.evaluations;out[21]=s.iterations;
  if(code<1 || code>3) {out[0]=4;return;}
  for(int k=0;k<(model==8?8:D);++k)if(!isfinite(p[k])) {out[0]=5;return;}
  if(p[1]<0 || 1+p[1]==1 || 1+p[4]==1 || 1+p[5]==1 || (model==8 && (p[7]<0 || 1+p[7]==1))) {out[0]=5;return;}
  // Keep the original geometry for residual evaluation; axis normalization
  // changes the aperture but cannot change the fitted kernel cache.
  if(model==8 && p[7]>9.99){out[0]=11;return;}
  OrderedPSF<Real> fitted(p,model==8?0:model);circular_gaussian::Model<Real> circular_fitted(p);
  variable_moffat::Model<Real> variable_fitted(p);double fitB=p[0];
  double axisx=fabs(p[4]),axisy=fabs(circular?p[4]:p[5]);bool swapped=axisx<axisy;
  if(swapped)swapd(axisx,axisy);
  if((model==8?(2*axisx)*sqrt(wbpp_psf_scalar_math::exp((1/p[7])*.6931471805599453)-1):half_width(model)*axisx)>rectwidth) {out[0]=6;return;}
  double background_out=fmax(0.0,fitB);
  if(background>0 && fabs(background_out-background)/background>background_variation)background_out=fitB=background;
  double theta=circular?0:p[6]+(swapped?PI/2:0);
  double sine,cosine;glass_wbpp_psf_sincos(theta,sine,cosine);theta=glass_wbpp_psf_atan2(sine,cosine);
  if(theta<0)theta+=PI;if(theta>=PI)theta-=PI;
  if(fabs(axisx-axisy)<.01)theta=0;
  double variable_radius=model==8?sqrt(wbpp_psf_scalar_math::pow10(1/p[7])-1):0;
  double radius=(model==8?variable_radius:aperture_radius(model))*growth;
  double rx=radius*axisx+1,ry=radius*axisy+1;Real flux(0),signal(0);int signal_count=0;
  for(int k=0;k<n;++k) {
    Real dx=Real(k%(sx1-sx0))-(Real(.5)*Real(sx1-sx0-1)+Real(p[2])),dy=Real(k/(sx1-sx0))-(Real(.5)*Real(sy1-sy0-1)+Real(p[3]));
    Real v=Real(samples[k])-Real(fitB),aux;
    Real K=model==8?variable_fitted.kernel(dx,dy,k>=(n&~3),aux):
      circular?circular_fitted.kernel(dx,dy):fitted.kernel(dx,dy,k>=(n&~3));
    scratch[k]=glass_real::to_double(glass_real::abs_(glass_real::fma_rn(-Real(p[1]),K,v)));
    if(v>0) {flux+=v;if(dx*dx/(Real(rx)*Real(rx))+dy*dy/(Real(ry)*Real(ry))<=Real(1)) {signal+=v;++signal_count;}}
  }
  double deviation=ordered_mad<Real>(scratch,n);
  out[2]=background_out;out[3]=p[1];out[4]=p[2]+rcx;out[5]=p[3]+rcy;
  out[6]=axisx;out[7]=axisy;out[8]=57.29577951308232087679815481410517*theta;out[9]=model==8?p[7]:beta_for(model);
  out[10]=deviation;out[11]=glass_real::to_double(flux);out[12]=glass_real::to_double(signal);out[13]=signal_count;
  if(model==8) {
    double half_radius=sqrt(wbpp_psf_scalar_math::exp((1/p[7])*.6931471805599453)-1);
    out[22]=(2*axisx)*half_radius;out[23]=(2*axisy)*half_radius;
    out[24]=(2*axisx)*variable_radius;out[25]=(2*axisy)*variable_radius;
  } else {
    out[22]=half_width(model)*axisx;out[23]=half_width(model)*axisy;
    out[24]=tenth_width(model)*axisx;out[25]=tenth_width(model)*axisy;
  }
  if(1+glass_real::to_double(signal)==1) {out[0]=7;return;}
  if(adaptive && centroid_filter) {
    double margin=.15*rectwidth,dx=out[4]-out[14],dy=out[5]-out[15];
    if(out[4]<x0+margin || out[4]>x1-margin || out[5]<y0+margin || out[5]>y1-margin || sqrt(dx*dx+dy*dy)>=centroid_limit)out[0]=8;
  }
 }
template<class Real>
__device__ void sa_fit_one(const float* pixels,int width,int height,
    const double* input,const int* input_status,int id,
    double* catalog,double* psf,int* regions,unsigned char* valid,int* status,
    double* samples,int capacity,double tolerance,State<Real>& state) {
  const double* source=input+std::size_t(id)*24;
  double* row=catalog+std::size_t(id)*24;double* fitrow=psf+std::size_t(id)*GLASS_PSF_COLUMNS;
  int* rect=regions+std::size_t(id)*4;
  if(threadIdx.x==0){
    for(int k=0;k<24;++k)row[k]=source[k];for(int k=0;k<GLASS_PSF_COLUMNS;++k)fitrow[k]=0;
    for(int k=0;k<4;++k)rect[k]=0;
    valid[id]=0;status[id]=input_status[id];fitrow[0]=10;fitrow[26]=id;
    state.ready=input_status[id]==0||input_status[id]==13||input_status[id]==14;
  }
  __syncthreads();
  if(!state.ready)return;
  bool ready=prepare(pixels,width,height,source,id,fitrow,samples,capacity,state,rect);
  if(threadIdx.x==0)state.ready=ready;
  __syncthreads();
  if(state.ready){
    const int code=fit_cooperative(samples,state.sx1-state.sx0,state.sy1-state.sy0,0,1e-8,state);
    if(threadIdx.x==0)finish(samples,capacity,state,code,fitrow);
  }
  __syncthreads();
  if(threadIdx.x==0){
    // Exact original SA post-fit predicates and Float32 output boundaries.
    if(fitrow[0]==0){double margin=.15*(rect[2]-rect[0]);
      double dx=fitrow[4]-(source[0]+.5),dy=fitrow[5]-(source[1]+.5);
      if(fitrow[4]<rect[0]+margin||fitrow[4]>rect[2]-margin||fitrow[5]<rect[1]+margin||fitrow[5]>rect[3]-margin||
          sqrt(__fma_rn(dy,dy,dx*dx))>=tolerance)fitrow[0]=8;}
    if(fitrow[0]!=0){status[id]=20+int(fitrow[0]);return;}
    row[0]=fitrow[4]-.5;row[1]=fitrow[5]-.5;
    for(int k=0;k<4;++k)row[6+k]=rect[k];
    row[10]=double(__double2float_rn((.7854*fitrow[24])*fitrow[25]));
    row[11]=double(__double2float_rn(fitrow[11]));row[12]=double(__double2float_rn(fitrow[2]));
    row[22]=double(__double2float_rn(fitrow[12]));row[23]=double(__double2float_rn(fitrow[10]));
    valid[id]=1;status[id]=0;
  }
}

template<class Real>
__global__ void sa_fit(const float* pixels,int width,int height,
    const double* input,const int* input_status,int start,int count,
    double* catalog,double* psf,int* regions,unsigned char* valid,int* status,
    double* work,int capacity,double tolerance) {
  const int local=blockIdx.x;if(local>=count)return;
  __shared__ State<Real> state;
  sa_fit_one(pixels,width,height,input,input_status,start+local,catalog,psf,
    regions,valid,status,work+std::size_t(local)*capacity*2,capacity,tolerance,state);
}

template<class Real>
__global__ void sa_fit_cohort(const WbppSaPsfFrame* frames,
    const WbppSaPsfTask* tasks,int count,int* next_task,
    double* work,int capacity,double tolerance) {
  __shared__ State<Real> state;
  __shared__ unsigned int task_index;
  double* samples=work+std::size_t(blockIdx.x)*capacity*2;
  for(;;) {
    if(threadIdx.x==0)task_index=atomicAdd(reinterpret_cast<unsigned int*>(next_task),1U);
    __syncthreads();
    if(task_index>=unsigned(count))return;
    const WbppSaPsfTask task=tasks[task_index];
    const WbppSaPsfFrame frame=frames[task.frame];
    sa_fit_one(frame.image,frame.width,frame.height,frame.input,frame.input_status,
      task.source,frame.catalog,frame.psf,frame.regions,frame.valid,frame.status,
      samples,capacity,tolerance,state);
    // Lane zero can return early from a failed source's post-fit predicates.
    // Every lane must finish that source before its private state is reused.
    __syncthreads();
  }
}

template<class Real>
__global__ void solver_probe_serial(const double* samples,int width,int height,
    const double* initial,double* parameters,int* counters){
  if(threadIdx.x||blockIdx.x)return;
  double p[8];for(int k=0;k<8;++k)p[k]=initial[k];int evaluations,iterations;
  const int code=circular_gaussian::fit<Real>(samples,width,height,p,0,1e-8,evaluations,iterations);
  for(int k=0;k<8;++k)parameters[k]=p[k];counters[0]=code;counters[1]=evaluations;counters[2]=iterations;
}
template<class Real>
__global__ void solver_probe(const double* samples,int width,int height,
    const double* initial,double* parameters,int* counters){
  __shared__ State<Real> state;if(threadIdx.x==0)for(int k=0;k<8;++k)state.p[k]=initial[k];
  __syncthreads();const int code=fit_cooperative(samples,width,height,0,1e-8,state);
  if(threadIdx.x==0){for(int k=0;k<8;++k)parameters[k]=state.p[k];
    counters[0]=code;counters[1]=state.evaluations;counters[2]=state.iterations;}
}
} // namespace cooperative_circular
