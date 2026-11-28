// Included after middle() in lps_detail. One complete block owns a line.
// Channel-major filtering preserves the original retained-sample order.
struct LpsLineState {
  unsigned int histogram[256];
  unsigned long long prefix;
  int rank,n,bad,counts[4],iter;
  double value,median,mad,high,former;
};

__device__ unsigned long long lps_line_rank(const double* values,int n,int rank,LpsLineState& s) {
  int lane=threadIdx.x;
  if(lane==0){s.prefix=0;s.rank=rank;}
  __syncthreads();
  for(int shift=56;shift>=0;shift-=8) {
    for(int i=lane;i<256;i+=blockDim.x)s.histogram[i]=0;
    __syncthreads();
    for(int i=lane;i<n;i+=blockDim.x) {
      auto bits=static_cast<unsigned long long>(__double_as_longlong(values[i]));
      auto key=(bits>>63)?~bits:(bits^0x8000000000000000ULL);
      if(shift==56 || (key>>(shift+8))==(s.prefix>>(shift+8)))
        atomicAdd(s.histogram+unsigned((key>>shift)&255),1U);
    }
    __syncthreads();
    if(lane==0) {
      unsigned sum=0;
      for(int bin=0;bin<256;++bin) {
        unsigned next=sum+s.histogram[bin];
        if(next>unsigned(s.rank)){s.rank-=sum;s.prefix|=static_cast<unsigned long long>(bin)<<shift;break;}
        sum=next;
      }
    }
    __syncthreads();
  }
  auto key=s.prefix;
  __syncthreads(); // All readers finish before the next rank resets prefix.
  return (key>>63)?(key^0x8000000000000000ULL):~key;
}

template<class Real> __device__ double lps_line_middle(double* values,int n,LpsLineState& s) {
  int lane=threadIdx.x;
  if(n<512) {
    if(lane==0)s.value=middle_r<Real>(values,n);
    __syncthreads();
    double value=s.value;__syncthreads();return value;
  }
  if(lane==0)s.bad=0;
  __syncthreads();
  for(int i=lane;i<n;i+=blockDim.x) {
    auto bits=static_cast<unsigned long long>(__double_as_longlong(values[i]));
    if(!isfinite(values[i]) || bits==0x8000000000000000ULL)atomicOr(&s.bad,1);
  }
  __syncthreads();
  if(s.bad) {
    if(lane==0)s.value=middle_r<Real>(values,n);
    __syncthreads();
    double value=s.value;__syncthreads();return value;
  }
  auto upper=lps_line_rank(values,n,n/2,s);
  if(n&1) {if(lane==0)s.value=__longlong_as_double(upper);}
  else {
    auto lower=lps_line_rank(values,n,n/2-1,s);
    if(lane==0)s.value=midpoint_value<Real>(__longlong_as_double(upper),__longlong_as_double(lower));
  }
  __syncthreads();
  double value=s.value;__syncthreads();return value;
}

template<class Real> __global__ void line_statistics_cooperative(const float* image,float* model,const int* lines,int count,
    int w,int h,bool columns,int rejection,double* workspace,double* output,int channels) {
  int line=blockIdx.x,lane=threadIdx.x;
  if(line>=count)return;
  int coordinate=lines[3*line],start=lines[3*line+1],end=lines[3*line+2],length=end-start+1;
  std::size_t plane=std::size_t(w)*h;
  double* work=workspace+std::size_t(line)*max(w,h)*channels;
  __shared__ LpsLineState s;
  if(lane==0){s.high=.99;s.former=1000;s.median=0;s.mad=0;s.iter=0;}
  __syncthreads();
  while(glass_real::to_double(Real(s.former)/Real(s.high))>1.001 && s.iter<10) {
    if(lane==0)s.n=0;
    __syncthreads();
    float high=float(s.high);
    for(int first=0;first<length*channels;first+=128) {
      int index=first+lane,c=index/length,p=start+index%length;
      float value=0;bool keep=false;
      if(index<length*channels) {
        value=image[c*plane+(columns?std::size_t(p)*w+coordinate:std::size_t(coordinate)*w+p)];
        keep=value<high;
      }
      unsigned mask=__ballot_sync(0xffffffffU,keep);
      if((lane&31)==0)s.counts[lane/32]=__popc(mask);
      __syncthreads();
      int offset=__popc(mask&((1U<<(lane&31))-1U));
      for(int warp=0;warp<lane/32;++warp)offset+=s.counts[warp];
      if(keep)work[s.n+offset]=double(value);
      __syncthreads();
      if(lane==0)for(int warp=0;warp<4;++warp)s.n+=s.counts[warp];
      __syncthreads();
    }
    double median=lps_line_middle<Real>(work,s.n,s);
    if(lane==0)s.median=median;
    __syncthreads();
    for(int i=lane;i<s.n;i+=128)work[i]=glass_real::to_double(glass_real::abs_(Real(work[i])-Real(s.median)));
    __syncthreads();
    double mad=s.n<2?0:lps_line_middle<Real>(work,s.n,s);
    if(lane==0){s.mad=mad;s.former=s.high;s.high=glass_real::to_double(Real(s.median)+Real(s.mad)*Real(1.4826)*Real(rejection));++s.iter;}
    __syncthreads();
  }
  for(int index=lane;index<length*channels;index+=128) {
    int c=index/length,p=start+index%length;
    model[c*plane+(columns?std::size_t(p)*w+coordinate:std::size_t(coordinate)*w+p)]=float(s.median);
  }
  if(lane==0){output[3*line]=s.median;output[3*line+1]=s.mad;output[3*line+2]=s.iter;}
}
