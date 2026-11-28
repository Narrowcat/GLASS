// StarAlignment's detector PSF profile. Included inside the PSF translation
// unit's private namespace so it shares the independently audited fitter.
// All selection, float rounding, minimum-area rejection and ordering run on CUDA.

__global__ void sa_psf_invert(float* pixels, std::size_t n) {
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n)pixels[i]=1.0f-pixels[i];
}

template<class Real>
__global__ void sa_psf_fit(const float* pixels,int width,int height,
    const double* input,const int* input_status,int start,int count,
    double* catalog,double* psf,int* regions,unsigned char* valid,int* status,
    double* work,int capacity,double tolerance,bool circular) {
  int local=blockIdx.x*blockDim.x+threadIdx.x;if(local>=count)return;
  int id=start+local;const double* source=input+std::size_t(id)*24;
  double* row=catalog+std::size_t(id)*24;
  double* fitrow=psf+std::size_t(id)*GLASS_PSF_COLUMNS;
  int* rect=regions+std::size_t(id)*4;
  for(int k=0;k<24;++k)row[k]=source[k];
  for(int k=0;k<GLASS_PSF_COLUMNS;++k)fitrow[k]=0;
  for(int k=0;k<4;++k)rect[k]=0;
  valid[id]=0;status[id]=input_status[id];fitrow[0]=10;fitrow[26]=id;
  // Detector MSS and conflicting-source rejection take place AFTER fitting.
  // Restore these candidates, but never restore an earlier science rejection.
  if(input_status[id]!=0&&input_status[id]!=13&&input_status[id]!=14)return;
  fit_source<Real>(pixels,width,height,source,id,fitrow,work+std::size_t(local)*capacity*2,
             capacity,0,true,1.0,1e-8,tolerance,double(.1f),.5,false,circular,rect);
  if(fitrow[0]==0) {
    double margin=.15*(rect[2]-rect[0]);
    double dx=fitrow[4]-(source[0]+.5),dy=fitrow[5]-(source[1]+.5);
    if(fitrow[4]<rect[0]+margin||fitrow[4]>rect[2]-margin||
       fitrow[5]<rect[1]+margin||fitrow[5]>rect[3]-margin||
       sqrt(__fma_rn(dy,dy,dx*dx))>=tolerance)fitrow[0]=8;
  }
  if(fitrow[0]!=0){status[id]=20+int(fitrow[0]);return;}
  row[0]=fitrow[4]-.5;row[1]=fitrow[5]-.5;
  for(int k=0;k<4;++k)row[6+k]=rect[k];
  row[10]=double(__double2float_rn((.7854*fitrow[24])*fitrow[25]));
  row[11]=double(__double2float_rn(fitrow[11]));
  row[12]=double(__double2float_rn(fitrow[2]));
  row[22]=double(__double2float_rn(fitrow[12]));
  row[23]=double(__double2float_rn(fitrow[10]));
  valid[id]=1;status[id]=0;
}

__device__ void sa_psf_sort_sizes(int* values,int count) {
  // Ascending heapsort, bounded storage and no recursive/device allocation.
  for(int i=count/2-1;i>=0;--i) {
    int parent=i,value=values[parent];
    while(2*parent+1<count) {
      int child=2*parent+1;
      if(child+1<count&&values[child]<values[child+1])++child;
      if(value>=values[child])break;
      values[parent]=values[child];parent=child;
    }
    values[parent]=value;
  }
  for(int end=count-1;end>0;--end) {
    int value=values[end];values[end]=values[0];int parent=0;
    while(2*parent+1<end) {
      int child=2*parent+1;
      if(child+1<end&&values[child]<values[child+1])++child;
      if(value>=values[child])break;
      values[parent]=values[child];parent=child;
    }
    values[parent]=value;
  }
}

__device__ bool sa_psf_brighter(const double* catalog,int a,int b) {
  return float(catalog[std::size_t(a)*24+11])>float(catalog[std::size_t(b)*24+11]);
}
__device__ void sa_psf_swap(int& a,int& b){int t=a;a=b;b=t;}
__device__ void sa_psf_flux_order(int* indices,int n,const double* catalog) {
  if(n<2)return;
  // Native deliberately nonstable partition ordering, including equal fluxes.
  int lo=0,hi=n-1,pending_lo[32],pending_hi[32],pending=0;
  while(true) {
    if(hi-lo<11) {
      for(int p=lo+1;p<=hi;++p){int value=indices[p],q=p;
        while(q>lo&&sa_psf_brighter(catalog,value,indices[q-1])){indices[q]=indices[q-1];--q;}
        indices[q]=value;
      }
      if(!pending)return;--pending;lo=pending_lo[pending];hi=pending_hi[pending];continue;
    }
    sa_psf_swap(indices[lo+1],indices[(lo+hi)/2]);
    if(sa_psf_brighter(catalog,indices[hi],indices[lo]))sa_psf_swap(indices[hi],indices[lo]);
    if(sa_psf_brighter(catalog,indices[hi],indices[lo+1]))sa_psf_swap(indices[hi],indices[lo+1]);
    if(sa_psf_brighter(catalog,indices[lo+1],indices[lo]))sa_psf_swap(indices[lo+1],indices[lo]);
    int pivot=indices[lo+1],left=lo+1,right=hi;
    while(true) {
      do{++left;}while(sa_psf_brighter(catalog,indices[left],pivot));
      do{--right;}while(sa_psf_brighter(catalog,pivot,indices[right]));
      if(right<left)break;sa_psf_swap(indices[left],indices[right]);
    }
    indices[lo+1]=indices[right];indices[right]=pivot;
    if(hi-left+1>=right-lo){pending_lo[pending]=left;pending_hi[pending++]=hi;hi=right-1;}
    else{pending_lo[pending]=lo;pending_hi[pending++]=right-1;lo=left;}
  }
}

__device__ int sa_psf_minimum_area(const double* catalog,const unsigned char* valid,
    int count,bool automatic_size,int* sizes,int* deltas,int& successful) {
  int n=0,minimum=0;
  for(int i=0;i<count;++i)if(valid[i])sizes[n++]=int(nearbyint(catalog[std::size_t(i)*24+10]));
  successful=n;
  if(automatic_size&&n>1) {
    sa_psf_sort_sizes(sizes,n);int nd=0,last=0;
    for(int i=1;i<n;++i){int d=sizes[i]-sizes[i-1];if(d>last){deltas[nd++]=d;last=d;}}
    if(nd) {
      int bandwidth=int(nearbyint(nd&1?double(deltas[nd/2]):.5*(double(deltas[nd/2-1])+deltas[nd/2])));
      int end=1;while(end<n&&sizes[end]<sizes[end-1]+bandwidth)++end;
      if(end==n)minimum=max(1,sizes[0]);
      else {int second=end+1;while(second<n&&sizes[second]<sizes[second-1]+bandwidth)++second;
        minimum=end>=second-end?max(1,sizes[0]):sizes[end];}
    }
  }
  return minimum;
}

__global__ void sa_psf_finalize(const double* catalog,const double* psf,
    unsigned char* valid,int* status,int count,bool automatic_size,
    int* sizes,int* deltas,int* indices,int* summary) {
  if(blockIdx.x||threadIdx.x)return;
  const int minimum=sa_psf_minimum_area(catalog,valid,count,automatic_size,sizes,deltas,summary[2]);
  int n=0;
  for(int i=0;i<count;++i)if(valid[i]) {
    const double* a=catalog+std::size_t(i)*24;
    if(a[10]<minimum){valid[i]=0;status[i]=13;continue;}
    // Query all successful pre-MSS fits, including already rejected neighbors.
    // This reproduces the original immutable spatial tree and removes both.
    bool conflict=false;
    for(int j=0;j<count&&!conflict;++j)if(i!=j&&psf[std::size_t(j)*GLASS_PSF_COLUMNS]==0) {
      const double* b=catalog+std::size_t(j)*24;
      if(fabs(a[0]-b[0])<=1&&fabs(a[1]-b[1])<=1)conflict=true;
    }
    if(conflict){valid[i]=0;status[i]=14;continue;}
    indices[n++]=i;
  }
  sa_psf_flux_order(indices,n,catalog);summary[0]=n;summary[1]=minimum;
}

__global__ void sa_psf_minimum(const double* catalog,const unsigned char* valid,int count,
    bool automatic_size,int* sizes,int* deltas,int* summary) {
  if(blockIdx.x||threadIdx.x)return;
  summary[1]=sa_psf_minimum_area(catalog,valid,count,automatic_size,sizes,deltas,summary[2]);
}

__global__ void sa_psf_neighbors(const double* catalog,const double* psf,
    unsigned char* valid,int* status,int count,const int* summary) {
  const int i=blockIdx.x;
  if(i>=count||!valid[i])return; // Uniform for this complete source block.
  const double* a=catalog+std::size_t(i)*24;
  if(a[10]<summary[1]){if(threadIdx.x==0){valid[i]=0;status[i]=13;}return;}
  __shared__ int conflict;
  if(threadIdx.x==0)conflict=0;
  __syncthreads();
  // The predicate depends only on immutable fitted coordinates and pre-MSS
  // PSF success, NEVER on another row's concurrently changing valid/status.
  // The result is an OR: it has no floating sum or selected-neighbor output.
  for(std::size_t base=0;base<std::size_t(count);base+=blockDim.x){
    const std::size_t j=base+threadIdx.x;
    if(j<std::size_t(count)&&std::size_t(i)!=j&&psf[j*GLASS_PSF_COLUMNS]==0){
      const double* b=catalog+std::size_t(j)*24;
      if(fabs(a[0]-b[0])<=1&&fabs(a[1]-b[1])<=1)atomicExch(&conflict,1);
    }
    __syncthreads();
    const bool stop=conflict!=0;
    __syncthreads(); // Every lane snapshots before another tile can set it.
    if(stop)break;
  }
  if(threadIdx.x==0&&conflict){valid[i]=0;status[i]=14;}
}

__global__ void sa_psf_finalize_order(const double* catalog,const unsigned char* valid,
    int count,int* indices,int* summary) {
  if(blockIdx.x||threadIdx.x)return;
  int n=0;
  for(int i=0;i<count;++i)if(valid[i])indices[n++]=i;
  // Keep the original source-order seed and deliberately nonstable native
  // partition/tie decisions. A stable key sort would change source prefixes.
  sa_psf_flux_order(indices,n,catalog);summary[0]=n;
}
