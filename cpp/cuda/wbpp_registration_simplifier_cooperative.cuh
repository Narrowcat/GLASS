#pragma once
#include "wbpp_registration_precision.cuh"
// Collective simplifier math: all original FP64 chains and point orders survive.
namespace wbpp_distortion {
__device__ double scalar_quick_select_raw(double* a,int n,int k){
 int lo=0,hi=n-1;while(lo<hi){double p=a[(lo+hi)/2];int i=lo,j=hi;
 while(i<=j){while(a[i]<p)++i;while(a[j]>p)--j;if(i<=j){double t=a[i];a[i++]=a[j];a[j--]=t;}}
 if(k<=j)hi=j;else if(k>=i)lo=i;else break;}return a[k];
}
namespace simplifier_rank {
struct State {
 double pivot,result;int lo,hi,i,j,pairs,left_count,right_count;
 int lp[4],rp[4],lt,rt;bool done;
};
__device__ double select(double* a,int n,int wanted,int* left,int* right,State& s){
 int lane=threadIdx.x,warp=lane/32,sub=lane%32;
 // Every thread must finish reading the previous call's done/result before
 // lane zero resets them; even-length medians call select back to back.
 __syncthreads();
 if(lane==0){s.lo=0;s.hi=n-1;s.done=false;}
 __syncthreads();
 for(;;){
  // Slower warps may still read the previous iteration's done/result.
  __syncthreads();
  if(lane==0){
   if(s.hi-s.lo+1<=32){s.result=scalar_quick_select_raw(a+s.lo,s.hi-s.lo+1,wanted-s.lo);s.done=true;}
   else s.pivot=a[s.lo+(s.hi-s.lo)/2];
  }
  __syncthreads();if(s.done)return s.result;
  const int lo=s.lo,hi=s.hi;const double pivot=s.pivot;int lc=0,rc=0;
  for(int base=0;base<=hi-lo;base+=128){
   const int i=lo+base+lane,j=hi-base-lane;
   const bool l=i<=hi&&!(a[i]<pivot),r=j>=lo&&!(a[j]>pivot);
   unsigned lb=__ballot_sync(0xffffffffU,l),rb=__ballot_sync(0xffffffffU,r);
   if(sub==0){s.lp[warp]=__popc(lb);s.rp[warp]=__popc(rb);}
   __syncthreads();
   if(lane==0){int lt=0,rt=0;for(int w=0;w<4;++w){int l=s.lp[w],r=s.rp[w];s.lp[w]=lt;s.rp[w]=rt;lt+=l;rt+=r;}s.lt=lt;s.rt=rt;}
   __syncthreads();
   const unsigned before=(1U<<sub)-1U;
   if(l)left[lo+lc+s.lp[warp]+__popc(lb&before)]=i;
   if(r)right[lo+rc+s.rp[warp]+__popc(rb&before)]=j;
   lc+=s.lt;rc+=s.rt;
  }
  __syncthreads();
  if(lane==0){
   // Before crossing, every rank-paired swap is disjoint. After the last
   // swap, the original while loop either exits immediately or scans toward
   // the remaining stops. Its last exchanged values act as closer sentinels
   // if the next original stop has moved; retain those exact final cursors.
   int first=0,last=min(lc,rc);while(first<last){int mid=first+(last-first)/2;if(left[lo+mid]<=right[lo+mid])first=mid+1;else last=mid;}
   s.pairs=first;const int li=left[lo+first-1],rj=right[lo+first-1];s.i=li+1;s.j=rj-1;
   if(s.i<=s.j){s.i=first<lc?min(left[lo+first],rj):rj;s.j=first<rc?max(right[lo+first],li):li;}
  }
  __syncthreads();
  for(int k=lane;k<s.pairs;k+=128){const int i=left[lo+k],j=right[lo+k];const double t=a[i];a[i]=a[j];a[j]=t;}
  __syncthreads();
  if(lane==0){if(wanted<=s.j)s.hi=s.j;else if(wanted>=s.i)s.lo=s.i;else{s.result=a[wanted];s.done=true;}}
  __syncthreads();if(s.done)return s.result;
 }
}
}

template<class Real>__device__ reg_real::Scalar<Real> simplifier_median_r(double*v,int n){
   using S=reg_real::Scalar<Real>;
   if(n<=32||scalar_order_requires_stability(v,n)){scalar_insertion_sort(v,n);return n&1?S(v[n/2]):.5*(S(v[n/2-1])+S(v[n/2]));}
   S upper=scalar_select_rank(v,n,n/2);return n&1?upper:.5*(S(scalar_select_rank(v,n,n/2-1))+upper);
  }
struct SimplifierCollectiveState {
 simplifier_rank::State rank;
 double first[3],second[5],mu,mv,cutoff,result;
 int m,maxrej,nc,nr,stop,stable;
 double reduction[128];int prefix[128],base,total;
};
__device__ double collective_rank(double* values,int n,int k,int* left,int* right,SimplifierCollectiveState& q){
 if(threadIdx.x==0)q.stable=n<=32;__syncthreads();
 for(int i=threadIdx.x;i<n;i+=blockDim.x)if(!isfinite(values[i])||(values[i]==0&&signbit(values[i])))atomicExch(&q.stable,1);
 __syncthreads();
 if(q.stable){if(threadIdx.x==0)q.result=scalar_select_rank(values,n,k);__syncthreads();return q.result;}
 return simplifier_rank::select(values,n,k,left,right,q.rank);
}
__device__ double collective_median(double* values,int n,int* left,int* right,SimplifierCollectiveState& q){
 if(threadIdx.x==0)q.stable=n<=32;__syncthreads();
 for(int i=threadIdx.x;i<n;i+=blockDim.x)if(!isfinite(values[i])||(values[i]==0&&signbit(values[i])))atomicExch(&q.stable,1);
 __syncthreads();
 if(q.stable){if(threadIdx.x==0)q.result=scalar_median(values,n);__syncthreads();return q.result;}
 double upper=simplifier_rank::select(values,n,n/2,left,right,q.rank);
 return n&1?upper:.5*(simplifier_rank::select(values,n,n/2-1,left,right,q.rank)+upper);
}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__device__ reg_real::Scalar<Real> collective_median_r(reg_real::Buffer<Real>  values,int n,int* left,int* right,SimplifierCollectiveState& q){
 if(threadIdx.x==0)q.stable=n<=32;__syncthreads();
 for(int i=threadIdx.x;i<n;i+=blockDim.x)if(!reg_real::Math<Real>::isfinite(values[i])||(values[i]==0&&signbit(double(values[i]))))atomicExch(&q.stable,1);
 __syncthreads();
 if(q.stable){if(threadIdx.x==0)reg_real::Buffer<Real>(&q.result)[0]=simplifier_median_r<Real>(values.raw,n);__syncthreads();return reg_real::Buffer<Real>(&q.result)[0];}
 reg_real::Scalar<Real> upper=simplifier_rank::select(values.raw,n,n/2,left,right,q.rank);
 return n&1?upper:reg_real::Scalar<Real>(.5)*(simplifier_rank::select(values.raw,n,n/2-1,left,right,q.rank)+upper);
}

__device__ void collective_plane(SimplifierWork W,SimplifierNode& D,int m,SimplifierCollectiveState& q){
 int lane=threadIdx.x;double ix=1./D.sx,iy=1./D.sy,im=1./m;
 if(lane<3){double sum=0;for(int j=0;j<m;++j){int i=W.inliers[j];
 if(lane==0)sum+=(W.x[i]-D.cx)*ix;else if(lane==1)sum+=(W.y[i]-D.cy)*iy;else sum+=W.z[i];}q.first[lane]=sum;}
 __syncthreads();
 double mu=q.first[0]*im,mv=q.first[1]*im,sz=q.first[2];
 if(lane<5){double sum=0;for(int j=0;j<m;++j){int i=W.inliers[j];
 double u=fma(W.x[i]-D.cx,ix,-mu),v=fma(W.y[i]-D.cy,iy,-mv),dz=fma(-sz,im,W.z[i]);
 if(lane==0)sum=fma(u,u,sum);else if(lane==1)sum=fma(u,v,sum);else if(lane==2)sum+=v*v;else if(lane==3)sum+=u*dz;else sum+=v*dz;}q.second[lane]=sum;}
 __syncthreads();
 if(lane==0){double suu=q.second[0],suv=q.second[1],svv=q.second[2],suz=q.second[3],svz=q.second[4];
 double tr=suu+svv,det=fma(suu,svv,-(suv*suv)),disc=sqrt(fmax(0.,fma(tr*tr,.25,-det))),l1=fma(tr,.5,disc),l2=fma(tr,.5,-disc),b=0,c=0;
 if(l1>1e-12*m){double e1u,e1v;if(fabs(suv)>1e-12*l1){e1u=l1-svv;e1v=suv;}else if(suu>=svv){e1u=1;e1v=0;}else{e1u=0;e1v=1;}
 double ie=1./sqrt(fma(e1v,e1v,e1u*e1u));e1u*=ie;e1v*=ie;
 double g1=fma(e1v,svz,e1u*suz)/l1,g2=l2>1e-12*l1?fma(-e1v,suz,e1u*svz)/l2:0.;b=fma(-e1v,g2,g1*e1u);c=fma(e1v,g1,g2*e1u);}
 D.a=fma(-c,mv,fma(sz,im,-(b*mu)));D.b=b;D.c=c;}
 __syncthreads();
}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__device__ void collective_plane_r(SimplifierWork W,SimplifierNode& D,int m,SimplifierCollectiveState& q){
 int lane=threadIdx.x;reg_real::Scalar<Real> ix=reg_real::Scalar<Real>(1.)/reg_real::Buffer<Real>(&D.sx)[0],iy=reg_real::Scalar<Real>(1.)/reg_real::Buffer<Real>(&D.sy)[0],im=reg_real::Scalar<Real>(1.)/m;
 if(lane<3){reg_real::Scalar<Real> sum=0;for(int j=0;j<m;++j){int i=W.inliers[j];
 if(lane==0)sum+=(reg_real::Buffer<Real>(const_cast<double*>(W.x))[i]-reg_real::Buffer<Real>(&D.cx)[0])*ix;else if(lane==1)sum+=(reg_real::Buffer<Real>(const_cast<double*>(W.y))[i]-reg_real::Buffer<Real>(&D.cy)[0])*iy;else sum+=reg_real::Buffer<Real>(const_cast<double*>(W.z))[i];}reg_real::Buffer<Real>(q.first)[lane]=sum;}
 __syncthreads();
 reg_real::Scalar<Real> mu=reg_real::Buffer<Real>(q.first)[0]*im,mv=reg_real::Buffer<Real>(q.first)[1]*im,sz=reg_real::Buffer<Real>(q.first)[2];
 if(lane<5){reg_real::Scalar<Real> sum=0;for(int j=0;j<m;++j){int i=W.inliers[j];
 reg_real::Scalar<Real> u=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(W.x))[i]-reg_real::Buffer<Real>(&D.cx)[0],ix,-mu),v=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(W.y))[i]-reg_real::Buffer<Real>(&D.cy)[0],iy,-mv),dz=reg_real::Math<Real>::fma(-sz,im,reg_real::Buffer<Real>(const_cast<double*>(W.z))[i]);
 if(lane==0)sum=reg_real::Math<Real>::fma(u,u,sum);else if(lane==1)sum=reg_real::Math<Real>::fma(u,v,sum);else if(lane==2)sum+=v*v;else if(lane==3)sum+=u*dz;else sum+=v*dz;}reg_real::Buffer<Real>(q.second)[lane]=sum;}
 __syncthreads();
 if(lane==0){reg_real::Scalar<Real> suu=reg_real::Buffer<Real>(q.second)[0],suv=reg_real::Buffer<Real>(q.second)[1],svv=reg_real::Buffer<Real>(q.second)[2],suz=reg_real::Buffer<Real>(q.second)[3],svz=reg_real::Buffer<Real>(q.second)[4];
 reg_real::Scalar<Real> tr=suu+svv,det=reg_real::Math<Real>::fma(suu,svv,-(suv*suv)),disc=reg_real::Math<Real>::sqrt(reg_real::Math<Real>::max(reg_real::Scalar<Real>(0.),reg_real::Math<Real>::fma(tr*tr,reg_real::Scalar<Real>(.25),-det))),l1=reg_real::Math<Real>::fma(tr,reg_real::Scalar<Real>(.5),disc),l2=reg_real::Math<Real>::fma(tr,reg_real::Scalar<Real>(.5),-disc),b=0,c=0;
 if(l1>reg_real::Scalar<Real>(1e-12)*m){reg_real::Scalar<Real> e1u,e1v;if(reg_real::Math<Real>::abs(suv)>reg_real::Scalar<Real>(1e-12)*l1){e1u=l1-svv;e1v=suv;}else if(suu>=svv){e1u=1;e1v=0;}else{e1u=0;e1v=1;}
 reg_real::Scalar<Real> ie=reg_real::Scalar<Real>(1.)/reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(e1v,e1v,e1u*e1u));e1u*=ie;e1v*=ie;
 reg_real::Scalar<Real> g1=reg_real::Math<Real>::fma(e1v,svz,e1u*suz)/l1,g2=l2>reg_real::Scalar<Real>(1e-12)*l1?reg_real::Math<Real>::fma(-e1v,suz,e1u*svz)/l2:reg_real::Scalar<Real>(0.);b=reg_real::Math<Real>::fma(-e1v,g2,g1*e1u);c=reg_real::Math<Real>::fma(e1v,g1,g2*e1u);}
 reg_real::Buffer<Real>(&D.a)[0]=reg_real::Math<Real>::fma(-c,mv,reg_real::Math<Real>::fma(sz,im,-(b*mu)));reg_real::Buffer<Real>(&D.b)[0]=b;reg_real::Buffer<Real>(&D.c)[0]=c;}
 __syncthreads();
}

// Scalar compaction keeps the exact c++ rejection-count condition, including ties.
__global__ void simplify_fit_collective(SimplifierWork W,int count,const int* offsets,double* scratch,int* inliers,int* cursors){
 int id=blockIdx.x;if(id>=count)return;int off=offsets[id],len=offsets[id+1]-off;
 W.r=scratch+size_t(3)*off;W.ar=W.r+len;W.s=W.ar+len;W.inliers=inliers+off;
 if(len<64){if(threadIdx.x==0){W.fit(id);if(W.nodes[id].leaf())for(int j=W.nodes[id].begin;j<W.nodes[id].end;++j)W.leafOf[j]=id;}return;}
 __shared__ SimplifierCollectiveState q;auto& D=W.nodes[id];int* left=cursors+size_t(2)*off;int* right=left+len;
 if(threadIdx.x==0){D.cx=(D.rect[0]+D.rect[2])*.5;D.cy=(D.rect[1]+D.rect[3])*.5;D.sx=fmax((D.rect[2]-D.rect[0])*.5,1e-300);D.sy=fmax((D.rect[3]-D.rect[1])*.5,1e-300);
 q.maxrej=int(W.rejectFraction*len);if(q.maxrej<1)q.maxrej=1;if(q.maxrej>len-3)q.maxrej=len-3;q.m=len;}
 for(int i=threadIdx.x;i<len;i+=blockDim.x)W.inliers[i]=W.index[D.begin+i];__syncthreads();
 for(int iteration=0;;++iteration){collective_plane(W,D,q.m,q);
 for(int i=threadIdx.x;i<len;i+=blockDim.x){int j=W.index[D.begin+i];W.r[i]=W.z[j]-D.plane(W.x[j],W.y[j]);W.ar[i]=fabs(W.r[i]);W.s[i]=W.r[i];}__syncthreads();
 double med=collective_median(W.s,len,left,right,q);
 for(int i=threadIdx.x;i<len;i+=blockDim.x)W.s[i]=fabs(W.r[i]-med);__syncthreads();
 double sigma=1.4826*collective_median(W.s,len,left,right,q);
 if(threadIdx.x==0){D.sigma=sigma;q.nc=0;double cutoff=4.*D.sigma;for(int i=0;i<len;++i)if(W.ar[i]>cutoff)++q.nc;q.nr=min(q.nc,q.maxrej);q.cutoff=cutoff;}
 __syncthreads();
 if(q.nc>q.maxrej){for(int i=threadIdx.x;i<len;i+=blockDim.x)W.s[i]=W.ar[i];__syncthreads();double cutoff=collective_rank(W.s,len,len-q.maxrej,left,right,q);
 if(threadIdx.x==0){q.cutoff=cutoff;q.nr=0;for(int i=0;i<len;++i)if(W.ar[i]>cutoff)++q.nr;if(q.nr>q.maxrej)q.nr=q.maxrej;}__syncthreads();}
 if(threadIdx.x==0){q.stop=!q.nr||iteration==2||q.maxrej==0;
 if(q.stop){D.raw=0;for(int i=0,c=0;i<len;++i)if(q.maxrej==0||!(W.ar[i]>q.cutoff)||++c>q.nr)D.raw=fmax(D.raw,W.ar[i]);D.threshold=D.raw;}
 else{q.m=0;for(int i=0,c=0;i<len;++i)if(!(W.ar[i]>q.cutoff)||++c>q.nr)W.inliers[q.m++]=W.index[D.begin+i];}}
 __syncthreads();if(q.stop)break;}
 if(D.leaf())for(int j=D.begin+threadIdx.x;j<D.end;j+=blockDim.x)W.leafOf[j]=id;
}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__global__ void simplify_fit_collective_r(SimplifierWork W,int count,const int* offsets,reg_real::Buffer<Real>  scratch,int* inliers,int* cursors){
 int id=blockIdx.x;if(id>=count)return;int off=offsets[id],len=offsets[id+1]-off;
 W.r=scratch.raw+size_t(3)*off;W.ar=W.r+len;W.s=W.ar+len;W.inliers=inliers+off;
 if(len<64){if(threadIdx.x==0){W.fit_r<Real>(id);if(W.nodes[id].leaf())for(int j=W.nodes[id].begin;j<W.nodes[id].end;++j)W.leafOf[j]=id;}return;}
 __shared__ SimplifierCollectiveState q;auto& D=W.nodes[id];int* left=cursors+size_t(2)*off;int* right=left+len;
 if(threadIdx.x==0){reg_real::Buffer<Real>(&D.cx)[0]=(reg_real::Buffer<Real>(D.rect)[0]+reg_real::Buffer<Real>(D.rect)[2])*reg_real::Scalar<Real>(.5);reg_real::Buffer<Real>(&D.cy)[0]=(reg_real::Buffer<Real>(D.rect)[1]+reg_real::Buffer<Real>(D.rect)[3])*reg_real::Scalar<Real>(.5);reg_real::Buffer<Real>(&D.sx)[0]=reg_real::Math<Real>::max((reg_real::Buffer<Real>(D.rect)[2]-reg_real::Buffer<Real>(D.rect)[0])*reg_real::Scalar<Real>(.5),reg_real::Scalar<Real>(1e-300));reg_real::Buffer<Real>(&D.sy)[0]=reg_real::Math<Real>::max((reg_real::Buffer<Real>(D.rect)[3]-reg_real::Buffer<Real>(D.rect)[1])*reg_real::Scalar<Real>(.5),reg_real::Scalar<Real>(1e-300));
 q.maxrej=int(W.rejectFraction*len);if(q.maxrej<1)q.maxrej=1;if(q.maxrej>len-3)q.maxrej=len-3;q.m=len;}
 for(int i=threadIdx.x;i<len;i+=blockDim.x)W.inliers[i]=W.index[D.begin+i];__syncthreads();
 for(int iteration=0;;++iteration){collective_plane_r<Real>(W,D,q.m,q);
 for(int i=threadIdx.x;i<len;i+=blockDim.x){int j=W.index[D.begin+i];reg_real::Buffer<Real>(const_cast<double*>(W.r))[i]=reg_real::Buffer<Real>(const_cast<double*>(W.z))[j]-D.plane_r<Real>(reg_real::Buffer<Real>(const_cast<double*>(W.x))[j],reg_real::Buffer<Real>(const_cast<double*>(W.y))[j]);reg_real::Buffer<Real>(const_cast<double*>(W.ar))[i]=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(W.r))[i]);reg_real::Buffer<Real>(const_cast<double*>(W.s))[i]=reg_real::Buffer<Real>(const_cast<double*>(W.r))[i];}__syncthreads();
 reg_real::Scalar<Real> med=collective_median_r<Real>(W.s,len,left,right,q);
 for(int i=threadIdx.x;i<len;i+=blockDim.x)reg_real::Buffer<Real>(const_cast<double*>(W.s))[i]=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(W.r))[i]-med);__syncthreads();
 reg_real::Scalar<Real> sigma=reg_real::Scalar<Real>(1.4826)*collective_median_r<Real>(W.s,len,left,right,q);
 if(threadIdx.x==0){reg_real::Buffer<Real>(&D.sigma)[0]=sigma;q.nc=0;reg_real::Scalar<Real> cutoff=reg_real::Scalar<Real>(4.)*reg_real::Buffer<Real>(&D.sigma)[0];for(int i=0;i<len;++i)if(reg_real::Buffer<Real>(const_cast<double*>(W.ar))[i]>cutoff)++q.nc;q.nr=min(q.nc,q.maxrej);reg_real::Buffer<Real>(&q.cutoff)[0]=cutoff;}
 __syncthreads();
 if(q.nc>q.maxrej){for(int i=threadIdx.x;i<len;i+=blockDim.x)reg_real::Buffer<Real>(const_cast<double*>(W.s))[i]=reg_real::Buffer<Real>(const_cast<double*>(W.ar))[i];__syncthreads();reg_real::Scalar<Real> cutoff=collective_rank(W.s,len,len-q.maxrej,left,right,q);
 if(threadIdx.x==0){reg_real::Buffer<Real>(&q.cutoff)[0]=cutoff;q.nr=0;for(int i=0;i<len;++i)if(reg_real::Buffer<Real>(const_cast<double*>(W.ar))[i]>cutoff)++q.nr;if(q.nr>q.maxrej)q.nr=q.maxrej;}__syncthreads();}
 if(threadIdx.x==0){q.stop=!q.nr||iteration==2||q.maxrej==0;
 if(q.stop){reg_real::Buffer<Real>(&D.raw)[0]=0;for(int i=0,c=0;i<len;++i)if(q.maxrej==0||!(reg_real::Buffer<Real>(const_cast<double*>(W.ar))[i]>reg_real::Buffer<Real>(&q.cutoff)[0])||++c>q.nr)reg_real::Buffer<Real>(&D.raw)[0]=reg_real::Math<Real>::max(reg_real::Buffer<Real>(&D.raw)[0],reg_real::Buffer<Real>(const_cast<double*>(W.ar))[i]);reg_real::Buffer<Real>(&D.threshold)[0]=reg_real::Buffer<Real>(&D.raw)[0];}
 else{q.m=0;for(int i=0,c=0;i<len;++i)if(!(reg_real::Buffer<Real>(const_cast<double*>(W.ar))[i]>reg_real::Buffer<Real>(&q.cutoff)[0])||++c>q.nr)W.inliers[q.m++]=W.index[D.begin+i];}}
 __syncthreads();if(q.stop)break;}
 if(D.leaf())for(int j=D.begin+threadIdx.x;j<D.end;j+=blockDim.x)W.leafOf[j]=id;
}

__global__ void simplify_flatness_collective(SimplifierWork W,int count,const int* offsets,double* scratch,int* cursors){
 int id=blockIdx.x;if(id>=count||W.nodes[id].leaf())return;auto& D=W.nodes[id];if(D.threshold<0)return;int len=D.end-D.begin,off=offsets[id];W.s=scratch+size_t(3)*off;
 if(len<64){if(threadIdx.x==0)W.flatness(id);return;}
 __shared__ SimplifierCollectiveState q;int* left=cursors+size_t(2)*off;int* right=left+len;
 for(int i=threadIdx.x;i<len;i+=blockDim.x)W.s[i]=W.nodes[W.leafOf[D.begin+i]].sigma;__syncthreads();
 double sig=collective_median(W.s,len,left,right,q);if(threadIdx.x==0)D.pooled=sig;__syncthreads();
 double t=0;for(int pos=D.begin+threadIdx.x;pos<D.end;pos+=blockDim.x){auto& L=W.nodes[W.leafOf[pos]];int j=W.index[pos];double d,allowance;
 if(L.threshold>=0){d=fabs(D.plane(W.x[j],W.y[j])-L.plane(W.x[j],W.y[j]));allowance=4.*sig*sqrt(3./(L.end-L.begin));}
 else{d=fabs(D.plane(W.x[j],W.y[j])-W.z[j]);allowance=4.*sig;}if(d-allowance>t)t=d-allowance;}
 q.reduction[threadIdx.x]=t;__syncthreads();for(int span=64;span;span/=2){if(threadIdx.x<span&&q.reduction[threadIdx.x+span]>q.reduction[threadIdx.x])q.reduction[threadIdx.x]=q.reduction[threadIdx.x+span];__syncthreads();}
 if(threadIdx.x==0)D.threshold=fmin(q.reduction[0],D.raw);
}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__global__ void simplify_flatness_collective_r(SimplifierWork W,int count,const int* offsets,reg_real::Buffer<Real>  scratch,int* cursors){
 int id=blockIdx.x;if(id>=count||W.nodes[id].leaf())return;auto& D=W.nodes[id];if(reg_real::Buffer<Real>(&D.threshold)[0]<0)return;int len=D.end-D.begin,off=offsets[id];W.s=scratch.raw+size_t(3)*off;
 if(len<64){if(threadIdx.x==0)W.flatness_r<Real>(id);return;}
 __shared__ SimplifierCollectiveState q;int* left=cursors+size_t(2)*off;int* right=left+len;
 for(int i=threadIdx.x;i<len;i+=blockDim.x)reg_real::Buffer<Real>(const_cast<double*>(W.s))[i]=W.nodes[W.leafOf[D.begin+i]].sigma;__syncthreads();
 reg_real::Scalar<Real> sig=collective_median_r<Real>(W.s,len,left,right,q);if(threadIdx.x==0)reg_real::Buffer<Real>(&D.pooled)[0]=sig;__syncthreads();
 reg_real::Scalar<Real> t=0;for(int pos=D.begin+threadIdx.x;pos<D.end;pos+=blockDim.x){auto& L=W.nodes[W.leafOf[pos]];int j=W.index[pos];reg_real::Scalar<Real> d,allowance;
 if(reg_real::Buffer<Real>(&L.threshold)[0]>=0){d=reg_real::Math<Real>::abs(D.plane_r<Real>(reg_real::Buffer<Real>(const_cast<double*>(W.x))[j],reg_real::Buffer<Real>(const_cast<double*>(W.y))[j])-L.plane_r<Real>(reg_real::Buffer<Real>(const_cast<double*>(W.x))[j],reg_real::Buffer<Real>(const_cast<double*>(W.y))[j]));allowance=reg_real::Scalar<Real>(4.)*sig*reg_real::Math<Real>::sqrt(reg_real::Scalar<Real>(3.)/(L.end-L.begin));}
 else{d=reg_real::Math<Real>::abs(D.plane_r<Real>(reg_real::Buffer<Real>(const_cast<double*>(W.x))[j],reg_real::Buffer<Real>(const_cast<double*>(W.y))[j])-reg_real::Buffer<Real>(const_cast<double*>(W.z))[j]);allowance=reg_real::Scalar<Real>(4.)*sig;}if(d-allowance>t)t=d-allowance;}
 reg_real::Buffer<Real>(q.reduction)[threadIdx.x]=t;__syncthreads();for(int span=64;span;span/=2){if(threadIdx.x<span&&reg_real::Buffer<Real>(q.reduction)[threadIdx.x+span]>reg_real::Buffer<Real>(q.reduction)[threadIdx.x])reg_real::Buffer<Real>(q.reduction)[threadIdx.x]=reg_real::Buffer<Real>(q.reduction)[threadIdx.x+span];__syncthreads();}
 if(threadIdx.x==0)reg_real::Buffer<Real>(&D.threshold)[0]=reg_real::Math<Real>::min(reg_real::Buffer<Real>(q.reduction)[0],reg_real::Buffer<Real>(&D.raw)[0]);
}

__global__ void simplify_hulls_collective(SimplifierWork W,int count,const int* offsets,int* sorted,int* hull,int* hullcounts){
 int id=blockIdx.x;if(id>=count)return;auto& D=W.nodes[id];int len=D.end-D.begin;if(D.threshold<0){if(threadIdx.x==0)hullcounts[id]=0;return;}
 W.sorted=sorted+offsets[id];W.hull=hull+size_t(2)*offsets[id];
 if(len<64){if(threadIdx.x==0){int m=W.make_hull(id);hullcounts[id]=m;D.hullsize=min(m+1,len);}return;}
 __shared__ int unsafe;
 if(threadIdx.x==0)unsafe=0;__syncthreads();
 for(int i=threadIdx.x;i<len;i+=blockDim.x){int j=W.index[D.begin+i];if(!isfinite(W.x[j])||!isfinite(W.y[j]))atomicExch(&unsafe,1);W.sorted[i]=D.begin+i;}
 __syncthreads();if(unsafe){if(threadIdx.x==0){int m=W.make_hull(id);hullcounts[id]=m;D.hullsize=min(m+1,len);}return;}
 int* source=W.sorted;int* target=W.hull;
 // Position breaks coordinate ties: this is exactly the old stable order.
 // Binary merge ranks preserve that unique total order without FP64 sums.
 for(int span=1;span<len;span*=2){
  for(int i=threadIdx.x;i<len;i+=blockDim.x){int base=(i/(2*span))*(2*span),mid=min(len,base+span),end=min(len,base+2*span);bool left=i<mid;int first=left?mid:base,last=left?end:mid,key=source[i];
   int lo=first,hi=last;while(lo<hi){int m=lo+(hi-lo)/2;bool before=left?W.hull_order_less(source[m],key):!W.hull_order_less(key,source[m]);if(before)lo=m+1;else hi=m;}
   target[base+(left?i-base:i-mid)+(lo-first)]=key;}
  __syncthreads();int* swap=source;source=target;target=swap;
 }
 if(source!=W.sorted){for(int i=threadIdx.x;i<len;i+=blockDim.x)W.sorted[i]=source[i];__syncthreads();}
 if(threadIdx.x==0){int k=0;for(int i=0;i<len;++i){while(k>=2&&W.cross(W.hull[k-2],W.hull[k-1],W.sorted[i])<=0)--k;W.hull[k++]=W.sorted[i];}
  for(int i=len-2,t=k+1;i>=0;--i){while(k>=t&&W.cross(W.hull[k-2],W.hull[k-1],W.sorted[i])<=0)--k;W.hull[k++]=W.sorted[i];}
  int m=k>1?k-1:1;hullcounts[id]=m;D.hullsize=min(m+1,len);}
}
struct SimplifierEmitPlan {
 SimplifierWork w;const int* hullcounts;int* ids;int* offsets;int count=0,total=0;
 __device__ void visit(int id,double tol){
  if(id<0)return;
  int st[256];int top=0;st[top++]=id;
  while(top){
   int cur=st[--top];if(cur<0)continue;
   auto& d=w.nodes[cur];int len=d.end-d.begin;
   if((d.threshold>=0&&d.threshold<=tol)||d.leaf()){ids[count]=cur;offsets[count++]=total;total+=(d.threshold>=0&&d.threshold<=tol&&d.hullsize<len)?hullcounts[cur]+1:len;continue;}
   for(int k=3;k>=0;--k)if(d.child[k]>=0&&top<256)st[top++]=d.child[k];
  }
 }
};
__global__ void simplify_plan_ordered(SimplifierWork W,int count,int maxpoints,double* tol,int* outcount,const int* hullcounts,int* ids,int* offsets,int* plansize){
 if(threadIdx.x||blockIdx.x)return;W.nn=count;W.count=0;double t=*tol;
 if(maxpoints>0&&W.length(0,t)>maxpoints){int nt=0;for(int i=0;i<W.nn;++i)if(W.nodes[i].threshold>=0)W.thresholds[nt++]=W.nodes[i].threshold;W.sort_double(W.thresholds,nt);int lo=0,hi=nt-1;while(lo<=hi&&W.thresholds[lo]<=t)++lo;
 if(lo<=hi){int best=-1;while(lo<=hi){int mid=(lo+hi)>>1;if(W.length(0,W.thresholds[mid])<=maxpoints){best=mid;hi=mid-1;}else lo=mid+1;}t=W.thresholds[best>=0?best:nt-1];}}
 SimplifierEmitPlan plan{W,hullcounts,ids,offsets};plan.visit(0,t);offsets[plan.count]=plan.total;*plansize=plan.count;*outcount=plan.total;*tol=t;
}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__global__ void simplify_plan_ordered_r(SimplifierWork W,int count,int maxpoints,reg_real::Buffer<Real>  tol,int* outcount,const int* hullcounts,int* ids,int* offsets,int* plansize){
 if(threadIdx.x||blockIdx.x)return;W.nn=count;W.count=0;reg_real::Scalar<Real> t=*tol;
 if(maxpoints>0&&W.length_r<Real>(0,t)>maxpoints){int nt=0;for(int i=0;i<W.nn;++i)if(W.nodes[i].threshold>=0)reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[nt++]=W.nodes[i].threshold;W.sort_double(W.thresholds,nt);int lo=0,hi=nt-1;while(lo<=hi&&reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[lo]<=t)++lo;
 if(lo<=hi){int best=-1;while(lo<=hi){int mid=(lo+hi)>>1;if(W.length_r<Real>(0,reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[mid])<=maxpoints){best=mid;hi=mid-1;}else lo=mid+1;}t=reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[best>=0?best:nt-1];}}
 SimplifierEmitPlan plan{W,hullcounts,ids,offsets};plan.visit(0,double(t));offsets[plan.count]=plan.total;*plansize=plan.count;*outcount=plan.total;*tol=t;
}

__global__ void simplify_emit_collective(SimplifierWork W,const int* layout_offsets,const int* hull,const int* hullcounts,const int* ids,const int* offsets,const int* plansize,const double* tol){
 int task=blockIdx.x;if(task>=*plansize)return;int id=ids[task],base=offsets[task];auto& D=W.nodes[id];int len=D.end-D.begin;double t=*tol;bool accepted=D.threshold>=0&&D.threshold<=t;
 if(accepted&&D.hullsize<len){int m=hullcounts[id];for(int i=threadIdx.x;i<m;i+=blockDim.x){int j=W.index[hull[size_t(2)*layout_offsets[id]+i]];double x=W.x[j],y=W.y[j];W.ox[base+i]=x;W.oy[base+i]=y;W.oz[base+i]=W.value(id,x,y,t);}
 __shared__ double center[2];if(threadIdx.x<2){double sum=0;for(int i=D.begin;i<D.end;++i)sum+=threadIdx.x==0?W.x[W.index[i]]:W.y[W.index[i]];center[threadIdx.x]=sum*(1./len);}__syncthreads();
 if(threadIdx.x==0){W.ox[base+m]=center[0];W.oy[base+m]=center[1];W.oz[base+m]=W.value(id,center[0],center[1],t);}}
 else for(int i=threadIdx.x;i<len;i+=blockDim.x){int j=W.index[D.begin+i];double x=W.x[j],y=W.y[j];W.ox[base+i]=x;W.oy[base+i]=y;W.oz[base+i]=accepted?W.value(id,x,y,t):W.z[j];}
}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__global__ void simplify_emit_collective_r(SimplifierWork W,const int* layout_offsets,const int* hull,const int* hullcounts,const int* ids,const int* offsets,const int* plansize,reg_real::ConstBuffer<Real>  tol){
 int task=blockIdx.x;if(task>=*plansize)return;int id=ids[task],base=offsets[task];auto& D=W.nodes[id];int len=D.end-D.begin;reg_real::Scalar<Real> t=*tol;bool accepted=reg_real::Buffer<Real>(&D.threshold)[0]>=0&&reg_real::Buffer<Real>(&D.threshold)[0]<=t;
 if(accepted&&D.hullsize<len){int m=hullcounts[id];for(int i=threadIdx.x;i<m;i+=blockDim.x){int j=W.index[hull[size_t(2)*layout_offsets[id]+i]];reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(W.x))[j],y=reg_real::Buffer<Real>(const_cast<double*>(W.y))[j];reg_real::Buffer<Real>(const_cast<double*>(W.ox))[base+i]=x;reg_real::Buffer<Real>(const_cast<double*>(W.oy))[base+i]=y;reg_real::Buffer<Real>(const_cast<double*>(W.oz))[base+i]=W.value_r<Real>(id,x,y,t);}
 __shared__ reg_real::Scalar<Real> center[2];if(threadIdx.x<2){reg_real::Scalar<Real> sum=0;for(int i=D.begin;i<D.end;++i)sum+=threadIdx.x==0?reg_real::Buffer<Real>(const_cast<double*>(W.x))[W.index[i]]:reg_real::Buffer<Real>(const_cast<double*>(W.y))[W.index[i]];center[threadIdx.x]=sum*(reg_real::Scalar<Real>(1.)/len);}__syncthreads();
 if(threadIdx.x==0){reg_real::Buffer<Real>(const_cast<double*>(W.ox))[base+m]=center[0];reg_real::Buffer<Real>(const_cast<double*>(W.oy))[base+m]=center[1];reg_real::Buffer<Real>(const_cast<double*>(W.oz))[base+m]=W.value_r<Real>(id,center[0],center[1],t);}}
 else for(int i=threadIdx.x;i<len;i+=blockDim.x){int j=W.index[D.begin+i];reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(W.x))[j],y=reg_real::Buffer<Real>(const_cast<double*>(W.y))[j];reg_real::Buffer<Real>(const_cast<double*>(W.ox))[base+i]=x;reg_real::Buffer<Real>(const_cast<double*>(W.oy))[base+i]=y;reg_real::Buffer<Real>(const_cast<double*>(W.oz))[base+i]=accepted?W.value_r<Real>(id,x,y,t):reg_real::Buffer<Real>(const_cast<double*>(W.z))[j];}
}

} // namespace wbpp_distortion
