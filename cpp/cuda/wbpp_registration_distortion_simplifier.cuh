// Independently implemented CUDA; native DLLs are development oracles only.
#pragma once
#include "wbpp_registration_precision.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include "wbpp_registration_order_statistics.cuh"
namespace wbpp_distortion {
struct SimplifierNode {
 double rect[4],cx,cy,sx,sy,a,b,c,raw,sigma,pooled,threshold;
 int begin,end,child[4],hullsize;
 __device__ bool leaf()const{return child[0]<0&&child[1]<0&&child[2]<0&&child[3]<0;}
 __device__ double plane(double x,double y)const{return a+b*(x-cx)/sx+c*(y-cy)/sy;}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__device__ reg_real::Scalar<Real> plane_r(reg_real::Scalar<Real> x,reg_real::Scalar<Real> y)const{using S=reg_real::Scalar<Real>;return S(a)+S(b)*(x-S(cx))/S(sx)+S(c)*(y-S(cy))/S(sy);}

};
struct SimplifierWork {
 const double *x,*y,*z;int n,nn,count;float rejectFraction=.1f;
 SimplifierNode*nodes;int *index,*leafOf,*inliers,*sorted,*hull;
 double *r,*ar,*s,*thresholds,*ox,*oy,*oz;
  __device__ void sort_double(double*v,int len){scalar_sort(v,len);}
  __device__ double median(double*v,int len){return scalar_median(v,len);}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__device__ reg_real::Scalar<Real> median_r(double*v,int len){
   using S=reg_real::Scalar<Real>;
   if(len<=32||scalar_order_requires_stability(v,len)){scalar_insertion_sort(v,len);return len&1?S(v[len/2]):reg_real::Scalar<Real>(.5)*(S(v[len/2-1])+S(v[len/2]));}
   S upper=scalar_select_rank(v,len,len/2);return len&1?upper:reg_real::Scalar<Real>(.5)*(S(scalar_select_rank(v,len,len/2-1))+upper);
  }

 __device__ int partition(int begin,int end,const double*p,double v){int k=begin;for(int i=begin;i<end;++i)if(p[index[i]]<=v){int a=index[k];index[k++]=index[i];index[i]=a;}return k;}
 __device__ int build(int begin,int end,double x0,double y0,double x1,double y1){
  struct BuildTask{int parent,slot,begin,end;double x0,y0,x1,y1;};
  BuildTask st[256];int top=0,root=-1;
  st[top++]={-1,0,begin,end,x0,y0,x1,y1};
  while(top){
   BuildTask t=st[--top];
   if(t.begin==t.end)continue;
   int id=nn++;auto&N=nodes[id];N.begin=t.begin;N.end=t.end;
   N.rect[0]=t.x0;N.rect[1]=t.y0;N.rect[2]=t.x1;N.rect[3]=t.y1;N.hullsize=-1;N.threshold=-1;N.sigma=N.pooled=0;
   for(int k=0;k<4;++k)N.child[k]=-1;
   if(t.parent<0)root=id;else nodes[t.parent].child[t.slot]=id;
   double xm=(t.x0+t.x1)*.5,ym=(t.y0+t.y1)*.5;
   if(t.end-t.begin<=15||xm-t.x0<1e-8||t.x1-xm<1e-8||ym-t.y0<1e-8||t.y1-ym<1e-8)continue;
   int mx=partition(t.begin,t.end,x,xm),my0=partition(t.begin,mx,y,ym),my1=partition(mx,t.end,y,ym);
   int cuts[5]={t.begin,my0,mx,my1,t.end};
   bool degenerate=false;for(int k=0;k<4;++k)if(cuts[k+1]-cuts[k]==t.end-t.begin){degenerate=true;break;}
   if(degenerate||top+4>256)continue;
   // Push in reverse of recursive visitation order (0, 2, 1, 3) for identical nn IDs.
   st[top++]={id,3,my1,t.end,xm,ym,t.x1,t.y1};
   st[top++]={id,1,mx,my1,xm,t.y0,t.x1,ym};
   st[top++]={id,2,my0,mx,t.x0,ym,xm,t.y1};
   st[top++]={id,0,t.begin,my0,t.x0,t.y0,xm,ym};
  }
  return root;
 }
 __device__ void fit_plane(SimplifierNode&D,int m){
  double su=0,sv=0,sz=0,ix=1./D.sx,iy=1./D.sy,im=1./m;
  for(int j=0;j<m;++j){int i=inliers[j];su+=(x[i]-D.cx)*ix;sv+=(y[i]-D.cy)*iy;sz+=z[i];}
  double mu=su*im,mv=sv*im,mz=sz*im,suu=0,suv=0,svv=0,suz=0,svz=0;
  for(int j=0;j<m;++j){int i=inliers[j];double u=fma(x[i]-D.cx,ix,-mu),v=fma(y[i]-D.cy,iy,-mv),dz=fma(-sz,im,z[i]);suu=fma(u,u,suu);suv=fma(u,v,suv);svv+=v*v;suz+=u*dz;svz+=v*dz;}
  double tr=suu+svv,det=fma(suu,svv,-(suv*suv)),disc=sqrt(fmax(0.,fma(tr*tr,.25,-det))),l1=fma(tr,.5,disc),l2=fma(tr,.5,-disc),b=0,c=0;
  if(l1>1e-12*m){double e1u,e1v;if(fabs(suv)>1e-12*l1){e1u=l1-svv;e1v=suv;}else if(suu>=svv){e1u=1;e1v=0;}else{e1u=0;e1v=1;}
   double ie=1./sqrt(fma(e1v,e1v,e1u*e1u));e1u*=ie;e1v*=ie;
   double g1=fma(e1v,svz,e1u*suz)/l1,g2=l2>1e-12*l1?fma(-e1v,suz,e1u*svz)/l2:0.;b=fma(-e1v,g2,g1*e1u);c=fma(e1v,g1,g2*e1u);
  }D.a=fma(-c,mv,fma(sz,im,-(b*mu)));D.b=b;D.c=c;
 }
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__device__ void fit_plane_r(SimplifierNode&D,int m){
  reg_real::Scalar<Real> su=0,sv=0,sz=0,ix=reg_real::Scalar<Real>(1.)/reg_real::Buffer<Real>(&D.sx)[0],iy=reg_real::Scalar<Real>(1.)/reg_real::Buffer<Real>(&D.sy)[0],im=reg_real::Scalar<Real>(1.)/m;
  for(int j=0;j<m;++j){int i=inliers[j];su+=(reg_real::Buffer<Real>(const_cast<double*>(x))[i]-reg_real::Buffer<Real>(&D.cx)[0])*ix;sv+=(reg_real::Buffer<Real>(const_cast<double*>(y))[i]-reg_real::Buffer<Real>(&D.cy)[0])*iy;sz+=reg_real::Buffer<Real>(const_cast<double*>(z))[i];}
  reg_real::Scalar<Real> mu=su*im,mv=sv*im,mz=sz*im,suu=0,suv=0,svv=0,suz=0,svz=0;
  for(int j=0;j<m;++j){int i=inliers[j];reg_real::Scalar<Real> u=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(x))[i]-reg_real::Buffer<Real>(&D.cx)[0],ix,-mu),v=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(y))[i]-reg_real::Buffer<Real>(&D.cy)[0],iy,-mv),dz=reg_real::Math<Real>::fma(-sz,im,reg_real::Buffer<Real>(const_cast<double*>(z))[i]);suu=reg_real::Math<Real>::fma(u,u,suu);suv=reg_real::Math<Real>::fma(u,v,suv);svv+=v*v;suz+=u*dz;svz+=v*dz;}
  reg_real::Scalar<Real> tr=suu+svv,det=reg_real::Math<Real>::fma(suu,svv,-(suv*suv)),disc=reg_real::Math<Real>::sqrt(reg_real::Math<Real>::max(reg_real::Scalar<Real>(0.),reg_real::Math<Real>::fma(tr*tr,reg_real::Scalar<Real>(.25),-det))),l1=reg_real::Math<Real>::fma(tr,reg_real::Scalar<Real>(.5),disc),l2=reg_real::Math<Real>::fma(tr,reg_real::Scalar<Real>(.5),-disc),b=0,c=0;
  if(l1>reg_real::Scalar<Real>(1e-12)*m){reg_real::Scalar<Real> e1u,e1v;if(reg_real::Math<Real>::abs(suv)>reg_real::Scalar<Real>(1e-12)*l1){e1u=l1-svv;e1v=suv;}else if(suu>=svv){e1u=1;e1v=0;}else{e1u=0;e1v=1;}
   reg_real::Scalar<Real> ie=reg_real::Scalar<Real>(1.)/reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(e1v,e1v,e1u*e1u));e1u*=ie;e1v*=ie;
   reg_real::Scalar<Real> g1=reg_real::Math<Real>::fma(e1v,svz,e1u*suz)/l1,g2=l2>reg_real::Scalar<Real>(1e-12)*l1?reg_real::Math<Real>::fma(-e1v,suz,e1u*svz)/l2:reg_real::Scalar<Real>(0.);b=reg_real::Math<Real>::fma(-e1v,g2,g1*e1u);c=reg_real::Math<Real>::fma(e1v,g1,g2*e1u);
  }reg_real::Buffer<Real>(&D.a)[0]=reg_real::Math<Real>::fma(-c,mv,reg_real::Math<Real>::fma(sz,im,-(b*mu)));reg_real::Buffer<Real>(&D.b)[0]=b;reg_real::Buffer<Real>(&D.c)[0]=c;
 }

 __device__ void fit(int id){auto&D=nodes[id];int len=D.end-D.begin;if(len<3)return;
  D.cx=(D.rect[0]+D.rect[2])*.5;D.cy=(D.rect[1]+D.rect[3])*.5;D.sx=fmax((D.rect[2]-D.rect[0])*.5,1e-300);D.sy=fmax((D.rect[3]-D.rect[1])*.5,1e-300);
  int maxrej=int(rejectFraction*len);if(maxrej<1)maxrej=1;if(maxrej>len-3)maxrej=len-3;
  int m=len;for(int i=0;i<len;++i)inliers[i]=index[D.begin+i];
  for(int iteration=0;;++iteration){fit_plane(D,m);
   for(int i=0;i<len;++i){int j=index[D.begin+i];r[i]=z[j]-D.plane(x[j],y[j]);ar[i]=fabs(r[i]);s[i]=r[i];}
   double med=median(s,len);for(int i=0;i<len;++i)s[i]=fabs(r[i]-med);D.sigma=1.4826*median(s,len);
   if(maxrej==0){D.raw=0;for(int i=0;i<len;++i)D.raw=fmax(D.raw,ar[i]);break;}
   double cutoff=4.*D.sigma;int nc=0;for(int i=0;i<len;++i)if(ar[i]>cutoff)++nc;int nr=nc<maxrej?nc:maxrej;
    if(nc>maxrej){for(int i=0;i<len;++i)s[i]=ar[i];cutoff=scalar_select_rank(s,len,len-maxrej);nr=0;for(int i=0;i<len;++i)if(ar[i]>cutoff)++nr;if(nr>maxrej)nr=maxrej;}
   if(!nr||iteration==2){D.raw=0;for(int i=0,c=0;i<len;++i)if(!(ar[i]>cutoff)||++c>nr)D.raw=fmax(D.raw,ar[i]);break;}
   m=0;for(int i=0,c=0;i<len;++i)if(!(ar[i]>cutoff)||++c>nr)inliers[m++]=index[D.begin+i];
  }D.threshold=D.raw;
 }
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__device__ void fit_r(int id){auto&D=nodes[id];int len=D.end-D.begin;if(len<3)return;
  reg_real::Buffer<Real>(&D.cx)[0]=(reg_real::Buffer<Real>(D.rect)[0]+reg_real::Buffer<Real>(D.rect)[2])*reg_real::Scalar<Real>(.5);reg_real::Buffer<Real>(&D.cy)[0]=(reg_real::Buffer<Real>(D.rect)[1]+reg_real::Buffer<Real>(D.rect)[3])*reg_real::Scalar<Real>(.5);reg_real::Buffer<Real>(&D.sx)[0]=reg_real::Math<Real>::max((reg_real::Buffer<Real>(D.rect)[2]-reg_real::Buffer<Real>(D.rect)[0])*reg_real::Scalar<Real>(.5),reg_real::Scalar<Real>(1e-300));reg_real::Buffer<Real>(&D.sy)[0]=reg_real::Math<Real>::max((reg_real::Buffer<Real>(D.rect)[3]-reg_real::Buffer<Real>(D.rect)[1])*reg_real::Scalar<Real>(.5),reg_real::Scalar<Real>(1e-300));
  int maxrej=int(rejectFraction*len);if(maxrej<1)maxrej=1;if(maxrej>len-3)maxrej=len-3;
  int m=len;for(int i=0;i<len;++i)inliers[i]=index[D.begin+i];
  for(int iteration=0;;++iteration){fit_plane_r<Real>(D,m);
   for(int i=0;i<len;++i){int j=index[D.begin+i];reg_real::Buffer<Real>(const_cast<double*>(r))[i]=reg_real::Buffer<Real>(const_cast<double*>(z))[j]-D.plane_r<Real>(reg_real::Buffer<Real>(const_cast<double*>(x))[j],reg_real::Buffer<Real>(const_cast<double*>(y))[j]);reg_real::Buffer<Real>(const_cast<double*>(ar))[i]=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(r))[i]);reg_real::Buffer<Real>(const_cast<double*>(s))[i]=reg_real::Buffer<Real>(const_cast<double*>(r))[i];}
   reg_real::Scalar<Real> med=median_r<Real>(s,len);for(int i=0;i<len;++i)reg_real::Buffer<Real>(const_cast<double*>(s))[i]=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(r))[i]-med);reg_real::Buffer<Real>(&D.sigma)[0]=reg_real::Scalar<Real>(1.4826)*median_r<Real>(s,len);
   if(maxrej==0){reg_real::Buffer<Real>(&D.raw)[0]=0;for(int i=0;i<len;++i)reg_real::Buffer<Real>(&D.raw)[0]=reg_real::Math<Real>::max(reg_real::Buffer<Real>(&D.raw)[0],reg_real::Buffer<Real>(const_cast<double*>(ar))[i]);break;}
   reg_real::Scalar<Real> cutoff=reg_real::Scalar<Real>(4.)*reg_real::Buffer<Real>(&D.sigma)[0];int nc=0;for(int i=0;i<len;++i)if(reg_real::Buffer<Real>(const_cast<double*>(ar))[i]>cutoff)++nc;int nr=nc<maxrej?nc:maxrej;
    if(nc>maxrej){for(int i=0;i<len;++i)reg_real::Buffer<Real>(const_cast<double*>(s))[i]=reg_real::Buffer<Real>(const_cast<double*>(ar))[i];cutoff=scalar_select_rank(s,len,len-maxrej);nr=0;for(int i=0;i<len;++i)if(reg_real::Buffer<Real>(const_cast<double*>(ar))[i]>cutoff)++nr;if(nr>maxrej)nr=maxrej;}
   if(!nr||iteration==2){reg_real::Buffer<Real>(&D.raw)[0]=0;for(int i=0,c=0;i<len;++i)if(!(reg_real::Buffer<Real>(const_cast<double*>(ar))[i]>cutoff)||++c>nr)reg_real::Buffer<Real>(&D.raw)[0]=reg_real::Math<Real>::max(reg_real::Buffer<Real>(&D.raw)[0],reg_real::Buffer<Real>(const_cast<double*>(ar))[i]);break;}
   m=0;for(int i=0,c=0;i<len;++i)if(!(reg_real::Buffer<Real>(const_cast<double*>(ar))[i]>cutoff)||++c>nr)inliers[m++]=index[D.begin+i];
  }reg_real::Buffer<Real>(&D.threshold)[0]=reg_real::Buffer<Real>(&D.raw)[0];
 }

 __device__ void flatness(int id){auto&D=nodes[id];if(D.threshold<0)return;int len=D.end-D.begin;
  for(int i=0;i<len;++i)s[i]=nodes[leafOf[D.begin+i]].sigma;double sig=median(s,len);D.pooled=sig;double t=0;
  for(int pos=D.begin;pos<D.end;++pos){auto&L=nodes[leafOf[pos]];int j=index[pos];double d,allowance;
   if(L.threshold>=0){d=fabs(D.plane(x[j],y[j])-L.plane(x[j],y[j]));allowance=4.*sig*sqrt(3./(L.end-L.begin));}
   else{d=fabs(D.plane(x[j],y[j])-z[j]);allowance=4.*sig;}if(d-allowance>t)t=d-allowance;
  }D.threshold=fmin(t,D.raw);
 }
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__device__ void flatness_r(int id){auto&D=nodes[id];if(reg_real::Buffer<Real>(&D.threshold)[0]<0)return;int len=D.end-D.begin;
  for(int i=0;i<len;++i)reg_real::Buffer<Real>(const_cast<double*>(s))[i]=nodes[leafOf[D.begin+i]].sigma;reg_real::Scalar<Real> sig=median_r<Real>(s,len);reg_real::Buffer<Real>(&D.pooled)[0]=sig;reg_real::Scalar<Real> t=0;
  for(int pos=D.begin;pos<D.end;++pos){auto&L=nodes[leafOf[pos]];int j=index[pos];reg_real::Scalar<Real> d,allowance;
   if(reg_real::Buffer<Real>(&L.threshold)[0]>=0){d=reg_real::Math<Real>::abs(D.plane_r<Real>(reg_real::Buffer<Real>(const_cast<double*>(x))[j],reg_real::Buffer<Real>(const_cast<double*>(y))[j])-L.plane_r<Real>(reg_real::Buffer<Real>(const_cast<double*>(x))[j],reg_real::Buffer<Real>(const_cast<double*>(y))[j]));allowance=reg_real::Scalar<Real>(4.)*sig*reg_real::Math<Real>::sqrt(reg_real::Scalar<Real>(3.)/(L.end-L.begin));}
   else{d=reg_real::Math<Real>::abs(D.plane_r<Real>(reg_real::Buffer<Real>(const_cast<double*>(x))[j],reg_real::Buffer<Real>(const_cast<double*>(y))[j])-reg_real::Buffer<Real>(const_cast<double*>(z))[j]);allowance=reg_real::Scalar<Real>(4.)*sig;}if(d-allowance>t)t=d-allowance;
  }reg_real::Buffer<Real>(&D.threshold)[0]=reg_real::Math<Real>::min(t,reg_real::Buffer<Real>(&D.raw)[0]);
 }

 __device__ double cross(int o,int a,int b){o=index[o];a=index[a];b=index[b];return (x[a]-x[o])*(y[b]-y[o])-(y[a]-y[o])*(x[b]-x[o]);}
  __device__ bool less(int a,int b){a=index[a];b=index[b];return x[a]<x[b]||(x[a]==x[b]&&y[a]<y[b]);}
  // Positions break coordinate ties exactly as the prior stable insertion
  // order. Only scratch indices move; point records and hull traversal do not.
  __device__ bool hull_order_less(int a,int b){if(less(a,b))return true;if(less(b,a))return false;return a<b;}
  __device__ void hull_down(int root,int len){
   for(;;){int child=2*root+1;if(child>=len)return;
    if(child+1<len&&hull_order_less(sorted[child],sorted[child+1]))++child;
    if(!hull_order_less(sorted[root],sorted[child]))return;
    int value=sorted[root];sorted[root]=sorted[child];sorted[child]=value;root=child;}
  }
  __device__ void sort_hull_order(int len){
   bool insertion=len<=32,ordered=true;
   for(int i=0;i<len&&!insertion;++i){int p=index[sorted[i]];if(!isfinite(x[p])||!isfinite(y[p]))insertion=true;if(i&&less(sorted[i],sorted[i-1]))ordered=false;}
   if(insertion){for(int i=1;i<len;++i){int a=sorted[i],j=i;while(j&&less(a,sorted[j-1])){sorted[j]=sorted[j-1];--j;}sorted[j]=a;}return;}
   if(ordered)return;
   for(int i=len/2;i>0;--i)hull_down(i-1,len);
   for(int end=len-1;end>0;--end){int value=sorted[0];sorted[0]=sorted[end];sorted[end]=value;hull_down(0,end);}
  }
 __device__ int make_hull(int id){auto&D=nodes[id];int len=D.end-D.begin;
  for(int i=0;i<len;++i)sorted[i]=D.begin+i;
  if(len<3){for(int i=0;i<len;++i)hull[i]=sorted[i];return len;}
   sort_hull_order(len);
  int k=0;for(int i=0;i<len;++i){while(k>=2&&cross(hull[k-2],hull[k-1],sorted[i])<=0)--k;hull[k++]=sorted[i];}
  for(int i=len-2,t=k+1;i>=0;--i){while(k>=t&&cross(hull[k-2],hull[k-1],sorted[i])<=0)--k;hull[k++]=sorted[i];}return k>1?k-1:1;
 }
 __device__ int simplified_length(int id){auto&D=nodes[id];if(D.hullsize<0){int m=make_hull(id)+1;D.hullsize=m<D.end-D.begin?m:D.end-D.begin;}return D.hullsize;}
 __device__ int length(int id,double tol){
  if(id<0)return 0;
  int st[256];int top=0,sum=0;st[top++]=id;
  while(top){
   int cur=st[--top];if(cur<0)continue;
   auto&D=nodes[cur];
   if(D.threshold>=0&&D.threshold<=tol){sum+=simplified_length(cur);continue;}
   if(D.leaf()){sum+=D.end-D.begin;continue;}
   for(int k=3;k>=0;--k)if(D.child[k]>=0&&top<256)st[top++]=D.child[k];
  }
  return sum;
 }
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__device__ int length_r(int id,reg_real::Scalar<Real> tol){
  if(id<0)return 0;
  int st[256];int top=0,sum=0;st[top++]=id;
  while(top){
   int cur=st[--top];if(cur<0)continue;
   auto&D=nodes[cur];
   if(reg_real::Buffer<Real>(&D.threshold)[0]>=0&&reg_real::Buffer<Real>(&D.threshold)[0]<=tol){sum+=simplified_length(cur);continue;}
   if(D.leaf()){sum+=D.end-D.begin;continue;}
   for(int k=3;k>=0;--k)if(D.child[k]>=0&&top<256)st[top++]=D.child[k];
  }
  return sum;
 }

 __device__ double value(int id,double xx,double yy,double tol){auto&D=nodes[id];double zz=D.plane(xx,yy);if(D.leaf())return zz;double sig=D.pooled,zc=zz,bound=0;
  int current=id;while(!nodes[current].leaf()){auto&N=nodes[current];double xm=(N.rect[0]+N.rect[2])*.5,ym=(N.rect[1]+N.rect[3])*.5;int next=N.child[(xx<=xm?0:1)+(yy<=ym?0:2)];if(next<0)break;auto&C=nodes[next];if(C.threshold<0||C.sigma>2.5*sig)break;
   double allowance=4.*sig*sqrt(3./(C.end-C.begin)),zn=C.plane(xx,yy);if(fabs(zn-zc)<=allowance)break;zc=zn;bound=allowance;current=next;
  }bound+=tol;return zz+fmin(bound,fmax(-bound,zc-zz));
 }
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__device__ reg_real::Scalar<Real> value_r(int id,reg_real::Scalar<Real> xx,reg_real::Scalar<Real> yy,reg_real::Scalar<Real> tol){auto&D=nodes[id];reg_real::Scalar<Real> zz=D.plane_r<Real>(xx,yy);if(D.leaf())return zz;reg_real::Scalar<Real> sig=reg_real::Buffer<Real>(&D.pooled)[0],zc=zz,bound=0;
  int current=id;while(!nodes[current].leaf()){auto&N=nodes[current];reg_real::Scalar<Real> xm=(reg_real::Buffer<Real>(N.rect)[0]+reg_real::Buffer<Real>(N.rect)[2])*reg_real::Scalar<Real>(.5),ym=(reg_real::Buffer<Real>(N.rect)[1]+reg_real::Buffer<Real>(N.rect)[3])*reg_real::Scalar<Real>(.5);int next=N.child[(xx<=xm?0:1)+(yy<=ym?0:2)];if(next<0)break;auto&C=nodes[next];if(reg_real::Buffer<Real>(&C.threshold)[0]<0||reg_real::Buffer<Real>(&C.sigma)[0]>reg_real::Scalar<Real>(2.5)*sig)break;
   reg_real::Scalar<Real> allowance=reg_real::Scalar<Real>(4.)*sig*reg_real::Math<Real>::sqrt(reg_real::Scalar<Real>(3.)/(C.end-C.begin)),zn=C.plane_r<Real>(xx,yy);if(reg_real::Math<Real>::abs(zn-zc)<=allowance)break;zc=zn;bound=allowance;current=next;
  }bound+=tol;return zz+reg_real::Math<Real>::min(bound,reg_real::Math<Real>::max(-bound,zc-zz));
 }

 __device__ void point(int id,double xx,double yy,double tol){ox[count]=xx;oy[count]=yy;oz[count]=value(id,xx,yy,tol);++count;}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__device__ void point_r(int id,reg_real::Scalar<Real> xx,reg_real::Scalar<Real> yy,reg_real::Scalar<Real> tol){reg_real::Buffer<Real>(const_cast<double*>(ox))[count]=xx;reg_real::Buffer<Real>(const_cast<double*>(oy))[count]=yy;reg_real::Buffer<Real>(const_cast<double*>(oz))[count]=value_r<Real>(id,xx,yy,tol);++count;}

 __device__ void emit(int id,double tol){
  if(id<0)return;
  int st[256];int top=0;st[top++]=id;
  while(top){
   int cur=st[--top];if(cur<0)continue;
   auto&D=nodes[cur];int len=D.end-D.begin;
   if(D.threshold>=0&&D.threshold<=tol){if(simplified_length(cur)<len){int m=make_hull(cur);for(int i=0;i<m;++i){int j=index[hull[i]];point(cur,x[j],y[j],tol);}double sx=0,sy=0;for(int i=D.begin;i<D.end;++i){sx+=x[index[i]];sy+=y[index[i]];}double ilen=1./len;point(cur,sx*ilen,sy*ilen,tol);}
    else for(int i=D.begin;i<D.end;++i){int j=index[i];point(cur,x[j],y[j],tol);}continue;
   }if(D.leaf()){for(int i=D.begin;i<D.end;++i){int j=index[i];ox[count]=x[j];oy[count]=y[j];oz[count++]=z[j];}continue;}
   for(int k=3;k>=0;--k)if(D.child[k]>=0&&top<256)st[top++]=D.child[k];
  }
 }
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__device__ void emit_r(int id,reg_real::Scalar<Real> tol){
  if(id<0)return;
  int st[256];int top=0;st[top++]=id;
  while(top){
   int cur=st[--top];if(cur<0)continue;
   auto&D=nodes[cur];int len=D.end-D.begin;
   if(reg_real::Buffer<Real>(&D.threshold)[0]>=0&&reg_real::Buffer<Real>(&D.threshold)[0]<=tol){if(simplified_length(cur)<len){int m=make_hull(cur);for(int i=0;i<m;++i){int j=index[hull[i]];point_r<Real>(cur,reg_real::Buffer<Real>(const_cast<double*>(x))[j],reg_real::Buffer<Real>(const_cast<double*>(y))[j],tol);}reg_real::Scalar<Real> sx=0,sy=0;for(int i=D.begin;i<D.end;++i){sx+=reg_real::Buffer<Real>(const_cast<double*>(x))[index[i]];sy+=reg_real::Buffer<Real>(const_cast<double*>(y))[index[i]];}reg_real::Scalar<Real> ilen=reg_real::Scalar<Real>(1.)/len;point_r<Real>(cur,sx*ilen,sy*ilen,tol);}
    else for(int i=D.begin;i<D.end;++i){int j=index[i];point_r<Real>(cur,reg_real::Buffer<Real>(const_cast<double*>(x))[j],reg_real::Buffer<Real>(const_cast<double*>(y))[j],tol);}continue;
   }if(D.leaf()){for(int i=D.begin;i<D.end;++i){int j=index[i];reg_real::Buffer<Real>(const_cast<double*>(ox))[count]=reg_real::Buffer<Real>(const_cast<double*>(x))[j];reg_real::Buffer<Real>(const_cast<double*>(oy))[count]=reg_real::Buffer<Real>(const_cast<double*>(y))[j];reg_real::Buffer<Real>(const_cast<double*>(oz))[count++]=reg_real::Buffer<Real>(const_cast<double*>(z))[j];}continue;}
   for(int k=3;k>=0;--k)if(D.child[k]>=0&&top<256)st[top++]=D.child[k];
  }
 }

};
__global__ void simplify_surface(SimplifierWork W,int maxpoints,double*tol,int*outcount){
 W.nn=W.count=0;double x0=W.x[0],x1=x0,y0=W.y[0],y1=y0;
 for(int i=0;i<W.n;++i){W.index[i]=i;x0=fmin(x0,W.x[i]);x1=fmax(x1,W.x[i]);y0=fmin(y0,W.y[i]);y1=fmax(y1,W.y[i]);}
 if(W.n<4){for(int i=0;i<W.n;++i){W.ox[i]=W.x[i];W.oy[i]=W.y[i];W.oz[i]=W.z[i];}*outcount=W.n;return;}
 W.build(0,W.n,x0,y0,x1,y1);
 for(int i=0;i<W.nn;++i){W.fit(i);if(W.nodes[i].leaf())for(int j=W.nodes[i].begin;j<W.nodes[i].end;++j)W.leafOf[j]=i;}
 for(int i=0;i<W.nn;++i)if(!W.nodes[i].leaf())W.flatness(i);
 double t=*tol;if(maxpoints>0&&W.length(0,t)>maxpoints){int nt=0;for(int i=0;i<W.nn;++i)if(W.nodes[i].threshold>=0)W.thresholds[nt++]=W.nodes[i].threshold;W.sort_double(W.thresholds,nt);int lo=0,hi=nt-1;while(lo<=hi&&W.thresholds[lo]<=t)++lo;
  if(lo<=hi){int best=-1;while(lo<=hi){int mid=(lo+hi)>>1;if(W.length(0,W.thresholds[mid])<=maxpoints){best=mid;hi=mid-1;}else lo=mid+1;}t=W.thresholds[best>=0?best:nt-1];}
 }W.emit(0,t);*outcount=W.count;*tol=t;
}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__global__ void simplify_surface_r(SimplifierWork W,int maxpoints,reg_real::Buffer<Real> tol,int*outcount){
 W.nn=W.count=0;double x0=W.x[0],x1=x0,y0=W.y[0],y1=y0;
 for(int i=0;i<W.n;++i){W.index[i]=i;x0=fmin(x0,W.x[i]);x1=fmax(x1,W.x[i]);y0=fmin(y0,W.y[i]);y1=fmax(y1,W.y[i]);}
 if(W.n<4){for(int i=0;i<W.n;++i){reg_real::Buffer<Real>(const_cast<double*>(W.ox))[i]=reg_real::Buffer<Real>(const_cast<double*>(W.x))[i];reg_real::Buffer<Real>(const_cast<double*>(W.oy))[i]=reg_real::Buffer<Real>(const_cast<double*>(W.y))[i];reg_real::Buffer<Real>(const_cast<double*>(W.oz))[i]=reg_real::Buffer<Real>(const_cast<double*>(W.z))[i];}*outcount=W.n;return;}
 W.build(0,W.n,x0,y0,x1,y1);
 for(int i=0;i<W.nn;++i){W.fit_r<Real>(i);if(W.nodes[i].leaf())for(int j=W.nodes[i].begin;j<W.nodes[i].end;++j)W.leafOf[j]=i;}
 for(int i=0;i<W.nn;++i)if(!W.nodes[i].leaf())W.flatness_r<Real>(i);
 reg_real::Scalar<Real> t=*tol;if(maxpoints>0&&W.length_r<Real>(0,t)>maxpoints){int nt=0;for(int i=0;i<W.nn;++i)if(W.nodes[i].threshold>=0)reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[nt++]=W.nodes[i].threshold;W.sort_double(W.thresholds,nt);int lo=0,hi=nt-1;while(lo<=hi&&reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[lo]<=t)++lo;
  if(lo<=hi){int best=-1;while(lo<=hi){int mid=(lo+hi)>>1;if(W.length_r<Real>(0,reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[mid])<=maxpoints){best=mid;hi=mid-1;}else lo=mid+1;}t=reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[best>=0?best:nt-1];}
 }W.emit_r<Real>(0,t);*outcount=W.count;*tol=t;
}

// Tree partition and emission retain their native order. Node fitting only
// accesses immutable point/index data and private scratch; flatness reads
// completed leaf fits, so independent nodes can execute concurrently.
__global__ void simplify_tree_layout(SimplifierWork W,int* offsets,int* layout){
 W.nn=W.count=0;double x0=W.x[0],x1=x0,y0=W.y[0],y1=y0;
 for(int i=0;i<W.n;++i){W.index[i]=i;x0=fmin(x0,W.x[i]);x1=fmax(x1,W.x[i]);y0=fmin(y0,W.y[i]);y1=fmax(y1,W.y[i]);}
 W.build(0,W.n,x0,y0,x1,y1);
 offsets[0]=0;for(int i=0;i<W.nn;++i){int length=W.nodes[i].end-W.nodes[i].begin;
  if(offsets[i]>2147483647-length){layout[0]=-1;layout[1]=0;return;}offsets[i+1]=offsets[i]+length;}
 layout[0]=W.nn;layout[1]=offsets[W.nn];
}
__global__ void simplify_fit_nodes(SimplifierWork W,int count,const int* offsets,double* scratch,int* inliers){
 const int id=blockIdx.x;if(id>=count||threadIdx.x)return;
 const int offset=offsets[id],length=offsets[id+1]-offset;
 W.r=scratch+size_t(3)*offset;W.ar=W.r+length;W.s=W.ar+length;W.inliers=inliers+offset;
 W.fit(id);
 if(W.nodes[id].leaf())for(int j=W.nodes[id].begin;j<W.nodes[id].end;++j)W.leafOf[j]=id;
}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__global__ void simplify_fit_nodes_r(SimplifierWork W,int count,const int* offsets,reg_real::Buffer<Real>  scratch,int* inliers){
 const int id=blockIdx.x;if(id>=count||threadIdx.x)return;
 const int offset=offsets[id],length=offsets[id+1]-offset;
 W.r=scratch.raw+size_t(3)*offset;W.ar=W.r+length;W.s=W.ar+length;W.inliers=inliers+offset;
 W.fit_r<Real>(id);
 if(W.nodes[id].leaf())for(int j=W.nodes[id].begin;j<W.nodes[id].end;++j)W.leafOf[j]=id;
}

__global__ void simplify_flatness_nodes(SimplifierWork W,int count,const int* offsets,double* scratch){
 const int id=blockIdx.x;if(id>=count||threadIdx.x||W.nodes[id].leaf())return;
 W.s=scratch+size_t(3)*offsets[id];W.flatness(id);
}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__global__ void simplify_flatness_nodes_r(SimplifierWork W,int count,const int* offsets,reg_real::Buffer<Real>  scratch){
 const int id=blockIdx.x;if(id>=count||threadIdx.x||W.nodes[id].leaf())return;
 W.s=scratch.raw+size_t(3)*offsets[id];W.flatness_r<Real>(id);
}

__global__ void simplify_emit_ordered(SimplifierWork W,int count,int maxpoints,double*tol,int*outcount){
 W.nn=count;W.count=0;
 double t=*tol;if(maxpoints>0&&W.length(0,t)>maxpoints){int nt=0;for(int i=0;i<W.nn;++i)if(W.nodes[i].threshold>=0)W.thresholds[nt++]=W.nodes[i].threshold;W.sort_double(W.thresholds,nt);int lo=0,hi=nt-1;while(lo<=hi&&W.thresholds[lo]<=t)++lo;
  if(lo<=hi){int best=-1;while(lo<=hi){int mid=(lo+hi)>>1;if(W.length(0,W.thresholds[mid])<=maxpoints){best=mid;hi=mid-1;}else lo=mid+1;}t=W.thresholds[best>=0?best:nt-1];}
 }W.emit(0,t);*outcount=W.count;*tol=t;
}
// Direct selectable arithmetic; FP64 callers retain the original method.
template<class Real>
__global__ void simplify_emit_ordered_r(SimplifierWork W,int count,int maxpoints,reg_real::Buffer<Real> tol,int*outcount){
 W.nn=count;W.count=0;
 reg_real::Scalar<Real> t=*tol;if(maxpoints>0&&W.length_r<Real>(0,t)>maxpoints){int nt=0;for(int i=0;i<W.nn;++i)if(W.nodes[i].threshold>=0)reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[nt++]=W.nodes[i].threshold;W.sort_double(W.thresholds,nt);int lo=0,hi=nt-1;while(lo<=hi&&reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[lo]<=t)++lo;
  if(lo<=hi){int best=-1;while(lo<=hi){int mid=(lo+hi)>>1;if(W.length_r<Real>(0,reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[mid])<=maxpoints){best=mid;hi=mid-1;}else lo=mid+1;}t=reg_real::Buffer<Real>(const_cast<double*>(W.thresholds))[best>=0?best:nt-1];}
 }W.emit_r<Real>(0,t);*outcount=W.count;*tol=t;
}

}
