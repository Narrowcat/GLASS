// Independently implemented CUDA; native DLLs are development oracles only.
#pragma once
#include "wbpp_registration_precision.cuh"
#include <cuda_runtime.h>
#include <cmath>
namespace wbpp_distortion {
__device__ inline double phi(double,double);
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ inline reg_real::Scalar<Real> phi_r(reg_real::Scalar<Real>,reg_real::Scalar<Real>);

__device__ inline void bk_swap(double&a,double&b){double t=a;a=b;b=t;}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ inline void bk_swap_r(reg_real::Reference<Real> a,reg_real::Reference<Real> b){reg_real::Scalar<Real> t=a;a=b;b=t;}

__device__ int bk_imax(const double*v,int n){if(n<1)return 0;double mx=fabs(v[0]);int ix=1;for(int i=1;i<n;++i)if(fabs(v[i])>mx){mx=fabs(v[i]);ix=i+1;}return ix;}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ int bk_imax_r(reg_real::ConstBuffer<Real> v,int n){if(n<1)return 0;reg_real::Scalar<Real> mx=reg_real::Math<Real>::abs(v[0]);int ix=1;for(int i=1;i<n;++i)if(reg_real::Math<Real>::abs(v[i])>mx){mx=reg_real::Math<Real>::abs(v[i]);ix=i+1;}return ix;}

__device__ void bk_add(int n,double k,const double*q,double*z){for(int i=0;i<n;++i)z[i]+=k*q[i];}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void bk_add_r(int n,reg_real::Scalar<Real> k,reg_real::ConstBuffer<Real> q,reg_real::Buffer<Real> z){for(int i=0;i<n;++i)z[i]+=k*q[i];}

__device__ double bk_dot(const double*a,const double*b,int n){double s[4]={};for(int i=0;i<n;++i)s[i&3]+=a[i]*b[i];return(s[0]+s[1])+(s[2]+s[3]);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ reg_real::Scalar<Real> bk_dot_r(reg_real::ConstBuffer<Real> a,reg_real::ConstBuffer<Real> b,int n){reg_real::Scalar<Real> s[4]={};for(int i=0;i<n;++i)s[i&3]+=a[i]*b[i];return(s[0]+s[1])+(s[2]+s[3]);}

__device__ __noinline__ int bk_factor(double*ap,int n,int*pvt){
 constexpr double alpha=.6403882032022076;--ap;--pvt;int info=0;
 for(int k=n,ik=n*(n-1)/2,im=0,step;k;k-=step){if(k<=1){pvt[1]=1;if(ap[1]==0)info=1;break;}int kk=ik+k;double a=fabs(ap[kk]);int imax=bk_imax(ap+ik+1,k-1);double cm=fabs(ap[ik+imax]);bool sw;
  if(a>=alpha*cm){step=1;sw=false;}else{double rm=0;im=imax*(imax-1)/2;for(int j=imax+1,imj=im+2*imax;j<=k;imj+=j,++j)rm=fmax(rm,fabs(ap[imj]));if(imax!=1)rm=fmax(rm,fabs(ap[bk_imax(ap+im+1,imax-1)+im]));if(fabs(ap[imax+im])>=alpha*rm){step=1;sw=true;}else if(a>=(cm/rm)*(alpha*cm)){step=1;sw=false;}else{step=2;sw=imax!=k-1;}}
  if(a==0&&cm==0){if(info==0)info=k;pvt[k]=k;}
  else if(step==1){if(sw){for(int i=0;i<imax;++i)bk_swap(ap[im+1+i],ap[ik+1+i]);for(int jj=imax,imj=ik+imax;jj<=k;++jj){int j=k+imax-jj;bk_swap(ap[ik+j],ap[imj]);imj-=j-1;}}
   for(int jj=1,ij=ik-(k-1);jj<k;++jj){int j=k-jj;double mul=(-1./ap[kk])*ap[ik+j];bk_add(j,mul,ap+ik+1,ap+ij+1);ap[ik+j]=mul;ij-=j-1;}pvt[k]=sw?imax:k;
  }else{int km1k=ik+k-1,ikm1=ik-(k-1);if(sw){for(int i=0;i<imax;++i)bk_swap(ap[im+1+i],ap[ikm1+1+i]);for(int jj=imax,imj=ikm1+imax;jj<k;++jj){int j=k-1+imax-jj;bk_swap(ap[ikm1+j],ap[imj]);imj-=j-1;}bk_swap(ap[km1k],ap[ik+imax]);}
   if(k!=2){double inv=1./ap[km1k],ak=inv*ap[kk],am1=inv*ap[ik],id=1./fma(-ak,am1,1.);for(int jj=1,ij=ik-(k-1)-(k-2);jj<k-1;++jj){int j=k-1-jj,jk=ik+j,jm1=ikm1+j;double bk=inv*ap[jk],bm1=inv*ap[jm1],mul=fma(am1,bk,-bm1)*id,mulm1=fma(ak,bm1,-bk)*id;bk_add(j,mul,ap+ik+1,ap+ij+1);bk_add(j,mulm1,ap+ikm1+1,ap+ij+1);ap[jk]=mul;ap[jm1]=mulm1;ij-=j-1;}}
   pvt[k]=sw?-imax:1-k;pvt[k-1]=pvt[k];
  }ik-=k-1;if(step==2)ik-=k-2;
 }return info;
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ __noinline__ int bk_factor_r(reg_real::Buffer<Real> ap,int n,int*pvt){
 const reg_real::Scalar<Real> alpha=reg_real::Scalar<Real>(.6403882032022076);--ap;--pvt;int info=0;
 for(int k=n,ik=n*(n-1)/2,im=0,step;k;k-=step){if(k<=1){pvt[1]=1;if(ap[1]==0)info=1;break;}int kk=ik+k;reg_real::Scalar<Real> a=reg_real::Math<Real>::abs(ap[kk]);int imax=bk_imax_r<Real>(ap+ik+1,k-1);reg_real::Scalar<Real> cm=reg_real::Math<Real>::abs(ap[ik+imax]);bool sw;
  if(a>=alpha*cm){step=1;sw=false;}else{reg_real::Scalar<Real> rm=0;im=imax*(imax-1)/2;for(int j=imax+1,imj=im+2*imax;j<=k;imj+=j,++j)rm=reg_real::Math<Real>::max(rm,reg_real::Math<Real>::abs(ap[imj]));if(imax!=1)rm=reg_real::Math<Real>::max(rm,reg_real::Math<Real>::abs(ap[bk_imax_r<Real>(ap+im+1,imax-1)+im]));if(reg_real::Math<Real>::abs(ap[imax+im])>=alpha*rm){step=1;sw=true;}else if(a>=(cm/rm)*(alpha*cm)){step=1;sw=false;}else{step=2;sw=imax!=k-1;}}
  if(a==0&&cm==0){if(info==0)info=k;pvt[k]=k;}
  else if(step==1){if(sw){for(int i=0;i<imax;++i)bk_swap_r<Real>(ap[im+1+i],ap[ik+1+i]);for(int jj=imax,imj=ik+imax;jj<=k;++jj){int j=k+imax-jj;bk_swap_r<Real>(ap[ik+j],ap[imj]);imj-=j-1;}}
   for(int jj=1,ij=ik-(k-1);jj<k;++jj){int j=k-jj;reg_real::Scalar<Real> mul=(-reg_real::Scalar<Real>(1.)/ap[kk])*ap[ik+j];bk_add_r<Real>(j,mul,ap+ik+1,ap+ij+1);ap[ik+j]=mul;ij-=j-1;}pvt[k]=sw?imax:k;
  }else{int km1k=ik+k-1,ikm1=ik-(k-1);if(sw){for(int i=0;i<imax;++i)bk_swap_r<Real>(ap[im+1+i],ap[ikm1+1+i]);for(int jj=imax,imj=ikm1+imax;jj<k;++jj){int j=k-1+imax-jj;bk_swap_r<Real>(ap[ikm1+j],ap[imj]);imj-=j-1;}bk_swap_r<Real>(ap[km1k],ap[ik+imax]);}
   if(k!=2){reg_real::Scalar<Real> inv=reg_real::Scalar<Real>(1.)/ap[km1k],ak=inv*ap[kk],am1=inv*ap[ik],id=reg_real::Scalar<Real>(1.)/reg_real::Math<Real>::fma(-ak,am1,reg_real::Scalar<Real>(1.));for(int jj=1,ij=ik-(k-1)-(k-2);jj<k-1;++jj){int j=k-1-jj,jk=ik+j,jm1=ikm1+j;reg_real::Scalar<Real> bk=inv*ap[jk],bm1=inv*ap[jm1],mul=reg_real::Math<Real>::fma(am1,bk,-bm1)*id,mulm1=reg_real::Math<Real>::fma(ak,bm1,-bk)*id;bk_add_r<Real>(j,mul,ap+ik+1,ap+ij+1);bk_add_r<Real>(j,mulm1,ap+ikm1+1,ap+ij+1);ap[jk]=mul;ap[jm1]=mulm1;ij-=j-1;}}
   pvt[k]=sw?-imax:1-k;pvt[k-1]=pvt[k];
  }ik-=k-1;if(step==2)ik-=k-2;
 }return info;
}

__device__ __noinline__ void bk_solve(const double*ap,int n,const int*pvt,double*b){--ap;--pvt;--b;
 for(int ik=n*(n-1)/2,k=n;k;){int kk=ik+k;if(pvt[k]>=0){if(k!=1){if(pvt[k]!=k)bk_swap(b[k],b[pvt[k]]);bk_add(k-1,b[k],ap+ik+1,b+1);}b[k]/=ap[kk];--k;ik-=k;}
  else{if(k!=2){int p=-pvt[k];if(p!=k-1)bk_swap(b[k-1],b[p]);bk_add(k-2,b[k],ap+ik+1,b+1);bk_add(k-2,b[k-1],ap+ik+2-k,b+1);}double inv=1./ap[ik+k-1],ak=inv*ap[kk],am1=inv*ap[ik],bk=inv*b[k],bm1=inv*b[k-1],id=1./fma(ak,am1,-1.);b[k]=fma(am1,bk,-bm1)*id;b[k-1]=fma(ak,bm1,-bk)*id;k-=2;ik-=k+k+1;}
 }
 for(int ik=0,k=1;k<=n;){if(pvt[k]>=0){if(k!=1){b[k]+=bk_dot(ap+ik+1,b+1,k-1);if(pvt[k]!=k)bk_swap(b[k],b[pvt[k]]);}ik+=k;++k;}
  else{if(k!=1){b[k]+=bk_dot(ap+ik+1,b+1,k-1);b[k+1]+=bk_dot(ap+ik+k+1,b+1,k-1);int p=-pvt[k];if(p!=k)bk_swap(b[k],b[p]);}ik+=k+k+1;k+=2;}
 }
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ __noinline__ void bk_solve_r(reg_real::ConstBuffer<Real> ap,int n,const int*pvt,reg_real::Buffer<Real> b){--ap;--pvt;--b;
 for(int ik=n*(n-1)/2,k=n;k;){int kk=ik+k;if(pvt[k]>=0){if(k!=1){if(pvt[k]!=k)bk_swap_r<Real>(b[k],b[pvt[k]]);bk_add_r<Real>(k-1,b[k],ap+ik+1,b+1);}b[k]/=ap[kk];--k;ik-=k;}
  else{if(k!=2){int p=-pvt[k];if(p!=k-1)bk_swap_r<Real>(b[k-1],b[p]);bk_add_r<Real>(k-2,b[k],ap+ik+1,b+1);bk_add_r<Real>(k-2,b[k-1],ap+ik+2-k,b+1);}reg_real::Scalar<Real> inv=reg_real::Scalar<Real>(1.)/ap[ik+k-1],ak=inv*ap[kk],am1=inv*ap[ik],bk=inv*b[k],bm1=inv*b[k-1],id=reg_real::Scalar<Real>(1.)/reg_real::Math<Real>::fma(ak,am1,-reg_real::Scalar<Real>(1.));b[k]=reg_real::Math<Real>::fma(am1,bk,-bm1)*id;b[k-1]=reg_real::Math<Real>::fma(ak,bm1,-bk)*id;k-=2;ik-=k+k+1;}
 }
 for(int ik=0,k=1;k<=n;){if(pvt[k]>=0){if(k!=1){b[k]+=bk_dot_r<Real>(ap+ik+1,b+1,k-1);if(pvt[k]!=k)bk_swap_r<Real>(b[k],b[pvt[k]]);}ik+=k;++k;}
  else{if(k!=1){b[k]+=bk_dot_r<Real>(ap+ik+1,b+1,k-1);b[k+1]+=bk_dot_r<Real>(ap+ik+k+1,b+1,k-1);int p=-pvt[k];if(p!=k)bk_swap_r<Real>(b[k],b[p]);}ik+=k+k+1;k+=2;}
 }
}

__global__ void bk_probe_kernel(double*A,int n,int*piv,double*b,int*status){*status=bk_factor(A,n,piv);if(!*status)bk_solve(A,n,piv,b);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void bk_probe_kernel_r(reg_real::Buffer<Real> A,int n,int*piv,reg_real::Buffer<Real> b,int*status){*status=bk_factor_r<Real>(A,n,piv);if(!*status)bk_solve_r<Real>(A,n,piv,b);}

__device__ void bk_recover_one(const double*x,const double*y,int n,const double*r,double*work,int*status){
 double*flag=work+size_t(n)*n+8*n+3;*flag=0;if(!*status)return;double reg=*r;int nm=n+3;int*piv=reinterpret_cast<int*>(work+size_t(n)*n+7*n+3);
 for(int j=0;j<nm;++j)for(int i=0;i<=j;++i){double v=0;if(j<n)v=i==j?reg:phi(x[i]-x[j],y[i]-y[j]);else if(i<n)v=j==n?1.:j==n+1?x[i]:y[i];work[i+j*(j+1)/2]=v;}
 int info=bk_factor(work,nm,piv);*status=info?9:0;*flag=1;
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void bk_recover_one_r(reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::ConstBuffer<Real> r,reg_real::Buffer<Real> work,int*status){
 reg_real::Buffer<Real> flag=work+size_t(n)*n+8*n+3;*flag=0;if(!*status)return;reg_real::Scalar<Real> reg=*r;int nm=n+3;int*piv=reinterpret_cast<int*>(work.raw+size_t(n)*n+7*n+3);
 for(int j=0;j<nm;++j)for(int i=0;i<=j;++i){reg_real::Scalar<Real> v=0;if(j<n)v=i==j?reg:phi_r<Real>(x[i]-x[j],y[i]-y[j]);else if(i<n)v=j==n?reg_real::Scalar<Real>(1.):j==n+1?x[i]:y[i];work[i+j*(j+1)/2]=v;}
 int info=bk_factor_r<Real>(work,nm,piv);*status=info?9:0;*flag=1;
}

__global__ void bk_recover(const double*x,const double*y,int n,const double*r,double*work,int*status){
 bk_recover_one(x,y,n,r,work,status);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void bk_recover_r(reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::ConstBuffer<Real> r,reg_real::Buffer<Real> work,int*status){
 bk_recover_one_r<Real>(x,y,n,r,work,status);
}

}
