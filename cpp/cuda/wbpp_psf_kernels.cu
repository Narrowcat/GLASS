#include "wbpp_psf.hpp"
#include "wbpp_real.cuh"
#include <type_traits>
#include "wbpp_psf_sincos.cuh"
#include "wbpp_psf_atan2.cuh"
#include "wbpp_psf_variable_scalar_math.cuh"
#include "wbpp_psf_variable_vector_math.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cfloat>
#include <stdexcept>

// The model and trust-region equations are implemented independently in this
// translation unit. Scalar work within a source is ordered; sources run in
// parallel on CUDA. Host code only transfers/allocates arrays.
namespace {
constexpr int D = 7;
constexpr double PI = 3.141592653589793238462643383279502884;
__device__ void swapd(double& a, double& b) { double t=a; a=b; b=t; }
__device__ double norm(const double* v, int n) {
  double s[4]={0,0,0,0}; int k=0;
  for (; k+3<n; k+=4) for(int j=0;j<4;++j) s[j]+=v[k+j]*v[k+j];
  for(;k<n;++k)s[0]+=v[k]*v[k];
  return sqrt((s[0]+s[1])+(s[2]+s[3]));
}
__device__ double order(double* values, int n, int rank) {
  int lo=0,hi=n-1;
  while(lo<hi) {
    double pivot=values[lo+(hi-lo)/2]; int i=lo,j=hi;
    while(i<=j) {
      while(values[i]<pivot)++i;
      while(values[j]>pivot)--j;
      if(i<=j) {swapd(values[i],values[j]);++i;--j;}
    }
    if(rank<=j)hi=j; else if(rank>=i)lo=i; else break;
  }
  return values[rank];
}
__device__ double median(double* values,int n) {
  double upper=order(values,n,n/2);
  return n%2 ? upper : (order(values,n,n/2-1)+upper)/2;
}
__device__ double beta_for(int model) {
  switch(model) {case 0:return 2;case 1:return 2.5;case 2:return 4;
    case 3:return 6;case 4:return 8;case 5:return 10;case 6:return 1.5;default:return 1;}
}
__device__ double half_width(int model) {
  switch(model) {case 0:return 2.3548200450309493;case 1:return 1.1305006161394060;
    case 2:return .8699588840921645;case 3:return .6998915581984769;
    case 4:return .6016900619596693;case 5:return .5358113941912513;
    case 6:return 1.5328418730817597;default:return 2;}
}
__device__ double tenth_width(int model) {
  switch(model) {case 0:return 4.291932052578694;case 1:return 2.459175822514185;
    case 2:return 1.764402913213331;case 3:return 1.367917055412454;
    case 4:return 1.155026289161115;case 5:return 1.017694279819175;
    case 6:return 3.816589489904712;default:return 6;}
}
__device__ double aperture_radius(int model) {
  switch(model) {case 0:return 2.145966;case 1:return 1.229588;case 2:return .882201;
    case 3:return .683959;case 4:return .577513;case 5:return .508847;
    case 6:return 1.908295;default:return 9;}
}
// Deterministic exp for the Gaussian kernel: nearest-integer base-two
// reduction, split ln(2), and a degree-13 Taylor polynomial evaluated with
// explicitly rounded FMAs. Coefficients are exactly the reciprocal factorials.
__device__ double gaussian_exp(double x) {
  const double factorial[14]={1,1,2,6,24,120,720,5040,40320,362880,3628800,39916800,479001600,6227020800};
  double exponent=nearbyint(x*1.4426950408889634074);
  double reduced=__fma_rn(exponent,-.693145751953125,x);
  reduced=__fma_rn(exponent,-1.42860682030941723212e-6,reduced);
  double polynomial=1/factorial[13];
  for(int degree=12;degree>=0;--degree)polynomial=__fma_rn(polynomial,reduced,1/factorial[degree]);
  long long integer=__double_as_longlong(exponent+6755399441055744.0)-__double_as_longlong(6755399441055744.0);
  double scale=__longlong_as_double(static_cast<unsigned long long>(integer+1023)<<52);
  return polynomial*scale;
}

template<class Real>
__device__ Real gaussian_exp_r(Real x) {
  if constexpr(std::is_same<Real,double>::value)return gaussian_exp(x);
  else {
    using namespace glass_real;
    const double factorial[14]={1,1,2,6,24,120,720,5040,40320,362880,3628800,39916800,479001600,6227020800};
    double exponent_double=nearbyint(to_double(x)*1.4426950408889634074);
    Real exponent(exponent_double);
    Real reduced=fma_rn(exponent,Real(-.693145751953125),x);
    reduced=fma_rn(exponent,Real(-1.42860682030941723212e-6),reduced);
    Real polynomial=Real(1)/Real(factorial[13]);
    for(int degree=12;degree>=0;--degree)
      polynomial=fma_rn(polynomial,reduced,Real(1)/Real(factorial[degree]));
    if(exponent_double>=-126 && exponent_double<=127)
      return polynomial*Real(ldexpf(1.0f,static_cast<int>(exponent_double)));
    // Preserve the native exponent-bit reconstruction outside Float32's
    // normal range, including its original out-of-range/nonfinite behavior.
    long long integer=__double_as_longlong(exponent_double+6755399441055744.0)-__double_as_longlong(6755399441055744.0);
    double scale=__longlong_as_double(static_cast<unsigned long long>(integer+1023)<<52);
    return Real(to_double(polynomial)*scale);
  }
}

// Pixel arithmetic follows the component's Real type. The parameter interface,
// model-preparation sin/cos and the small LM solver retain native Double.
// Double expressions retain the original FMA, association and tail choices.
template<class Real> struct OrderedPSFData {
 Real A,B,ct,st,irho,rho,isx,isy,dth,inv,cq,cs;int family;
};
template<class Real> struct OrderedPSF : OrderedPSFData<Real> {
 using OrderedPSFData<Real>::A;using OrderedPSFData<Real>::B;using OrderedPSFData<Real>::ct;using OrderedPSFData<Real>::st;
 using OrderedPSFData<Real>::irho;using OrderedPSFData<Real>::rho;using OrderedPSFData<Real>::isx;using OrderedPSFData<Real>::isy;
 using OrderedPSFData<Real>::dth;using OrderedPSFData<Real>::inv;using OrderedPSFData<Real>::cq;using OrderedPSFData<Real>::cs;using OrderedPSFData<Real>::family;
 __device__ explicit OrderedPSF(const OrderedPSFData<Real>& prepared):OrderedPSFData<Real>(prepared) {}

 __device__ OrderedPSF(const double* p,int f){
  if constexpr(std::is_same<Real,double>::value){
   family=f;A=p[1];B=p[0];glass_wbpp_psf_sincos(p[6],st,ct);
   isx=1/p[4];isy=1/p[5];rho=fabs(p[5]*isx);irho=1/rho;dth=irho-rho;
   inv=1/(p[4]*p[4]);const double beta[8]={2,2.5,4,6,8,10,1.5,1};
   cq=-beta[f]*inv;cs=((2*beta[f])*inv)*isx;
   if(f==0){cq=-.5/(p[4]*p[4]);cs=1/((p[4]*p[4])*p[4]);}
  }else{
   // Preserve the native preparation relationships, including native dth
   // when equal axes make the angle derivative zero. Pixels still use Real.
   const OrderedPSF<double> prepared(p,f);
   family=prepared.family;A=Real(prepared.A);B=Real(prepared.B);
   ct=Real(prepared.ct);st=Real(prepared.st);isx=Real(prepared.isx);isy=Real(prepared.isy);
   rho=Real(prepared.rho);irho=Real(prepared.irho);dth=Real(prepared.dth);
   inv=Real(prepared.inv);cq=Real(prepared.cq);cs=Real(prepared.cs);
  }
 }
 __device__ Real kernel(Real dx,Real dy,bool tail){tail=tail||family==0;Real rx=glass_real::fma_rn(dx,ct,-(dy*st));Real ry=(tail?glass_real::fma_rn(dy,ct,dx*st):glass_real::fma_rn(dx,st,dy*ct))*irho;Real q=tail?glass_real::fma_rn(ry,ry,rx*rx):rx*rx+ry*ry;if(family==0)return gaussian_exp_r(cq*q);Real t=q*inv,z=Real(1)+t;Real z2=(tail&&family>=2&&family<=5)?glass_real::fma_rn(z,t,z):z*z;switch(family){case 1:return Real(1)/(z2*glass_real::sqrt_(z));case 2:return Real(1)/(z2*z2);case 3:{Real z3=tail?glass_real::fma_rn(z2,t,z2):z*z2;return Real(1)/(z3*z3);}case 4:{Real z3=tail?glass_real::fma_rn(z2,t,z2):z2*z;Real z4=tail?glass_real::fma_rn(z3,t,z3):z*z3;return Real(1)/(z4*z4);}case 5:{Real z3=tail?glass_real::fma_rn(z2,t,z2):z2*z;Real z4=tail?glass_real::fma_rn(z3,t,z3):z3*z;Real z5=tail?glass_real::fma_rn(z4,t,z4):z*z4;return Real(1)/(z5*z5);}case 6:return Real(1)/(z*glass_real::sqrt_(z));default:return Real(1)/z;}}
 __device__ void jac(Real dx,Real dy,bool tail,Real K,Real* j){
  Real rx=glass_real::fma_rn(dx,ct,-(dy*st));Real ry=(tail?glass_real::fma_rn(dy,ct,dx*st):glass_real::fma_rn(dx,st,dy*ct))*irho;Real ry2=ry*ry;Real q=tail?glass_real::fma_rn(rx,rx,ry2):rx*rx+ry2;Real z=Real(1)+q*inv;
  Real iz=family==0?Real(1):Real(1)/z,kq=family==0?cq*K:tail?(K*cq)*iz:(cq*K)/z,akq=A*kq;if(family==0)z=Real(1);
  j[0]=Real(-1);j[1]=-K;
  if(!tail){Real two=akq+akq,negative=Real(-2)*akq,ks=((cs*K)*q)/z;j[2]=two*((rx*ct)+(ry*st)*irho);j[3]=negative*((rx*st)-(ry*ct)*irho);j[4]=family==0?-A*(((kq+kq)*ry2)*isx+ks):-A*glass_real::fma_rn((kq+kq)*ry2,isx,ks);j[5]=(two*ry2)*isy;j[6]=((negative*rx)*ry)*dth;}
  else{Real two=(A+A)*kq,negative=Real(-2)*akq;j[2]=glass_real::fma_rn(irho,ry*st,rx*ct)*two;j[3]=glass_real::fma_rn(st,rx,-((ry*ct)*irho))*negative;j[4]=family==0?-A*glass_real::fma_rn(K*cs,q,((kq+kq)*ry2)*isx):-A*glass_real::fma_rn(iz,(K*cs)*q,((kq+kq)*ry2)*isx);j[5]=(ry2*two)*isy;j[6]=(ry*dth)*(rx*negative);}
 }
};
template<class Real>
__device__ Real ordered_dot(const Real* a,const Real* b,int n){Real lane[8]={};int k=0;for(;k+7<n;k+=8)for(int i=0;i<8;++i)lane[i]=glass_real::fma_rn(a[k+i],b[k+i],lane[i]);Real q[4];for(int i=0;i<4;++i)q[i]=lane[i]+lane[i+4];Real sum=(q[0]+q[1])+(q[2]+q[3]);for(;k<n;++k)sum+=a[k]*b[k];return sum;}

template<class Real>
__device__ void ordered_normal(const double* samples,int width,int height,const double* p,int model,double* h,double* g){
 OrderedPSF<Real> m(p,model);Real hr[49]={},gr[7]={};
 int n=width*height;for(int start=0;start<n;start+=64){Real J[7][64],res[64];int count=min(64,n-start);for(int i=0;i<count;++i){int k=start+i;Real dx=Real(k%width)-(Real(.5)*Real(width-1)+Real(p[2])),dy=Real(k/width)-(Real(.5)*Real(height-1)+Real(p[3]));Real K=m.kernel(dx,dy,k>=(n&~3));Real j[7];m.jac(dx,dy,i>=(count&~3),K,j);for(int c=0;c<7;++c)J[c][i]=j[c];res[i]=glass_real::fma_rn(-Real(p[1]),K,Real(samples[k])-Real(p[0]));}for(int j=0;j<7;++j){gr[j]+=ordered_dot(J[j],res,count);for(int l=j;l<7;++l)hr[j*7+l]+=ordered_dot(J[j],J[l],count);}}
 for(int j=0;j<7;++j){g[j]=glass_real::to_double(gr[j]);for(int l=j;l<7;++l)h[j*7+l]=glass_real::to_double(hr[j*7+l]);}
 for(int j=0;j<7;++j)for(int l=0;l<j;++l)h[j*7+l]=h[l*7+j];
}

template<class Real>
__device__ double residual_norm(const double* samples,int width,int height,const double* p,int model) {
  OrderedPSF<Real> f(p,model);Real sums[4]={0,0,0,0};int n=width*height,n4=n&~3;
  for(int k=0;k<n;++k) {
    Real dx=Real(k%width)-(Real(.5)*Real(width-1)+Real(p[2])),dy=Real(k/width)-(Real(.5)*Real(height-1)+Real(p[3]));
    Real residual=glass_real::fma_rn(-Real(p[1]),f.kernel(dx,dy,k>=n4),Real(samples[k])-Real(p[0]));
    sums[k<n4?k%4:0]+=residual*residual;
  }
  return glass_real::to_double(glass_real::sqrt_((sums[0]+sums[1])+(sums[2]+sums[3])));
}
template<class Real>
__device__ void normal_system(const double* samples,int width,int height,const double* p,int model,double* h,double* g) {
  ordered_normal<Real>(samples,width,height,p,model,h,g);
}
// Rank-revealing Cholesky of the normal matrix, R in row-major order.
__device__ int factor(const double* a,double* r,int* perm) {
  double w[D*D];for(int k=0;k<D*D;++k) {w[k]=a[k];r[k]=0;}
  for(int k=0;k<D;++k)perm[k]=k;
  for(int j=0;j<D;++j) {
    int best=j;for(int k=j+1;k<D;++k)if(w[k*D+k]>w[best*D+best])best=k;
    if(!(w[best*D+best]>1e-13*a[perm[best]*D+perm[best]]))return j;
    if(best!=j) {
      for(int k=0;k<D;++k)swapd(w[j*D+k],w[best*D+k]);
      for(int k=0;k<D;++k)swapd(w[k*D+j],w[k*D+best]);
      for(int k=0;k<j;++k)swapd(r[k*D+j],r[k*D+best]);
      int t=perm[j];perm[j]=perm[best];perm[best]=t;
    }
    r[j*D+j]=sqrt(w[j*D+j]);
    for(int k=j+1;k<D;++k)r[j*D+k]=w[j*D+k]*(1/r[j*D+j]);
    for(int k=j+1;k<D;++k)for(int l=k;l<D;++l) {
      w[k*D+l]=__fma_rn(-r[j*D+k],r[j*D+l],w[k*D+l]);w[l*D+k]=w[k*D+l];
    }
  }
  return D;
}
// QR of [R;sqrt(lambda)*diag] with Givens rotations, avoiding squared
// conditioning in the trust-region solve. The returned U supports d||Dx||/dlambda.
__device__ void damped_step(const double* r,const int* perm,const double* diagonal,const double* q,double lambda,double* x,double* u) {
  double rhs[D];for(int k=0;k<D*D;++k)u[k]=r[k];for(int k=0;k<D;++k)rhs[k]=q[k];
  for(int j=0;j<D;++j) {
    double row[D]={0},tail=0;row[j]=sqrt(lambda)*diagonal[perm[j]];
    for(int k=j;k<D;++k)if(row[k]!=0) {
      double c,s,rr=u[k*D+k];
      if(fabs(rr)<fabs(row[k])) {double t=rr/row[k];s=1/sqrt(__fma_rn(t,t,1.0));c=s*t;}
      else {double t=row[k]/rr;c=1/sqrt(__fma_rn(t,t,1.0));s=c*t;}
      double temp=__fma_rn(c,rhs[k],s*tail);tail=__fma_rn(c,tail,-s*rhs[k]);rhs[k]=temp;
      u[k*D+k]=__fma_rn(s,row[k],c*rr);
      for(int l=k+1;l<D;++l) {temp=__fma_rn(c,u[k*D+l],s*row[l]);row[l]=__fma_rn(c,row[l],-s*u[k*D+l]);u[k*D+l]=temp;}
    }
  }
  int rank=0;while(rank<D && u[rank*D+rank]!=0)++rank;
  for(int k=rank;k<D;++k)rhs[k]=0;
  for(int k=rank-1;k>=0;--k) {double sum=0;for(int j=k+1;j<rank;++j)sum+=u[k*D+j]*rhs[j];rhs[k]=(rhs[k]-sum)/u[k*D+k];}
  for(int k=0;k<D;++k)x[perm[k]]=rhs[k];
}
__device__ void trust_step(const double* r,const int* perm,const double* diagonal,const double* q,double radius,double& lambda,double* x) {
  double z[D],scaled[D],u[D*D];int rank=0;while(rank<D && r[rank*D+rank]!=0)++rank;
  for(int k=0;k<D;++k)z[k]=k<rank?q[k]:0;
  for(int k=rank-1;k>=0;--k) {z[k]/=r[k*D+k];for(int j=0;j<k;++j)z[j]=__fma_rn(-r[j*D+k],z[k],z[j]);}
  for(int k=0;k<D;++k)x[perm[k]]=z[k];
  for(int k=0;k<D;++k)scaled[k]=diagonal[k]*x[k];
  double length=norm(scaled,D),error=length-radius;
  if(error<=.1*radius) {lambda=0;return;}
  double lower=0;
  if(rank==D) {
    for(int k=0;k<D;++k)z[k]=diagonal[perm[k]]*(scaled[perm[k]]*(1/length));
    for(int k=0;k<D;++k) {double sum=0;for(int j=0;j<k;++j)sum+=r[j*D+k]*z[j];z[k]=(z[k]-sum)/r[k*D+k];}
    double a=norm(z,D);lower=(error/radius)/(a*a);
  }
  for(int k=0;k<D;++k) {double sum=0;for(int j=0;j<=k;++j)sum+=r[j*D+k]*q[j];z[k]=sum/diagonal[perm[k]];}
  double gradient=norm(z,D),upper=gradient*(1/radius);
  if(upper==0)upper=DBL_MIN/fmin(radius,.1);
  lambda=fmin(fmax(lambda,lower),upper);if(lambda==0)lambda=gradient/length;
  for(int iteration=0;iteration<10;++iteration) {
    if(lambda==0)lambda=fmax(DBL_MIN,.001*upper);
    damped_step(r,perm,diagonal,q,lambda,x,u);
    for(int k=0;k<D;++k)scaled[k]=diagonal[k]*x[k];
    length=norm(scaled,D);double previous=error;error=length-radius;
    if(fabs(error)<=.1*radius || (lower==0 && error<=previous && previous<0) || iteration==9)return;
    for(int k=0;k<D;++k)z[k]=diagonal[perm[k]]*(scaled[perm[k]]*(1/length));
    for(int k=0;k<D;++k) {z[k]/=u[k*D+k];for(int j=k+1;j<D;++j)z[j]=__fma_rn(-u[k*D+j],z[k],z[j]);}
    double a=norm(z,D),correction=(error*(1/radius))/(a*a);
    if(error>0)lower=fmax(lower,lambda);else if(error<0)upper=fmin(upper,lambda);
    lambda=fmax(lower,lambda+correction);
  }
}
template<class Real>
__device__ int fit(const double* samples,int width,int height,double* p,int model,double tolerance,int& evaluations,int& iterations) {
  double h[D*D],g[D],r[D*D],q[D],diagonal[D],col[D],step[D],trial[D],temp[D];int perm[D];
  double fnorm=residual_norm<Real>(samples,width,height,p,model),lambda=0,radius=0,xnorm=0;
  evaluations=1;iterations=0;int accepted=0;
  while(evaluations<800) {
    normal_system<Real>(samples,width,height,p,model,h,g);++iterations;
    for(int k=0;k<D;++k)col[k]=sqrt(h[k*D+k]);
    int rank=factor(h,r,perm);
    for(int k=0;k<D;++k) {double sum=g[perm[k]];for(int j=0;j<k;++j)sum-=r[j*D+k]*q[j];q[k]=k<rank?sum/r[k*D+k]:0;}
    if(accepted==0) {
      for(int k=0;k<D;++k) {diagonal[k]=col[k]!=0?col[k]:1;temp[k]=diagonal[k]*p[k];}
      xnorm=norm(temp,D);radius=xnorm!=0?100*xnorm:100;
    }
    double gradient=0;
    if(fnorm!=0)for(int k=0;k<D;++k)if(col[k]!=0)gradient=fmax(gradient,fabs(g[k]/(col[k]*fnorm)));
    if(gradient<=0)return 4;
    for(int k=0;k<D;++k)diagonal[k]=fmax(diagonal[k],col[k]);
    while(evaluations<800) {
      trust_step(r,perm,diagonal,q,radius,lambda,step);
      for(int k=0;k<D;++k) {step[k]=-step[k];trial[k]=p[k]+step[k];temp[k]=diagonal[k]*step[k];}
      double stepnorm=norm(temp,D);if(accepted==0)radius=fmin(radius,stepnorm);
      bool valid=trial[1]>=0 && fabs(trial[5]/trial[4])>=2*DBL_EPSILON;
      double next=valid?residual_norm<Real>(samples,width,height,trial,model):1e150;++evaluations;
      double actual=-1;if(.1*next<fnorm) {double t=next/fnorm;actual=__fma_rn(-t,t,1.0);}
      for(int k=0;k<D;++k)temp[k]=0;
      for(int k=0;k<D;++k)for(int j=0;j<=k;++j)temp[j]=__fma_rn(r[j*D+k],step[perm[k]],temp[j]);
      double inverse_fnorm=1/fnorm;double a=norm(temp,D)*inverse_fnorm,b=(sqrt(lambda)*stepnorm)*inverse_fnorm;
      double predicted=__fma_rn(b,b+b,a*a),directional=-__fma_rn(b,b,a*a),ratio=predicted!=0?actual/predicted:0;
      if(ratio<=.25) {
        double scale=actual>=0?.5:(-.5/__fma_rn(.5,actual,directional))*(-directional);
        if(.1*next>=fnorm || scale<.1)scale=.1;
        radius=scale*fmin(radius,stepnorm*10.0);lambda/=scale;
      } else if(lambda==0 || ratio>=.75) {radius=stepnorm/.5;lambda*=.5;}
      if(ratio>=1e-4) {
        for(int k=0;k<D;++k) {p[k]=trial[k];temp[k]=diagonal[k]*p[k];}
        fnorm=next;xnorm=norm(temp,D);++accepted;
      }
      bool smallfunction=fabs(actual)<=tolerance && predicted<=tolerance && .5*ratio<=1;
      bool smallstep=radius<=tolerance*xnorm;
      if(smallfunction||smallstep)return smallfunction?(smallstep?3:1):2;
      int stringent=0;
      if(evaluations>=800)stringent=5;
      if(fabs(actual)<=DBL_EPSILON && predicted<=DBL_EPSILON && .5*ratio<=1)stringent=6;
      if(radius<=DBL_EPSILON*xnorm)stringent=7;
      if(gradient<=DBL_EPSILON)stringent=8;
      if(stringent)return stringent;
      if(ratio>=1e-4)break;
    }
  }
  return 5;
}

// StarAlignment uses a circular Gaussian with five independent parameters.
// Keep this solver specialization isolated from the certified seven-parameter
// families. The 600-evaluation bound is 100*(parameters+1).
namespace circular_gaussian {
constexpr int D=5;
template<class Real> struct Model {
  Real A,B,cq,cs;
  __device__ explicit Model(const double* p) {
    if constexpr(std::is_same<Real,double>::value){
      A=p[1];B=p[0];double sx2=p[4]*p[4];cq=-.5/sx2;cs=1/(sx2*p[4]);
    }else{
      const Model<double> prepared(p);
      A=Real(prepared.A);B=Real(prepared.B);cq=Real(prepared.cq);cs=Real(prepared.cs);
    }
  }
  __device__ Real kernel(Real dx,Real dy) const {
    return gaussian_exp_r(cq*glass_real::fma_rn(dy,dy,dx*dx));
  }
  __device__ void jac(Real dx,Real dy,Real K,bool tail,Real* j) const {
    Real q=glass_real::fma_rn(dy,dy,dx*dx),kq=cq*K,akq=A*kq;
    Real two=tail?(A+A)*kq:akq+akq;
    j[0]=Real(-1);j[1]=-K;j[2]=two*dx;j[3]=two*dy;
    j[4]=tail?-((q*cs)*(K*A)):-A*((K*cs)*q);
  }
};
template<class Real>
__device__ double residual_norm(const double* samples,int width,int height,const double* p,int) {
  Model<Real> m(p);Real sums[4]={};int n=width*height,n4=n&~3;
  for(int k=0;k<n;++k) {
    Real dx=Real(k%width)-(Real(.5)*Real(width-1)+Real(p[2])),dy=Real(k/width)-(Real(.5)*Real(height-1)+Real(p[3]));
    Real v=glass_real::fma_rn(-Real(p[1]),m.kernel(dx,dy),Real(samples[k])-Real(p[0]));
    sums[k<n4?k%4:0]+=v*v;
  }
  return glass_real::to_double(glass_real::sqrt_((sums[0]+sums[1])+(sums[2]+sums[3])));
}
template<class Real>
__device__ void normal_system(const double* samples,int width,int height,const double* p,int,double* h,double* g) {
  Model<Real> m(p);Real hr[25]={},gr[5]={};
  int n=width*height;
  for(int start=0;start<n;start+=64) {
    Real J[5][64],res[64];int count=min(64,n-start);
    for(int i=0;i<count;++i) {
      int k=start+i;Real dx=Real(k%width)-(Real(.5)*Real(width-1)+Real(p[2])),dy=Real(k/width)-(Real(.5)*Real(height-1)+Real(p[3]));
      Real K=m.kernel(dx,dy),j[5];m.jac(dx,dy,K,i>=(count&~3),j);
      for(int c=0;c<5;++c)J[c][i]=j[c];res[i]=glass_real::fma_rn(-Real(p[1]),K,Real(samples[k])-Real(p[0]));
    }
    for(int j=0;j<5;++j) {gr[j]+=ordered_dot(J[j],res,count);for(int l=j;l<5;++l)hr[j*5+l]+=ordered_dot(J[j],J[l],count);}
  }
  for(int j=0;j<5;++j){g[j]=glass_real::to_double(gr[j]);for(int l=j;l<5;++l)h[j*5+l]=glass_real::to_double(hr[j*5+l]);}
  for(int j=0;j<5;++j)for(int l=0;l<j;++l)h[j*5+l]=h[l*5+j];
}
// Rank-revealing Cholesky of the normal matrix, R in row-major order.
__device__ int factor(const double* a,double* r,int* perm) {
  double w[D*D];for(int k=0;k<D*D;++k) {w[k]=a[k];r[k]=0;}
  for(int k=0;k<D;++k)perm[k]=k;
  for(int j=0;j<D;++j) {
    int best=j;for(int k=j+1;k<D;++k)if(w[k*D+k]>w[best*D+best])best=k;
    if(!(w[best*D+best]>1e-13*a[perm[best]*D+perm[best]]))return j;
    if(best!=j) {
      for(int k=0;k<D;++k)swapd(w[j*D+k],w[best*D+k]);
      for(int k=0;k<D;++k)swapd(w[k*D+j],w[k*D+best]);
      for(int k=0;k<j;++k)swapd(r[k*D+j],r[k*D+best]);
      int t=perm[j];perm[j]=perm[best];perm[best]=t;
    }
    r[j*D+j]=sqrt(w[j*D+j]);
    for(int k=j+1;k<D;++k)r[j*D+k]=w[j*D+k]*(1/r[j*D+j]);
    for(int k=j+1;k<D;++k)for(int l=k;l<D;++l) {
      w[k*D+l]=__fma_rn(-r[j*D+k],r[j*D+l],w[k*D+l]);w[l*D+k]=w[k*D+l];
    }
  }
  return D;
}
// QR of [R;sqrt(lambda)*diag] with Givens rotations, avoiding squared
// conditioning in the trust-region solve. The returned U supports d||Dx||/dlambda.
__device__ void damped_step(const double* r,const int* perm,const double* diagonal,const double* q,double lambda,double* x,double* u) {
  double rhs[D];for(int k=0;k<D*D;++k)u[k]=r[k];for(int k=0;k<D;++k)rhs[k]=q[k];
  for(int j=0;j<D;++j) {
    double row[D]={0},tail=0;row[j]=sqrt(lambda)*diagonal[perm[j]];
    for(int k=j;k<D;++k)if(row[k]!=0) {
      double c,s,rr=u[k*D+k];
      if(fabs(rr)<fabs(row[k])) {double t=rr/row[k];s=1/sqrt(__fma_rn(t,t,1.0));c=s*t;}
      else {double t=row[k]/rr;c=1/sqrt(__fma_rn(t,t,1.0));s=c*t;}
      double temp=__fma_rn(c,rhs[k],s*tail);tail=__fma_rn(c,tail,-s*rhs[k]);rhs[k]=temp;
      u[k*D+k]=__fma_rn(s,row[k],c*rr);
      for(int l=k+1;l<D;++l) {temp=__fma_rn(c,u[k*D+l],s*row[l]);row[l]=__fma_rn(c,row[l],-s*u[k*D+l]);u[k*D+l]=temp;}
    }
  }
  int rank=0;while(rank<D && u[rank*D+rank]!=0)++rank;
  for(int k=rank;k<D;++k)rhs[k]=0;
  for(int k=rank-1;k>=0;--k) {double sum=0;for(int j=k+1;j<rank;++j)sum+=u[k*D+j]*rhs[j];rhs[k]=(rhs[k]-sum)/u[k*D+k];}
  for(int k=0;k<D;++k)x[perm[k]]=rhs[k];
}
__device__ void trust_step(const double* r,const int* perm,const double* diagonal,const double* q,double radius,double& lambda,double* x) {
  double z[D],scaled[D],u[D*D];int rank=0;while(rank<D && r[rank*D+rank]!=0)++rank;
  for(int k=0;k<D;++k)z[k]=k<rank?q[k]:0;
  for(int k=rank-1;k>=0;--k) {z[k]/=r[k*D+k];for(int j=0;j<k;++j)z[j]=__fma_rn(-r[j*D+k],z[k],z[j]);}
  for(int k=0;k<D;++k)x[perm[k]]=z[k];
  for(int k=0;k<D;++k)scaled[k]=diagonal[k]*x[k];
  double length=norm(scaled,D),error=length-radius;
  if(error<=.1*radius) {lambda=0;return;}
  double lower=0;
  if(rank==D) {
    for(int k=0;k<D;++k)z[k]=diagonal[perm[k]]*(scaled[perm[k]]*(1/length));
    for(int k=0;k<D;++k) {double sum=0;for(int j=0;j<k;++j)sum+=r[j*D+k]*z[j];z[k]=(z[k]-sum)/r[k*D+k];}
    double a=norm(z,D);lower=(error/radius)/(a*a);
  }
  for(int k=0;k<D;++k) {double sum=0;for(int j=0;j<=k;++j)sum+=r[j*D+k]*q[j];z[k]=sum/diagonal[perm[k]];}
  double gradient=norm(z,D),upper=gradient*(1/radius);
  if(upper==0)upper=DBL_MIN/fmin(radius,.1);
  lambda=fmin(fmax(lambda,lower),upper);if(lambda==0)lambda=gradient/length;
  for(int iteration=0;iteration<10;++iteration) {
    if(lambda==0)lambda=fmax(DBL_MIN,.001*upper);
    damped_step(r,perm,diagonal,q,lambda,x,u);
    for(int k=0;k<D;++k)scaled[k]=diagonal[k]*x[k];
    length=norm(scaled,D);double previous=error;error=length-radius;
    if(fabs(error)<=.1*radius || (lower==0 && error<=previous && previous<0) || iteration==9)return;
    for(int k=0;k<D;++k)z[k]=diagonal[perm[k]]*(scaled[perm[k]]*(1/length));
    for(int k=0;k<D;++k) {z[k]/=u[k*D+k];for(int j=k+1;j<D;++j)z[j]=__fma_rn(-u[k*D+j],z[k],z[j]);}
    double a=norm(z,D),correction=(error*(1/radius))/(a*a);
    if(error>0)lower=fmax(lower,lambda);else if(error<0)upper=fmin(upper,lambda);
    lambda=fmax(lower,lambda+correction);
  }
}
template<class Real>
__device__ int fit(const double* samples,int width,int height,double* p,int model,double tolerance,int& evaluations,int& iterations) {
  double h[D*D],g[D],r[D*D],q[D],diagonal[D],col[D],step[D],trial[D],temp[D];int perm[D];
  double fnorm=residual_norm<Real>(samples,width,height,p,model),lambda=0,radius=0,xnorm=0;
  evaluations=1;iterations=0;int accepted=0;
  while(evaluations<600) {
    normal_system<Real>(samples,width,height,p,model,h,g);++iterations;
    for(int k=0;k<D;++k)col[k]=sqrt(h[k*D+k]);
    int rank=factor(h,r,perm);
    for(int k=0;k<D;++k) {double sum=g[perm[k]];for(int j=0;j<k;++j)sum-=r[j*D+k]*q[j];q[k]=k<rank?sum/r[k*D+k]:0;}
    if(accepted==0) {
      for(int k=0;k<D;++k) {diagonal[k]=col[k]!=0?col[k]:1;temp[k]=diagonal[k]*p[k];}
      xnorm=norm(temp,D);radius=xnorm!=0?100*xnorm:100;
    }
    double gradient=0;
    if(fnorm!=0)for(int k=0;k<D;++k)if(col[k]!=0)gradient=fmax(gradient,fabs(g[k]/(col[k]*fnorm)));
    if(gradient<=0)return 4;
    for(int k=0;k<D;++k)diagonal[k]=fmax(diagonal[k],col[k]);
    while(evaluations<600) {
      trust_step(r,perm,diagonal,q,radius,lambda,step);
      for(int k=0;k<D;++k) {step[k]=-step[k];trial[k]=p[k]+step[k];temp[k]=diagonal[k]*step[k];}
      double stepnorm=norm(temp,D);if(accepted==0)radius=fmin(radius,stepnorm);
      bool valid=trial[1]>=0;
      double next=valid?residual_norm<Real>(samples,width,height,trial,model):1e150;++evaluations;
      double actual=-1;if(.1*next<fnorm) {double t=next/fnorm;actual=__fma_rn(-t,t,1.0);}
      for(int k=0;k<D;++k)temp[k]=0;
      for(int k=0;k<D;++k)for(int j=0;j<=k;++j)temp[j]=__fma_rn(r[j*D+k],step[perm[k]],temp[j]);
      double inverse_fnorm=1/fnorm;double a=norm(temp,D)*inverse_fnorm,b=(sqrt(lambda)*stepnorm)*inverse_fnorm;
      double predicted=__fma_rn(b,b+b,a*a),directional=-__fma_rn(b,b,a*a),ratio=predicted!=0?actual/predicted:0;
      if(ratio<=.25) {
        double scale=actual>=0?.5:(-.5/__fma_rn(.5,actual,directional))*(-directional);
        if(.1*next>=fnorm || scale<.1)scale=.1;
        radius=scale*fmin(radius,stepnorm*10.0);lambda/=scale;
      } else if(lambda==0 || ratio>=.75) {radius=stepnorm/.5;lambda*=.5;}
      if(ratio>=1e-4) {
        for(int k=0;k<D;++k) {p[k]=trial[k];temp[k]=diagonal[k]*p[k];}
        fnorm=next;xnorm=norm(temp,D);++accepted;
      }
      bool smallfunction=fabs(actual)<=tolerance && predicted<=tolerance && .5*ratio<=1;
      bool smallstep=radius<=tolerance*xnorm;
      if(smallfunction||smallstep)return smallfunction?(smallstep?3:1):2;
      int stringent=0;
      if(evaluations>=600)stringent=5;
      if(fabs(actual)<=DBL_EPSILON && predicted<=DBL_EPSILON && .5*ratio<=1)stringent=6;
      if(radius<=DBL_EPSILON*xnorm)stringent=7;
      if(gradient<=DBL_EPSILON)stringent=8;
      if(stringent)return stringent;
      if(ratio>=1e-4)break;
    }
  }
  return 5;
}

}

__device__ double variable_log(double x,bool tail){return tail?wbpp_psf_scalar_math::log(x):glass_wbpp_psf_vector_log(x);}
__device__ double variable_exp(double x,bool tail){return tail?wbpp_psf_scalar_math::exp(x):glass_wbpp_psf_vector_exp(x);}

template<class Real> __device__ Real variable_log_r(Real x,bool tail) {
  if constexpr(std::is_same<Real,double>::value)return variable_log(x,tail);
  else return glass_real::log_(x);
}
template<class Real> __device__ Real variable_exp_r(Real x,bool tail) {
  if constexpr(std::is_same<Real,double>::value)return variable_exp(x,tail);
  else return glass_real::exp_(x);
}
#include "wbpp_psf_variable.cuh"

__device__ void partition_rank(double* a,int length,int rank){
 int lo=0,hi=length-1;
 while(hi>lo+1){
  int pivot_slot=lo+1,mid=(lo+hi)/2;
  swapd(a[pivot_slot],a[mid]);
  if(a[hi]<a[lo])swapd(a[hi],a[lo]);
  if(a[hi]<a[pivot_slot])swapd(a[hi],a[pivot_slot]);
  if(a[pivot_slot]<a[lo])swapd(a[pivot_slot],a[lo]);
  double pivot=a[pivot_slot];int left=pivot_slot,right=hi;
  while(true){do{++left;}while(a[left]<pivot);do{--right;}while(a[right]>pivot);if(right<left)break;swapd(a[left],a[right]);}
  a[pivot_slot]=a[right];a[right]=pivot;
  if(right>=rank)hi=right-1;
  if(right<=rank)lo=left;
 }
 if(hi==lo+1 && a[hi]<a[lo])swapd(a[hi],a[lo]);
}
template<class Real>
__device__ double ordered_mad(double* a,int n) {
  int trim=int(.1*n);bool trimmed=trim>0 && n-trim-1>trim;
  if(trimmed) {partition_rank(a,n,trim);partition_rank(a+trim+1,n-trim-1,n-2*trim-2);}
  else trim=0;
  int count=n-2*trim;Real lane[8]={};int i=0;
  for(;i+7<count;i+=8)for(int j=0;j<8;++j)lane[j]+=Real(a[trim+i+j]);
  Real t[4];for(int j=0;j<4;++j)t[j]=lane[j]+lane[j+4];
  Real sum=(t[0]+t[1])+(t[2]+t[3]);for(;i<count;++i)sum+=Real(a[trim+i]);
  return glass_real::to_double((trimmed?glass_real::fma_rn(Real(trim),Real(a[trim])+Real(a[n-trim-1]),sum):sum)/Real(n));
}

__device__ int sample_region(const float* image,int width,int height,int x0,int y0,int x1,int y1,double* samples,int capacity) {
  x0=max(0,x0);y0=max(0,y0);x1=min(width,x1);y1=min(height,y1);
  if(x0>=x1 || y0>=y1)return 0;
  long long size=(long long)(x1-x0)*(y1-y0);if(size>capacity)return -1;
  int n=0;for(int y=y0;y<y1;++y)for(int x=x0;x<x1;++x) {
    double value=image[(size_t)y*width+x];if(!isfinite(value))return -2;samples[n++]=value;
  }
  return n;
}
template<class Real>
__device__ void fit_source(const float* image,int width,int height,const double* star,int id,double* out,double* samples,int capacity,int model,bool adaptive,double growth,double tolerance,double centroid_limit,double background_variation,double center_offset,bool centroid_filter,bool circular=false,int* requested_region=nullptr) {
  for(int k=0;k<GLASS_PSF_COLUMNS;++k)out[k]=0;
  out[26]=id;out[28]=model;out[14]=star[0]+center_offset;out[15]=star[1]+center_offset;
  double* scratch=samples+capacity;
  int x0,y0,x1,y1;
  if(adaptive) {
    int extent=max(int(star[4]-star[2]),int(star[5]-star[3]));
    x0=int(star[0]+.5-extent);y0=int(star[1]+.5-extent);
    x1=int(star[0]+.5+extent);y1=int(star[1]+.5+extent);
    double previous=1;
    while(true) {
      int n=sample_region(image,width,height,x0,y0,x1,y1,scratch,capacity);
      if(n<=0) {out[0]=n==-1?2:(n==-2?3:1);return;}
      double level=median(scratch,n);
      if(previous<=level || (previous-level)/previous<.01)break;
      previous=level;--x0;--y0;++x1;++y1;
    }
  } else {x0=int(star[2]);y0=int(star[3]);x1=int(star[4]);y1=int(star[5]);}
  if(requested_region){requested_region[0]=x0;requested_region[1]=y0;requested_region[2]=x1;requested_region[3]=y1;}
  double rectwidth=x1-x0;
  int sx0=max(0,x0),sy0=max(0,y0),sx1=min(width,x1+1),sy1=min(height,y1+1);
  int n=sample_region(image,width,height,sx0,sy0,sx1,sy1,samples,capacity);
  if(n<(model==8?8:circular?5:D)) {out[0]=n==-1?2:(n==-2?3:1);return;}
  out[16]=sx0;out[17]=sy0;out[18]=sx1;out[19]=sy1;
  double maximum=-DBL_MAX;
  for(int k=0;k<n;++k) {scratch[k]=samples[k];maximum=fmax(maximum,samples[k]);}
  double background=median(scratch,n);
  for(int k=0;k<n;++k)scratch[k]=fabs(samples[k]-background);
  double sigma=2*1.4826*median(scratch,n);int kept=0;
  for(int k=0;k<n;++k)if(samples[k]-background<sigma)scratch[kept++]=samples[k];
  if(kept>=3)background=median(scratch,kept);
  out[27]=background;
  double rcx=.5*(sx0+sx1),rcy=.5*(sy0+sy1);
  double p[8]={background,maximum-background,star[0]+center_offset-rcx,star[1]+center_offset-rcy,.15*rectwidth,.15*rectwidth,0,3};
  int evals,iterations;int code=model==8?variable_moffat::fit<Real>(samples,sx1-sx0,sy1-sy0,p,model,tolerance,evals,iterations):circular?circular_gaussian::fit<Real>(samples,sx1-sx0,sy1-sy0,p,model,tolerance,evals,iterations):fit<Real>(samples,sx1-sx0,sy1-sy0,p,model,tolerance,evals,iterations);
  out[1]=code;out[20]=evals;out[21]=iterations;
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
#include "wbpp_psf_sa.cuh"
#include "wbpp_psf_cooperative_legacy.cuh"
#include "wbpp_psf_cooperative.cuh"
#include "wbpp_psf_circular_cooperative.cuh"

template<class Real>
__global__ void fit_catalog(const float* image,int width,int height,const double* stars,int count,double* result,double* work,int capacity,int model,bool adaptive,double growth,double tolerance,double centroid_limit,double background_variation,double center_offset,bool centroid_filter,bool circular) {
  int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=count)return;
  double* out=result+id*GLASS_PSF_COLUMNS;
  double* workspace=work+(size_t)id*capacity*2;
  if(model>=0) {
    fit_source<Real>(image,width,height,stars+id*6,id,out,workspace,capacity,model,adaptive,growth,tolerance,centroid_limit,background_variation,center_offset,centroid_filter,circular);
  } else {
    const int candidates[5]={1,2,3,5,0};double candidate[GLASS_PSF_COLUMNS];bool found=false;
    for(int k=0;k<5;++k) {
      fit_source<Real>(image,width,height,stars+id*6,id,candidate,workspace,capacity,candidates[k],adaptive,growth,tolerance,centroid_limit,background_variation,center_offset,centroid_filter);
      bool acceptable=candidate[0]==0;
      if(k==0 || (acceptable && (!found || candidate[10]<out[10]))) {
        for(int j=0;j<GLASS_PSF_COLUMNS;++j)out[j]=candidate[j];
        if(acceptable)found=true;
      }
    }
  }
}
// Each source retains its own image origin and clipping bounds. In particular,
// packing these crops into one image would change the PSF coordinate arithmetic.
template<class Real>
__global__ void fit_crops(const float* images,int width,int height,const double* stars,
    int count,double* result,double* work,int capacity,int model,double growth,
    double tolerance,double background_variation) {
  int id=blockIdx.x*blockDim.x+threadIdx.x;if(id>=count)return;
  const float* image=images+std::size_t(id)*width*height;
  double* out=result+std::size_t(id)*GLASS_PSF_COLUMNS;
  double* workspace=work+std::size_t(id)*capacity*2;
  if(model>=0) {
    fit_source<Real>(image,width,height,stars+std::size_t(id)*6,id,out,workspace,capacity,
      model,false,growth,tolerance,1.5,background_variation,0,false);
  } else {
    const int candidates[5]={1,2,3,5,0};double candidate[GLASS_PSF_COLUMNS];bool found=false;
    for(int k=0;k<5;++k) {
      fit_source<Real>(image,width,height,stars+std::size_t(id)*6,id,candidate,workspace,capacity,
        candidates[k],false,growth,tolerance,1.5,background_variation,0,false);
      bool acceptable=candidate[0]==0;
      if(k==0 || (acceptable && (!found || candidate[10]<out[10]))) {
        for(int j=0;j<GLASS_PSF_COLUMNS;++j)out[j]=candidate[j];
        if(acceptable)found=true;
      }
    }
  }
}
__global__ void mark_duplicates(const double* data,int count,int* rejected) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  const double* a=data+i*GLASS_PSF_COLUMNS;
  rejected[i]=0;
  if(a[0]!=0)return;
  for(int j=0;j<count;++j)if(i!=j) {
    const double* b=data+j*GLASS_PSF_COLUMNS;
    if(b[0]==0 && fabs(a[4]-b[4])<=1 && fabs(a[5]-b[5])<=1) {rejected[i]=1;return;}
  }
}
__global__ void apply_duplicate_flags(double* data,int count,const int* rejected) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count && rejected[i])data[i*GLASS_PSF_COLUMNS]=9;
}
__global__ void sincos_probe(const double* angles,double* output,std::size_t count) {
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<count)glass_wbpp_psf_sincos(angles[i],output[i*2],output[i*2+1]);
}
__global__ void atan2_probe(const double* pairs,double* output,std::size_t count) {
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<count)output[i]=glass_wbpp_psf_atan2(pairs[i*2],pairs[i*2+1]);
}
__global__ void variable_math_probe(const double* input,double* output,std::size_t count,int operation) {
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<count) {
    double x=input[i];
    switch(operation) {
      case 0:output[i]=glass_wbpp_psf_vector_log(x);break;
      case 1:output[i]=glass_wbpp_psf_vector_exp(x);break;
      case 2:output[i]=wbpp_psf_scalar_math::log(x);break;
      case 3:output[i]=wbpp_psf_scalar_math::exp(x);break;
      default:output[i]=wbpp_psf_scalar_math::pow10(x);break;
    }
  }
}
}
void glass_wbpp_psf_launch(const float* image,int width,int height,const double* stars,int count,double* output,double* work,int max_samples,int model,bool adaptive,double growth,double tolerance,double centroid_tolerance,double background_variation,double center_offset,bool centroid_filter,bool circular) {
  glass_real::dispatch(glass_real::Component::psf_fixed,[&](auto tag){
    using Real=decltype(tag);
  // Independent one-source blocks keep a single 800-evaluation failed fit from
  // serializing 31 already-converged neighbors, and distribute a modest batch
  // over all SMs. All pixel statistics and iteration work remain on the device.
  if(count)fit_catalog<Real><<<count,1>>>(image,width,height,stars,count,output,work,max_samples,model,adaptive,growth,tolerance,centroid_tolerance,background_variation,center_offset,centroid_filter,circular);

  });
}
void glass_wbpp_psf_duplicates_launch(double* output,int count,int* scratch) {
  if(count) {
    mark_duplicates<<<(count+127)/128,128>>>(output,count,scratch);
    apply_duplicate_flags<<<(count+127)/128,128>>>(output,count,scratch);
  }
}
void glass_wbpp_psf_sincos_launch(const double* angles,double* output,std::size_t count) {
  if(count)sincos_probe<<<static_cast<unsigned>((count+255)/256),256>>>(angles,output,count);
}
void glass_wbpp_psf_atan2_launch(const double* pairs,double* output,std::size_t count) {
  if(count)atan2_probe<<<static_cast<unsigned>((count+255)/256),256>>>(pairs,output,count);
}
void glass_wbpp_psf_cooperative_launch(const float* image,int width,int height,
    const double* stars,int count,double* output,double* work,int max_samples,
    int model,bool adaptive,double growth,double tolerance,double centroid_tolerance,
    double background_variation,double center_offset,bool centroid_filter) {
  glass_real::dispatch(glass_real::Component::psf_fixed,[&](auto tag){
    using Real=decltype(tag);
  // SS uses tighter tolerance without PSFEstimator centroid filtering.
  // Prepared-model64-lane blocks admit more independent SS stars while
  // retaining ordered64-sample normal tiles and four residual chains.
  // IC/LN retain their independently measured legacy64-lane path.
  if(count) {
    if(tolerance<=1e-8 && !centroid_filter)
      cooperative_fixed::fit_catalog<Real><<<count,cooperative_fixed::SAMPLE_WINDOW>>>(image,width,height,stars,count,
        output,work,max_samples,model,adaptive,growth,tolerance,centroid_tolerance,
        background_variation,center_offset,centroid_filter);
    else cooperative_fixed_legacy::fit_catalog<Real><<<count,64>>>(image,width,height,stars,count,
        output,work,max_samples,model,adaptive,growth,tolerance,centroid_tolerance,
        background_variation,center_offset,centroid_filter);
  }

  });
}
void glass_wbpp_psf_crops_launch(const float* images,int width,int height,
    const double* stars,int count,double* output,double* work,int max_samples,
    int model,double growth,double tolerance,double background_variation) {
  glass_real::dispatch(glass_real::Component::psf_fixed,[&](auto tag){
    using Real=decltype(tag);
  if(count)fit_crops<Real><<<count,1>>>(images,width,height,stars,count,output,work,
    max_samples,model,growth,tolerance,background_variation);

  });
}
void glass_wbpp_psf_variable_math_launch(const double* input,double* output,std::size_t count,int operation) {
  if(count)variable_math_probe<<<static_cast<unsigned>((count+255)/256),256>>>(input,output,count,operation);
}
void glass_wbpp_sa_psf_invert(float* pixels,std::size_t count) {
  if(count)sa_psf_invert<<<static_cast<unsigned>((count+255)/256),256>>>(pixels,count);
}
void glass_wbpp_sa_psf_launch(const float* image,int width,int height,
    const double* catalog,const int* input_status,int start,int count,
    double* output,double* psf,int* regions,unsigned char* valid,int* status,
    double* work,int max_samples,double centroid_tolerance,bool circular) {
  glass_real::dispatch(glass_real::Component::psf_sa,[&](auto tag){
    using Real=decltype(tag);
  if(count)sa_psf_fit<Real><<<count,1>>>(image,width,height,catalog,input_status,start,count,
    output,psf,regions,valid,status,work,max_samples,centroid_tolerance,circular);

  });
}
void glass_wbpp_sa_psf_finalize(const double* catalog,const double* psf,
    unsigned char* valid,int* status,int count,bool automatic_size,
    int* sizes,int* deltas,int* indices,int* summary) {
  sa_psf_finalize<<<1,1>>>(catalog,psf,valid,status,count,automatic_size,sizes,deltas,indices,summary);
}
void glass_wbpp_sa_psf_finalize_parallel(const double* catalog,const double* psf,
    unsigned char* valid,int* status,int count,bool automatic_size,
    int* sizes,int* deltas,int* indices,int* summary) {
  sa_psf_minimum<<<1,1>>>(catalog,valid,count,automatic_size,sizes,deltas,summary);
  if(count)sa_psf_neighbors<<<count,128>>>(catalog,psf,valid,status,count,summary);
  sa_psf_finalize_order<<<1,1>>>(catalog,valid,count,indices,summary);
}

void glass_wbpp_sa_psf_circular_cooperative_launch(const float* image,int width,int height,
    const double* catalog,const int* input_status,int start,int count,double* output,double* psf,
    int* regions,unsigned char* valid,int* status,double* work,int max_samples,double centroid_tolerance) {
  glass_real::dispatch(glass_real::Component::psf_sa,[&](auto tag){
    using Real=decltype(tag);
  if(count)cooperative_circular::sa_fit<Real><<<count,cooperative_circular::SAMPLE_WINDOW>>>(image,width,height,catalog,input_status,start,count,
    output,psf,regions,valid,status,work,max_samples,centroid_tolerance);

  });
}
void glass_wbpp_sa_circular_solver_probe(const double* samples,int width,int height,const double* initial,
    double* parameters,int* counters,bool cooperative) {
  glass_real::dispatch(glass_real::Component::psf_sa,[&](auto tag){
    using Real=decltype(tag);
  if(cooperative)cooperative_circular::solver_probe<Real><<<1,cooperative_circular::SAMPLE_WINDOW>>>(samples,width,height,initial,parameters,counters);
  else cooperative_circular::solver_probe_serial<Real><<<1,1>>>(samples,width,height,initial,parameters,counters);

  });
}

void glass_wbpp_sa_psf_cohort_launch(const WbppSaPsfFrame* frames,
    const WbppSaPsfTask* tasks,int task_count,int* next_task,int workers,
    double* work,int max_samples,double centroid_tolerance) {
  glass_real::dispatch(glass_real::Component::psf_sa,[&](auto tag){
    using Real=decltype(tag);
  if(task_count&&workers)cooperative_circular::sa_fit_cohort<Real><<<workers,cooperative_circular::SAMPLE_WINDOW>>>(
    frames,tasks,task_count,next_task,work,max_samples,centroid_tolerance);

  });
}
int glass_wbpp_sa_psf_cohort_worker_limit(){
  int device=0,blocks=0;cudaDeviceProp properties{};
  auto status=cudaGetDevice(&device);
  if(status==cudaSuccess)status=cudaGetDeviceProperties(&properties,device);
  if(status==cudaSuccess)glass_real::dispatch(glass_real::Component::psf_sa,[&](auto tag){
    using Real=decltype(tag);status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,
    cooperative_circular::sa_fit_cohort<Real>,cooperative_circular::SAMPLE_WINDOW,0);
  });
  if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
  return blocks*properties.multiProcessorCount;
}

void glass_wbpp_fixed_psf_cohort_launch(const WbppFixedPsfFrame* frames,
    const WbppSaPsfTask* tasks,int task_count,int* next_task,int workers,
    double* work,int max_samples,int model,bool adaptive,double growth,double tolerance,
    double centroid_limit,double background_variation,double center_offset,bool centroid_filter){
  glass_real::dispatch(glass_real::Component::psf_fixed,[&](auto tag){
    using Real=decltype(tag);
  if(!task_count||!workers)return;
  if(tolerance<=1e-8&&!centroid_filter)
    cooperative_fixed::fit_cohort<Real><<<workers,cooperative_fixed::SAMPLE_WINDOW>>>(frames,tasks,task_count,next_task,
      work,max_samples,model,adaptive,growth,tolerance,centroid_limit,background_variation,center_offset,centroid_filter);
  else cooperative_fixed_legacy::fit_cohort<Real><<<workers,64>>>(frames,tasks,task_count,next_task,
      work,max_samples,model,adaptive,growth,tolerance,centroid_limit,background_variation,center_offset,centroid_filter);

  });
}
int glass_wbpp_fixed_psf_sample_window(double tolerance,bool centroid_filter){
  return tolerance<=1e-8&&!centroid_filter?cooperative_fixed::SAMPLE_WINDOW:64;
}
int glass_wbpp_fixed_psf_cohort_worker_limit(double tolerance,bool centroid_filter){
  int device=0,blocks=0;cudaDeviceProp properties{};
  auto status=cudaGetDevice(&device);
  if(status==cudaSuccess)status=cudaGetDeviceProperties(&properties,device);
  if(status==cudaSuccess)glass_real::dispatch(glass_real::Component::psf_fixed,[&](auto tag){
    using Real=decltype(tag);
    if(tolerance<=1e-8&&!centroid_filter)status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,
      cooperative_fixed::fit_cohort<Real>,cooperative_fixed::SAMPLE_WINDOW,0);
    else status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,cooperative_fixed_legacy::fit_cohort<Real>,64,0);
  });
  if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
  return blocks*properties.multiProcessorCount;
}
