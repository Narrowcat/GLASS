// Independently implemented CUDA; native DLLs are development oracles only.
#pragma once
#include "wbpp_registration_precision.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include "wbpp_registration_distortion_bk.cuh"
#include "wbpp_registration_cholesky_parallel.cuh"

// Independent CUDA implementation of the audited PI 1.9.5/PCL 2.11 TPS
// arithmetic. Build with --fmad=false: each contraction below is explicit.
namespace wbpp_distortion {
struct SplineView { int count; const double *x,*y,*coeff; double x0,y0,r0; };
struct ModelView { double H[9]; SplineView x,y; bool incremental; };
__device__ inline double spline_log(double x) {
    if(x<2.2250738585072014e-308)x=2.2250738585072014e-308;
    auto bits=__double_as_longlong(x);
    double e=double(bits>>52)-1023;
    double m=__longlong_as_double((bits&0x000fffffffffffffLL)|0x3ff0000000000000LL);
    if(m>1.41421356237309504880){m*=.5;e+=1;}
    double z=(m-1)/(m+1),f=z*z,p=1./21;
    p=fma(p,f,1./19);p=fma(p,f,1./17);p=fma(p,f,1./15);
    p=fma(p,f,1./13);p=fma(p,f,1./11);p=fma(p,f,1./9);
    p=fma(p,f,1./7);p=fma(p,f,1./5);p=fma(p,f,1./3);
    double s=z+z,u=s*f,tail=u*p;
    return fma(e,.693359375,s)+fma(e,-2.121944400546905827679e-4,tail);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ inline reg_real::Scalar<Real> spline_log_r(reg_real::Scalar<Real> x) {
 using S=reg_real::Scalar<Real>;using M=reg_real::Math<Real>;
 // Exponent extraction is integer bookkeeping. Keep the df64 low part in
 // the normalized mantissa and in every polynomial operation.
 if(x<S(reg_real::Scalar<Real>(2.2250738585072014e-308)))x=S(reg_real::Scalar<Real>(2.2250738585072014e-308));
 int exponent=0;frexpf(float(x),&exponent);--exponent;
 S e=exponent,m=x/S(ldexpf(1.f,exponent));
 if(m>reg_real::Scalar<Real>(1.41421356237309504880)){m*=reg_real::Scalar<Real>(.5);e+=1;}
 S z=(m-1)/(m+1),f=z*z,p=S(1)/21;
 p=M::fma(p,f,S(1)/19);p=M::fma(p,f,S(1)/17);p=M::fma(p,f,S(1)/15);
 p=M::fma(p,f,S(1)/13);p=M::fma(p,f,S(1)/11);p=M::fma(p,f,S(1)/9);
 p=M::fma(p,f,S(1)/7);p=M::fma(p,f,S(1)/5);p=M::fma(p,f,S(1)/3);
 S s=z+z,u=s*f,tail=u*p;
 return M::fma(e,reg_real::Scalar<Real>(.693359375),s)+M::fma(e,-reg_real::Scalar<Real>(2.121944400546905827679e-4),tail);
}

__device__ inline double phi(double dx,double dy) {
    double r2=fma(dx,dx,dy*dy);
    return (.5*r2)*spline_log(r2);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ inline reg_real::Scalar<Real> phi_r(reg_real::Scalar<Real> dx,reg_real::Scalar<Real> dy) {
    reg_real::Scalar<Real> r2=reg_real::Math<Real>::fma(dx,dx,dy*dy);
    return (reg_real::Scalar<Real>(.5)*r2)*spline_log_r<Real>(r2);
}

__device__ double evaluate(const SplineView& s,double x,double y) {
    x=s.r0*(x-s.x0);y=s.r0*(y-s.y0);
    double a[4]={0,0,0,0};
    for(int i=0;i<s.count;++i)
        a[i&3]=fma(s.coeff[i],phi(x-s.x[i],y-s.y[i]),a[i&3]);
    double p=fma(s.coeff[s.count],1.,0.);
    p=fma(s.coeff[s.count+1],x,p);p=fma(s.coeff[s.count+2],y,p);
    return ((a[0]+a[1])+(a[2]+a[3]))+p;
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ reg_real::Scalar<Real> evaluate_r(const SplineView& s,reg_real::Scalar<Real> x,reg_real::Scalar<Real> y) {
    x=s.r0*(x-s.x0);y=s.r0*(y-s.y0);
    reg_real::Scalar<Real> a[4]={0,0,0,0};
    for(int i=0;i<s.count;++i)
        a[i&3]=reg_real::Math<Real>::fma(reg_real::ConstBuffer<Real>(s.coeff)[i],phi_r<Real>(x-reg_real::ConstBuffer<Real>(s.x)[i],y-reg_real::ConstBuffer<Real>(s.y)[i]),a[i&3]);
    reg_real::Scalar<Real> p=reg_real::Math<Real>::fma(reg_real::ConstBuffer<Real>(s.coeff)[s.count],reg_real::Scalar<Real>(1.),reg_real::Scalar<Real>(0.));
    p=reg_real::Math<Real>::fma(reg_real::ConstBuffer<Real>(s.coeff)[s.count+1],x,p);p=reg_real::Math<Real>::fma(reg_real::ConstBuffer<Real>(s.coeff)[s.count+2],y,p);
    return ((a[0]+a[1])+(a[2]+a[3]))+p;
}

__global__ void evaluate_tile(ModelView model,int width,int y0,int rows,double* out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=width*rows)return;
    double x=double(i%width),y=double(y0+i/width);
    double u=evaluate(model.x,x,y),v=evaluate(model.y,x,y);
    if(model.incremental){
        double w=1./fma(model.H[6],x,fma(model.H[7],y,model.H[8]));
        u=fma(fma(model.H[0],x,fma(model.H[1],y,model.H[2])),w,u);
        v=fma(fma(model.H[3],x,fma(model.H[4],y,model.H[5])),w,v);
    }
    out[2*i]=u;out[2*i+1]=v;
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void evaluate_tile_r(ModelView model,int width,int y0,int rows,reg_real::Buffer<Real>  out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=width*rows)return;
    reg_real::Scalar<Real> x=reg_real::Scalar<Real>(i%width),y=reg_real::Scalar<Real>(y0+i/width);
    reg_real::Scalar<Real> u=evaluate_r<Real>(model.x,x,y),v=evaluate_r<Real>(model.y,x,y);
    if(model.incremental){
        reg_real::Scalar<Real> w=reg_real::Scalar<Real>(1.)/reg_real::Math<Real>::fma(model.H[6],x,reg_real::Math<Real>::fma(model.H[7],y,model.H[8]));
        u=reg_real::Math<Real>::fma(reg_real::Math<Real>::fma(model.H[0],x,reg_real::Math<Real>::fma(model.H[1],y,model.H[2])),w,u);
        v=reg_real::Math<Real>::fma(reg_real::Math<Real>::fma(model.H[3],x,reg_real::Math<Real>::fma(model.H[4],y,model.H[5])),w,v);
    }
    out[2*i]=u;out[2*i+1]=v;
}

__device__ void smoothing_one(const double*x,const double*y,int n,float r,double* rr) {
    if(!(r>0)){*rr=0;return;}
    double a[8]={},xmin=1e300,xmax=-1e300,ymin=1e300,ymax=-1e300;
    int nb=n&~7;
    for(int i=0;i<nb;++i)a[i&7]+=fma(y[i],y[i],x[i]*x[i]);
    double s=((a[0]+a[4])+(a[1]+a[5]))+((a[2]+a[6])+(a[3]+a[7]));
    for(int i=nb;i<n;++i)s+=fma(y[i],y[i],x[i]*x[i]);
    for(int i=0;i<n;++i){xmin=fmin(xmin,x[i]);xmax=fmax(xmax,x[i]);ymin=fmin(ymin,y[i]);ymax=fmax(ymax,y[i]);}
    double invscale=.25/sqrt((.5/n)*s),dx=(xmax-xmin)*invscale,dy=(ymax-ymin)*invscale;
    double diag=fmax(1.,fma(dy,dy,dx*dx));
    double l=fmax(1.,fabs(.5*wbpp_ucrt_math::log(diag)));
    *rr=double(float(double(r)*(diag*l)));
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void smoothing_one_r(reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,float r,reg_real::Buffer<Real>  rr) {
    if(!(r>0)){*rr=0;return;}
    reg_real::Scalar<Real> a[8]={},xmin=reg_real::Scalar<Real>(1e300),xmax=-reg_real::Scalar<Real>(1e300),ymin=reg_real::Scalar<Real>(1e300),ymax=-reg_real::Scalar<Real>(1e300);
    int nb=n&~7;
    for(int i=0;i<nb;++i)a[i&7]+=reg_real::Math<Real>::fma(y[i],y[i],x[i]*x[i]);
    reg_real::Scalar<Real> s=((a[0]+a[4])+(a[1]+a[5]))+((a[2]+a[6])+(a[3]+a[7]));
    for(int i=nb;i<n;++i)s+=reg_real::Math<Real>::fma(y[i],y[i],x[i]*x[i]);
    for(int i=0;i<n;++i){xmin=reg_real::Math<Real>::min(xmin,x[i]);xmax=reg_real::Math<Real>::max(xmax,x[i]);ymin=reg_real::Math<Real>::min(ymin,y[i]);ymax=reg_real::Math<Real>::max(ymax,y[i]);}
    reg_real::Scalar<Real> invscale=reg_real::Scalar<Real>(.25)/reg_real::Math<Real>::sqrt((reg_real::Scalar<Real>(.5)/n)*s),dx=(xmax-xmin)*invscale,dy=(ymax-ymin)*invscale;
    reg_real::Scalar<Real> diag=reg_real::Math<Real>::max(reg_real::Scalar<Real>(1.),reg_real::Math<Real>::fma(dy,dy,dx*dx));
    reg_real::Scalar<Real> l=reg_real::Math<Real>::max(reg_real::Scalar<Real>(1.),reg_real::Math<Real>::abs(reg_real::Scalar<Real>(.5)*reg_real::Math<Real>::log(diag)));
    *rr=reg_real::Scalar<Real>(float(reg_real::Scalar<Real>(r)*(diag*l)));
}

__global__ void smoothing(const double*x,const double*y,int n,float r,double* rr) {smoothing_one(x,y,n,r,rr);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void smoothing_r(reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,float r,reg_real::Buffer<Real>  rr) {smoothing_one_r<Real>(x,y,n,r,rr);}

__device__ void assemble_one(const double*x,const double*y,int n,const double* r,double*A,double*P) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t<n){P[3*t]=1;P[3*t+1]=x[t];P[3*t+2]=y[t];}
    if(t>=n*n)return;int i=t/n,j=t%n;
    A[t]=(i==j)?*r:phi(x[i]-x[j],y[i]-y[j]);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void assemble_one_r(reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::ConstBuffer<Real>  r,reg_real::Buffer<Real> A,reg_real::Buffer<Real> P) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t<n){P[3*t]=1;P[3*t+1]=x[t];P[3*t+2]=y[t];}
    if(t>=n*n)return;int i=t/n,j=t%n;
    A[t]=(i==j)?*r:phi_r<Real>(x[i]-x[j],y[i]-y[j]);
}

__global__ void assemble(const double*x,const double*y,int n,const double* r,double*A,double*P) {assemble_one(x,y,n,r,A,P);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void assemble_r(reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::ConstBuffer<Real>  r,reg_real::Buffer<Real> A,reg_real::Buffer<Real> P) {assemble_one_r<Real>(x,y,n,r,A,P);}

__device__ void qr_one(double* P,int n,double* tau,int* status) {
    double rmax=0;
    for(int j=0;j<3;++j){
        double alpha=P[3*j+j],s2=0;
        for(int i=j+1;i<n;++i){double v=P[3*i+j];s2+=v*v;}
        double beta=alpha;
        if(s2==0)tau[j]=0;
        else{
            beta=sqrt(alpha*alpha+s2);if(alpha>0)beta=-beta;
            tau[j]=(beta-alpha)/beta;double scale=1/(alpha-beta);
            for(int i=j+1;i<n;++i)P[3*i+j]*=scale;
            P[3*j+j]=beta;
            for(int c=j+1;c<3;++c){
                double w=P[3*j+c];
                for(int i=j+1;i<n;++i)w+=P[3*i+j]*P[3*i+c];
                w*=tau[j];P[3*j+c]-=w;
                for(int i=j+1;i<n;++i)P[3*i+c]-=w*P[3*i+j];
            }
        }
        rmax=fmax(rmax,fabs(beta));if(fabs(beta)<=1e-12*rmax){*status=1;return;}
    }
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void qr_one_r(reg_real::Buffer<Real>  P,int n,reg_real::Buffer<Real>  tau,int* status) {
    reg_real::Scalar<Real> rmax=0;
    for(int j=0;j<3;++j){
        reg_real::Scalar<Real> alpha=P[3*j+j],s2=0;
        for(int i=j+1;i<n;++i){reg_real::Scalar<Real> v=P[3*i+j];s2+=v*v;}
        reg_real::Scalar<Real> beta=alpha;
        if(s2==0)tau[j]=0;
        else{
            beta=reg_real::Math<Real>::sqrt(alpha*alpha+s2);if(alpha>0)beta=-beta;
            tau[j]=(beta-alpha)/beta;reg_real::Scalar<Real> scale=1/(alpha-beta);
            for(int i=j+1;i<n;++i)P[3*i+j]*=scale;
            P[3*j+j]=beta;
            for(int c=j+1;c<3;++c){
                reg_real::Scalar<Real> w=P[3*j+c];
                for(int i=j+1;i<n;++i)w+=P[3*i+j]*P[3*i+c];
                w*=tau[j];P[3*j+c]-=w;
                for(int i=j+1;i<n;++i)P[3*i+c]-=w*P[3*i+j];
            }
        }
        rmax=reg_real::Math<Real>::max(rmax,reg_real::Math<Real>::abs(beta));if(reg_real::Math<Real>::abs(beta)<=reg_real::Scalar<Real>(1e-12)*rmax){*status=1;return;}
    }
}

__global__ void qr(double* P,int n,double* tau,int* status) {qr_one(P,n,tau,status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void qr_r(reg_real::Buffer<Real>  P,int n,reg_real::Buffer<Real>  tau,int* status) {qr_one_r<Real>(P,n,tau,status);}

// Independent columns preserve each native dot product's ordered F64 FMA
// chain. P is immutable during this launch; v[k] == P[3*k+j] for k > j.
__device__ void reflect_vectors_columns_one(const double*A,const double*P,const double*tau,int n,int j,double*v,double*w) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n||tau[j]==0)return;
    v[i]=i<j?0:i==j?1:P[3*i+j];
    double t=A[j*n+i];
    for(int k=j+1;k<n;++k)t=fma(P[3*k+j],A[k*n+i],t);
    w[i]=t*tau[j];
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void reflect_vectors_columns_one_r(reg_real::ConstBuffer<Real> A,reg_real::ConstBuffer<Real> P,reg_real::ConstBuffer<Real> tau,int n,int j,reg_real::Buffer<Real> v,reg_real::Buffer<Real> w) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n||tau[j]==0)return;
    v[i]=i<j?0:i==j?1:P[3*i+j];
    reg_real::Scalar<Real> t=A[j*n+i];
    for(int k=j+1;k<n;++k)t=reg_real::Math<Real>::fma(P[3*k+j],A[k*n+i],t);
    w[i]=t*tau[j];
}

__global__ void reflect_vectors_columns(const double*A,const double*P,const double*tau,int n,int j,double*v,double*w) {reflect_vectors_columns_one(A,P,tau,n,j,v,w);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void reflect_vectors_columns_r(reg_real::ConstBuffer<Real> A,reg_real::ConstBuffer<Real> P,reg_real::ConstBuffer<Real> tau,int n,int j,reg_real::Buffer<Real> v,reg_real::Buffer<Real> w) {reflect_vectors_columns_one_r<Real>(A,P,tau,n,j,v,w);}

// Retain the original sequential reduction and update, after the default
// stream's column-kernel completion. No parallel reduction or reassociation.
__device__ void reflect_vectors_finish_one(const double*tau,int n,int j,const double*v,const double*w,double*u) {
    if(tau[j]==0)return;
    double vw=0;for(int k=j;k<n;++k)vw+=v[k]*w[k];double beta=.5*tau[j]*vw;
    for(int i=0;i<n;++i)u[i]=w[i]-beta*v[i];
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void reflect_vectors_finish_one_r(reg_real::ConstBuffer<Real> tau,int n,int j,reg_real::ConstBuffer<Real> v,reg_real::ConstBuffer<Real> w,reg_real::Buffer<Real> u) {
    if(tau[j]==0)return;
    reg_real::Scalar<Real> vw=0;for(int k=j;k<n;++k)vw+=v[k]*w[k];reg_real::Scalar<Real> beta=reg_real::Scalar<Real>(.5)*tau[j]*vw;
    for(int i=0;i<n;++i)u[i]=w[i]-beta*v[i];
}

__global__ void reflect_vectors_finish(const double*tau,int n,int j,const double*v,const double*w,double*u) {reflect_vectors_finish_one(tau,n,j,v,w,u);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void reflect_vectors_finish_r(reg_real::ConstBuffer<Real> tau,int n,int j,reg_real::ConstBuffer<Real> v,reg_real::ConstBuffer<Real> w,reg_real::Buffer<Real> u) {reflect_vectors_finish_one_r<Real>(tau,n,j,v,w,u);}

__device__ void reflect_update_one(double*A,int n,const double*tau,int j,const double*v,const double*u) {
    if(tau[j]==0)return;int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n*n){int i=t/n,k=t%n;A[t]-=v[i]*u[k]+u[i]*v[k];}
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void reflect_update_one_r(reg_real::Buffer<Real> A,int n,reg_real::ConstBuffer<Real> tau,int j,reg_real::ConstBuffer<Real> v,reg_real::ConstBuffer<Real> u) {
    if(tau[j]==0)return;int t=blockIdx.x*blockDim.x+threadIdx.x;if(t<n*n){int i=t/n,k=t%n;A[t]-=v[i]*u[k]+u[i]*v[k];}
}

__global__ void reflect_update(double*A,int n,const double*tau,int j,const double*v,const double*u) {reflect_update_one(A,n,tau,j,v,u);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void reflect_update_r(reg_real::Buffer<Real> A,int n,reg_real::ConstBuffer<Real> tau,int j,reg_real::ConstBuffer<Real> v,reg_real::ConstBuffer<Real> u) {reflect_update_one_r<Real>(A,n,tau,j,v,u);}

__global__ void chol_diagonal(double*A,int n,int k0,int kb,int*status) {
    if(*status)return;
    for(int j=k0;j<k0+kb;++j){
        double d=A[j*n+j];for(int l=k0;l<j;++l)d=fma(-A[j*n+l],A[j*n+l],d);
        if(!(d>0)){*status=2;return;}d=sqrt(d);A[j*n+j]=d;double id=1/d;
        for(int i=j+1;i<k0+kb;++i){double s=A[i*n+j];for(int l=k0;l<j;++l)s=fma(-A[i*n+l],A[j*n+l],s);A[i*n+j]=s*id;}
    }
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void chol_diagonal_r(reg_real::Buffer<Real> A,int n,int k0,int kb,int*status) {
    if(*status)return;
    for(int j=k0;j<k0+kb;++j){
        reg_real::Scalar<Real> d=A[j*n+j];for(int l=k0;l<j;++l)d=reg_real::Math<Real>::fma(-A[j*n+l],A[j*n+l],d);
        if(!(d>0)){*status=2;return;}d=reg_real::Math<Real>::sqrt(d);A[j*n+j]=d;reg_real::Scalar<Real> id=1/d;
        for(int i=j+1;i<k0+kb;++i){reg_real::Scalar<Real> s=A[i*n+j];for(int l=k0;l<j;++l)s=reg_real::Math<Real>::fma(-A[i*n+l],A[j*n+l],s);A[i*n+j]=s*id;}
    }
}

__device__ void chol_panel_one(double*A,int n,int k0,int kb,int*status) {
    if(*status)return;int i=k0+kb+blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    for(int j=k0;j<k0+kb;++j){double x=A[i*n+j]/A[j*n+j];A[i*n+j]=x;for(int l=j+1;l<k0+kb;++l)A[i*n+l]=fma(-x,A[l*n+j],A[i*n+l]);}
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void chol_panel_one_r(reg_real::Buffer<Real> A,int n,int k0,int kb,int*status) {
    if(*status)return;int i=k0+kb+blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    for(int j=k0;j<k0+kb;++j){reg_real::Scalar<Real> x=A[i*n+j]/A[j*n+j];A[i*n+j]=x;for(int l=j+1;l<k0+kb;++l)A[i*n+l]=reg_real::Math<Real>::fma(-x,A[l*n+j],A[i*n+l]);}
}

__global__ void chol_panel(double*A,int n,int k0,int kb,int*status) {chol_panel_one(A,n,k0,kb,status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void chol_panel_r(reg_real::Buffer<Real> A,int n,int k0,int kb,int*status) {chol_panel_one_r<Real>(A,n,k0,kb,status);}

__device__ void chol_update_one(double*A,int n,int k0,int kb,int*status) {
    if(*status)return;int start=k0+kb,m=n-start,t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=m*m)return;
    int i=start+t/m,j=start+t%m;if(j>i)return;
    double s=A[i*n+j];for(int l=k0;l<k0+kb;++l)s=fma(-A[i*n+l],A[j*n+l],s);A[i*n+j]=s;
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void chol_update_one_r(reg_real::Buffer<Real> A,int n,int k0,int kb,int*status) {
    if(*status)return;int start=k0+kb,m=n-start,t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=m*m)return;
    int i=start+t/m,j=start+t%m;if(j>i)return;
    reg_real::Scalar<Real> s=A[i*n+j];for(int l=k0;l<k0+kb;++l)s=reg_real::Math<Real>::fma(-A[i*n+l],A[j*n+l],s);A[i*n+j]=s;
}

__global__ void chol_update(double*A,int n,int k0,int kb,int*status) {chol_update_one(A,n,k0,kb,status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void chol_update_r(reg_real::Buffer<Real> A,int n,int k0,int kb,int*status) {chol_update_one_r<Real>(A,n,k0,kb,status);}

__device__ void householder(const double*P,const double*tau,int n,double*v,bool transposed) {
    for(int jj=0;jj<3;++jj){int j=transposed?jj:2-jj;if(tau[j]==0)continue;
        double w=v[j];for(int i=j+1;i<n;++i)w+=P[3*i+j]*v[i];w*=tau[j];v[j]-=w;
        for(int i=j+1;i<n;++i)v[i]-=w*P[3*i+j];
    }
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void householder_r(reg_real::ConstBuffer<Real> P,reg_real::ConstBuffer<Real> tau,int n,reg_real::Buffer<Real> v,bool transposed) {
    for(int jj=0;jj<3;++jj){int j=transposed?jj:2-jj;if(tau[j]==0)continue;
        reg_real::Scalar<Real> w=v[j];for(int i=j+1;i<n;++i)w+=P[3*i+j]*v[i];w*=tau[j];v[j]-=w;
        for(int i=j+1;i<n;++i)v[i]-=w*P[3*i+j];
    }
}

__device__ __noinline__ void solve_one(const double*A,const double*P,const double*tau,const double*z,int n,double*cv,double*zs,int*status) {
    if(*status)return;
    if(A[size_t(n)*n+8*n+3]!=0){for(int i=0;i<n;++i)cv[i]=z[i];for(int i=n;i<n+3;++i)cv[i]=0;bk_solve(A,n+3,reinterpret_cast<const int*>(A+size_t(n)*n+7*n+3),cv);return;}
    for(int i=0;i<n;++i)zs[i]=z[i];householder(P,tau,n,zs,true);
    for(int i=3;i<n;++i){double s=zs[i];for(int l=3;l<i;++l)s=fma(-A[i*n+l],zs[l],s);zs[i]=s/A[i*n+i];}
    for(int i=n-1;i>=3;--i){double s=zs[i];for(int l=i+1;l<n;++l)s=fma(-A[l*n+i],zs[l],s);zs[i]=s/A[i*n+i];}
    for(int i=0;i<n;++i)cv[i]=i<3?0:zs[i];householder(P,tau,n,cv,false);
    double rhs[3];
    for(int j=0;j<3;++j){double t=0;for(int k=3;k<n;++k)t=fma(A[j*n+k],zs[k],t);rhs[j]=zs[j]-t;}
    for(int j=2;j>=0;--j){double t=rhs[j];for(int c=j+1;c<3;++c)t=fma(-P[3*j+c],rhs[c],t);rhs[j]=t/P[3*j+j];}
    for(int j=0;j<3;++j)cv[n+j]=rhs[j];
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ __noinline__ void solve_one_r(reg_real::ConstBuffer<Real> A,reg_real::ConstBuffer<Real> P,reg_real::ConstBuffer<Real> tau,reg_real::ConstBuffer<Real> z,int n,reg_real::Buffer<Real> cv,reg_real::Buffer<Real> zs,int*status) {
    if(*status)return;
    if(A[size_t(n)*n+8*n+3]!=0){for(int i=0;i<n;++i)cv[i]=z[i];for(int i=n;i<n+3;++i)cv[i]=0;bk_solve_r<Real>(A,n+3,reinterpret_cast<const int*>(A.raw+size_t(n)*n+7*n+3),cv);return;}
    for(int i=0;i<n;++i)zs[i]=z[i];householder_r<Real>(P,tau,n,zs,true);
    for(int i=3;i<n;++i){reg_real::Scalar<Real> s=zs[i];for(int l=3;l<i;++l)s=reg_real::Math<Real>::fma(-A[i*n+l],zs[l],s);zs[i]=s/A[i*n+i];}
    for(int i=n-1;i>=3;--i){reg_real::Scalar<Real> s=zs[i];for(int l=i+1;l<n;++l)s=reg_real::Math<Real>::fma(-A[l*n+i],zs[l],s);zs[i]=s/A[i*n+i];}
    for(int i=0;i<n;++i)cv[i]=i<3?reg_real::Scalar<Real>(0):reg_real::Scalar<Real>(zs[i]);householder_r<Real>(P,tau,n,cv,false);
    reg_real::Scalar<Real> rhs[3];
    for(int j=0;j<3;++j){reg_real::Scalar<Real> t=0;for(int k=3;k<n;++k)t=reg_real::Math<Real>::fma(A[j*n+k],zs[k],t);rhs[j]=zs[j]-t;}
    for(int j=2;j>=0;--j){reg_real::Scalar<Real> t=rhs[j];for(int c=j+1;c<3;++c)t=reg_real::Math<Real>::fma(-P[3*j+c],rhs[c],t);rhs[j]=t/P[3*j+j];}
    for(int j=0;j<3;++j)cv[n+j]=rhs[j];
}

__global__ void solve(const double*A,const double*P,const double*tau,const double*z,int n,double*cv,double*zs,int*status){solve_one(A,P,tau,z,n,cv,zs,status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void solve_r(reg_real::ConstBuffer<Real> A,reg_real::ConstBuffer<Real> P,reg_real::ConstBuffer<Real> tau,reg_real::ConstBuffer<Real> z,int n,reg_real::Buffer<Real> cv,reg_real::Buffer<Real> zs,int*status){solve_one_r<Real>(A,P,tau,z,n,cv,zs,status);}

// Keep each row's original ascending-column F64 FMA chain. Forward rows are
// independent once a pivot value is ready; backward dots prefetch coefficients
// cooperatively but retain the scalar accumulation order. Shared RHS replaces
// global scratch traffic without adding an allocation to the job workspace.
template<int lanes,int capacity>
__device__ void solve_cooperative_one(const double*A,const double*P,const double*tau,const double*z,int n,double*cv,double*zs,int*status){
 const int lane=threadIdx.x;
 if(blockDim.x!=lanes||*status)return;
 // Small/oversized systems and packed Bunch-Kaufman factors use the audited
 // scalar implementation; all lanes take the same branch before barriers.
 if(n<=32||n>capacity||A[size_t(n)*n+8*n+3]!=0){if(lane==0)solve_one(A,P,tau,z,n,cv,zs,status);return;}
 __shared__ double values[capacity],coefficients[lanes],weight,rhs[3];
 for(int i=lane;i<n;i+=lanes)values[i]=z[i];__syncthreads();
 for(int j=0;j<3;++j){
  if(tau[j]==0)continue;
  if(lane==0){double w=values[j];for(int i=j+1;i<n;++i)w+=P[3*i+j]*values[i];weight=w*tau[j];values[j]-=weight;}
  __syncthreads();for(int i=j+1+lane;i<n;i+=lanes)values[i]-=weight*P[3*i+j];__syncthreads();
 }
 for(int column=3;column<n;++column){
  if(lane==0)values[column]/=A[size_t(column)*n+column];__syncthreads();
  const double value=values[column];
  for(int row=column+1+lane;row<n;row+=lanes)values[row]=fma(-A[size_t(row)*n+column],value,values[row]);
  __syncthreads();
 }
 for(int row=n-1;row>=3;--row){
  double value=lane==0?values[row]:0.;
  for(int first=row+1;first<n;first+=lanes){
   if(first+lane<n)coefficients[lane]=A[size_t(first+lane)*n+row];__syncthreads();
   if(lane==0){int last=first+lanes<n?first+lanes:n;for(int column=first;column<last;++column)value=fma(-coefficients[column-first],values[column],value);}
   __syncthreads();
  }
  if(lane==0)values[row]=value/A[size_t(row)*n+row];__syncthreads();
 }
 for(int i=lane;i<n;i+=lanes){zs[i]=values[i];cv[i]=i<3?0:values[i];}__syncthreads();
 for(int j=2;j>=0;--j){
  if(tau[j]==0)continue;
  if(lane==0){double w=cv[j];for(int i=j+1;i<n;++i)w+=P[3*i+j]*cv[i];weight=w*tau[j];cv[j]-=weight;}
  __syncthreads();for(int i=j+1+lane;i<n;i+=lanes)cv[i]-=weight*P[3*i+j];__syncthreads();
 }
 if(lane<3){double t=0;for(int k=3;k<n;++k)t=fma(A[size_t(lane)*n+k],values[k],t);rhs[lane]=values[lane]-t;}
 __syncthreads();
 if(lane==0){for(int j=2;j>=0;--j){double t=rhs[j];for(int c=j+1;c<3;++c)t=fma(-P[3*j+c],rhs[c],t);rhs[j]=t/P[3*j+j];}}
 __syncthreads();if(lane<3)cv[n+lane]=rhs[lane];
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real,int lanes,int capacity>
__device__ void solve_cooperative_one_r(reg_real::ConstBuffer<Real> A,reg_real::ConstBuffer<Real> P,reg_real::ConstBuffer<Real> tau,reg_real::ConstBuffer<Real> z,int n,reg_real::Buffer<Real> cv,reg_real::Buffer<Real> zs,int*status){
 const int lane=threadIdx.x;
 if(blockDim.x!=lanes||*status)return;
 // Small/oversized systems and packed Bunch-Kaufman factors use the audited
 // scalar implementation; all lanes take the same branch before barriers.
 if(n<=32||n>capacity||A[size_t(n)*n+8*n+3]!=0){if(lane==0)solve_one_r<Real>(A,P,tau,z,n,cv,zs,status);return;}
 __shared__ reg_real::Scalar<Real> values[capacity],coefficients[lanes],weight,rhs[3];
 for(int i=lane;i<n;i+=lanes)values[i]=z[i];__syncthreads();
 for(int j=0;j<3;++j){
  if(tau[j]==0)continue;
  if(lane==0){reg_real::Scalar<Real> w=values[j];for(int i=j+1;i<n;++i)w+=P[3*i+j]*values[i];weight=w*tau[j];values[j]-=weight;}
  __syncthreads();for(int i=j+1+lane;i<n;i+=lanes)values[i]-=weight*P[3*i+j];__syncthreads();
 }
 for(int column=3;column<n;++column){
  if(lane==0)values[column]/=A[size_t(column)*n+column];__syncthreads();
  const reg_real::Scalar<Real> value=values[column];
  for(int row=column+1+lane;row<n;row+=lanes)values[row]=reg_real::Math<Real>::fma(-A[size_t(row)*n+column],value,values[row]);
  __syncthreads();
 }
 for(int row=n-1;row>=3;--row){
  reg_real::Scalar<Real> value=lane==0?values[row]:reg_real::Scalar<Real>(0.);
  for(int first=row+1;first<n;first+=lanes){
   if(first+lane<n)coefficients[lane]=A[size_t(first+lane)*n+row];__syncthreads();
   if(lane==0){int last=first+lanes<n?first+lanes:n;for(int column=first;column<last;++column)value=reg_real::Math<Real>::fma(-coefficients[column-first],values[column],value);}
   __syncthreads();
  }
  if(lane==0)values[row]=value/A[size_t(row)*n+row];__syncthreads();
 }
 for(int i=lane;i<n;i+=lanes){zs[i]=values[i];cv[i]=i<3?0:values[i];}__syncthreads();
 for(int j=2;j>=0;--j){
  if(tau[j]==0)continue;
  if(lane==0){reg_real::Scalar<Real> w=cv[j];for(int i=j+1;i<n;++i)w+=P[3*i+j]*cv[i];weight=w*tau[j];cv[j]-=weight;}
  __syncthreads();for(int i=j+1+lane;i<n;i+=lanes)cv[i]-=weight*P[3*i+j];__syncthreads();
 }
 if(lane<3){reg_real::Scalar<Real> t=0;for(int k=3;k<n;++k)t=reg_real::Math<Real>::fma(A[size_t(lane)*n+k],values[k],t);rhs[lane]=values[lane]-t;}
 __syncthreads();
 if(lane==0){for(int j=2;j>=0;--j){reg_real::Scalar<Real> t=rhs[j];for(int c=j+1;c<3;++c)t=reg_real::Math<Real>::fma(-P[3*j+c],rhs[c],t);rhs[j]=t/P[3*j+j];}}
 __syncthreads();if(lane<3)cv[n+lane]=rhs[lane];
}

__global__ void solve_cooperative(const double*A,const double*P,const double*tau,const double*z,int n,double*cv,double*zs,int*status){
 if(blockIdx.x)return;
 solve_cooperative_one<128,4096>(A,P,tau,z,n,cv,zs,status);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void solve_cooperative_r(reg_real::ConstBuffer<Real> A,reg_real::ConstBuffer<Real> P,reg_real::ConstBuffer<Real> tau,reg_real::ConstBuffer<Real> z,int n,reg_real::Buffer<Real> cv,reg_real::Buffer<Real> zs,int*status){
 if(blockIdx.x)return;
 solve_cooperative_one_r<Real,128,4096>(A,P,tau,z,n,cv,zs,status);
}

// Raw-node generation entry point. Inputs already have normalized coordinates.
// Workspace: n*n + 8*n + 4 doubles; status initialized to zero by caller.
inline void factor_dense(const double*x,const double*y,int n,const double*effective_r,double*work,int*status,cudaStream_t stream=0) {
    double*A=work,*P=A+n*n,*tau=P+3*n,*v=tau+3,*w=v+n,*u=w+n,*zs=u+n,*r=zs+n;
    WBPP_REGISTRATION_LAUNCH(assemble,assemble_r,((n*n+255)/256,256,0,stream),(x,y,n,effective_r,A,P));
    WBPP_REGISTRATION_LAUNCH(qr,qr_r,(1,1,0,stream),(P,n,tau,status));
    for(int j=0;j<3;++j){WBPP_REGISTRATION_LAUNCH(reflect_vectors_columns,reflect_vectors_columns_r,((n+127)/128,128,0,stream),(A,P,tau,n,j,v,w));WBPP_REGISTRATION_LAUNCH(reflect_vectors_finish,reflect_vectors_finish_r,(1,1,0,stream),(tau,n,j,v,w,u));WBPP_REGISTRATION_LAUNCH(reflect_update,reflect_update_r,((n*n+255)/256,256,0,stream),(A,n,tau,j,v,u));}
    for(int k0=3;k0<n;k0+=64){int kb=n-k0<64?n-k0:64;
        WBPP_REGISTRATION_LAUNCH(chol_diagonal_parallel,chol_diagonal_parallel_r,(1,64,0,stream),(A,n,k0,kb,status));
        int m=n-k0-kb;if(m){WBPP_REGISTRATION_LAUNCH(chol_panel,chol_panel_r,((m+127)/128,128,0,stream),(A,n,k0,kb,status));WBPP_REGISTRATION_LAUNCH(chol_update,chol_update_r,((m*m+255)/256,256,0,stream),(A,n,k0,kb,status));}
    }
    WBPP_REGISTRATION_LAUNCH(bk_recover,bk_recover_r,(1,1,0,stream),(x,y,n,effective_r,work,status));
}
inline void solve_dense(const double*work,const double*z,int n,double*cv,double*zs,int*status,cudaStream_t stream=0){const double*P=work+size_t(n)*n;WBPP_REGISTRATION_LAUNCH(solve_cooperative,solve_cooperative_r,(1,128,0,stream),(work,P,P+3*n,z,n,cv,zs,status));}
inline void generate_dense(const double*x,const double*y,const double*z,int n,float smooth,double*cv,double*work,int*status,cudaStream_t stream=0) {
    double*r=work+size_t(n)*n+7*n+3;
    WBPP_REGISTRATION_LAUNCH(smoothing,smoothing_r,(1,1,0,stream),(x,y,n,smooth,r));factor_dense(x,y,n,r,work,status,stream);
    solve_dense(work,z,n,cv,work+size_t(n)*n+6*n+3,status,stream);
}
}
