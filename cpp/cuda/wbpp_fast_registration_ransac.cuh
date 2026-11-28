#pragma once
// Include after the separately audited normalized DLT math primitive.
// This is the independent FastIntegration worker, not StarAlignment Engine.
namespace wbpp_fi_ransac {
struct RNG {
 unsigned long long s[16];int p;
 __device__ explicit RNG(unsigned long long seed):p(0){for(int i=0;i<16;++i){seed^=seed>>12;seed^=seed<<25;seed^=seed>>27;s[i]=seed*0x2545f4914f6cdd1dULL;}}
 __device__ unsigned long long next(){unsigned long long a=s[p],b=s[p=(p+1)&15];b^=b<<31;return(s[p]=b^a^(b>>11)^(a>>30))*0x106689d45497fdb5ULL;}
};
struct Result {double H[9],rms,edv,pex,pey,inl,ovl,reg;float quality;int iterations,best_iteration,count,status;};
struct Workspace {double*A,*errors,*scratch;int*ids,*best_ids,*positions;};
__device__ double median(double*a,int n){
 for(int i=1;i<n;++i){double v=a[i];int j=i;while(j>0&&a[j-1]>v){a[j]=a[j-1];--j;}a[j]=v;}
 return n&1?a[n/2]:(a[n/2-1]+a[n/2])*0.5;
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__device__ reg_real::Scalar<Real> median_r(double* a,int n){
 for(int i=1;i<n;++i){reg_real::Scalar<Real> v=reg_real::Buffer<Real>(const_cast<double*>(a))[i];int j=i;while(j>0&&reg_real::Buffer<Real>(const_cast<double*>(a))[j-1]>v){reg_real::Buffer<Real>(const_cast<double*>(a))[j]=reg_real::Buffer<Real>(const_cast<double*>(a))[j-1];--j;}reg_real::Buffer<Real>(const_cast<double*>(a))[j]=v;}
 return n&1?reg_real::Buffer<Real>(const_cast<double*>(a))[n/2]:(reg_real::Buffer<Real>(const_cast<double*>(a))[n/2-1]+reg_real::Buffer<Real>(const_cast<double*>(a))[n/2])*reg_real::Scalar<Real>(0.5);
}

__device__ void residual(const double*H,const double*p,const double*q,int i,double&dx,double&dy){
 double x=p[2*i],y=p[2*i+1],inv=1./fma(H[6],x,fma(H[7],y,H[8]));
 dx=fabs(fma(-fma(H[0],x,fma(H[1],y,H[2])),inv,q[2*i]));
 dy=fabs(fma(-fma(H[3],x,fma(H[4],y,H[5])),inv,q[2*i+1]));
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__device__ void residual_r(const double* H,const double* p,const double* q,int i,reg_real::Scalar<Real>&dx,reg_real::Scalar<Real>&dy){
 reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i];reg_real::Scalar<Real> y=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1];reg_real::Scalar<Real> inv=reg_real::Scalar<Real>(1.)/reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[6],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[7],y,reg_real::Buffer<Real>(const_cast<double*>(H))[8]));
 dx=reg_real::Math<Real>::abs(reg_real::Math<Real>::fma(-reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[0],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[1],y,reg_real::Buffer<Real>(const_cast<double*>(H))[2])),inv,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]));
 dy=reg_real::Math<Real>::abs(reg_real::Math<Real>::fma(-reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[3],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[4],y,reg_real::Buffer<Real>(const_cast<double*>(H))[5])),inv,reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]));
}

// Compute the same longest empty integer-coordinate run without a dimension-
// sized histogram: sorting occupied bins preserves endpoints and duplicates.
__device__ int longest_gap(const double*p,const int*ids,int m,int axis,int lo,int size,int*pos){
 for(int j=0;j<m;++j)pos[j]=int(p[2*ids[j]+axis])-lo;
 for(int i=1;i<m;++i){int v=pos[i],j=i;while(j>0&&pos[j-1]>v){pos[j]=pos[j-1];--j;}pos[j]=v;}
 int gap=pos[0];for(int j=1;j<m;++j)gap=max(gap,pos[j]-pos[j-1]-1);
 return max(gap,size-1-pos[m-1]);
}
__device__ __noinline__ void worker(const double*p,const double*q,int n,double tolerance,int maxit,
 const float*weights,unsigned long long seed,Workspace w,Result&r){
 r={};r.H[0]=r.H[4]=r.H[8]=1;if(n<8){r.status=1;return;}if(seed==0){r.status=4;return;}
 double xmin=2147483647.,ymin=xmin,xmax=-2147483648.,ymax=xmax;
 for(int i=0;i<n;++i){xmin=fmin(xmin,p[2*i]);ymin=fmin(ymin,p[2*i+1]);xmax=fmax(xmax,p[2*i]);ymax=fmax(ymax,p[2*i+1]);}
 if(xmin==xmax||ymin==ymax){r.status=2;return;}
 double area=fabs((xmax-xmin)*(ymax-ymin));int xlo=int(xmin),ylo=int(ymin),width=abs(int(xmax)-xlo)+1,height=abs(int(ymax)-ylo)+1;
 RNG rng(seed);do {
  int sample[4],m=0;while(m<4){int j=int(rng.next()%static_cast<unsigned long long>(n));bool exists=false;for(int k=0;k<m;++k)if(sample[k]==j)exists=true;if(!exists)sample[m++]=j;}
  for(int i=0;i<4;++i)w.ids[i]=sample[i];double H[9];
  if(dlt(p,q,w.ids,4,H,w.A)){
   for(int i=0;i<n;++i){bool sampled=false;for(int k=0;k<4;++k)if(sample[k]==i)sampled=true;if(sampled)continue;
    double dx,dy;residual(H,p,q,i,dx,dy);if(dx<=tolerance&&dy<=tolerance)w.ids[m++]=i;}
   if(m>4&&dlt(p,q,w.ids,m,H,w.A)){
    double ss=0,pex=0,pey=0,ax=2147483647.,ay=ax,bx=-2147483648.,by=bx;m=0;
    for(int i=0;i<n;++i){double dx,dy;residual(H,p,q,i,dx,dy);if(dx<=tolerance&&dy<=tolerance){
     w.ids[m]=i;double e2=fma(dy,dy,dx*dx);ss+=e2;w.errors[m++]=sqrt(e2);pex=fmax(pex,dx);pey=fmax(pey,dy);
     ax=fmin(ax,p[2*i]);ay=fmin(ay,p[2*i+1]);bx=fmax(bx,p[2*i]);by=fmax(by,p[2*i+1]);}}
    if(m>=8){double rms=sqrt(ss/m);for(int j=0;j<m;++j)w.scratch[j]=w.errors[j];double center=median(w.scratch,m);
     for(int j=0;j<m;++j)w.scratch[j]=fabs(w.errors[j]-center);double edv=1.4826*median(w.scratch,m);
     double ovl=fabs((bx-ax)*(by-ay))/area;
     double g1=double(longest_gap(p,w.ids,m,0,xlo,width,w.positions))/width,g2=double(longest_gap(p,w.ids,m,1,ylo,height,w.positions))/height;
     double reg=1.-fmax(g1,g2);float quality;
     if(m>16){double s=double((float(m)*weights[0])/float(n));s=fma(ovl,double(weights[1]),s);s=fma(reg,double(weights[2]),s);s+=((tolerance-rms)*double(weights[3]))/tolerance;quality=float(s);}
     else quality=float(m)/float(n);
     if(quality>r.quality){double saved[9];if(dlt(p,q,w.ids,m,saved,w.A)){
      for(int j=0;j<9;++j)r.H[j]=saved[j];for(int j=0;j<m;++j)w.best_ids[j]=w.ids[j];
      r.rms=rms;r.edv=edv;r.pex=pex;r.pey=pey;r.ovl=ovl;r.reg=reg;r.quality=quality;r.best_iteration=r.iterations+1;r.count=m;
      if(m==n)break;}}
    }
   }
  }
 }while(++r.iterations<maxit);
 r.inl=1.-double(n-r.count)/n;if(!r.count)r.status=3;
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__device__ __noinline__ void worker_r(const double* p,const double* q,int n,reg_real::Scalar<Real> tolerance,int maxit,
 const float*weights,unsigned long long seed,Workspace w,Result&r){
 r={};reg_real::Buffer<Real>(r.H)[0]=reg_real::Buffer<Real>(r.H)[4]=reg_real::Buffer<Real>(r.H)[8]=1;if(n<8){r.status=1;return;}if(seed==0){r.status=4;return;}
 reg_real::Scalar<Real> xmin=reg_real::Scalar<Real>(2147483647.),ymin=xmin,xmax=-reg_real::Scalar<Real>(2147483648.),ymax=xmax;
 for(int i=0;i<n;++i){xmin=reg_real::Math<Real>::min(xmin,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]);ymin=reg_real::Math<Real>::min(ymin,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]);xmax=reg_real::Math<Real>::max(xmax,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]);ymax=reg_real::Math<Real>::max(ymax,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]);}
 if(xmin==xmax||ymin==ymax){r.status=2;return;}
 reg_real::Scalar<Real> area=reg_real::Math<Real>::abs((xmax-xmin)*(ymax-ymin));int xlo=int(xmin),ylo=int(ymin),width=abs(int(xmax)-xlo)+1,height=abs(int(ymax)-ylo)+1;
 RNG rng(seed);do {
  int sample[4],m=0;while(m<4){int j=int(rng.next()%static_cast<unsigned long long>(n));bool exists=false;for(int k=0;k<m;++k)if(sample[k]==j)exists=true;if(!exists)sample[m++]=j;}
  for(int i=0;i<4;++i)w.ids[i]=sample[i];double H[9];
  if(dlt_r<Real>(p,q,w.ids,4,H,w.A)){
   for(int i=0;i<n;++i){bool sampled=false;for(int k=0;k<4;++k)if(sample[k]==i)sampled=true;if(sampled)continue;
    reg_real::Scalar<Real> dx,dy;residual_r<Real>(H,p,q,i,dx,dy);if(dx<=tolerance&&dy<=tolerance)w.ids[m++]=i;}
   if(m>4&&dlt_r<Real>(p,q,w.ids,m,H,w.A)){
    reg_real::Scalar<Real> ss=0,pex=0,pey=0,ax=reg_real::Scalar<Real>(2147483647.),ay=ax,bx=-reg_real::Scalar<Real>(2147483648.),by=bx;m=0;
    for(int i=0;i<n;++i){reg_real::Scalar<Real> dx,dy;residual_r<Real>(H,p,q,i,dx,dy);if(dx<=tolerance&&dy<=tolerance){
     w.ids[m]=i;reg_real::Scalar<Real> e2=reg_real::Math<Real>::fma(dy,dy,dx*dx);ss+=e2;reg_real::Buffer<Real>(w.errors)[m++]=reg_real::Math<Real>::sqrt(e2);pex=reg_real::Math<Real>::max(pex,dx);pey=reg_real::Math<Real>::max(pey,dy);
     ax=reg_real::Math<Real>::min(ax,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]);ay=reg_real::Math<Real>::min(ay,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]);bx=reg_real::Math<Real>::max(bx,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]);by=reg_real::Math<Real>::max(by,reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]);}}
    if(m>=8){reg_real::Scalar<Real> rms=reg_real::Math<Real>::sqrt(ss/m);for(int j=0;j<m;++j)reg_real::Buffer<Real>(w.scratch)[j]=reg_real::Buffer<Real>(w.errors)[j];reg_real::Scalar<Real> center=median_r<Real>(w.scratch,m);
     for(int j=0;j<m;++j)reg_real::Buffer<Real>(w.scratch)[j]=reg_real::Math<Real>::abs(reg_real::Buffer<Real>(w.errors)[j]-center);reg_real::Scalar<Real> edv=reg_real::Scalar<Real>(1.4826)*median_r<Real>(w.scratch,m);
     reg_real::Scalar<Real> ovl=reg_real::Math<Real>::abs((bx-ax)*(by-ay))/area;
     reg_real::Scalar<Real> g1=reg_real::Scalar<Real>(longest_gap(p,w.ids,m,0,xlo,width,w.positions))/width,g2=reg_real::Scalar<Real>(longest_gap(p,w.ids,m,1,ylo,height,w.positions))/height;
     reg_real::Scalar<Real> reg=reg_real::Scalar<Real>(1.)-reg_real::Math<Real>::max(g1,g2);float quality;
     if(m>16){reg_real::Scalar<Real> s=reg_real::Scalar<Real>((float(m)*weights[0])/float(n));s=reg_real::Math<Real>::fma(ovl,reg_real::Scalar<Real>(weights[1]),s);s=reg_real::Math<Real>::fma(reg,reg_real::Scalar<Real>(weights[2]),s);s+=((tolerance-rms)*reg_real::Scalar<Real>(weights[3]))/tolerance;quality=float(s);}
     else quality=float(m)/float(n);
     if(quality>r.quality){double saved[9];if(dlt_r<Real>(p,q,w.ids,m,saved,w.A)){
      for(int j=0;j<9;++j)reg_real::Buffer<Real>(r.H)[j]=reg_real::Buffer<Real>(const_cast<double*>(saved))[j];for(int j=0;j<m;++j)w.best_ids[j]=w.ids[j];
      reg_real::Buffer<Real>(&r.rms)[0]=rms;reg_real::Buffer<Real>(&r.edv)[0]=edv;reg_real::Buffer<Real>(&r.pex)[0]=pex;reg_real::Buffer<Real>(&r.pey)[0]=pey;reg_real::Buffer<Real>(&r.ovl)[0]=ovl;reg_real::Buffer<Real>(&r.reg)[0]=reg;r.quality=quality;r.best_iteration=r.iterations+1;r.count=m;
      if(m==n)break;}}
    }
   }
  }
 }while(++r.iterations<maxit);
 reg_real::Buffer<Real>(&r.inl)[0]=reg_real::Scalar<Real>(1.)-reg_real::Scalar<Real>(n-r.count)/n;if(!r.count)r.status=3;
}

__global__ void run_worker(const double*p,const double*q,int n,float tolerance,int maxit,const float*weights,
 unsigned long long seed,double*work,int*iwork,Result*out){
 if(threadIdx.x||blockIdx.x)return;Workspace w{work,work+18*n+81,work+19*n+81,iwork,iwork+n,iwork+2*n};
 worker(p,q,n,double(tolerance),maxit,weights,seed,w,*out);
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__global__ void run_worker_r(const double* p,const double* q,int n,float tolerance,int maxit,const float*weights,
 unsigned long long seed,double* work,int*iwork,Result*out){
 if(threadIdx.x||blockIdx.x)return;Workspace w{work,work+18*n+81,work+19*n+81,iwork,iwork+n,iwork+2*n};
 worker_r<Real>(p,q,n,reg_real::Scalar<Real>(tolerance),maxit,weights,seed,w,*out);
}

__device__ void normalized_weights(const float*raw,float*w){
 float sum=(raw[0]+raw[1])+(raw[3]+raw[2]);
 if(sum==0){for(int j=0;j<4;++j)w[j]=.25f;}
 else{float inv=1.f/sum;for(int j=0;j<4;++j)w[j]=raw[j]*inv;}
}
// One block per native worker, one sequential GPU thread preserves reductions.
// Double workspace per worker: 20*n+81. Integer workspace per worker: 3*n.
// Each seed is the nonzero initial uint64 returned by native RandomSeed(),
// before the 16-word xorshift state expansion. Seeds are explicit for replay.
__global__ void run_workers(const double*p,const double*q,int n,float tolerance,int maxit,
 const float*raw_weights,const unsigned long long*seeds,int workers,double*work,int*iwork,Result*out){
 int i=blockIdx.x;if(threadIdx.x||i>=workers)return;double*a=work+size_t(i)*(20*n+81);int*b=iwork+size_t(i)*3*n;
 Workspace w{a,a+18*n+81,a+19*n+81,b,b+n,b+2*n};float weights[4];normalized_weights(raw_weights,weights);
 // Native divides maxIterations by workers in binary64 then rounds to nearest
 // using the active nearest/even conversion, not ceiling or truncation.
 int per_worker=__double2int_rn(double(maxit)/workers);
 worker(p,q,n,double(tolerance),per_worker,weights,seeds[i],w,out[i]);
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__global__ void run_workers_r(const double* p,const double* q,int n,float tolerance,int maxit,
 const float*raw_weights,const unsigned long long*seeds,int workers,double* work,int*iwork,Result*out){
 int i=blockIdx.x;if(threadIdx.x||i>=workers)return;double* a=work+size_t(i)*(20*n+81);int*b=iwork+size_t(i)*3*n;
 Workspace w{a,a+18*n+81,a+19*n+81,b,b+n,b+2*n};float weights[4];normalized_weights(raw_weights,weights);
 // Native divides maxIterations by workers in binary64 then rounds to nearest
 // using the active nearest/even conversion, not ceiling or truncation.
 int per_worker=__double2int_rn(double(maxit)/workers);
 worker_r<Real>(p,q,n,reg_real::Scalar<Real>(tolerance),per_worker,weights,seeds[i],w,out[i]);
}

__global__ void select_worker(const Result*results,const int*iwork,int n,int workers,
 Result*out,int*out_ids,int*selected_worker){
 if(threadIdx.x||blockIdx.x)return;int best=0,total=results[0].iterations;
 for(int i=1;i<workers;++i){if(results[best].quality<results[i].quality)best=i;total+=results[i].iterations;}
 *out=results[best];out->iterations=total;*selected_worker=best;
 for(int j=0;j<out->count;++j)out_ids[j]=iwork[size_t(best)*3*n+n+j];
}
}
