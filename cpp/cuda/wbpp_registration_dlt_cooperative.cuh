
#pragma once
// Direct calls use a complete 128-thread block. Solver calls use a separate
// controller warp with thread zero active and 128 worker threads in later
// warps; their thread-level barrier counts 129 participants. Every reduction
// preserves source row order; independent columns and row updates run together.
using DltBarrier=cuda::barrier<cuda::thread_scope_block>;
__device__ void dlt_synchronize(DltBarrier*gate){if(gate)gate->arrive_and_wait();else __syncthreads();}
struct DltCooperativeState {
 double cx,cy,cu,cv,s1,s2,norm,alpha,v0,tau,sums[9];bool okay,active;
};
__device__ __noinline__ bool dlt_finish_cooperative(int n,const double*A,double*H,double cx,double cy,double cu,double cv,double s1,double s2){
double R[81],V[81],W[9];for(int i=0;i<9;++i)for(int j=0;j<9;++j){R[9*i+j]=(n<=4||j>=i)?A[9*i+j]:0;V[9*i+j]=(i==j)?1:0;}
  double cmin=0,cmax=0;for(int j=0;j<9;++j){double z=0;for(int i=0;i<9;++i)z+=R[9*i+j]*R[9*i+j];
    if(z>0){if(cmin==0||z<cmin)cmin=z;if(cmax==0||z>cmax)cmax=z;}}
  bool jacobi=cmin<=0||cmax/cmin>1e12;
  if(!jacobi){if(!bidiagonal_svd(R,W,V))return false;}
  else jacobi9(R,W,V);
  // Native SVD orders descending with selection swaps; the last column of V
  // is the DLT null vector, including an exact-zero singular value for n=4.
  for(int i=0;i<8;++i){int k=i;for(int j=i+1;j<9;++j)if(W[j]>W[k])k=j;
    if(k!=i){double w=W[i];W[i]=W[k];W[k]=w;for(int r=0;r<9;++r){double x=V[9*r+i];V[9*r+i]=V[9*r+k];V[9*r+k]=x;}}}
  double T1[9]={s1,0,-s1*cx,0,s1,-s1*cy,0,0,1},T2[9]={s2,0,-s2*cu,0,s2,-s2*cv,0,0,1},T2i[9],N[9],tmp[9];
  if(!inverse3(T2,T2i))return false;
  for(int i=0;i<9;++i)N[i]=V[9*i+8];if(fabs(N[8])<=2.220446049250313e-16)return false;
  multiply3(T2i,N,tmp);multiply3(tmp,T1,H);
  if(fabs(H[8])<=2.220446049250313e-16)return false;
  double factor=1/H[8];for(int i=0;i<9;++i){H[i]*=factor;if(!isfinite(H[i]))return false;}
  return true;
}
template<class Real>
__device__ __noinline__ bool dlt_finish_cooperative_r(int n,const double* A,double* H,reg_real::Scalar<Real> cx,reg_real::Scalar<Real> cy,reg_real::Scalar<Real> cu,reg_real::Scalar<Real> cv,reg_real::Scalar<Real> s1,reg_real::Scalar<Real> s2){
double R[81];double V[81];double W[9];for(int i=0;i<9;++i)for(int j=0;j<9;++j){reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j]=(n<=4||j>=i)?reg_real::Scalar<Real>(reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+j]):reg_real::Scalar<Real>(0);reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+j]=(i==j)?1:0;}
  reg_real::Scalar<Real> cmin=0,cmax=0;for(int j=0;j<9;++j){reg_real::Scalar<Real> z=0;for(int i=0;i<9;++i)z+=reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j]*reg_real::Buffer<Real>(const_cast<double*>(R))[9*i+j];
    if(z>0){if(cmin==0||z<cmin)cmin=z;if(cmax==0||z>cmax)cmax=z;}}
  bool jacobi=cmin<=0||cmax/cmin>reg_real::Scalar<Real>(1e12);
  if(!jacobi){if(!bidiagonal_svd_r<Real>(R,W,V))return false;}
  else jacobi9_r<Real>(R,W,V);
  // Native SVD orders descending with selection swaps; the last column of V
  // is the DLT null vector, including an exact-zero singular value for n=reg_real::Scalar<Real>(4.)
  for(int i=0;i<8;++i){int k=i;for(int j=i+1;j<9;++j)if(reg_real::Buffer<Real>(const_cast<double*>(W))[j]>reg_real::Buffer<Real>(const_cast<double*>(W))[k])k=j;
    if(k!=i){reg_real::Scalar<Real> w=reg_real::Buffer<Real>(const_cast<double*>(W))[i];reg_real::Buffer<Real>(const_cast<double*>(W))[i]=reg_real::Buffer<Real>(const_cast<double*>(W))[k];reg_real::Buffer<Real>(const_cast<double*>(W))[k]=w;for(int r=0;r<9;++r){reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+i];reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+i]=reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+k];reg_real::Buffer<Real>(const_cast<double*>(V))[9*r+k]=x;}}}
  double T1[9]={double(s1),double(0),double(-s1*cx),double(0),double(s1),double(-s1*cy),double(0),double(0),double(1)};double T2[9]={double(s2),double(0),double(-s2*cu),double(0),double(s2),double(-s2*cv),double(0),double(0),double(1)};double T2i[9];double N[9];double tmp[9];
  if(!inverse3_r<Real>(T2,T2i))return false;
  for(int i=0;i<9;++i)reg_real::Buffer<Real>(const_cast<double*>(N))[i]=reg_real::Buffer<Real>(const_cast<double*>(V))[9*i+8];if(reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(N))[8])<=reg_real::Scalar<Real>(2.220446049250313e-16))return false;
  multiply3_r<Real>(T2i,N,tmp);multiply3_r<Real>(tmp,T1,H);
  if(reg_real::Math<Real>::abs(reg_real::Buffer<Real>(const_cast<double*>(H))[8])<=reg_real::Scalar<Real>(2.220446049250313e-16))return false;
  reg_real::Scalar<Real> factor=1/reg_real::Buffer<Real>(const_cast<double*>(H))[8];for(int i=0;i<9;++i){reg_real::Buffer<Real>(const_cast<double*>(H))[i]*=factor;if(!reg_real::Math<Real>::isfinite(reg_real::Buffer<Real>(const_cast<double*>(H))[i]))return false;}
  return true;
}

__device__ bool dlt_cooperative_state(const double*p,const double*q,const int*ids,int n,double*H,double*A,DltCooperativeState&st,DltBarrier*gate=nullptr){
 const int lane=gate?(threadIdx.x==0?0:threadIdx.x-31):threadIdx.x;const int lanes=gate?129:blockDim.x;
 if(lane==0){
  st.okay=false;
  if(n>=4){
   double cx=0,cy=0,cu=0,cv=0;
   for(int j=0;j<n;++j){int i=ids[j];cx+=p[2*i];cy+=p[2*i+1];cu+=q[2*i];cv+=q[2*i+1];}
   double inv_n=1.0/n;cx*=inv_n;cy*=inv_n;cu*=inv_n;cv*=inv_n;double d1=0,d2=0;
   for(int j=0;j<n;++j){int i=ids[j];double x=p[2*i]-cx,y=p[2*i+1]-cy,u=q[2*i]-cu,v=q[2*i+1]-cv;d1+=sqrt(x*x+y*y);d2+=sqrt(u*u+v*v);}
   d1/=n;d2/=n;
   if(d1>0&&d2>0&&isfinite(d1)&&isfinite(d2)){st.cx=cx;st.cy=cy;st.cu=cu;st.cv=cv;st.s1=kSqrt2/d1;st.s2=kSqrt2/d2;st.okay=true;}
  }
 }
 dlt_synchronize(gate);if(!st.okay)return false;
 const int rows=max(2*n,9);
 for(int i=lane;i<rows*9;i+=lanes)A[i]=0;dlt_synchronize(gate);
 for(int j=lane;j<n;j+=lanes){int i=ids[j];double x=st.s1*(p[2*i]-st.cx),y=st.s1*(p[2*i+1]-st.cy),u=st.s2*(q[2*i]-st.cu),v=st.s2*(q[2*i+1]-st.cv);double*a=A+18*j,*b=a+9;
  a[3]=-x;a[4]=-y;a[5]=-1;a[6]=v*x;a[7]=v*y;a[8]=v;
  b[0]=x;b[1]=y;b[2]=1;b[6]=-u*x;b[7]=-u*y;b[8]=-u;
 }
 dlt_synchronize(gate);
 if(n>4)for(int k=0;k<9;++k){
  if(lane>=k&&lane<9){double sum=0;for(int i=k+1;i<rows;++i){double t=A[9*i+k];sum+=t*A[9*i+lane];}if(lane==k)st.norm=sum;else st.sums[lane]=sum;}
  dlt_synchronize(gate);
  if(lane==0){st.active=st.norm!=0;if(st.active){double x0=A[9*k+k];st.alpha=sqrt(x0*x0+st.norm);if(x0>0)st.alpha=-st.alpha;st.v0=x0-st.alpha;st.tau=2/(st.v0*st.v0+st.norm);}}
  dlt_synchronize(gate);
  if(st.active){
   if(lane>k&&lane<9){st.sums[lane]=st.tau*(st.sums[lane]+st.v0*A[9*k+lane]);A[9*k+lane]-=st.sums[lane]*st.v0;}
   dlt_synchronize(gate);
   for(int i=k+1+lane;i<rows;i+=lanes){double t=A[9*i+k];for(int j=k+1;j<9;++j)A[9*i+j]-=st.sums[j]*t;}
   dlt_synchronize(gate);if(lane==0)A[9*k+k]=st.alpha;
  }
  dlt_synchronize(gate);
 }
 if(lane==0)st.okay=dlt_finish_cooperative(n,A,H,st.cx,st.cy,st.cu,st.cv,st.s1,st.s2);
 dlt_synchronize(gate);return st.okay;
}
template<class Real>
__device__ bool dlt_cooperative_state_r(const double* p,const double* q,const int*ids,int n,double* H,double* A,DltCooperativeState&st,DltBarrier*gate=nullptr){
 const int lane=gate?(threadIdx.x==0?0:threadIdx.x-31):threadIdx.x;const int lanes=gate?129:blockDim.x;
 if(lane==0){
  st.okay=false;
  if(n>=4){
   reg_real::Scalar<Real> cx=0,cy=0,cu=0,cv=0;
   for(int j=0;j<n;++j){int i=ids[j];cx+=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i];cy+=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1];cu+=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i];cv+=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1];}
   reg_real::Scalar<Real> inv_n=reg_real::Scalar<Real>(1.0)/n;cx*=inv_n;cy*=inv_n;cu*=inv_n;cv*=inv_n;reg_real::Scalar<Real> d1=0,d2=0;
   for(int j=0;j<n;++j){int i=ids[j];reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]-cx,y=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]-cy,u=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]-cu,v=reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]-cv;d1+=reg_real::Math<Real>::sqrt(x*x+y*y);d2+=reg_real::Math<Real>::sqrt(u*u+v*v);}
   d1/=n;d2/=n;
   if(d1>0&&d2>0&&reg_real::Math<Real>::isfinite(d1)&&reg_real::Math<Real>::isfinite(d2)){reg_real::Buffer<Real>(&st.cx)[0]=cx;reg_real::Buffer<Real>(&st.cy)[0]=cy;reg_real::Buffer<Real>(&st.cu)[0]=cu;reg_real::Buffer<Real>(&st.cv)[0]=cv;reg_real::Buffer<Real>(&st.s1)[0]=kSqrt2/d1;reg_real::Buffer<Real>(&st.s2)[0]=kSqrt2/d2;st.okay=true;}
  }
 }
 dlt_synchronize(gate);if(!st.okay)return false;
 const int rows=max(2*n,9);
 for(int i=lane;i<rows*9;i+=lanes)reg_real::Buffer<Real>(const_cast<double*>(A))[i]=0;dlt_synchronize(gate);
 for(int j=lane;j<n;j+=lanes){int i=ids[j];reg_real::Scalar<Real> x=reg_real::Buffer<Real>(&st.s1)[0]*(reg_real::Buffer<Real>(const_cast<double*>(p))[2*i]-reg_real::Buffer<Real>(&st.cx)[0]),y=reg_real::Buffer<Real>(&st.s1)[0]*(reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1]-reg_real::Buffer<Real>(&st.cy)[0]),u=reg_real::Buffer<Real>(&st.s2)[0]*(reg_real::Buffer<Real>(const_cast<double*>(q))[2*i]-reg_real::Buffer<Real>(&st.cu)[0]),v=reg_real::Buffer<Real>(&st.s2)[0]*(reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1]-reg_real::Buffer<Real>(&st.cv)[0]);double* a=A+18*j,*b=a+9;
  reg_real::Buffer<Real>(const_cast<double*>(a))[3]=-x;reg_real::Buffer<Real>(const_cast<double*>(a))[4]=-y;reg_real::Buffer<Real>(const_cast<double*>(a))[5]=-1;reg_real::Buffer<Real>(const_cast<double*>(a))[6]=v*x;reg_real::Buffer<Real>(const_cast<double*>(a))[7]=v*y;reg_real::Buffer<Real>(const_cast<double*>(a))[8]=v;
  reg_real::Buffer<Real>(const_cast<double*>(b))[0]=x;reg_real::Buffer<Real>(const_cast<double*>(b))[1]=y;reg_real::Buffer<Real>(const_cast<double*>(b))[2]=1;reg_real::Buffer<Real>(const_cast<double*>(b))[6]=-u*x;reg_real::Buffer<Real>(const_cast<double*>(b))[7]=-u*y;reg_real::Buffer<Real>(const_cast<double*>(b))[8]=-u;
 }
 dlt_synchronize(gate);
 if(n>4)for(int k=0;k<9;++k){
  if(lane>=k&&lane<9){reg_real::Scalar<Real> sum=0;for(int i=k+1;i<rows;++i){reg_real::Scalar<Real> t=reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+k];sum+=t*reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+lane];}if(lane==k)reg_real::Buffer<Real>(&st.norm)[0]=sum;else reg_real::Buffer<Real>(st.sums)[lane]=sum;}
  dlt_synchronize(gate);
  if(lane==0){st.active=reg_real::Buffer<Real>(&st.norm)[0]!=0;if(st.active){reg_real::Scalar<Real> x0=reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+k];reg_real::Buffer<Real>(&st.alpha)[0]=reg_real::Math<Real>::sqrt(x0*x0+reg_real::Buffer<Real>(&st.norm)[0]);if(x0>0)reg_real::Buffer<Real>(&st.alpha)[0]=-reg_real::Buffer<Real>(&st.alpha)[0];reg_real::Buffer<Real>(&st.v0)[0]=x0-reg_real::Buffer<Real>(&st.alpha)[0];reg_real::Buffer<Real>(&st.tau)[0]=2/(reg_real::Buffer<Real>(&st.v0)[0]*reg_real::Buffer<Real>(&st.v0)[0]+reg_real::Buffer<Real>(&st.norm)[0]);}}
  dlt_synchronize(gate);
  if(st.active){
   if(lane>k&&lane<9){reg_real::Buffer<Real>(st.sums)[lane]=reg_real::Buffer<Real>(&st.tau)[0]*(reg_real::Buffer<Real>(st.sums)[lane]+reg_real::Buffer<Real>(&st.v0)[0]*reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+lane]);reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+lane]-=reg_real::Buffer<Real>(st.sums)[lane]*reg_real::Buffer<Real>(&st.v0)[0];}
   dlt_synchronize(gate);
   for(int i=k+1+lane;i<rows;i+=lanes){reg_real::Scalar<Real> t=reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+k];for(int j=k+1;j<9;++j)reg_real::Buffer<Real>(const_cast<double*>(A))[9*i+j]-=reg_real::Buffer<Real>(st.sums)[j]*t;}
   dlt_synchronize(gate);if(lane==0)reg_real::Buffer<Real>(const_cast<double*>(A))[9*k+k]=reg_real::Buffer<Real>(&st.alpha)[0];
  }
  dlt_synchronize(gate);
 }
 if(lane==0)st.okay=dlt_finish_cooperative_r<Real>(n,A,H,reg_real::Buffer<Real>(&st.cx)[0],reg_real::Buffer<Real>(&st.cy)[0],reg_real::Buffer<Real>(&st.cu)[0],reg_real::Buffer<Real>(&st.cv)[0],reg_real::Buffer<Real>(&st.s1)[0],reg_real::Buffer<Real>(&st.s2)[0]);
 dlt_synchronize(gate);return st.okay;
}


__device__ bool dlt_cooperative(const double*p,const double*q,const int*ids,int n,double*H,double*A){
 __shared__ DltCooperativeState st;return dlt_cooperative_state(p,q,ids,n,H,A,st);
}
template<class Real>
__device__ bool dlt_cooperative_r(const double* p,const double* q,const int*ids,int n,double* H,double* A){
 __shared__ DltCooperativeState st;return dlt_cooperative_state_r<Real>(p,q,ids,n,H,A,st);
}

struct DltCooperativeRequest {int command,n;const int* ids;double* H;DltCooperativeState scratch;DltBarrier*gate;};
__device__ bool dlt_request(DltCooperativeRequest*request,const double*p,const double*q,const int*ids,int n,double*H,double*A){
 request->n=n;request->ids=ids;request->H=H;request->command=1;
 request->gate->arrive_and_wait();
 const bool okay=dlt_cooperative_state(p,q,ids,n,H,A,request->scratch,request->gate);
 request->gate->arrive_and_wait();return okay;
}
template<class Real>
__device__ bool dlt_request_r(DltCooperativeRequest*request,const double* p,const double* q,const int*ids,int n,double* H,double* A){
 request->n=n;request->ids=ids;request->H=H;request->command=1;
 request->gate->arrive_and_wait();
 const bool okay=dlt_cooperative_state_r<Real>(p,q,ids,n,H,A,request->scratch,request->gate);
 request->gate->arrive_and_wait();return okay;
}
