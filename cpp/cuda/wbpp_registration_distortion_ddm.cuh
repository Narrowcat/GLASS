// Independently implemented CUDA; native DLLs are development oracles only.
#pragma once
#include "wbpp_registration_precision.cuh"
#include "wbpp_registration_distortion_dense.cuh"
#include "wbpp_registration_distortion_ddm_tree.cuh"
#include <vector>
#include "wbpp_registration_workspace.cuh"
#include "wbpp_registration_lu_parallel.cuh"
#include "wbpp_registration_triangular_parallel.cuh"
namespace wbpp_distortion {
template<class T>using DDMBuffer=WbppRegistrationBuffer<T>;
struct CSRView{int rows,cols;int*start,*col;double*val;};
__device__ void ddm_layout_one(DDMGeometry g,int nb,int ng,const int*lengths,int*bi,int*gi,int*rowlen,int*start){
 for(int b=0;b<nb;++b){const auto&a=g.tree.nodes[g.batches[b]];bi[3*b]=a.begin;bi[3*b+1]=a.end;bi[3*b+2]=lengths[b];for(int j=a.begin;j<a.end;++j)rowlen[g.tree.index[j]]=lengths[b]+3;}
 for(int b=0;b<ng;++b){const auto&a=g.tree.nodes[g.groups[b]];gi[2*b]=a.begin;gi[2*b+1]=a.end;}
 start[0]=0;for(int i=0;i<g.tree.n;++i)start[i+1]=start[i]+rowlen[i];
}
__global__ void ddm_layout(DDMGeometry g,int nb,int ng,const int*lengths,int*bi,int*gi,int*rowlen,int*start){ddm_layout_one(g,nb,ng,lengths,bi,gi,rowlen,start);}
__device__ void ddm_gather_one(const double*x,const double*y,const int*idx,int n,double*ox,double*oy){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){ox[i]=x[idx[i]];oy[i]=y[idx[i]];}}
__global__ void ddm_gather(const double*x,const double*y,const int*idx,int n,double*ox,double*oy){ddm_gather_one(x,y,idx,n,ox,oy);}
__device__ void ddm_cardinals_one(const double*factor,int nc,int nt,const int*targets,const int*centers,int globaln,CSRView S,double*tmp,int*status){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=nt)return;double*z=tmp+size_t(t)*(3*nc+3),*cv=z+nc,*zs=cv+nc+3;for(int i=0;i<nc;++i)z[i]=i==t?1.:0.;const double*P=factor+size_t(nc)*nc;solve_one(factor,P,P+3*nc,z,nc,cv,zs,status);if(*status)return;
 int off=S.start[targets[t]];for(int i=0;i<nc;++i){S.col[off+i]=centers[i];S.val[off+i]=cv[i];}for(int i=0;i<3;++i){S.col[off+nc+i]=globaln+i;S.val[off+nc+i]=cv[nc+i];}
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_cardinals_one_r(reg_real::ConstBuffer<Real> factor,int nc,int nt,const int*targets,const int*centers,int globaln,CSRView S,reg_real::Buffer<Real> tmp,int*status){
 int t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=nt)return;reg_real::Buffer<Real> z=tmp+size_t(t)*(3*nc+3),cv=z+nc,zs=cv+nc+3;for(int i=0;i<nc;++i)z[i]=i==t?reg_real::Scalar<Real>(1.):reg_real::Scalar<Real>(0.);reg_real::ConstBuffer<Real> P=factor+size_t(nc)*nc;solve_one_r<Real>(factor,P,P+3*nc,z,nc,cv,zs,status);if(*status)return;
 int off=S.start[targets[t]];for(int i=0;i<nc;++i){S.col[off+i]=centers[i];reg_real::Buffer<Real>(S.val)[off+i]=cv[i];}for(int i=0;i<3;++i){S.col[off+nc+i]=globaln+i;reg_real::Buffer<Real>(S.val)[off+nc+i]=cv[nc+i];}
}

__global__ void ddm_cardinals(const double*factor,int nc,int nt,const int*targets,const int*centers,int globaln,CSRView S,double*tmp,int*status){ddm_cardinals_one(factor,nc,nt,targets,centers,globaln,S,tmp,status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_cardinals_r(reg_real::ConstBuffer<Real> factor,int nc,int nt,const int*targets,const int*centers,int globaln,CSRView S,reg_real::Buffer<Real> tmp,int*status){ddm_cardinals_one_r<Real>(factor,nc,nt,targets,centers,globaln,S,tmp,status);}

__global__ void ddm_transpose(CSRView S,CSRView T,int*fill){for(int i=0;i<=T.rows;++i)T.start[i]=0;for(int k=0;k<S.start[S.rows];++k)++T.start[S.col[k]+1];for(int i=0;i<T.rows;++i){T.start[i+1]+=T.start[i];fill[i]=T.start[i];}for(int i=0;i<S.rows;++i)for(int k=S.start[i];k<S.start[i+1];++k){int p=fill[S.col[k]]++;T.col[p]=i;T.val[p]=S.val[k];}}
__global__ void ddm_transpose_count(CSRView S,CSRView T,int nnz){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k<nnz)atomicAdd(T.start+S.col[k]+1,1);
}
// Every RHS writes a disjoint source row and scratch slice. One cooperative
// block per RHS exposes those independent systems to the GPU scheduler while
// retaining the dense solver's ordered arithmetic and packed-factor fallback.
template<int lanes>
__device__ void ddm_cardinals_cooperative_one(const double*factor,int nc,int nt,const int*targets,const int*centers,int globaln,CSRView S,double*tmp,int*status){
 int t=blockIdx.x,lane=threadIdx.x;if(t>=nt)return;
 double*z=tmp+size_t(t)*(3*nc+3),*cv=z+nc,*zs=cv+nc+3;
 for(int i=lane;i<nc;i+=lanes)z[i]=i==t?1.:0.;__syncthreads();
 const double*P=factor+size_t(nc)*nc;
 solve_cooperative_one<lanes,1024>(factor,P,P+3*nc,z,nc,cv,zs,status);
 __syncthreads();if(*status)return;
 int off=S.start[targets[t]];
 for(int i=lane;i<nc;i+=lanes){S.col[off+i]=centers[i];S.val[off+i]=cv[i];}
 if(lane<3){S.col[off+nc+lane]=globaln+lane;S.val[off+nc+lane]=cv[nc+lane];}
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real,int lanes>
__device__ void ddm_cardinals_cooperative_one_r(reg_real::ConstBuffer<Real> factor,int nc,int nt,const int*targets,const int*centers,int globaln,CSRView S,reg_real::Buffer<Real> tmp,int*status){
 int t=blockIdx.x,lane=threadIdx.x;if(t>=nt)return;
 reg_real::Buffer<Real> z=tmp+size_t(t)*(3*nc+3),cv=z+nc,zs=cv+nc+3;
 for(int i=lane;i<nc;i+=lanes)z[i]=i==t?reg_real::Scalar<Real>(1.):reg_real::Scalar<Real>(0.);__syncthreads();
 reg_real::ConstBuffer<Real> P=factor+size_t(nc)*nc;
 solve_cooperative_one_r<Real,lanes,1024>(factor,P,P+3*nc,z,nc,cv,zs,status);
 __syncthreads();if(*status)return;
 int off=S.start[targets[t]];
 for(int i=lane;i<nc;i+=lanes){S.col[off+i]=centers[i];reg_real::Buffer<Real>(S.val)[off+i]=cv[i];}
 if(lane<3){S.col[off+nc+lane]=globaln+lane;reg_real::Buffer<Real>(S.val)[off+nc+lane]=cv[nc+lane];}
}

template<int lanes>
__global__ void ddm_cardinals_cooperative(const double*factor,int nc,int nt,const int*targets,const int*centers,int globaln,CSRView S,double*tmp,int*status){ddm_cardinals_cooperative_one<lanes>(factor,nc,nt,targets,centers,globaln,S,tmp,status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real,int lanes>
__global__ void ddm_cardinals_cooperative_r(reg_real::ConstBuffer<Real> factor,int nc,int nt,const int*targets,const int*centers,int globaln,CSRView S,reg_real::Buffer<Real> tmp,int*status){ddm_cardinals_cooperative_one_r<Real,lanes>(factor,nc,nt,targets,centers,globaln,S,tmp,status);}

__global__ void ddm_transpose_prefix(CSRView T,int*fill){
 for(int i=0;i<T.rows;++i){T.start[i+1]+=T.start[i];fill[i]=T.start[i];}
}
__global__ void ddm_transpose_scatter(CSRView S,CSRView T,int*fill,int nnz){
 int k=blockIdx.x*blockDim.x+threadIdx.x;if(k<nnz)T.col[atomicAdd(fill+S.col[k],1)]=k;
}
__device__ void ddm_entry_sift(int*entries,int root,int length){
 const int value=entries[root];
 for(int child=2*root+1;child<length;child=2*root+1){
  if(child+1<length&&entries[child]<entries[child+1])++child;
  if(value>=entries[child])break;entries[root]=entries[child];root=child;
 }
 entries[root]=value;
}
// Sort original entry indices within each destination column. Atomic scatter
// order is irrelevant: these unique indices restore the serial traversal order,
// including duplicate columns and empty source rows. No extra scratch buffer.
__global__ void ddm_transpose_order(CSRView S,CSRView T){
 int column=blockIdx.x*blockDim.x+threadIdx.x;if(column>=T.rows)return;
 const int begin=T.start[column],length=T.start[column+1]-begin;int*entries=T.col+begin;
 for(int root=length/2-1;root>=0;--root)ddm_entry_sift(entries,root,length);
 for(int last=length-1;last>0;--last){int t=entries[0];entries[0]=entries[last];entries[last]=t;ddm_entry_sift(entries,0,last);}
 for(int i=0;i<length;++i){
  const int k=entries[i];int lo=0,hi=S.rows;
  while(lo<hi){int mid=lo+(hi-lo)/2;if(S.start[mid+1]<=k)lo=mid+1;else hi=mid;}
  T.val[begin+i]=S.val[k];entries[i]=lo;
 }
}
inline void ddm_transpose_parallel(CSRView S,CSRView T,int*fill,int nnz,cudaStream_t stream=0){
 // A few columns cannot distribute the ordering work; avoid extra launches for
 // these small cases. Production DDM matrices have thousands of columns.
 if(T.rows<=32||nnz<128){ddm_transpose<<<1,1,0,stream>>>(S,T,fill);return;}
 cudaMemsetAsync(T.start,0,size_t(T.rows+1)*sizeof(int),stream);
 if(nnz)ddm_transpose_count<<<(nnz+255)/256,256,0,stream>>>(S,T,nnz);
 ddm_transpose_prefix<<<1,1,0,stream>>>(T,fill);
 if(nnz)ddm_transpose_scatter<<<(nnz+255)/256,256,0,stream>>>(S,T,fill,nnz);
 if(T.rows)ddm_transpose_order<<<(T.rows+127)/128,128,0,stream>>>(S,T);
}
__device__ void ddm_matrix_one(const double*x,const double*y,int n,double*K){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n*n){int r=i/n,c=i%n;K[i]=phi(x[c]-x[r],y[c]-y[r]);}}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_matrix_one_r(reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::Buffer<Real> K){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n*n){int r=i/n,c=i%n;K[i]=phi_r<Real>(x[c]-x[r],y[c]-y[r]);}}

__global__ void ddm_matrix(const double*x,const double*y,int n,double*K){ddm_matrix_one(x,y,n,K);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_matrix_r(reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::Buffer<Real> K){ddm_matrix_one_r<Real>(x,y,n,K);}

__device__ void ddm_block_matrix_one(const double*K,const double*x,const double*y,int n,const double*r,const int*idx,int nw,CSRView S,double*LU){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nw*nw)return;int rr=idx[i/nw],t=idx[i%nw];double s=0;for(int p=S.start[t];p<S.start[t+1];++p){int c=S.col[p];double a=c<n?K[size_t(rr)*n+c]+(c==rr?*r:0.):c==n?1.:c==n+1?x[rr]:y[rr];s=fma(S.val[p],a,s);}LU[i]=s;
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_block_matrix_one_r(reg_real::ConstBuffer<Real> K,reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::ConstBuffer<Real> r,const int*idx,int nw,CSRView S,reg_real::Buffer<Real> LU){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nw*nw)return;int rr=idx[i/nw],t=idx[i%nw];reg_real::Scalar<Real> s=0;for(int p=S.start[t];p<S.start[t+1];++p){int c=S.col[p];reg_real::Scalar<Real> a=c<n?K[size_t(rr)*n+c]+(c==rr?*r:reg_real::Scalar<Real>(0.)):c==n?reg_real::Scalar<Real>(1.):c==n+1?x[rr]:y[rr];s=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(S.val)[p],a,s);}LU[i]=s;
}

__global__ void ddm_block_matrix(const double*K,const double*x,const double*y,int n,const double*r,const int*idx,int nw,CSRView S,double*LU){ddm_block_matrix_one(K,x,y,n,r,idx,nw,S,LU);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_block_matrix_r(reg_real::ConstBuffer<Real> K,reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::ConstBuffer<Real> r,const int*idx,int nw,CSRView S,reg_real::Buffer<Real> LU){ddm_block_matrix_one_r<Real>(K,x,y,n,r,idx,nw,S,LU);}

__global__ void ddm_lu_panel(double*A,int n,int k0,int kb,int*piv,int*status){if(*status)return;int k1=k0+kb;
 for(int j=k0;j<k1;++j){int p=j;double mx=fabs(A[j*n+j]);for(int i=j+1;i<n;++i)if(fabs(A[i*n+j])>mx){mx=fabs(A[i*n+j]);p=i;}piv[j]=p;if(mx==0){*status=7;return;}if(p!=j)for(int c=0;c<n;++c){double t=A[j*n+c];A[j*n+c]=A[p*n+c];A[p*n+c]=t;}
 double inv=1./A[j*n+j];for(int i=j+1;i<n;++i){double l=A[i*n+j]*inv;A[i*n+j]=l;for(int c=j+1;c<k1;++c)A[i*n+c]=fma(-l,A[j*n+c],A[i*n+c]);}}
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_lu_panel_r(reg_real::Buffer<Real> A,int n,int k0,int kb,int*piv,int*status){if(*status)return;int k1=k0+kb;
 for(int j=k0;j<k1;++j){int p=j;reg_real::Scalar<Real> mx=reg_real::Math<Real>::abs(A[j*n+j]);for(int i=j+1;i<n;++i)if(reg_real::Math<Real>::abs(A[i*n+j])>mx){mx=reg_real::Math<Real>::abs(A[i*n+j]);p=i;}piv[j]=p;if(mx==0){*status=7;return;}if(p!=j)for(int c=0;c<n;++c){reg_real::Scalar<Real> t=A[j*n+c];A[j*n+c]=A[p*n+c];A[p*n+c]=t;}
 reg_real::Scalar<Real> inv=reg_real::Scalar<Real>(1.)/A[j*n+j];for(int i=j+1;i<n;++i){reg_real::Scalar<Real> l=A[i*n+j]*inv;A[i*n+j]=l;for(int c=j+1;c<k1;++c)A[i*n+c]=reg_real::Math<Real>::fma(-l,A[j*n+c],A[i*n+c]);}}
}

__device__ void ddm_lu_upper_one(double*A,int n,int k0,int kb,int*status){if(*status)return;int c=k0+kb+blockIdx.x*blockDim.x+threadIdx.x;if(c>=n)return;for(int r=k0+1;r<k0+kb;++r){double s=A[r*n+c];for(int l=k0;l<r;++l)s=fma(-A[r*n+l],A[l*n+c],s);A[r*n+c]=s;}}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_lu_upper_one_r(reg_real::Buffer<Real> A,int n,int k0,int kb,int*status){if(*status)return;int c=k0+kb+blockIdx.x*blockDim.x+threadIdx.x;if(c>=n)return;for(int r=k0+1;r<k0+kb;++r){reg_real::Scalar<Real> s=A[r*n+c];for(int l=k0;l<r;++l)s=reg_real::Math<Real>::fma(-A[r*n+l],A[l*n+c],s);A[r*n+c]=s;}}

__global__ void ddm_lu_upper(double*A,int n,int k0,int kb,int*status){ddm_lu_upper_one(A,n,k0,kb,status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_lu_upper_r(reg_real::Buffer<Real> A,int n,int k0,int kb,int*status){ddm_lu_upper_one_r<Real>(A,n,k0,kb,status);}

__device__ void ddm_lu_update_one(double*A,int n,int k0,int kb,int*status){if(*status)return;int k1=k0+kb,m=n-k1,t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=m*m)return;int i=k1+t/m,j=k1+t%m;double s=A[i*n+j];for(int l=k0;l<k1;++l)s=fma(-A[i*n+l],A[l*n+j],s);A[i*n+j]=s;}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_lu_update_one_r(reg_real::Buffer<Real> A,int n,int k0,int kb,int*status){if(*status)return;int k1=k0+kb,m=n-k1,t=blockIdx.x*blockDim.x+threadIdx.x;if(t>=m*m)return;int i=k1+t/m,j=k1+t%m;reg_real::Scalar<Real> s=A[i*n+j];for(int l=k0;l<k1;++l)s=reg_real::Math<Real>::fma(-A[i*n+l],A[l*n+j],s);A[i*n+j]=s;}

__global__ void ddm_lu_update(double*A,int n,int k0,int kb,int*status){ddm_lu_update_one(A,n,k0,kb,status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_lu_update_r(reg_real::Buffer<Real> A,int n,int k0,int kb,int*status){ddm_lu_update_one_r<Real>(A,n,k0,kb,status);}

inline void ddm_lu_factor(double*A,int n,int*piv,int*status,cudaStream_t stream){for(int k=0;k<n;k+=64){int b=n-k<64?n-k:64;WBPP_REGISTRATION_LAUNCH(ddm_lu_panel_parallel,ddm_lu_panel_parallel_r,(1,128,0,stream),(A,n,k,b,piv,status));int m=n-k-b;if(m){WBPP_REGISTRATION_LAUNCH(ddm_lu_upper,ddm_lu_upper_r,((m+127)/128,128,0,stream),(A,n,k,b,status));WBPP_REGISTRATION_LAUNCH(ddm_lu_update,ddm_lu_update_r,((m*m+255)/256,256,0,stream),(A,n,k,b,status));}}}
__device__ void ddm_lu_solve_one(const double*A,int n,const int*piv,const int*idx,const double*res,double*c,double*b){
 for(int i=0;i<n;++i)b[i]=res[idx[i]];for(int j=0;j<n;++j)if(piv[j]!=j){double t=b[j];b[j]=b[piv[j]];b[piv[j]]=t;}
 for(int i=1;i<n;++i){double s=b[i];for(int l=0;l<i;++l)s=fma(-A[i*n+l],b[l],s);b[i]=s;}
 for(int i=n-1;i>=0;--i){double s=b[i];for(int l=i+1;l<n;++l)s=fma(-A[i*n+l],b[l],s);b[i]=s/A[i*n+i];}for(int i=0;i<n;++i)c[idx[i]]=b[i];
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_lu_solve_one_r(reg_real::ConstBuffer<Real> A,int n,const int*piv,const int*idx,reg_real::ConstBuffer<Real> res,reg_real::Buffer<Real> c,reg_real::Buffer<Real> b){
 for(int i=0;i<n;++i)b[i]=res[idx[i]];for(int j=0;j<n;++j)if(piv[j]!=j){reg_real::Scalar<Real> t=b[j];b[j]=b[piv[j]];b[piv[j]]=t;}
 for(int i=1;i<n;++i){reg_real::Scalar<Real> s=b[i];for(int l=0;l<i;++l)s=reg_real::Math<Real>::fma(-A[i*n+l],b[l],s);b[i]=s;}
 for(int i=n-1;i>=0;--i){reg_real::Scalar<Real> s=b[i];for(int l=i+1;l<n;++l)s=reg_real::Math<Real>::fma(-A[i*n+l],b[l],s);b[i]=s/A[i*n+i];}for(int i=0;i<n;++i)c[idx[i]]=b[i];
}

__global__ void ddm_lu_solve(const double*A,int n,const int*piv,const int*idx,const double*res,double*c,double*b){ddm_lu_solve_one(A,n,piv,idx,res,c,b);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_lu_solve_r(reg_real::ConstBuffer<Real> A,int n,const int*piv,const int*idx,reg_real::ConstBuffer<Real> res,reg_real::Buffer<Real> c,reg_real::Buffer<Real> b){ddm_lu_solve_one_r<Real>(A,n,piv,idx,res,c,b);}

// Native Precondition::ParallelFor assigns disjoint KD partition blocks. Keep
// each block's ordered F64 solve and scatter, while executing blocks together.
__global__ void ddm_lu_solve_groups(const double*LU,const int*ranges,int groups,
 const int*piv,const int*idx,const double*res,double*c,double*b){
 int g=blockIdx.x;if(g>=groups||threadIdx.x)return;size_t offset=0;
 for(int j=0;j<g;++j){int m=ranges[2*j+1]-ranges[2*j];offset+=size_t(m)*m;}
 int begin=ranges[2*g],n=ranges[2*g+1]-begin;
 ddm_lu_solve_one(LU+offset,n,piv+begin,idx+begin,res,c,b+begin);
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_lu_solve_groups_r(reg_real::ConstBuffer<Real> LU,const int*ranges,int groups,
 const int*piv,const int*idx,reg_real::ConstBuffer<Real> res,reg_real::Buffer<Real> c,reg_real::Buffer<Real> b){
 int g=blockIdx.x;if(g>=groups||threadIdx.x)return;size_t offset=0;
 for(int j=0;j<g;++j){int m=ranges[2*j+1]-ranges[2*j];offset+=size_t(m)*m;}
 int begin=ranges[2*g],n=ranges[2*g+1]-begin;
 ddm_lu_solve_one_r<Real>(LU+offset,n,piv+begin,idx+begin,res,c,b+begin);
}

__device__ void ddm_backmap_one(CSRView T,const double*c,double*u){int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=T.rows)return;double a[4]={};int k0=T.start[j];for(int k=k0;k<T.start[j+1];++k)a[(k-k0)&3]=fma(T.val[k],c[T.col[k]],a[(k-k0)&3]);u[j]=(a[0]+a[1])+(a[2]+a[3]);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_backmap_one_r(CSRView T,reg_real::ConstBuffer<Real> c,reg_real::Buffer<Real> u){int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=T.rows)return;reg_real::Scalar<Real> a[4]={};int k0=T.start[j];for(int k=k0;k<T.start[j+1];++k)a[(k-k0)&3]=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(T.val)[k],c[T.col[k]],a[(k-k0)&3]);u[j]=(a[0]+a[1])+(a[2]+a[3]);}

__global__ void ddm_backmap(CSRView T,const double*c,double*u){ddm_backmap_one(T,c,u);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_backmap_r(CSRView T,reg_real::ConstBuffer<Real> c,reg_real::Buffer<Real> u){ddm_backmap_one_r<Real>(T,c,u);}

__device__ double ddm_value(const double*K,const double*x,const double*y,int n,const double*u,int row){double a[4]={};for(int i=0;i<n;++i)a[i&3]=fma(u[i],K[size_t(row)*n+i],a[i&3]);double p=fma(u[n],1.,0.);p=fma(u[n+1],x[row],p);p=fma(u[n+2],y[row],p);return((a[0]+a[1])+(a[2]+a[3]))+p;}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ reg_real::Scalar<Real> ddm_value_r(reg_real::ConstBuffer<Real> K,reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::ConstBuffer<Real> u,int row){reg_real::Scalar<Real> a[4]={};for(int i=0;i<n;++i)a[i&3]=reg_real::Math<Real>::fma(u[i],K[size_t(row)*n+i],a[i&3]);reg_real::Scalar<Real> p=reg_real::Math<Real>::fma(u[n],reg_real::Scalar<Real>(1.),reg_real::Scalar<Real>(0.));p=reg_real::Math<Real>::fma(u[n+1],x[row],p);p=reg_real::Math<Real>::fma(u[n+2],y[row],p);return((a[0]+a[1])+(a[2]+a[3]))+p;}

__device__ void ddm_apply_one(const double*K,const double*x,const double*y,int n,const double*reg,const double*u,double*out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=ddm_value(K,x,y,n,u,i)+*reg*u[i];}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_apply_one_r(reg_real::ConstBuffer<Real> K,reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::ConstBuffer<Real> reg,reg_real::ConstBuffer<Real> u,reg_real::Buffer<Real> out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=ddm_value_r<Real>(K,x,y,n,u,i)+*reg*u[i];}

__global__ void ddm_apply(const double*K,const double*x,const double*y,int n,const double*reg,const double*u,double*out){ddm_apply_one(K,x,y,n,reg,u,out);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_apply_r(reg_real::ConstBuffer<Real> K,reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::ConstBuffer<Real> reg,reg_real::ConstBuffer<Real> u,reg_real::Buffer<Real> out){ddm_apply_one_r<Real>(K,x,y,n,reg,u,out);}

__device__ void ddm_corrector_rhs_one(const double*K,const double*x,const double*y,int n,const double*reg,const double*u,const double*res,const int*idx,int nc,double*rhs){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<nc){int t=idx[i];rhs[i]=res[t]-ddm_value(K,x,y,n,u,t)-*reg*u[t];}}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_corrector_rhs_one_r(reg_real::ConstBuffer<Real> K,reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::ConstBuffer<Real> reg,reg_real::ConstBuffer<Real> u,reg_real::ConstBuffer<Real> res,const int*idx,int nc,reg_real::Buffer<Real> rhs){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<nc){int t=idx[i];rhs[i]=res[t]-ddm_value_r<Real>(K,x,y,n,u,t)-*reg*u[t];}}

__global__ void ddm_corrector_rhs(const double*K,const double*x,const double*y,int n,const double*reg,const double*u,const double*res,const int*idx,int nc,double*rhs){ddm_corrector_rhs_one(K,x,y,n,reg,u,res,idx,nc,rhs);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_corrector_rhs_r(reg_real::ConstBuffer<Real> K,reg_real::ConstBuffer<Real> x,reg_real::ConstBuffer<Real> y,int n,reg_real::ConstBuffer<Real> reg,reg_real::ConstBuffer<Real> u,reg_real::ConstBuffer<Real> res,const int*idx,int nc,reg_real::Buffer<Real> rhs){ddm_corrector_rhs_one_r<Real>(K,x,y,n,reg,u,res,idx,nc,rhs);}

__device__ void ddm_corrector_add_one(const int*idx,int nc,int n,const double*dc,double*u){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<nc)u[idx[i]]+=dc[i];if(i<3)u[n+i]+=dc[nc+i];}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_corrector_add_one_r(const int*idx,int nc,int n,reg_real::ConstBuffer<Real> dc,reg_real::Buffer<Real> u){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<nc)u[idx[i]]+=dc[i];if(i<3)u[n+i]+=dc[nc+i];}

__global__ void ddm_corrector_add(const int*idx,int nc,int n,const double*dc,double*u){ddm_corrector_add_one(idx,nc,n,dc,u);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_corrector_add_r(const int*idx,int nc,int n,reg_real::ConstBuffer<Real> dc,reg_real::Buffer<Real> u){ddm_corrector_add_one_r<Real>(idx,nc,n,dc,u);}

__device__ double ddm_dot(const double*a,const double*b,int n){double s[4]={};for(int i=0;i<n;++i)s[i&3]=fma(a[i],b[i],s[i&3]);return(s[0]+s[1])+(s[2]+s[3]);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ reg_real::Scalar<Real> ddm_dot_r(reg_real::ConstBuffer<Real> a,reg_real::ConstBuffer<Real> b,int n){reg_real::Scalar<Real> s[4]={};for(int i=0;i<n;++i)s[i&3]=reg_real::Math<Real>::fma(a[i],b[i],s[i&3]);return(s[0]+s[1])+(s[2]+s[3]);}

__device__ void ddm_norm_one(const double*a,int n,double*out){*out=sqrt(ddm_dot(a,a,n));}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_norm_one_r(reg_real::ConstBuffer<Real> a,int n,reg_real::Buffer<Real> out){*out=reg_real::Math<Real>::sqrt(ddm_dot_r<Real>(a,a,n));}

__global__ void ddm_norm(const double*a,int n,double*out){ddm_norm_one(a,n,out);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_norm_r(reg_real::ConstBuffer<Real> a,int n,reg_real::Buffer<Real> out){ddm_norm_one_r<Real>(a,n,out);}

__device__ void ddm_cycle_start_one(const double*r,int n,double beta,double*V,double*g){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)V[i]=r[i]/beta;if(i<51)g[i]=i?0.:beta;}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_cycle_start_one_r(reg_real::ConstBuffer<Real> r,int n,reg_real::Scalar<Real> beta,reg_real::Buffer<Real> V,reg_real::Buffer<Real> g){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)V[i]=r[i]/beta;if(i<51)g[i]=i?reg_real::Scalar<Real>(0.):beta;}

__global__ void ddm_cycle_start(const double*r,int n,double beta,double*V,double*g){ddm_cycle_start_one(r,n,beta,V,g);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_cycle_start_r(reg_real::ConstBuffer<Real> r,int n,reg_real::Scalar<Real> beta,reg_real::Buffer<Real> V,reg_real::Buffer<Real> g){ddm_cycle_start_one_r<Real>(r,n,beta,V,g);}

__device__ void ddm_orthogonalize_one(double*wk,const double*vi,int n,double*H){double h=ddm_dot(wk,vi,n);*H=h;for(int k=0;k<n;++k)wk[k]=fma(-h,vi[k],wk[k]);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_orthogonalize_one_r(reg_real::Buffer<Real> wk,reg_real::ConstBuffer<Real> vi,int n,reg_real::Buffer<Real> H){reg_real::Scalar<Real> h=ddm_dot_r<Real>(wk,vi,n);*H=h;for(int k=0;k<n;++k)wk[k]=reg_real::Math<Real>::fma(-h,vi[k],wk[k]);}

__global__ void ddm_orthogonalize(double*wk,const double*vi,int n,double*H){ddm_orthogonalize_one(wk,vi,n,H);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_orthogonalize_r(reg_real::Buffer<Real> wk,reg_real::ConstBuffer<Real> vi,int n,reg_real::Buffer<Real> H){ddm_orthogonalize_one_r<Real>(wk,vi,n,H);}

__device__ void ddm_rotate_one(double*wk,int n,int j,double*V,double*Hm,double*cs,double*sn,double*g,double target,int*finished){
 double hn=sqrt(ddm_dot(wk,wk,n));double*Hj=Hm+size_t(j)*51;Hj[j+1]=hn;if(hn>0)for(int k=0;k<n;++k)V[size_t(j+1)*n+k]=wk[k]/hn;
 for(int i=0;i<j;++i){double t=cs[i]*Hj[i]+sn[i]*Hj[i+1];Hj[i+1]=-sn[i]*Hj[i]+cs[i]*Hj[i+1];Hj[i]=t;}double a=Hj[j],b=Hj[j+1],rr=sqrt(a*a+b*b);
 if(rr==0){cs[j]=1;sn[j]=0;}else{cs[j]=a/rr;sn[j]=b/rr;}Hj[j]=rr;Hj[j+1]=0;double gj=g[j];g[j]=cs[j]*gj;g[j+1]=-sn[j]*gj;*finished=fabs(g[j+1])<=target||hn==0;
}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_rotate_one_r(reg_real::Buffer<Real> wk,int n,int j,reg_real::Buffer<Real> V,reg_real::Buffer<Real> Hm,reg_real::Buffer<Real> cs,reg_real::Buffer<Real> sn,reg_real::Buffer<Real> g,reg_real::Scalar<Real> target,int*finished){
 reg_real::Scalar<Real> hn=reg_real::Math<Real>::sqrt(ddm_dot_r<Real>(wk,wk,n));reg_real::Buffer<Real> Hj=Hm+size_t(j)*51;Hj[j+1]=hn;if(hn>0)for(int k=0;k<n;++k)V[size_t(j+1)*n+k]=wk[k]/hn;
 for(int i=0;i<j;++i){reg_real::Scalar<Real> t=cs[i]*Hj[i]+sn[i]*Hj[i+1];Hj[i+1]=-sn[i]*Hj[i]+cs[i]*Hj[i+1];Hj[i]=t;}reg_real::Scalar<Real> a=Hj[j],b=Hj[j+1],rr=reg_real::Math<Real>::sqrt(a*a+b*b);
 if(rr==0){cs[j]=1;sn[j]=0;}else{cs[j]=a/rr;sn[j]=b/rr;}Hj[j]=rr;Hj[j+1]=0;reg_real::Scalar<Real> gj=g[j];g[j]=cs[j]*gj;g[j+1]=-sn[j]*gj;*finished=reg_real::Math<Real>::abs(g[j+1])<=target||hn==0;
}

__global__ void ddm_rotate(double*wk,int n,int j,double*V,double*Hm,double*cs,double*sn,double*g,double target,int*finished){ddm_rotate_one(wk,n,j,V,Hm,cs,sn,g,target,finished);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_rotate_r(reg_real::Buffer<Real> wk,int n,int j,reg_real::Buffer<Real> V,reg_real::Buffer<Real> Hm,reg_real::Buffer<Real> cs,reg_real::Buffer<Real> sn,reg_real::Buffer<Real> g,reg_real::Scalar<Real> target,int*finished){ddm_rotate_one_r<Real>(wk,n,j,V,Hm,cs,sn,g,target,finished);}

__device__ void ddm_backsolve_one(const double*Hm,const double*g,int its,double*yv){for(int i=its-1;i>=0;--i){double t=g[i];for(int k=i+1;k<its;++k)t=fma(-Hm[i+size_t(k)*51],yv[k],t);yv[i]=t/Hm[i+size_t(i)*51];}}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_backsolve_one_r(reg_real::ConstBuffer<Real> Hm,reg_real::ConstBuffer<Real> g,int its,reg_real::Buffer<Real> yv){for(int i=its-1;i>=0;--i){reg_real::Scalar<Real> t=g[i];for(int k=i+1;k<its;++k)t=reg_real::Math<Real>::fma(-Hm[i+size_t(k)*51],yv[k],t);yv[i]=t/Hm[i+size_t(i)*51];}}

__global__ void ddm_backsolve(const double*Hm,const double*g,int its,double*yv){ddm_backsolve_one(Hm,g,its,yv);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_backsolve_r(reg_real::ConstBuffer<Real> Hm,reg_real::ConstBuffer<Real> g,int its,reg_real::Buffer<Real> yv){ddm_backsolve_one_r<Real>(Hm,g,its,yv);}

__device__ void ddm_combine_one(const double*V,const double*yv,int n,int its,double*wk){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){double s=0;for(int j=0;j<its;++j)s=fma(yv[j],V[size_t(j)*n+i],s);wk[i]=s;}}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_combine_one_r(reg_real::ConstBuffer<Real> V,reg_real::ConstBuffer<Real> yv,int n,int its,reg_real::Buffer<Real> wk){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){reg_real::Scalar<Real> s=0;for(int j=0;j<its;++j)s=reg_real::Math<Real>::fma(yv[j],V[size_t(j)*n+i],s);wk[i]=s;}}

__global__ void ddm_combine(const double*V,const double*yv,int n,int its,double*wk){ddm_combine_one(V,yv,n,its,wk);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_combine_r(reg_real::ConstBuffer<Real> V,reg_real::ConstBuffer<Real> yv,int n,int its,reg_real::Buffer<Real> wk){ddm_combine_one_r<Real>(V,yv,n,its,wk);}

__device__ void ddm_add_one(int n,const double*dx,double*cv){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)cv[i]+=dx[i];}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_add_one_r(int n,reg_real::ConstBuffer<Real> dx,reg_real::Buffer<Real> cv){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)cv[i]+=dx[i];}

__global__ void ddm_add(int n,const double*dx,double*cv){ddm_add_one(n,dx,cv);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_add_r(int n,reg_real::ConstBuffer<Real> dx,reg_real::Buffer<Real> cv){ddm_add_one_r<Real>(n,dx,cv);}

__device__ void ddm_residual_one(const double*z,const double*fx,int n,double*r){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)r[i]=z[i]-fx[i];}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_residual_one_r(reg_real::ConstBuffer<Real> z,reg_real::ConstBuffer<Real> fx,int n,reg_real::Buffer<Real> r){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)r[i]=z[i]-fx[i];}

__global__ void ddm_residual(const double*z,const double*fx,int n,double*r){ddm_residual_one(z,fx,n,r);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_residual_r(reg_real::ConstBuffer<Real> z,reg_real::ConstBuffer<Real> fx,int n,reg_real::Buffer<Real> r){ddm_residual_one_r<Real>(z,fx,n,r);}

__device__ void ddm_regularize_one(double*A,int n){double mx=0;for(int i=0;i<n;++i)mx=fmax(mx,fabs(A[i*n+i]));double d=1e-10*mx;for(int i=0;i<n;++i)for(int j=0;j<n;++j)A[i*n+j]+=i==j?d:0.;}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__device__ void ddm_regularize_one_r(reg_real::Buffer<Real> A,int n){reg_real::Scalar<Real> mx=0;for(int i=0;i<n;++i)mx=reg_real::Math<Real>::max(mx,reg_real::Math<Real>::abs(A[i*n+i]));reg_real::Scalar<Real> d=reg_real::Scalar<Real>(1e-10)*mx;for(int i=0;i<n;++i)for(int j=0;j<n;++j)A[i*n+j]+=i==j?d:reg_real::Scalar<Real>(0.);}

__global__ void ddm_regularize(double*A,int n){ddm_regularize_one(A,n);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void ddm_regularize_r(reg_real::Buffer<Real> A,int n){ddm_regularize_one_r<Real>(A,n);}

struct DDMDebug{int*order=nullptr,*index=nullptr,*start=nullptr,*col=nullptr,*piv=nullptr;double*val=nullptr,*LU=nullptr;int nnz=0,iterations=0;double residual=0;};
inline int generate_ddm(const double*x,const double*y,const double*z,int n,float smooth,double*cv,cudaStream_t stream=0,DDMDebug*debug=nullptr){
 // All host arithmetic below sizes buffers and schedules catalog/GPU math.
 int n1=n/25>25?n/25:25,n2=n/625>25?n/625:25,ncorr=int(.16*n+10);if(ncorr>4096)ncorr=4096;if(ncorr>n)ncorr=n;
 DDMBuffer<int>ii(size_t(8)*n+20),status(2);DDMBuffer<KDNode>nodes(size_t(2)*(n+n1+n2));DDMBuffer<double>gd(size_t(n)+2*n1+2*n2+2);
 DDMGeometry g{};g.tree={x,y,n,0,ii.p,nodes.p};g.order=ii.p+n;g.batches=ii.p+2*n;g.groups=ii.p+3*n;g.counts=ii.p+4*n;
 g.n1=n1;g.n2=n2;g.ncorr=ncorr;g.sx1=gd.p+n;g.sy1=g.sx1+n1;g.sx2=g.sy1+n1;g.sy2=g.sx2+n2;g.scratch=gd.p;g.diameter=g.sy2+n2;
 g.t1={g.sx1,g.sy1,n1,0,ii.p+5*n,nodes.p+2*n};g.t2={g.sx2,g.sy2,n2,0,ii.p+6*n,nodes.p+2*n+2*n1};double*reg=g.diameter+1;
 wbpp_registration_stack();cudaMemsetAsync(status.p,0,8,stream);WBPP_REGISTRATION_LAUNCH(smoothing,smoothing_r,(1,1,0,stream),(x,y,n,smooth,reg));ddm_geometry_parallel<<<1,128,0,stream>>>(g);
 int counts[2];cudaMemcpyAsync(counts,g.counts,8,cudaMemcpyDeviceToHost,stream);int e=int(cudaStreamSynchronize(stream));if(e)return 1000+e;int nb=counts[0],ng=counts[1];
 DDMBuffer<int>centers(size_t(nb)*n),ctmp(size_t(nb)*n),lengths(nb),bi(3*nb),gi(2*ng),rowlen(n),start(n+1);DDMBuffer<double>dt(size_t(nb)*n);DDMBuffer<unsigned char>flags(size_t(nb)*n);cudaMemsetAsync(flags.p,0,size_t(nb)*n,stream);
 // KD traversals have independent, variable-length control flow. Isolate each
 // batch in its own block instead of serializing up to 32 traversals in a warp.
 ddm_neighborhood<<<nb,1,0,stream>>>(g,nb,centers.p,lengths.p,ctmp.p,dt.p,flags.p);
 ddm_layout<<<1,1,0,stream>>>(g,nb,ng,lengths.p,bi.p,gi.p,rowlen.p,start.p);
 std::vector<int>hb(3*nb),hg(2*ng);int nnz=0;cudaMemcpyAsync(hb.data(),bi.p,hb.size()*4,cudaMemcpyDeviceToHost,stream);cudaMemcpyAsync(hg.data(),gi.p,hg.size()*4,cudaMemcpyDeviceToHost,stream);cudaMemcpyAsync(&nnz,start.p+n,4,cudaMemcpyDeviceToHost,stream);
 e=int(cudaStreamSynchronize(stream));if(e)return 1000+e;
 DDMBuffer<int>scol(nnz),tstart(n+4),tcol(nnz),fill(n+3);DDMBuffer<double>sval(nnz),tval(nnz);CSRView S{n,n+3,start.p,scol.p,sval.p},T{n+3,n,tstart.p,tcol.p,tval.p};
 for(int b=0;b<nb;++b){int nc=hb[3*b+2],nt=hb[3*b+1]-hb[3*b];DDMBuffer<double>local(2*nc),factor(size_t(nc)*nc+8*nc+4),tmp(size_t(nt)*(3*nc+3));
  ddm_gather<<<(nc+127)/128,128,0,stream>>>(x,y,centers.p+size_t(b)*n,nc,local.p,local.p+nc);factor_dense(local.p,local.p+nc,nc,reg,factor.p,status.p,stream);
  if(nc<=32||nc>1024)WBPP_REGISTRATION_LAUNCH(ddm_cardinals,ddm_cardinals_r,((nt+31)/32,32,0,stream),(factor.p,nc,nt,g.tree.index+hb[3*b],centers.p+size_t(b)*n,n,S,tmp.p,status.p));
  else glass_real::dispatch(glass_real::Component::registration,[&](auto tag){using Real=decltype(tag);if constexpr(std::is_same<Real,double>::value) ddm_cardinals_cooperative<128><<<nt,128,0,stream>>>(factor.p,nc,nt,g.tree.index+hb[3*b],centers.p+size_t(b)*n,n,S,tmp.p,status.p);else ddm_cardinals_cooperative_r<Real,128><<<nt,128,0,stream>>>(factor.p,nc,nt,g.tree.index+hb[3*b],centers.p+size_t(b)*n,n,S,tmp.p,status.p);});
 }
 int st=0;cudaMemcpyAsync(&st,status.p,4,cudaMemcpyDeviceToHost,stream);e=int(cudaStreamSynchronize(stream));if(e)return 1000+e;if(st)return st;
 ddm_transpose_parallel(S,T,fill.p,nnz,stream);DDMBuffer<double>K(size_t(n)*n);WBPP_REGISTRATION_LAUNCH(ddm_matrix,ddm_matrix_r,((n*n+255)/256,256,0,stream),(x,y,n,K.p));
 std::vector<size_t>offsets(ng+1,0);for(int b=0;b<ng;++b){int nw=hg[2*b+1]-hg[2*b];offsets[b+1]=offsets[b]+size_t(nw)*nw;}
 DDMBuffer<double>LU(offsets.back()),block_rhs(n);DDMBuffer<int>piv(n);
 for(int b=0;b<ng;++b){int begin=hg[2*b],nw=hg[2*b+1]-begin;double*matrix=LU.p+offsets[b];WBPP_REGISTRATION_LAUNCH(ddm_block_matrix,ddm_block_matrix_r,((nw*nw+255)/256,256,0,stream),(K.p,x,y,n,reg,g.tree.index+begin,nw,S,matrix));ddm_lu_factor(matrix,nw,piv.p+begin,status.p,stream);
  cudaMemcpyAsync(&st,status.p,4,cudaMemcpyDeviceToHost,stream);e=int(cudaStreamSynchronize(stream));if(e)return 1000+e;if(st){if(st!=7)return st;cudaMemsetAsync(status.p,0,4,stream);WBPP_REGISTRATION_LAUNCH(ddm_block_matrix,ddm_block_matrix_r,((nw*nw+255)/256,256,0,stream),(K.p,x,y,n,reg,g.tree.index+begin,nw,S,matrix));WBPP_REGISTRATION_LAUNCH(ddm_regularize,ddm_regularize_r,(1,1,0,stream),(matrix,nw));ddm_lu_factor(matrix,nw,piv.p+begin,status.p,stream);cudaMemcpyAsync(&st,status.p,4,cudaMemcpyDeviceToHost,stream);e=int(cudaStreamSynchronize(stream));if(e)return 1000+e;if(st)return st;}
 }
 DDMBuffer<double>coarse(2*ncorr),cfactor(size_t(ncorr)*ncorr+8*ncorr+4),crhs(ncorr),ccv(ncorr+3),czs(ncorr);
 ddm_gather<<<(ncorr+127)/128,128,0,stream>>>(x,y,g.order,ncorr,coarse.p,coarse.p+ncorr);factor_dense(coarse.p,coarse.p+ncorr,ncorr,reg,cfactor.p,status.p,stream);
 if(debug){debug->nnz=nnz;if(debug->order)cudaMemcpyAsync(debug->order,g.order,ncorr*4,cudaMemcpyDeviceToHost,stream);if(debug->index)cudaMemcpyAsync(debug->index,g.tree.index,n*4,cudaMemcpyDeviceToHost,stream);if(debug->start)cudaMemcpyAsync(debug->start,S.start,(n+1)*4,cudaMemcpyDeviceToHost,stream);if(debug->col)cudaMemcpyAsync(debug->col,S.col,nnz*4,cudaMemcpyDeviceToHost,stream);if(debug->val)cudaMemcpyAsync(debug->val,S.val,nnz*8,cudaMemcpyDeviceToHost,stream);if(debug->LU)cudaMemcpyAsync(debug->LU,LU.p,offsets.back()*8,cudaMemcpyDeviceToHost,stream);if(debug->piv)cudaMemcpyAsync(debug->piv,piv.p,n*4,cudaMemcpyDeviceToHost,stream);}
 DDMBuffer<double>res(n),fx(n),c(n),u(n+3),V(size_t(51)*n),wk(n),Hm(51*50),cs(50),sn(50),gg(51),yv(50),norm(1);
 auto precondition=[&](const double*rr,double*uu){
   glass_real::dispatch(glass_real::Component::registration,[&](auto tag){using Real=decltype(tag);if constexpr(std::is_same<Real,double>::value) ddm_lu_solve_groups_cooperative<128><<<ng,128,0,stream>>>(LU.p,gi.p,ng,piv.p,g.tree.index,rr,c.p,block_rhs.p);else ddm_lu_solve_groups_cooperative_r<Real,128><<<ng,128,0,stream>>>(LU.p,gi.p,ng,piv.p,g.tree.index,rr,c.p,block_rhs.p);});
  WBPP_REGISTRATION_LAUNCH(ddm_backmap,ddm_backmap_r,((n+3+127)/128,128,0,stream),(T,c.p,uu));WBPP_REGISTRATION_LAUNCH(ddm_corrector_rhs,ddm_corrector_rhs_r,((ncorr+127)/128,128,0,stream),(K.p,x,y,n,reg,uu,rr,g.order,ncorr,crhs.p));solve_dense(cfactor.p,crhs.p,ncorr,ccv.p,czs.p,status.p,stream);WBPP_REGISTRATION_LAUNCH(ddm_corrector_add,ddm_corrector_add_r,((ncorr+127)/128,128,0,stream),(g.order,ncorr,n,ccv.p,uu));
 };
 cudaMemsetAsync(cv,0,(n+3)*8,stream);WBPP_REGISTRATION_LAUNCH(ddm_norm,ddm_norm_r,(1,1,0,stream),(z,n,norm.p));double znorm=0;cudaMemcpyAsync(&znorm,norm.p,8,cudaMemcpyDeviceToHost,stream);e=int(cudaStreamSynchronize(stream));if(e)return 1000+e;if(znorm==0)return 0;
 cudaMemcpyAsync(res.p,z,n*8,cudaMemcpyDeviceToDevice,stream);double residual=0;int iterations=0;
 for(int cycle=0;cycle<3;++cycle){WBPP_REGISTRATION_LAUNCH(ddm_norm,ddm_norm_r,(1,1,0,stream),(res.p,n,norm.p));double beta=0;cudaMemcpyAsync(&beta,norm.p,8,cudaMemcpyDeviceToHost,stream);e=int(cudaStreamSynchronize(stream));if(e)return 1000+e;residual=beta/znorm;if(residual<=1e-8)break;
  WBPP_REGISTRATION_LAUNCH(ddm_cycle_start,ddm_cycle_start_r,((n+255)/256,256,0,stream),(res.p,n,beta,V.p,gg.p));int its=0;
  for(int j=0;j<50;++j){precondition(V.p+size_t(j)*n,u.p);WBPP_REGISTRATION_LAUNCH(ddm_apply,ddm_apply_r,((n+127)/128,128,0,stream),(K.p,x,y,n,reg,u.p,wk.p));for(int i=0;i<=j;++i)WBPP_REGISTRATION_LAUNCH(ddm_orthogonalize,ddm_orthogonalize_r,(1,1,0,stream),(wk.p,V.p+size_t(i)*n,n,Hm.p+i+size_t(j)*51));
   WBPP_REGISTRATION_LAUNCH(ddm_rotate,ddm_rotate_r,(1,1,0,stream),(wk.p,n,j,V.p,Hm.p,cs.p,sn.p,gg.p,1e-8*znorm,status.p+1));int done=0;cudaMemcpyAsync(&done,status.p+1,4,cudaMemcpyDeviceToHost,stream);e=int(cudaStreamSynchronize(stream));if(e)return 1000+e;its=j+1;if(done)break;
  }
  iterations+=its;WBPP_REGISTRATION_LAUNCH(ddm_backsolve,ddm_backsolve_r,(1,1,0,stream),(Hm.p,gg.p,its,yv.p));WBPP_REGISTRATION_LAUNCH(ddm_combine,ddm_combine_r,((n+127)/128,128,0,stream),(V.p,yv.p,n,its,wk.p));precondition(wk.p,u.p);WBPP_REGISTRATION_LAUNCH(ddm_add,ddm_add_r,((n+3+127)/128,128,0,stream),(n+3,u.p,cv));WBPP_REGISTRATION_LAUNCH(ddm_apply,ddm_apply_r,((n+127)/128,128,0,stream),(K.p,x,y,n,reg,cv,fx.p));WBPP_REGISTRATION_LAUNCH(ddm_residual,ddm_residual_r,((n+127)/128,128,0,stream),(z,fx.p,n,res.p));
 }
 if(debug){debug->iterations=iterations;debug->residual=residual;}if(residual>1e-6){if(n>12000)return 8;DDMBuffer<double>fallback(size_t(n)*n+8*n+4);factor_dense(x,y,n,reg,fallback.p,status.p,stream);solve_dense(fallback.p,z,n,cv,fallback.p+size_t(n)*n+6*n+3,status.p,stream);}
 cudaMemcpyAsync(&st,status.p,4,cudaMemcpyDeviceToHost,stream);e=int(cudaStreamSynchronize(stream));return e?1000+e:st;
}
}
