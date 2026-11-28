#pragma once
#include "wbpp_registration_precision.cuh"
#include "wbpp_registration_distortion_ddm.cuh"
#include "wbpp_registration_distortion_dense_cohort.cuh"
#include <algorithm>
#include <memory>
#include <string>

namespace wbpp_distortion {

struct DDMRequest {const double*x,*y,*z;int n;float smooth;double*cv;};
struct DDMCohortRetry {};

// Private model state remains alive until the entire cohort's default-stream
// work has finished. No tensor is published and no input/image is mutated.
struct DDMCohortState {
 DDMRequest q;int n,n1,n2,ncorr,nb=0,ng=0,nnz=0,iterations=0;
 double znorm=0,residual=0;bool completed=false;
 DDMGeometry g{};CSRView S{},T{};
 std::vector<int>hb,hg;std::vector<size_t>offsets;
 DDMBuffer<int>ii,status,centers,ctmp,lengths,bi,gi,rowlen,start,scol,tstart,tcol,fill,piv,control;
 DDMBuffer<KDNode>nodes;DDMBuffer<unsigned char>flags;
 DDMBuffer<double>gd,dt,sval,tval,K,LU,block_rhs,coarse,cfactor,crhs,ccv,czs;
 DDMBuffer<double>res,fx,c,u,V,wk,Hm,cs,sn,gg,yv,norm;
 explicit DDMCohortState(DDMRequest request):q(request),n(q.n),n1(std::max(n/25,25)),n2(std::max(n/625,25)),ncorr(std::min(n,std::min(4096,int(.16*n+10)))){}
 double*reg()const{return g.diameter+1;}
 void geometry(){
  ii=DDMBuffer<int>(size_t(8)*n+20);status=DDMBuffer<int>(2);nodes=DDMBuffer<KDNode>(size_t(2)*(n+n1+n2));gd=DDMBuffer<double>(size_t(n)+2*n1+2*n2+2);
  g.tree={q.x,q.y,n,0,ii.p,nodes.p};g.order=ii.p+n;g.batches=ii.p+2*n;g.groups=ii.p+3*n;g.counts=ii.p+4*n;
  g.n1=n1;g.n2=n2;g.ncorr=ncorr;g.sx1=gd.p+n;g.sy1=g.sx1+n1;g.sx2=g.sy1+n1;g.sy2=g.sx2+n2;g.scratch=gd.p;g.diameter=g.sy2+n2;
  g.t1={g.sx1,g.sy1,n1,0,ii.p+5*n,nodes.p+2*n};g.t2={g.sx2,g.sy2,n2,0,ii.p+6*n,nodes.p+2*n+2*n1};
 }
 void neighborhood(){
  centers=DDMBuffer<int>(size_t(nb)*n);ctmp=DDMBuffer<int>(size_t(nb)*n);lengths=DDMBuffer<int>(nb);bi=DDMBuffer<int>(3*nb);gi=DDMBuffer<int>(2*ng);rowlen=DDMBuffer<int>(n);start=DDMBuffer<int>(n+1);
  dt=DDMBuffer<double>(size_t(nb)*n);flags=DDMBuffer<unsigned char>(size_t(nb)*n);hb.resize(3*nb);hg.resize(2*ng);
 }
 void sparse(){
  scol=DDMBuffer<int>(nnz);tstart=DDMBuffer<int>(n+4);tcol=DDMBuffer<int>(nnz);fill=DDMBuffer<int>(n+3);sval=DDMBuffer<double>(nnz);tval=DDMBuffer<double>(nnz);
  S={n,n+3,start.p,scol.p,sval.p};T={n+3,n,tstart.p,tcol.p,tval.p};
 }
 void matrices(){
  K=DDMBuffer<double>(size_t(n)*n);offsets.assign(ng+1,0);
  for(int b=0;b<ng;++b){const int nw=hg[2*b+1]-hg[2*b];offsets[b+1]=offsets[b]+size_t(nw)*nw;}
  LU=DDMBuffer<double>(offsets.back());block_rhs=DDMBuffer<double>(n);piv=DDMBuffer<int>(n);
  coarse=DDMBuffer<double>(2*ncorr);cfactor=DDMBuffer<double>(size_t(ncorr)*ncorr+8*ncorr+4);crhs=DDMBuffer<double>(ncorr);ccv=DDMBuffer<double>(ncorr+3);czs=DDMBuffer<double>(ncorr);
 }
 void iteration(){
  res=DDMBuffer<double>(n);fx=DDMBuffer<double>(n);c=DDMBuffer<double>(n);u=DDMBuffer<double>(n+3);V=DDMBuffer<double>(size_t(51)*n);wk=DDMBuffer<double>(n);Hm=DDMBuffer<double>(51*50);cs=DDMBuffer<double>(50);sn=DDMBuffer<double>(50);gg=DDMBuffer<double>(51);yv=DDMBuffer<double>(50);norm=DDMBuffer<double>(1);control=DDMBuffer<int>(3);
 }
};
struct DDMGeometryTask {DDMGeometry g;const double*x,*y;int n;float smooth;double*reg;int nb,ng;int*centers,*lengths,*ctmp;double*dt;unsigned char*flags;int*bi,*gi,*rowlen,*start;};
__global__ void cohort_ddm_geometry(const DDMGeometryTask*tasks){const auto t=tasks[blockIdx.y];ddm_geometry_parallel_one(t.g);}
__global__ void cohort_ddm_smoothing(const DDMGeometryTask*tasks){const auto t=tasks[blockIdx.y];smoothing_one(t.x,t.y,t.n,t.smooth,t.reg);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_smoothing_r(const DDMGeometryTask*tasks){const auto t=tasks[blockIdx.y];smoothing_one_r<Real>(t.x,t.y,t.n,t.smooth,t.reg);}

__global__ void cohort_ddm_neighborhood(const DDMGeometryTask*tasks){const auto t=tasks[blockIdx.y];ddm_neighborhood_one(t.g,t.nb,t.centers,t.lengths,t.ctmp,t.dt,t.flags);}
__global__ void cohort_ddm_layout(const DDMGeometryTask*tasks){const auto t=tasks[blockIdx.y];ddm_layout_one(t.g,t.nb,t.ng,t.lengths,t.bi,t.gi,t.rowlen,t.start);}
inline DDMGeometryTask ddm_geometry_view(const DDMCohortState&s){return{s.g,s.q.x,s.q.y,s.n,s.q.smooth,s.reg(),s.nb,s.ng,s.centers.p,s.lengths.p,s.ctmp.p,s.dt.p,s.flags.p,s.bi.p,s.gi.p,s.rowlen.p,s.start.p};}

struct DDMCardinalTask {DenseFactorTask factor;int nt,globaln;const int*targets,*centers;CSRView S;double*tmp;};
struct DDMCardinalStorage {DDMBuffer<double>local,factor,tmp;DDMBuffer<int>status;};
__global__ void cohort_ddm_cardinals(const DDMCardinalTask*tasks){const auto t=tasks[blockIdx.y];ddm_cardinals_cooperative_one<128>(t.factor.work,t.factor.n,t.nt,t.targets,t.centers,t.globaln,t.S,t.tmp,t.factor.status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_cardinals_r(const DDMCardinalTask*tasks){const auto t=tasks[blockIdx.y];ddm_cardinals_cooperative_one_r<Real,128>(t.factor.work,t.factor.n,t.nt,t.targets,t.centers,t.globaln,t.S,t.tmp,t.factor.status);}

__global__ void cohort_ddm_cardinals_scalar(const DDMCardinalTask*tasks){const auto t=tasks[blockIdx.y];ddm_cardinals_one(t.factor.work,t.factor.n,t.nt,t.targets,t.centers,t.globaln,t.S,t.tmp,t.factor.status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_cardinals_scalar_r(const DDMCardinalTask*tasks){const auto t=tasks[blockIdx.y];ddm_cardinals_one_r<Real>(t.factor.work,t.factor.n,t.nt,t.targets,t.centers,t.globaln,t.S,t.tmp,t.factor.status);}

inline void ddm_factor_cohort(const std::vector<DenseFactorTask>&tasks,cudaStream_t stream){
 // Ragged systems are grouped by size only. A factor never observes another
 // model's operations, status, smoothing, pivots or accumulation.
 for(int bound=32;bound<=16384;bound*=2){
  std::vector<DenseFactorTask>bucket;int nmax=0;
  for(auto t:tasks)if(t.n<=bound&&(bound==32||t.n>bound/2)){bucket.push_back(t);nmax=std::max(nmax,t.n);}
  if(bucket.empty())continue;
  DDMBuffer<DenseFactorTask>device(bucket.size());device.upload(bucket.data());factor_dense_cohort(device.p,int(bucket.size()),nmax,stream);
 }
}
struct DDMLUTask {const double*K,*x,*y,*reg;int n,nw;const int*index;CSRView S;double*matrix;int*piv,*status;};
__global__ void cohort_ddm_block_matrix(const DDMLUTask*tasks){const auto t=tasks[blockIdx.y];ddm_block_matrix_one(t.K,t.x,t.y,t.n,t.reg,t.index,t.nw,t.S,t.matrix);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_block_matrix_r(const DDMLUTask*tasks){const auto t=tasks[blockIdx.y];ddm_block_matrix_one_r<Real>(t.K,t.x,t.y,t.n,t.reg,t.index,t.nw,t.S,t.matrix);}

__global__ void cohort_ddm_lu_panel(const DDMLUTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.nw)return;ddm_lu_panel_parallel_one(t.matrix,t.nw,k,t.nw-k<64?t.nw-k:64,t.piv,t.status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_lu_panel_r(const DDMLUTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.nw)return;ddm_lu_panel_parallel_one_r<Real>(t.matrix,t.nw,k,t.nw-k<64?t.nw-k:64,t.piv,t.status);}

__global__ void cohort_ddm_lu_upper(const DDMLUTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.nw)return;ddm_lu_upper_one(t.matrix,t.nw,k,t.nw-k<64?t.nw-k:64,t.status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_lu_upper_r(const DDMLUTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.nw)return;ddm_lu_upper_one_r<Real>(t.matrix,t.nw,k,t.nw-k<64?t.nw-k:64,t.status);}

__global__ void cohort_ddm_lu_update(const DDMLUTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.nw)return;ddm_lu_update_one(t.matrix,t.nw,k,t.nw-k<64?t.nw-k:64,t.status);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_lu_update_r(const DDMLUTask*tasks,int k){const auto t=tasks[blockIdx.y];if(k>=t.nw)return;ddm_lu_update_one_r<Real>(t.matrix,t.nw,k,t.nw-k<64?t.nw-k:64,t.status);}

__global__ void cohort_ddm_regularize(const DDMLUTask*tasks){const auto t=tasks[blockIdx.y];ddm_regularize_one(t.matrix,t.nw);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_regularize_r(const DDMLUTask*tasks){const auto t=tasks[blockIdx.y];ddm_regularize_one_r<Real>(t.matrix,t.nw);}

inline void ddm_lu_cohort(const std::vector<DDMLUTask>&tasks,cudaStream_t stream,bool regularize=false){
 if(tasks.empty())return;int nmax=0;for(auto t:tasks)nmax=std::max(nmax,t.nw);
 DDMBuffer<DDMLUTask>device(tasks.size());device.upload(tasks.data());const int count=int(tasks.size());
 WBPP_REGISTRATION_LAUNCH(cohort_ddm_block_matrix,cohort_ddm_block_matrix_r,(dim3((nmax*nmax+255)/256,count),256,0,stream),(device.p));
 if(regularize)WBPP_REGISTRATION_LAUNCH(cohort_ddm_regularize,cohort_ddm_regularize_r,(dim3(1,count),1,0,stream),(device.p));
 for(int k=0;k<nmax;k+=64){
  WBPP_REGISTRATION_LAUNCH(cohort_ddm_lu_panel,cohort_ddm_lu_panel_r,(dim3(1,count),128,0,stream),(device.p,k));
  const int m=nmax-k-std::min(64,nmax-k);
  if(m){WBPP_REGISTRATION_LAUNCH(cohort_ddm_lu_upper,cohort_ddm_lu_upper_r,(dim3((m+127)/128,count),128,0,stream),(device.p,k));WBPP_REGISTRATION_LAUNCH(cohort_ddm_lu_update,cohort_ddm_lu_update_r,(dim3((m*m+255)/256,count),256,0,stream),(device.p,k));}
 }
}

struct DDMSolveTask {
 const double*x,*y,*z,*K,*reg,*LU,*factor;int n,ncorr,ng;
 const int*ranges,*piv,*index,*order;CSRView T;
 double*cv,*block_rhs,*res,*fx,*c,*u,*V,*wk,*Hm,*cs,*sn,*gg,*yv,*norm,*crhs,*ccv,*czs;
 int*status,*control;double beta,target;
 __device__ bool active()const{return control[1]!=0;}
 __device__ const double*rhs(int j)const{return j<0?wk:V+size_t(j)*n;}
};
inline DDMSolveTask ddm_solve_view(const DDMCohortState&s,double beta){return{s.q.x,s.q.y,s.q.z,s.K.p,s.reg(),s.LU.p,s.cfactor.p,s.n,s.ncorr,s.ng,s.gi.p,s.piv.p,s.g.tree.index,s.g.order,s.T,s.q.cv,s.block_rhs.p,s.res.p,s.fx.p,s.c.p,s.u.p,s.V.p,s.wk.p,s.Hm.p,s.cs.p,s.sn.p,s.gg.p,s.yv.p,s.norm.p,s.crhs.p,s.ccv.p,s.czs.p,s.status.p,s.control.p,beta,1e-8*s.znorm};}
__global__ void cohort_ddm_lu_solve(const DDMSolveTask*tasks,int j){const auto t=tasks[blockIdx.y];if(t.active())ddm_lu_solve_groups_cooperative_one<128>(t.LU,t.ranges,t.ng,t.piv,t.index,t.rhs(j),t.c,t.block_rhs);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_lu_solve_r(const DDMSolveTask*tasks,int j){const auto t=tasks[blockIdx.y];if(t.active())ddm_lu_solve_groups_cooperative_one_r<Real,128>(t.LU,t.ranges,t.ng,t.piv,t.index,t.rhs(j),t.c,t.block_rhs);}

__global__ void cohort_ddm_backmap(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_backmap_one(t.T,t.c,t.u);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_backmap_r(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_backmap_one_r<Real>(t.T,t.c,t.u);}

__global__ void cohort_ddm_corrector_rhs(const DDMSolveTask*tasks,int j){const auto t=tasks[blockIdx.y];if(t.active())ddm_corrector_rhs_one(t.K,t.x,t.y,t.n,t.reg,t.u,t.rhs(j),t.order,t.ncorr,t.crhs);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_corrector_rhs_r(const DDMSolveTask*tasks,int j){const auto t=tasks[blockIdx.y];if(t.active())ddm_corrector_rhs_one_r<Real>(t.K,t.x,t.y,t.n,t.reg,t.u,t.rhs(j),t.order,t.ncorr,t.crhs);}

__global__ void cohort_ddm_corrector_solve(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active()){const double*P=t.factor+size_t(t.ncorr)*t.ncorr;solve_cooperative_one<128,4096>(t.factor,P,P+3*t.ncorr,t.crhs,t.ncorr,t.ccv,t.czs,t.status);}}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_corrector_solve_r(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active()){reg_real::ConstBuffer<Real> P=t.factor+size_t(t.ncorr)*t.ncorr;solve_cooperative_one_r<Real,128,4096>(t.factor,P,P+3*t.ncorr,t.crhs,t.ncorr,t.ccv,t.czs,t.status);}}

__global__ void cohort_ddm_corrector_add(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_corrector_add_one(t.order,t.ncorr,t.n,t.ccv,t.u);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_corrector_add_r(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_corrector_add_one_r<Real>(t.order,t.ncorr,t.n,t.ccv,t.u);}

__global__ void cohort_ddm_apply(const DDMSolveTask*tasks,bool final){const auto t=tasks[blockIdx.y];if(t.active())ddm_apply_one(t.K,t.x,t.y,t.n,t.reg,final?t.cv:t.u,final?t.fx:t.wk);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_apply_r(const DDMSolveTask*tasks,bool final){const auto t=tasks[blockIdx.y];if(t.active())ddm_apply_one_r<Real>(t.K,t.x,t.y,t.n,t.reg,final?t.cv:t.u,final?t.fx:t.wk);}

__global__ void cohort_ddm_norm(const DDMSolveTask*tasks,bool initial){const auto t=tasks[blockIdx.y];ddm_norm_one(initial?t.z:t.res,t.n,t.norm);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_norm_r(const DDMSolveTask*tasks,bool initial){const auto t=tasks[blockIdx.y];ddm_norm_one_r<Real>(initial?t.z:t.res,t.n,t.norm);}

__global__ void cohort_ddm_cycle_start(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_cycle_start_one(t.res,t.n,t.beta,t.V,t.gg);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_cycle_start_r(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_cycle_start_one_r<Real>(t.res,t.n,t.beta,t.V,t.gg);}

__global__ void cohort_ddm_orthogonalize(const DDMSolveTask*tasks,int j,int i){const auto t=tasks[blockIdx.y];if(t.active())ddm_orthogonalize_one(t.wk,t.V+size_t(i)*t.n,t.n,t.Hm+i+size_t(j)*51);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_orthogonalize_r(const DDMSolveTask*tasks,int j,int i){const auto t=tasks[blockIdx.y];if(t.active())ddm_orthogonalize_one_r<Real>(t.wk,t.V+size_t(i)*t.n,t.n,t.Hm+i+size_t(j)*51);}

__global__ void cohort_ddm_rotate(const DDMSolveTask*tasks,int j){const auto t=tasks[blockIdx.y];if(t.active())ddm_rotate_one(t.wk,t.n,j,t.V,t.Hm,t.cs,t.sn,t.gg,t.target,t.status+1);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_rotate_r(const DDMSolveTask*tasks,int j){const auto t=tasks[blockIdx.y];if(t.active())ddm_rotate_one_r<Real>(t.wk,t.n,j,t.V,t.Hm,t.cs,t.sn,t.gg,t.target,t.status+1);}

__global__ void cohort_ddm_iteration_finish(const DDMSolveTask*tasks,int count,int j,int*running){
 const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;const auto t=tasks[i];if(!t.active())return;
 t.control[2]=j+1;if(t.status[1])t.control[1]=0;else atomicAdd(running,1);
}
__global__ void cohort_ddm_reactivate(const DDMSolveTask*tasks,int count){const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)tasks[i].control[1]=tasks[i].control[0];}
__global__ void cohort_ddm_backsolve(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_backsolve_one(t.Hm,t.gg,t.control[2],t.yv);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_backsolve_r(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_backsolve_one_r<Real>(t.Hm,t.gg,t.control[2],t.yv);}

__global__ void cohort_ddm_combine(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_combine_one(t.V,t.yv,t.n,t.control[2],t.wk);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_combine_r(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_combine_one_r<Real>(t.V,t.yv,t.n,t.control[2],t.wk);}

__global__ void cohort_ddm_add(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_add_one(t.n+3,t.u,t.cv);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_add_r(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_add_one_r<Real>(t.n+3,t.u,t.cv);}

__global__ void cohort_ddm_residual(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_residual_one(t.z,t.fx,t.n,t.res);}
// Selectable registration arithmetic; original FP64 body above is retained.
template<class Real>
__global__ void cohort_ddm_residual_r(const DDMSolveTask*tasks){const auto t=tasks[blockIdx.y];if(t.active())ddm_residual_one_r<Real>(t.z,t.fx,t.n,t.res);}

inline void ddm_precondition_cohort(const DDMSolveTask*tasks,int count,int n,int ncorr,int groups,int j,cudaStream_t stream){
 WBPP_REGISTRATION_LAUNCH(cohort_ddm_lu_solve,cohort_ddm_lu_solve_r,(dim3(groups,count),128,0,stream),(tasks,j));
 WBPP_REGISTRATION_LAUNCH(cohort_ddm_backmap,cohort_ddm_backmap_r,(dim3((n+3+127)/128,count),128,0,stream),(tasks));
 WBPP_REGISTRATION_LAUNCH(cohort_ddm_corrector_rhs,cohort_ddm_corrector_rhs_r,(dim3((ncorr+127)/128,count),128,0,stream),(tasks,j));
 WBPP_REGISTRATION_LAUNCH(cohort_ddm_corrector_solve,cohort_ddm_corrector_solve_r,(dim3(1,count),128,0,stream),(tasks));
 WBPP_REGISTRATION_LAUNCH(cohort_ddm_corrector_add,cohort_ddm_corrector_add_r,(dim3((ncorr+127)/128,count),128,0,stream),(tasks));
}

inline std::vector<int> generate_ddm_cohort_impl(const std::vector<DDMRequest>&requests,cudaStream_t stream,DDMDebug*debug){
 const int count=int(requests.size());if(!count)return{};wbpp_registration_stack();
 std::vector<std::unique_ptr<DDMCohortState>>states;std::vector<DDMGeometryTask>geometry;int nmax=0,nbmax=0,ngmax=0,ncmax=0;
 for(auto q:requests){auto s=std::make_unique<DDMCohortState>(q);s->geometry();cudaMemsetAsync(s->status.p,0,8,stream);nmax=std::max(nmax,s->n);ncmax=std::max(ncmax,s->ncorr);geometry.push_back(ddm_geometry_view(*s));states.push_back(std::move(s));}
 DDMBuffer<DDMGeometryTask>gdevice(count);gdevice.upload(geometry.data());
 WBPP_REGISTRATION_LAUNCH(cohort_ddm_smoothing,cohort_ddm_smoothing_r,(dim3(1,count),1,0,stream),(gdevice.p));cohort_ddm_geometry<<<dim3(1,count),128,0,stream>>>(gdevice.p);
 std::vector<int>counts(2*count);
 for(int i=0;i<count;++i)cudaMemcpyAsync(counts.data()+2*i,states[i]->g.counts,8,cudaMemcpyDeviceToHost,stream);
 wbpp_registration_checked(cudaStreamSynchronize(stream));
 for(int i=0;i<count;++i){auto&s=*states[i];s.nb=counts[2*i];s.ng=counts[2*i+1];if(s.nb<1||s.ng<1)throw DDMCohortRetry{};s.neighborhood();cudaMemsetAsync(s.flags.p,0,size_t(s.nb)*s.n,stream);nbmax=std::max(nbmax,s.nb);ngmax=std::max(ngmax,s.ng);geometry[i]=ddm_geometry_view(s);}
 gdevice.upload(geometry.data());cohort_ddm_neighborhood<<<dim3(nbmax,count),1,0,stream>>>(gdevice.p);cohort_ddm_layout<<<dim3(1,count),1,0,stream>>>(gdevice.p);
 for(auto&s:states){cudaMemcpyAsync(s->hb.data(),s->bi.p,s->hb.size()*4,cudaMemcpyDeviceToHost,stream);cudaMemcpyAsync(s->hg.data(),s->gi.p,s->hg.size()*4,cudaMemcpyDeviceToHost,stream);cudaMemcpyAsync(&s->nnz,s->start.p+s->n,4,cudaMemcpyDeviceToHost,stream);}
 wbpp_registration_checked(cudaStreamSynchronize(stream));
 std::vector<DDMCardinalStorage>storage;std::vector<DDMCardinalTask>cards;std::vector<DenseFactorTask>factors;
 for(auto&s:states){s->sparse();for(int b=0;b<s->nb;++b){const int nc=s->hb[3*b+2],nt=s->hb[3*b+1]-s->hb[3*b];DDMCardinalStorage c;c.local=DDMBuffer<double>(2*nc);c.factor=DDMBuffer<double>(size_t(nc)*nc+8*nc+4);c.tmp=DDMBuffer<double>(size_t(nt)*(3*nc+3));c.status=DDMBuffer<int>(1);cudaMemsetAsync(c.status.p,0,4,stream);
  ddm_gather<<<(nc+127)/128,128,0,stream>>>(s->q.x,s->q.y,s->centers.p+size_t(b)*s->n,nc,c.local.p,c.local.p+nc);
  DenseFactorTask factor{c.local.p,c.local.p+nc,s->reg(),c.factor.p,c.status.p,nc};factors.push_back(factor);cards.push_back({factor,nt,s->n,s->g.tree.index+s->hb[3*b],s->centers.p+size_t(b)*s->n,s->S,c.tmp.p});storage.push_back(std::move(c));}}
 ddm_factor_cohort(factors,stream);std::vector<int>status(storage.size());for(size_t i=0;i<storage.size();++i)cudaMemcpyAsync(status.data()+i,storage[i].status.p,4,cudaMemcpyDeviceToHost,stream);wbpp_registration_checked(cudaStreamSynchronize(stream));
 if(std::any_of(status.begin(),status.end(),[](int s){return s!=0;}))throw DDMCohortRetry{};
 for(bool scalar:{false,true}){std::vector<DDMCardinalTask>bucket;int ntmax=0;for(auto t:cards)if((t.factor.n<=32||t.factor.n>1024)==scalar){bucket.push_back(t);ntmax=std::max(ntmax,t.nt);}if(bucket.empty())continue;DDMBuffer<DDMCardinalTask>device(bucket.size());device.upload(bucket.data());if(scalar)WBPP_REGISTRATION_LAUNCH(cohort_ddm_cardinals_scalar,cohort_ddm_cardinals_scalar_r,(dim3((ntmax+31)/32,int(bucket.size())),32,0,stream),(device.p));else WBPP_REGISTRATION_LAUNCH(cohort_ddm_cardinals,cohort_ddm_cardinals_r,(dim3(ntmax,int(bucket.size())),128,0,stream),(device.p));}
 wbpp_registration_checked(cudaStreamSynchronize(stream));storage.clear();cards.clear();factors.clear();
 std::vector<DDMLUTask>lu;int groupcount=0;for(auto&s:states)groupcount+=s->ng;DDMBuffer<int>group_status(groupcount);cudaMemsetAsync(group_status.p,0,groupcount*4,stream);
 for(auto&s:states){ddm_transpose_parallel(s->S,s->T,s->fill.p,s->nnz,stream);s->matrices();WBPP_REGISTRATION_LAUNCH(ddm_matrix,ddm_matrix_r,((s->n*s->n+255)/256,256,0,stream),(s->q.x,s->q.y,s->n,s->K.p));for(int b=0;b<s->ng;++b){const int begin=s->hg[2*b],nw=s->hg[2*b+1]-begin;lu.push_back({s->K.p,s->q.x,s->q.y,s->reg(),s->n,nw,s->g.tree.index+begin,s->S,s->LU.p+s->offsets[b],s->piv.p+begin,group_status.p+lu.size()});}}
 ddm_lu_cohort(lu,stream);status.resize(groupcount);group_status.download(status.data());std::vector<DDMLUTask>regularized;
 for(int i=0;i<groupcount;++i)if(status[i]){if(status[i]!=7)throw DDMCohortRetry{};cudaMemsetAsync(lu[i].status,0,4,stream);regularized.push_back(lu[i]);}
 ddm_lu_cohort(regularized,stream,true);if(!regularized.empty()){group_status.download(status.data());if(std::any_of(status.begin(),status.end(),[](int s){return s!=0;}))throw DDMCohortRetry{};}
 for(auto&s:states){ddm_gather<<<(s->ncorr+127)/128,128,0,stream>>>(s->q.x,s->q.y,s->g.order,s->ncorr,s->coarse.p,s->coarse.p+s->ncorr);factors.push_back({s->coarse.p,s->coarse.p+s->ncorr,s->reg(),s->cfactor.p,s->status.p,s->ncorr});}
 ddm_factor_cohort(factors,stream);status.resize(count);for(int i=0;i<count;++i)cudaMemcpyAsync(status.data()+i,states[i]->status.p,4,cudaMemcpyDeviceToHost,stream);wbpp_registration_checked(cudaStreamSynchronize(stream));if(std::any_of(status.begin(),status.end(),[](int s){return s!=0;}))throw DDMCohortRetry{};
 std::vector<DDMSolveTask>views;
 for(auto&s:states){s->iteration();cudaMemsetAsync(s->q.cv,0,(s->n+3)*8,stream);views.push_back(ddm_solve_view(*s,0));}
 DDMBuffer<DDMSolveTask>device(count);device.upload(views.data());WBPP_REGISTRATION_LAUNCH(cohort_ddm_norm,cohort_ddm_norm_r,(dim3(1,count),1,0,stream),(device.p,true));
 for(auto&s:states)cudaMemcpyAsync(&s->znorm,s->norm.p,8,cudaMemcpyDeviceToHost,stream);wbpp_registration_checked(cudaStreamSynchronize(stream));
 for(auto&s:states){s->completed=s->znorm==0;cudaMemcpyAsync(s->res.p,s->q.z,s->n*8,cudaMemcpyDeviceToDevice,stream);}
 DDMBuffer<int>running(1);std::vector<double>betas(count);std::vector<int>controls(size_t(count)*3);
 for(int cycle=0;cycle<3;++cycle){
  WBPP_REGISTRATION_LAUNCH(cohort_ddm_norm,cohort_ddm_norm_r,(dim3(1,count),1,0,stream),(device.p,false));
  for(int i=0;i<count;++i)cudaMemcpyAsync(betas.data()+i,states[i]->norm.p,8,cudaMemcpyDeviceToHost,stream);wbpp_registration_checked(cudaStreamSynchronize(stream));int active=0;
  for(int i=0;i<count;++i){auto&s=*states[i];if(!s.completed){s.residual=betas[i]/s.znorm;s.completed=s.residual<=1e-8;}const int work=!s.completed;active+=work;controls[3*i]=controls[3*i+1]=work;controls[3*i+2]=0;cudaMemcpyAsync(s.control.p,controls.data()+3*i,12,cudaMemcpyHostToDevice,stream);views[i]=ddm_solve_view(s,betas[i]);}
  if(!active)break;device.upload(views.data());WBPP_REGISTRATION_LAUNCH(cohort_ddm_cycle_start,cohort_ddm_cycle_start_r,(dim3((nmax+255)/256,count),256,0,stream),(device.p));
  for(int j=0;j<50;++j){
   ddm_precondition_cohort(device.p,count,nmax,ncmax,ngmax,j,stream);WBPP_REGISTRATION_LAUNCH(cohort_ddm_apply,cohort_ddm_apply_r,(dim3((nmax+127)/128,count),128,0,stream),(device.p,false));
   for(int i=0;i<=j;++i)WBPP_REGISTRATION_LAUNCH(cohort_ddm_orthogonalize,cohort_ddm_orthogonalize_r,(dim3(1,count),1,0,stream),(device.p,j,i));
   WBPP_REGISTRATION_LAUNCH(cohort_ddm_rotate,cohort_ddm_rotate_r,(dim3(1,count),1,0,stream),(device.p,j));cudaMemsetAsync(running.p,0,4,stream);cohort_ddm_iteration_finish<<<(count+127)/128,128,0,stream>>>(device.p,count,j,running.p);
   int remaining=0;cudaMemcpyAsync(&remaining,running.p,4,cudaMemcpyDeviceToHost,stream);wbpp_registration_checked(cudaStreamSynchronize(stream));if(!remaining)break;
  }
  for(int i=0;i<count;++i)cudaMemcpyAsync(controls.data()+3*i,states[i]->control.p,12,cudaMemcpyDeviceToHost,stream);wbpp_registration_checked(cudaStreamSynchronize(stream));for(int i=0;i<count;++i)states[i]->iterations+=controls[3*i+2];
  cohort_ddm_reactivate<<<(count+127)/128,128,0,stream>>>(device.p,count);WBPP_REGISTRATION_LAUNCH(cohort_ddm_backsolve,cohort_ddm_backsolve_r,(dim3(1,count),1,0,stream),(device.p));WBPP_REGISTRATION_LAUNCH(cohort_ddm_combine,cohort_ddm_combine_r,(dim3((nmax+127)/128,count),128,0,stream),(device.p));
  ddm_precondition_cohort(device.p,count,nmax,ncmax,ngmax,-1,stream);WBPP_REGISTRATION_LAUNCH(cohort_ddm_add,cohort_ddm_add_r,(dim3((nmax+3+127)/128,count),128,0,stream),(device.p));WBPP_REGISTRATION_LAUNCH(cohort_ddm_apply,cohort_ddm_apply_r,(dim3((nmax+127)/128,count),128,0,stream),(device.p,true));WBPP_REGISTRATION_LAUNCH(cohort_ddm_residual,cohort_ddm_residual_r,(dim3((nmax+127)/128,count),128,0,stream),(device.p));
 }
 std::vector<int>result(count,0);
 for(int i=0;i<count;++i){auto&s=*states[i];if(debug){debug[i].nnz=s.nnz;debug[i].iterations=s.iterations;debug[i].residual=s.residual;}if(s.residual>1e-6){if(s.n>12000){result[i]=8;continue;}DDMBuffer<double>fallback(size_t(s.n)*s.n+8*s.n+4);factor_dense(s.q.x,s.q.y,s.n,s.reg(),fallback.p,s.status.p,stream);solve_dense(fallback.p,s.q.z,s.n,s.q.cv,fallback.p+size_t(s.n)*s.n+6*s.n+3,s.status.p,stream);}cudaMemcpyAsync(result.data()+i,s.status.p,4,cudaMemcpyDeviceToHost,stream);}
 wbpp_registration_checked(cudaStreamSynchronize(stream));return result;
}
inline std::vector<int> generate_ddm_cohort(const std::vector<DDMRequest>&requests,cudaStream_t stream=0,DDMDebug*debug=nullptr,int*batched=nullptr){
 if(batched)*batched=0;
 if(stream)throw std::invalid_argument("DDM cohort requires the owned default stream");
 if(requests.size()<2){std::vector<int>result;for(size_t i=0;i<requests.size();++i){auto q=requests[i];result.push_back(generate_ddm(q.x,q.y,q.z,q.n,q.smooth,q.cv,stream,debug?debug+i:nullptr));}return result;}
 try{auto result=generate_ddm_cohort_impl(requests,stream,debug);if(batched)*batched=1;return result;}
 catch(const DDMCohortRetry&){}
 catch(const std::runtime_error&e){if(std::string(e.what()).find("measurement_workspace_budget_exceeded:")!=0)throw;}
 // All simultaneous state and temporary factors unwind before retrying. This
 // preserves the audited serial error/regularization behavior and cap.
 std::vector<int>result;for(size_t i=0;i<requests.size();++i){auto q=requests[i];result.push_back(generate_ddm(q.x,q.y,q.z,q.n,q.smooth,q.cv,stream,debug?debug+i:nullptr));}return result;
}
} // namespace wbpp_distortion
