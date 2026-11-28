// Independently implemented CUDA; native DLLs are development oracles only.
#pragma once
#include "wbpp_registration_distortion_dense.cuh"
#include "wbpp_registration_distortion_dense_batch.cuh"
#include "wbpp_registration_distortion_simplifier.cuh"
#include "wbpp_registration_simplifier_cooperative.cuh"
#include "wbpp_registration_distortion_normalize.cuh"
#include "wbpp_registration_distortion_ddm.cuh"
#include <utility>
#include <string>
namespace wbpp_distortion {
template<class T>using DeviceBuffer=WbppRegistrationBuffer<T>;
struct OwnedSpline {
 DeviceBuffer<double>data;int count=0;double norm[3]={0,0,1};
 SplineView view()const{return{count,data.p,data.p+count,data.p+2*count,norm[0],norm[1],norm[2]};}
};
struct BuildResult {int status=0,simplified=0,sanitized=0;double tolerance=0;};
struct SplinePreparation {
 DeviceBuffer<double>d,norm,tol;DeviceBuffer<int>ints,stats;
 DeviceBuffer<SimplifierNode>nodes;DeviceBuffer<SplineNodeData>points;
};
// Host orchestration only; catalog math, selections and solves all execute on CUDA.
// Nonzero statuses: 3/4/5 normalization errors; 7 singular DDM subdomain;
// 8 DDM convergence failure above the native dense-fallback limit;
// 9 singular Bunch-Kaufman fallback; >=1000 CUDA runtime error.
inline BuildResult prepare_spline_from_device(const double*x,const double*y,const double*z,int n,
 float rejectFraction,int maxpoints,OwnedSpline&out,SplinePreparation&prepared,cudaStream_t stream=0){
 BuildResult result;if(n<3){result.status=3;return result;}
 prepared.d=DeviceBuffer<double>(size_t(n)*11);prepared.norm=DeviceBuffer<double>(3);prepared.tol=DeviceBuffer<double>(1);
 prepared.ints=DeviceBuffer<int>(size_t(n)*7);prepared.stats=DeviceBuffer<int>(2);
 prepared.nodes=DeviceBuffer<SimplifierNode>(size_t(n)*2);prepared.points=DeviceBuffer<SplineNodeData>(n);
 auto &d=prepared.d,&norm=prepared.norm,&tol=prepared.tol;auto &ints=prepared.ints,&stats=prepared.stats;
 auto &nodes=prepared.nodes;auto &points=prepared.points;
 if(!d.p||!ints.p||!stats.p||!nodes.p||!points.p||!norm.p||!tol.p){result.status=1000+int(cudaErrorMemoryAllocation);return result;}
 cudaMemsetAsync(tol.p,0,8,stream);cudaMemsetAsync(stats.p,0,8,stream);wbpp_registration_stack();
 SimplifierWork w{};w.x=x;w.y=y;w.z=z;w.n=n;w.rejectFraction=rejectFraction;w.nodes=nodes.p;
 w.r=d.p;w.ar=d.p+n;w.s=d.p+2*n;w.thresholds=d.p+3*n;w.ox=d.p+5*n;w.oy=d.p+6*n;w.oz=d.p+7*n;
 w.index=ints.p;w.leafOf=ints.p+n;w.inliers=ints.p+2*n;w.sorted=ints.p+3*n;w.hull=ints.p+4*n;
 if(n<128){WBPP_REGISTRATION_LAUNCH(simplify_surface,simplify_surface_r,(1,1,0,stream),(w,maxpoints,tol.p,stats.p));}
 else{
  DeviceBuffer<int>offsets(size_t(2)*n+1),layout(2);
  simplify_tree_layout<<<1,1,0,stream>>>(w,offsets.p,layout.p);
  int sizes[2]={};cudaMemcpyAsync(sizes,layout.p,8,cudaMemcpyDeviceToHost,stream);
  int e=int(cudaStreamSynchronize(stream));if(e){result.status=1000+e;return result;}
  if(sizes[0]<1||sizes[0]>2*n||sizes[1]<n){result.status=3;return result;}
  DeviceBuffer<double>scratch(size_t(3)*sizes[1]);DeviceBuffer<int>inliers(sizes[1]);
  // All extra buffers are private and admitted before changing node fits.
  const std::size_t extra=std::size_t(sizes[1])*20+std::size_t(sizes[0])*12+8;
  auto* workspace=wbpp_measurement_current_workspace;
  const bool admitted=!workspace||!workspace->limit_bytes()||
      extra<=workspace->limit_bytes()-workspace->live_bytes();
  if(admitted){
   DeviceBuffer<int>cursors(std::size_t(sizes[1])*2),sorted(sizes[1]),hull(std::size_t(sizes[1])*2);
   DeviceBuffer<int>hullcounts(sizes[0]),ids(sizes[0]),outoffsets(std::size_t(sizes[0])+1),plansize(1);
   WBPP_REGISTRATION_LAUNCH(simplify_fit_collective,simplify_fit_collective_r,(sizes[0],128,0,stream),(w,sizes[0],offsets.p,scratch.p,inliers.p,cursors.p));
   WBPP_REGISTRATION_LAUNCH(simplify_flatness_collective,simplify_flatness_collective_r,(sizes[0],128,0,stream),(w,sizes[0],offsets.p,scratch.p,cursors.p));
   simplify_hulls_collective<<<sizes[0],128,0,stream>>>(w,sizes[0],offsets.p,sorted.p,hull.p,hullcounts.p);
   WBPP_REGISTRATION_LAUNCH(simplify_plan_ordered,simplify_plan_ordered_r,(1,1,0,stream),(w,sizes[0],maxpoints,tol.p,stats.p,hullcounts.p,ids.p,outoffsets.p,plansize.p));
   WBPP_REGISTRATION_LAUNCH(simplify_emit_collective,simplify_emit_collective_r,(sizes[0],128,0,stream),(w,offsets.p,hull.p,hullcounts.p,ids.p,outoffsets.p,plansize.p,tol.p));
  }else{
  WBPP_REGISTRATION_LAUNCH(simplify_fit_nodes,simplify_fit_nodes_r,(sizes[0],1,0,stream),(w,sizes[0],offsets.p,scratch.p,inliers.p));
  WBPP_REGISTRATION_LAUNCH(simplify_flatness_nodes,simplify_flatness_nodes_r,(sizes[0],1,0,stream),(w,sizes[0],offsets.p,scratch.p));
  WBPP_REGISTRATION_LAUNCH(simplify_emit_ordered,simplify_emit_ordered_r,(1,1,0,stream),(w,sizes[0],maxpoints,tol.p,stats.p));
  }
 }
 cudaMemcpyAsync(&result.simplified,stats.p,4,cudaMemcpyDeviceToHost,stream);cudaMemcpyAsync(&result.tolerance,tol.p,8,cudaMemcpyDeviceToHost,stream);
 int e=int(cudaStreamSynchronize(stream));if(e){result.status=1000+e;return result;}
 double*nx=d.p+8*n,*ny=d.p+9*n,*nz=d.p+10*n;
 glass_real::dispatch(glass_real::Component::registration,[&](auto tag){
   using Real=decltype(tag);
   if constexpr(std::is_same<Real,double>::value)normalize_nodes<<<1,kNormalizeBlockThreads,0,stream>>>(w.ox,w.oy,w.oz,result.simplified,points.p,nx,ny,nz,norm.p,stats.p,stats.p+1);
   else normalize_nodes_r<Real><<<1,1,0,stream>>>(w.ox,w.oy,w.oz,result.simplified,points.p,nx,ny,nz,norm.p,stats.p,stats.p+1);
  });
 cudaMemcpyAsync(&result.sanitized,stats.p,4,cudaMemcpyDeviceToHost,stream);cudaMemcpyAsync(&result.status,stats.p+1,4,cudaMemcpyDeviceToHost,stream);cudaMemcpyAsync(out.norm,norm.p,24,cudaMemcpyDeviceToHost,stream);
 e=int(cudaStreamSynchronize(stream));if(e){result.status=1000+e;return result;}if(result.status)return result;
 int m=result.sanitized;out.data=DeviceBuffer<double>(size_t(3)*m+3);out.count=m;
 if(!out.data.p){result.status=1000+int(cudaErrorMemoryAllocation);return result;}
 cudaMemcpyAsync(out.data.p,nx,m*8,cudaMemcpyDeviceToDevice,stream);cudaMemcpyAsync(out.data.p+m,ny,m*8,cudaMemcpyDeviceToDevice,stream);
 return result;
}
inline BuildResult build_spline_from_device(const double*x,const double*y,const double*z,int n,
 float smooth,float rejectFraction,int maxpoints,OwnedSpline&out,cudaStream_t stream=0){
 SplinePreparation prepared;
 auto result=prepare_spline_from_device(x,y,z,n,rejectFraction,maxpoints,out,prepared,stream);
 if(result.status)return result;
 const int m=result.sanitized;const double*nx=prepared.d.p+8*n,*ny=prepared.d.p+9*n,*nz=prepared.d.p+10*n;
 if(m>=2000){result.status=generate_ddm(nx,ny,nz,m,smooth,out.data.p+2*m,stream);return result;}
 DeviceBuffer<double>work(size_t(m)*m+8*m+4);if(!work.p){result.status=1000+int(cudaErrorMemoryAllocation);return result;}
 generate_dense(nx,ny,nz,m,smooth,out.data.p+2*m,work.p,prepared.stats.p+1,stream);
 cudaMemcpyAsync(&result.status,prepared.stats.p+1,4,cudaMemcpyDeviceToHost,stream);int e=int(cudaStreamSynchronize(stream));if(e)result.status=1000+e;return result;
}
struct BuildPairResult {BuildResult x,y;};

inline BuildResult prepare_compact_spline(const double*x,const double*y,const double*z,int n,
 float rejectFraction,int maxpoints,OwnedSpline&out,DeviceBuffer<double>&rhs,cudaStream_t stream){
 SplinePreparation prepared;
 auto result=prepare_spline_from_device(x,y,z,n,rejectFraction,maxpoints,out,prepared,stream);
 if(!result.status){
  rhs=DeviceBuffer<double>(result.sanitized);
  // DDM clears its coefficients before reading Z. Keep Z private, never alias
  // it with the coefficient tail, even when only dense models are batched.
  cudaMemcpyAsync(rhs.p,prepared.d.p+10*n,size_t(result.sanitized)*8,cudaMemcpyDeviceToDevice,stream);
 }
 return result;
}
inline void finish_compact_spline(OwnedSpline&out,const double*z,float smooth,BuildResult&result,cudaStream_t stream){
 if(result.status)return;const int m=out.count;
 if(m>=2000){result.status=generate_ddm(out.data.p,out.data.p+m,z,m,smooth,out.data.p+2*m,stream);return;}
 DeviceBuffer<double>work(size_t(m)*m+8*m+4);DeviceBuffer<int>status(1);
 cudaMemsetAsync(status.p,0,4,stream);
 generate_dense(out.data.p,out.data.p+m,z,m,smooth,out.data.p+2*m,work.p,status.p,stream);
 cudaMemcpyAsync(&result.status,status.p,4,cudaMemcpyDeviceToHost,stream);
 const int e=int(cudaStreamSynchronize(stream));if(e)result.status=1000+e;
}
inline bool try_build_spline_pair(const double*x,const double*y,const double*zx,const double*zy,int n,
 float smooth,float rejectFraction,int maxpoints,OwnedSpline&ox,OwnedSpline&oy,BuildPairResult&result,cudaStream_t stream){
 DeviceBuffer<double>rx,ry;OwnedSpline sx,sy;
 result.x=prepare_compact_spline(x,y,zx,n,rejectFraction,maxpoints,sx,rx,stream);
 if(result.x.status)return true;
 result.y=prepare_compact_spline(x,y,zy,n,rejectFraction,maxpoints,sy,ry,stream);
 if(!result.y.status&&sx.count<2000&&sy.count<2000){
  const size_t wx=size_t(sx.count)*sx.count+8*sx.count+4,wy=size_t(sy.count)*sy.count+8*sy.count+4;
  auto*owner=wbpp_measurement_current_workspace;const size_t bytes=(wx+wy)*sizeof(double)+2*sizeof(int);
  // Retained inactive blocks can be evicted by the default-stream pool. Only
  // live allocations require simultaneous admission; never enlarge the cap.
  if(owner&&owner->limit_bytes()&&bytes>owner->limit_bytes()-owner->live_bytes())return false;
  DeviceBuffer<double>ax(wx),ay(wy);DeviceBuffer<int>status(2);cudaMemsetAsync(status.p,0,8,stream);
  DenseBatchTask a{sx.data.p,sx.data.p+sx.count,rx.p,sx.data.p+2*sx.count,ax.p,status.p,sx.count,smooth};
  DenseBatchTask b{sy.data.p,sy.data.p+sy.count,ry.p,sy.data.p+2*sy.count,ay.p,status.p+1,sy.count,smooth};
  generate_dense_pair(a,b,stream);
  cudaMemcpyAsync(&result.x.status,status.p,4,cudaMemcpyDeviceToHost,stream);
  cudaMemcpyAsync(&result.y.status,status.p+1,4,cudaMemcpyDeviceToHost,stream);
  const int e=int(cudaStreamSynchronize(stream));if(e)result.x.status=1000+e;
 }else{
  // Native DDM and normalization failures preserve the X-before-Y priority.
  finish_compact_spline(sx,rx.p,smooth,result.x,stream);
  if(!result.x.status)finish_compact_spline(sy,ry.p,smooth,result.y,stream);
 }
 ox=std::move(sx);oy=std::move(sy);return true;
}
inline BuildPairResult build_spline_pair_from_device(const double*x,const double*y,const double*zx,const double*zy,int n,
 float smooth,float rejectFraction,int maxpoints,OwnedSpline&ox,OwnedSpline&oy,cudaStream_t stream=0){
 BuildPairResult result;
 try{
  if(try_build_spline_pair(x,y,zx,zy,n,smooth,rejectFraction,maxpoints,ox,oy,result,stream))return result;
 }catch(const std::runtime_error&e){
  // A compact staging allocation can also encounter the workspace cap. Its
  // private buffers unwind before the original serial path retries below.
  if(std::string(e.what()).find("measurement_workspace_budget_exceeded:")!=0)throw;
 }
 result={};
 result.x=build_spline_from_device(x,y,zx,n,smooth,rejectFraction,maxpoints,ox,stream);
 if(!result.x.status)result.y=build_spline_from_device(x,y,zy,n,smooth,rejectFraction,maxpoints,oy,stream);
 return result;
}
struct HomographyValue {double h[9];};
__global__ void point_residuals(const double*reference,const double*target,int n,HomographyValue H,double*x,double*y,double*zx,double*zy){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;double xx=reference[2*i],yy=reference[2*i+1];x[i]=xx;y[i]=yy;
 double w=1./fma(H.h[6],xx,fma(H.h[7],yy,H.h[8]));
 double u=fma(H.h[0],xx,fma(H.h[1],yy,H.h[2]))*w,v=fma(H.h[3],xx,fma(H.h[4],yy,H.h[5]))*w;
 zx[i]=target[2*i]-u;zy[i]=target[2*i+1]-v;
}
__global__ void evaluate_points(SplineView s,const double*xy,int n,double*out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=evaluate(s,xy[2*i],xy[2*i+1]);}
__global__ void evaluate_grid(ModelView model,int nx,int ny,int x0,int y0,int delta,double*out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nx*ny)return;double x=double(x0+delta*(i%nx)),y=double(y0+delta*(i/nx));
 double u=evaluate(model.x,x,y),v=evaluate(model.y,x,y);
 if(model.incremental){double w=1./fma(model.H[6],x,fma(model.H[7],y,model.H[8]));u=fma(fma(model.H[0],x,fma(model.H[1],y,model.H[2])),w,u);v=fma(fma(model.H[3],x,fma(model.H[4],y,model.H[5])),w,v);}
 out[2*i]=u;out[2*i+1]=v;
}
template<class Real>
__global__ void point_residuals_r(const double*reference,const double*target,int n,HomographyValue H,double*x,double*y,double*zx,double*zy){
 using namespace glass_real;
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;Real xx(reference[2*i]),yy(reference[2*i+1]);x[i]=to_double(xx);y[i]=to_double(yy);
 Real w=Real(1)/fma_rn(Real(H.h[6]),xx,fma_rn(Real(H.h[7]),yy,Real(H.h[8])));
 Real u=fma_rn(Real(H.h[0]),xx,fma_rn(Real(H.h[1]),yy,Real(H.h[2])))*w;
 Real v=fma_rn(Real(H.h[3]),xx,fma_rn(Real(H.h[4]),yy,Real(H.h[5])))*w;
 zx[i]=to_double(Real(target[2*i])-u);zy[i]=to_double(Real(target[2*i+1])-v);
}
template<class Real>
__global__ void evaluate_points_r(SplineView s,const double*xy,int n,double*out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=double(evaluate_r<Real>(s,xy[2*i],xy[2*i+1]));
}
template<class Real>
__global__ void evaluate_grid_r(ModelView model,int nx,int ny,int x0,int y0,int delta,double*out){
 using S=reg_real::Scalar<Real>;using M=reg_real::Math<Real>;
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nx*ny)return;S x(x0+delta*(i%nx)),y(y0+delta*(i/nx));
 S u=evaluate_r<Real>(model.x,x,y),v=evaluate_r<Real>(model.y,x,y);
 if(model.incremental){S w=1./M::fma(model.H[6],x,M::fma(model.H[7],y,model.H[8]));u=M::fma(M::fma(model.H[0],x,M::fma(model.H[1],y,model.H[2])),w,u);v=M::fma(M::fma(model.H[3],x,M::fma(model.H[4],y,model.H[5])),w,v);}
 out[2*i]=double(u);out[2*i+1]=double(v);
}
}
