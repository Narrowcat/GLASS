#include "wbpp_fast_registration.hpp"
#include "wbpp_registration_precision.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <thrust/device_vector.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace wbpp_fast_registration_numeric {
#include "wbpp_fast_registration_numeric.cuh"
}
namespace wbpp_fi_ransac {using wbpp_fast_registration_numeric::dlt;using wbpp_fast_registration_numeric::dlt_r;}
#include "wbpp_fast_registration_ransac.cuh"
#include "wbpp_fast_registration_candidates.cuh"

namespace {
void checked(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T>T*ptr(thrust::device_vector<T>&v){return thrust::raw_pointer_cast(v.data());}
__global__ void failure(WbppFastRegistrationSummary*out,int status,int count){*out={};out->status=status;out->candidates=count;}
__global__ void gather(const double*r,const double*s,int*pairs,int raw,int padded,double*p,double*q){
 if(threadIdx.x||blockIdx.x)return;
 for(int i=raw;i<padded;++i){pairs[2*i]=pairs[2*(i-raw)];pairs[2*i+1]=pairs[2*(i-raw)+1];}
 for(int i=0;i<padded;++i)for(int j=0;j<2;++j){p[2*i+j]=r[2*pairs[2*i]+j];q[2*i+j]=s[2*pairs[2*i+1]+j];}
}
__global__ void final_fit(const double*p,const double*q,int n,int raw,
 const wbpp_fi_ransac::Result*best,const int*ids,const int*selected_worker,
 double*workspace,double*H,double*inverse,double*errors,WbppFastRegistrationSummary*out){
 if(threadIdx.x||blockIdx.x)return;const auto&r=*best;*out={};
 out->status=r.status;out->candidates=raw;out->padded_candidates=n;out->inliers=r.count;
 out->iterations=r.iterations;out->best_iteration=r.best_iteration;out->selected_worker=*selected_worker;
 out->quality=r.quality;out->rms=r.rms;out->error_deviation=r.edv;out->peak_x=r.pex;out->peak_y=r.pey;
 out->inlier_fraction=r.inl;out->overlap=r.ovl;out->regularity=r.reg;
 if(r.status)return;
 if(!wbpp_fast_registration_numeric::dlt(p,q,ids,r.count,H,workspace)||!wbpp_fast_registration_numeric::inverse3(H,inverse)){out->status=5;return;}
 for(int i=0;i<n;++i){double x=p[2*i],y=p[2*i+1],w=1./fma(H[6],x,fma(H[7],y,H[8]));
  double u=fma(H[0],x,fma(H[1],y,H[2]))*w,v=fma(H[3],x,fma(H[4],y,H[5]))*w;
  double dx=u-q[2*i],dy=v-q[2*i+1];errors[i]=sqrt(fma(dy,dy,dx*dx));}
}
// Direct registration experiment; original FP64 implementation remains above.
template<class Real>
__global__ void final_fit_r(const double* p,const double* q,int n,int raw,
 const wbpp_fi_ransac::Result*best,const int*ids,const int*selected_worker,
 double* workspace,double* H,double* inverse,double* errors,WbppFastRegistrationSummary*out){
 if(threadIdx.x||blockIdx.x)return;const auto&r=*best;*out={};
 out->status=r.status;out->candidates=raw;out->padded_candidates=n;out->inliers=r.count;
 out->iterations=r.iterations;out->best_iteration=r.best_iteration;out->selected_worker=*selected_worker;
 out->quality=r.quality;out->rms=r.rms;out->error_deviation=r.edv;out->peak_x=r.pex;out->peak_y=r.pey;
 out->inlier_fraction=r.inl;out->overlap=r.ovl;out->regularity=r.reg;
 if(r.status)return;
 if(!wbpp_fast_registration_numeric::dlt_r<Real>(p,q,ids,r.count,H,workspace)||!wbpp_fast_registration_numeric::inverse3_r<Real>(H,inverse)){out->status=5;return;}
 for(int i=0;i<n;++i){reg_real::Scalar<Real> x=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i];reg_real::Scalar<Real> y=reg_real::Buffer<Real>(const_cast<double*>(p))[2*i+1];reg_real::Scalar<Real> w=reg_real::Scalar<Real>(1.)/reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[6],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[7],y,reg_real::Buffer<Real>(const_cast<double*>(H))[8]));
  reg_real::Scalar<Real> u=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[0],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[1],y,reg_real::Buffer<Real>(const_cast<double*>(H))[2]))*w;reg_real::Scalar<Real> v=reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[3],x,reg_real::Math<Real>::fma(reg_real::Buffer<Real>(const_cast<double*>(H))[4],y,reg_real::Buffer<Real>(const_cast<double*>(H))[5]))*w;
  reg_real::Scalar<Real> dx=u-reg_real::Buffer<Real>(const_cast<double*>(q))[2*i],dy=v-reg_real::Buffer<Real>(const_cast<double*>(q))[2*i+1];reg_real::Buffer<Real>(const_cast<double*>(errors))[i]=reg_real::Math<Real>::sqrt(reg_real::Math<Real>::fma(dy,dy,dx*dx));}
}

void fit(const double*p,const double*q,int n,int raw,const WbppFastRegistrationOptions&o,
 const std::uint64_t*seeds,int workers,double*H,double*inverse,int*ids,double*residuals,WbppFastRegistrationSummary*summary){
 checked(cudaDeviceSetLimit(cudaLimitStackSize,32768));
 thrust::device_vector<double>work(std::size_t(workers)*(20*n+81));
 thrust::device_vector<int>iwork(std::size_t(workers)*3*n),selected(1);
 thrust::device_vector<float>weights(4);thrust::device_vector<wbpp_fi_ransac::Result>results(workers),best(1);
 checked(cudaMemcpy(ptr(weights),o.weights,4*sizeof(float),cudaMemcpyHostToDevice));
 WBPP_REGISTRATION_LAUNCH(wbpp_fi_ransac::run_workers,wbpp_fi_ransac::run_workers_r,(workers,1),(p,q,n,o.tolerance,o.iterations,ptr(weights),reinterpret_cast<const unsigned long long*>(seeds),workers,ptr(work),ptr(iwork),ptr(results)));
 wbpp_fi_ransac::select_worker<<<1,1>>>(ptr(results),ptr(iwork),n,workers,ptr(best),ids,ptr(selected));
 WBPP_REGISTRATION_LAUNCH(final_fit,final_fit_r,(1,1),(p,q,n,raw,ptr(best),ids,ptr(selected),ptr(work),H,inverse,residuals,summary));
 checked(cudaGetLastError());checked(cudaDeviceSynchronize());
}
}
void glass_wbpp_fast_fit_pairs(const double*reference,const double*source,int n,
 const WbppFastRegistrationOptions&o,const std::uint64_t*seeds,int workers,
 double*H,double*inverse,int*ids,double*residuals,WbppFastRegistrationSummary*summary){
 fit(reference,source,n,n,o,seeds,workers,H,inverse,ids,residuals,summary);
}
void glass_wbpp_fast_match_catalogs(const double*reference,int nr,const double*source,int ns,
 const WbppFastRegistrationOptions&o,const std::uint64_t*seeds,int workers,
 double*H,double*inverse,int*pairs,int*ids,double*residuals,WbppFastRegistrationSummary*summary){
 int rp=std::min(o.descriptors_per_star,nr-4),sp=std::min(o.descriptors_per_star,ns-4),rd=nr*rp,sd=ns*sp;
 thrust::device_vector<int>neighbors_r(std::size_t(nr)*(rp+3)),neighbors_s(std::size_t(ns)*(sp+3));
 {thrust::device_vector<fi_candidates::Neighbor>scratch(std::max(std::size_t(nr)*(nr-1),std::size_t(ns)*(ns-1)));
  WBPP_REGISTRATION_LAUNCH(fi_candidates::nearest,fi_candidates::nearest_r,((nr+127)/128,128),(reference,nr,rp+3,ptr(scratch),ptr(neighbors_r)));
  WBPP_REGISTRATION_LAUNCH(fi_candidates::nearest,fi_candidates::nearest_r,((ns+127)/128,128),(source,ns,sp+3,ptr(scratch),ptr(neighbors_s)));}
 thrust::device_vector<float>rdesc(std::size_t(rd)*6),sdesc(std::size_t(sd)*6);
 thrust::device_vector<int>ri(std::size_t(rd)*5),si(std::size_t(sd)*5),rs(rd),ss(sd),ro(rd),so(sd),counts(2);
 WBPP_REGISTRATION_LAUNCH(fi_candidates::polygons,fi_candidates::polygons_r,((rd+127)/128,128),(reference,nr,rp,rp+3,ptr(neighbors_r),ptr(rdesc),ptr(ri),ptr(rs)));
 WBPP_REGISTRATION_LAUNCH(fi_candidates::polygons,fi_candidates::polygons_r,((sd+127)/128,128),(source,ns,sp,sp+3,ptr(neighbors_s),ptr(sdesc),ptr(si),ptr(ss)));
 fi_candidates::descriptor_unique<<<1,1>>>(ptr(ri),rd,ptr(ro),ptr(counts));
 fi_candidates::descriptor_unique<<<1,1>>>(ptr(si),sd,ptr(so),ptr(counts)+1);
 thrust::device_vector<int>votes(std::size_t(nr)*ns),rb(nr),sb(ns),count(1);
 thrust::device_vector<fi_candidates::VoteRecord>records(std::size_t(nr)*ns);
 fi_candidates::vote<<<256,256>>>(ptr(rdesc),ptr(ri),ptr(ro),ptr(counts),ptr(sdesc),ptr(si),ptr(so),ptr(counts)+1,ns,ptr(votes),o.descriptor_tolerance);
 fi_candidates::finalize<<<1,1>>>(ptr(votes),nr,ns,ptr(records),ptr(rb),ptr(sb),pairs,ptr(count));
 int raw;checked(cudaMemcpy(&raw,ptr(count),sizeof(int),cudaMemcpyDeviceToHost));
 if(raw<6){failure<<<1,1>>>(summary,1,raw);checked(cudaGetLastError());checked(cudaDeviceSynchronize());return;}
 int n=std::max(raw,8);thrust::device_vector<double>p(std::size_t(n)*2),q(std::size_t(n)*2);
 gather<<<1,1>>>(reference,source,pairs,raw,n,ptr(p),ptr(q));
 fit(ptr(p),ptr(q),n,raw,o,seeds,workers,H,inverse,ids,residuals,summary);
}
