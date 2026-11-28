// Independently implemented CUDA; native DLLs are development oracles only.
#pragma once
#include "wbpp_registration_precision.cuh"
#include "wbpp_registration_distortion_model.cuh"
#include "wbpp_registration_outer_device.cuh"
#include <vector>
namespace native_distortion_outer {
struct Iteration {int matches,retained;double score,threshold;};
struct DistortionResult {
 int status=0,count=0,tolerance=0;bool converged=false;
 wbpp_distortion::OwnedSpline x,y,inverse_x,inverse_y;
 double H[9],inverseH[9];std::vector<Iteration>iterations;
};
__global__ void residual_fields(const double*node,const double*reference,int n,double*x,double*y,double*zx,double*zy){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;double xx=node[2*i],yy=node[2*i+1];x[i]=xx;y[i]=yy;zx[i]=xx-reference[2*i];zy[i]=yy-reference[2*i+1];}
// Selectable registration geometry; preserve the original FP64 route.
template<class Real>
__global__ void residual_fields_r(reg_real::ConstBuffer<Real> node,reg_real::ConstBuffer<Real> reference,int n,reg_real::Buffer<Real> x,reg_real::Buffer<Real> y,reg_real::Buffer<Real> zx,reg_real::Buffer<Real> zy){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;reg_real::Scalar<Real> xx=node[2*i],yy=node[2*i+1];x[i]=xx;y[i]=yy;zx[i]=xx-reference[2*i];zy[i]=yy-reference[2*i+1];}

__global__ void apply_residual_splines(wbpp_distortion::SplineView sx,wbpp_distortion::SplineView sy,const double*xy,int n,double*out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;double x=xy[2*i],y=xy[2*i+1];out[2*i]=x-wbpp_distortion::evaluate(sx,x,y);out[2*i+1]=y-wbpp_distortion::evaluate(sy,x,y);}
// Selectable registration geometry; preserve the original FP64 route.
template<class Real>
__global__ void apply_residual_splines_r(wbpp_distortion::SplineView sx,wbpp_distortion::SplineView sy,reg_real::ConstBuffer<Real> xy,int n,reg_real::Buffer<Real> out){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;reg_real::Scalar<Real> x=xy[2*i],y=xy[2*i+1];out[2*i]=x-wbpp_distortion::evaluate_r<Real>(sx,x,y);out[2*i+1]=y-wbpp_distortion::evaluate_r<Real>(sy,x,y);}

inline DistortionResult solve_distortion(const double*reference,int nr,const double*source,int ns,const double*bounds,const double*H,int*best_pairs,int maxpoints=4000,float smooth=.005f){
 DistortionResult out;
 WbppMeasurementVector<double>working(ns*2),next(ns*2),p(ns*2),q(ns*2),qx(ns*2),correction(9),inverse(9),global_inverse(9),errors(ns),score(1),ratios(ns),sorted(ns),distances(ns),threshold(1),x(ns),y(ns),zx(ns),zy(ns);
 WbppMeasurementVector<int>order(nr),scratch(nr),ok(1),matched(ns),pairs(ns*2),count(1),tol(1);
 inverse_matrix<<<1,1>>>(H,ptr(global_inverse),ptr(ok));int status;wbpp_registration_copy(&status,ptr(ok),4,cudaMemcpyDeviceToHost);if(!status){out.status=10;return out;}
 wbpp_registration_copy(out.H,H,72,cudaMemcpyDeviceToHost);wbpp_registration_copy(out.inverseH,ptr(global_inverse),72,cudaMemcpyDeviceToHost);
 matching_tolerance<<<1,1>>>(bounds,ns,1.f,ptr(tol));wbpp_registration_copy(&out.tolerance,ptr(tol),4,cudaMemcpyDeviceToHost);
 reference_order<<<1,1>>>(reference,nr,ptr(order),ptr(scratch),ptr(ok));wbpp_registration_copy(&status,ptr(ok),4,cudaMemcpyDeviceToHost);if(!status){out.status=11;return out;}
 WBPP_REGISTRATION_LAUNCH(transform_points,transform_points_r,((ns+127)/128,128),(ptr(global_inverse),source,ns,ptr(working)));
 int older=0,last=0,stagnant=0;double best_score=std::numeric_limits<double>::infinity();
 for(int it=1;it<=20;++it){
  WBPP_REGISTRATION_LAUNCH(nearest_matches,nearest_matches_r,((ns+127)/128,128),(reference,nr,ptr(order),ptr(working),ns,out.tolerance,ptr(matched)));
  compact_matches<<<1,kMatchBlockThreads>>>(ptr(matched),ns,ptr(pairs),ptr(count));int n;wbpp_registration_copy(&n,ptr(count),4,cudaMemcpyDeviceToHost);if(n<8){out.status=12;return out;}
  int raw=n;WBPP_REGISTRATION_LAUNCH(outlier_ratios,outlier_ratios_r,((n+127)/128,128),(reference,nr,ptr(working),ptr(pairs),ptr(count),160,ptr(ratios)));
  glass_real::dispatch(glass_real::Component::registration,[&](auto tag){
   using Real=decltype(tag);
   // errors is idle here; direct_homography overwrites residuals before reading.
   if constexpr(std::is_same<Real,double>::value)filter_matches<<<1,kMatchBlockThreads>>>(ptr(pairs),ptr(count),ptr(ratios),4.,5.,ptr(sorted),ptr(distances),ptr(threshold),ptr(errors));
   else filter_matches_r<Real><<<1,1>>>(ptr(pairs),ptr(count),ptr(ratios),4.,5.,ptr(sorted),ptr(distances),ptr(threshold));
  });wbpp_registration_copy(&n,ptr(count),4,cudaMemcpyDeviceToHost);if(n<3){out.status=13;return out;}
  fitting_points<<<(n+127)/128,128>>>(reference,ptr(working),ptr(pairs),ptr(count),ptr(p),ptr(q));
  glass_wbpp_direct_homography(ptr(p),ptr(q),n,ptr(correction),ptr(inverse),ptr(errors),ptr(ok));wbpp_registration_copy(&status,ptr(ok),4,cudaMemcpyDeviceToHost);if(!status){out.status=14;return out;}
  WBPP_REGISTRATION_LAUNCH(correction_score,correction_score_r,(1,1),(ptr(correction),ptr(score)));double value,limit;wbpp_registration_copy(&value,ptr(score),8,cudaMemcpyDeviceToHost);wbpp_registration_copy(&limit,ptr(threshold),8,cudaMemcpyDeviceToHost);out.iterations.push_back({raw,n,value,limit});
  if(n>out.count||(n==out.count&&value<best_score)){out.count=n;best_score=value;stagnant=0;wbpp_registration_copy(best_pairs,ptr(pairs),n*8,cudaMemcpyDeviceToDevice);}else ++stagnant;
  out.converged=(it>1&&std::abs(older-last)<2&&std::abs(last-n)<2)||stagnant>4;if(out.converged||it==20)break;
  WBPP_REGISTRATION_LAUNCH(transform_points,transform_points_r,((ns+127)/128,128),(ptr(inverse),ptr(working),ns,ptr(next)));
  WBPP_REGISTRATION_LAUNCH(transform_points,transform_points_r,((n+127)/128,128),(ptr(inverse),ptr(q),n,ptr(qx)));
  WBPP_REGISTRATION_LAUNCH(residual_fields,residual_fields_r,((n+127)/128,128),(ptr(qx),ptr(p),n,ptr(x),ptr(y),ptr(zx),ptr(zy)));
  wbpp_distortion::OwnedSpline sx,sy;
  auto built=wbpp_distortion::build_spline_pair_from_device(ptr(x),ptr(y),ptr(zx),ptr(zy),n,smooth,.2f,maxpoints,sx,sy);
  if(built.x.status){out.status=100+built.x.status;return out;}
  if(built.y.status){out.status=200+built.y.status;return out;}
  WBPP_REGISTRATION_LAUNCH(apply_residual_splines,apply_residual_splines_r,((ns+127)/128,128),(sx.view(),sy.view(),ptr(next),ns,ptr(working)));checked(cudaGetLastError());checked(wbpp_registration_synchronize());
  if(n>=last){if(it>1)older=last;last=n;}
 }
 int n=out.count;wbpp_registration_copy(ptr(count),&n,4,cudaMemcpyHostToDevice);fitting_points<<<(n+127)/128,128>>>(reference,source,best_pairs,ptr(count),ptr(p),ptr(q));
 wbpp_distortion::HomographyValue global{},back{};std::copy(out.H,out.H+9,global.h);std::copy(out.inverseH,out.inverseH+9,back.h);
 WBPP_REGISTRATION_LAUNCH(wbpp_distortion::point_residuals,wbpp_distortion::point_residuals_r,((n+127)/128,128),(ptr(p),ptr(q),n,global,ptr(x),ptr(y),ptr(zx),ptr(zy)));
 auto built=wbpp_distortion::build_spline_pair_from_device(ptr(x),ptr(y),ptr(zx),ptr(zy),n,smooth,.1f,maxpoints,out.x,out.y);if(built.x.status){out.status=300+built.x.status;return out;}if(built.y.status){out.status=400+built.y.status;return out;}
 WBPP_REGISTRATION_LAUNCH(wbpp_distortion::point_residuals,wbpp_distortion::point_residuals_r,((n+127)/128,128),(ptr(q),ptr(p),n,back,ptr(x),ptr(y),ptr(zx),ptr(zy)));
 built=wbpp_distortion::build_spline_pair_from_device(ptr(x),ptr(y),ptr(zx),ptr(zy),n,smooth,.1f,maxpoints,out.inverse_x,out.inverse_y);if(built.x.status){out.status=500+built.x.status;return out;}if(built.y.status){out.status=600+built.y.status;return out;}
 return out;
}
}
