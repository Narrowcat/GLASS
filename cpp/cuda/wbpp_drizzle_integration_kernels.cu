// CUDA implementation of published Drizzle overlap geometry.
// Copyright (c) 2003-2024 Pleiades Astrophoto S.L. All Rights Reserved.
//
// Redistribution and use in both source and binary forms, with or without
// modification, is permitted provided that the following conditions are met:
//
// 1. All redistributions of source code must retain the above copyright
//    notice, this list of conditions and the following disclaimer.
//
// 2. All redistributions in binary form must reproduce the above copyright
//    notice, this list of conditions and the following disclaimer in the
//    documentation and/or other materials provided with the distribution.
//
// 3. Neither the names "PixInsight" and "Pleiades Astrophoto", nor the names
//    of their contributors, may be used to endorse or promote products derived
//    from this software without specific prior written permission. For written
//    permission, please contact info@pixinsight.com.
//
// 4. All products derived from this software, in any form whatsoever, must
//    reproduce the following acknowledgment in the end-user documentation
//    and/or other materials provided with the product:
//
//    "This product is based on software from the PixInsight project, developed
//    by Pleiades Astrophoto and its contributors (https://pixinsight.com/)."
//
//    Alternatively, if that is where third-party acknowledgments normally
//    appear, this acknowledgment must be reproduced in the product itself.
//
// THIS SOFTWARE IS PROVIDED BY PLEIADES ASTROPHOTO AND ITS CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
// TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
// PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL PLEIADES ASTROPHOTO OR ITS
// CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
// EXEMPLARY OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, BUSINESS
// INTERRUPTION; PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; AND LOSS OF USE,
// DATA OR PROFITS) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
// ----------------------------------------------------------------------------

#include "wbpp_drizzle_integration.hpp"
#include "wbpp_psf_sincos.cuh"
#include "wbpp_warp_grid_sample.cuh"
#include "wbpp_real.cuh"
#include <type_traits>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/extrema.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace {
struct P { double x, y; };
struct R { double x0, y0, x1, y1; };
struct Polygon { P p[32]; int n = 0; __device__ void add(P v) { if (n < 32) p[n++] = v; } };
__device__ bool inside(P p, R r) { return p.x>=r.x0 && p.x<=r.x1 && p.y>=r.y0 && p.y<=r.y1; }
__device__ bool inside(P p, const Polygon& q) {
  if(q.n<3) return false;
  bool s=(q.p[1].x-p.x)*(q.p[0].y-p.y)-(q.p[0].x-p.x)*(q.p[1].y-p.y)<0;
  for(int i=1;i<q.n;++i) {int j=(i+1)%q.n;
    if(((q.p[j].x-p.x)*(q.p[i].y-p.y)-(q.p[i].x-p.x)*(q.p[j].y-p.y)<0)!=s)return false;}
  return true;
}
__device__ bool clockwise(P a,P b,P c) {
  if(a.x>=c.x) {if(b.x<c.x)return true;} else if(b.x>=c.x)return false;
  double d=(a.x-c.x)*(b.y-c.y)-(b.x-c.x)*(a.y-c.y);
  if(d!=0)return d<0;
  double da=a.x-c.x,db=b.x-c.x;
  return da!=db ? fabs(da)<fabs(db) : fabs(a.y-c.y)<fabs(b.y-c.y);
}
__device__ void sort(Polygon& p,P c) {
  for(int i=1;i<p.n;++i) {P v=p.p[i];int j=i;while(j>0 && clockwise(v,p.p[j-1],c)){p.p[j]=p.p[j-1];--j;}p.p[j]=v;}
}
__device__ void sort(Polygon& p) {P c{0,0};for(int i=0;i<p.n;++i){c.x+=p.p[i].x;c.y+=p.p[i].y;}double inv=1.0/p.n;c.x*=inv;c.y*=inv;sort(p,c);}
__device__ double area(const Polygon& p) {double s=0;for(int i=0,j=p.n-1;i<p.n;j=i++)s=fma(p.p[j].x+p.p[i].x,p.p[j].y-p.p[i].y,s);return fabs(s)/2;}
__device__ void horizontal(Polygon& p,P a,P b,double x0,double y,double x1) {
  if(a.y==b.y || (a.y<=y && b.y<=y) || (a.y>y && b.y>y))return;
  if(((a.x==x0 || a.x==x1)&&a.y==y)||((b.x==x0 || b.x==x1)&&b.y==y))return;
  if(a.x==b.x){if(a.x>x0 && a.x<x1)p.add({a.x,y});}
  else {double m=(b.y-a.y)/(b.x-a.x);double x=fma(m,a.x,y-a.y)/m;if(x>x0 && x<x1)p.add({x,y});}
}
__device__ void vertical(Polygon& p,P a,P b,double x,double y0,double y1) {
  if(a.x==b.x || (a.x<=x && b.x<=x) || (a.x>x && b.x>x))return;
  if(((a.y==y0 || a.y==y1)&&a.x==x)||((b.y==y0 || b.y==y1)&&b.x==x))return;
  if(a.y==b.y){if(a.y>y0 && a.y<y1)p.add({x,a.y});}
  else {double m=(b.y-a.y)/(b.x-a.x);double y=fma(-m,a.x,fma(m,x,a.y));if(y>y0 && y<y1)p.add({x,y});}
}
__device__ Polygon intersection(const Polygon& q,R r) {
  Polygon p;
  for(int i=0;i<4;++i){P a=q.p[i],b=q.p[(i+1)%4];
    if(fmin(a.y,b.y)<r.y1 && fmax(a.y,b.y)>r.y0 && fmin(a.x,b.x)<r.x1 && fmax(a.x,b.x)>r.x0){
      horizontal(p,a,b,r.x0,r.y0,r.x1);horizontal(p,a,b,r.x0,r.y1,r.x1);
      vertical(p,a,b,r.x0,r.y0,r.y1);vertical(p,a,b,r.x1,r.y0,r.y1);}}
  for(int i=0;i<4;++i)if(inside(q.p[i],r))p.add(q.p[i]);
  P corners[4]={{r.x0,r.y0},{r.x0,r.y1},{r.x1,r.y0},{r.x1,r.y1}};
  for(int i=0;i<4;++i)if(inside(corners[i],q))p.add(corners[i]);
  if(p.n>3)sort(p);return p;
}
__device__ bool on_segment(P a,P b,P p,double dx,double dy) {
  bool xin=p.x<fmax(a.x,b.x) && p.x>fmin(a.x,b.x),yin=p.y<fmax(a.y,b.y) && p.y>fmin(a.y,b.y);
  if(fabs(dx)<1e-8)return yin;
  if(fabs(dy)<=1e-8)return xin;
  return xin && yin;
}
__device__ void circle_intersections(Polygon& p,P p1,P p2,P c,double r2) {
  P a{p1.x-c.x,p1.y-c.y},b{p2.x-c.x,p2.y-c.y};
  double dx=p2.x-p1.x,dy=p2.y-p1.y,dr2=fma(dx,dx,dy*dy),d=a.x*b.y-b.x*a.y;
  double disc=fma(r2,dr2,-(d*d));if(disc<=0)return;
  double sd=sqrt(disc),tx=dx*sd,inv=1/dr2,base=-d*dx;if(dy<0)tx=-tx;
  P v[2]={{fma(d,dy,tx)*inv,fma(sd,fabs(dy),base)*inv},{fma(d,dy,-tx)*inv,fma(-sd,fabs(dy),base)*inv}};
  for(int i=0;i<2;++i)if(on_segment(a,b,v[i],dx,dy))p.add({v[i].x+c.x,v[i].y+c.y});
}
__device__ double circular_area(const Polygon& q,P c,double r) {
  double r2=r*r;bool is[4];int n=0;
  for(int i=0;i<4;++i){double x=q.p[i].x-c.x,y=q.p[i].y-c.y;is[i]=fma(x,x,y*y)<=r2;n+=is[i];}
  if(n==4)return area(q);
  Polygon p;for(int i=0;i<4;++i)circle_intersections(p,q.p[i],q.p[(i+1)%4],c,r2);
  double result=0;if(p.n>1){sort(p,c);for(int i=1;i<p.n;i+=2){double x=p.p[i].x-p.p[i-1].x,y=p.p[i].y-p.p[i-1].y;
    double theta=2*asin(fmin(sqrt(fma(x,x,y*y))*(.5/r),1.0));result+=(theta-sin(theta))*(r2*.5);}}
  for(int i=0;i<4;++i)if(is[i])p.add(q.p[i]);
  if(p.n<3)return inside(c,q)?fma(3.14159265358979323846,r2,-result):0;
  sort(p);return result+area(p);
}
__device__ double kernel_area(const Polygon& q,R r,int kernel,int grid) {
  if(kernel==1)return circular_area(q,{(r.x0+r.x1)/2,(r.y0+r.y1)/2},(r.x1-r.x0)/2);
  Polygon p=intersection(q,r);if(p.n<3)return 0;if(kernel==0)return area(p);
  double drop=r.x1-r.x0,rad=drop/2,d=drop/grid,d2=d/2;
  double shape=kernel==2?2:(kernel==3?1:(kernel==4?1.5:kernel-2));
  double sigma=rad/pow(-shape*log(0.025),1/shape),rk=shape*pow(sigma,shape),s=0;
  for(int i=0;i<grid;++i){double x=i*d+d2;for(int j=0;j<grid;++j){double y=j*d+d2;
    if(inside({r.x0+x,r.y0+y},p)){double dx=x-rad,dy=y-rad;s+=exp(-pow(sqrt(dx*dx+dy*dy),shape)/rk)/(grid*grid);}}}
  return s;
}
__device__ P transform(const double* h,double x,double y) {
  double z=fma(h[6],x,fma(h[7],y,h[8])),inv=1/z;
  return {fma(h[0],x,fma(h[1],y,h[2]))*inv,fma(h[3],x,fma(h[4],y,h[5]))*inv};
}
// The angle index of the F64 expression rint(fmod(atan2(dy,dx),pi/2)*180/pi)
// (+90 if negative). A Float32 estimate decides it only when provably far
// from every boundary: atan2f is within 3 ulp (CUDA math, <=7.2e-7 rad on
// [-pi,pi]), Float32 inputs add at most 6e-8 rad and the Float32 wrap and
// degree arithmetic below 7e-6 deg, a total below 6e-5 deg. The estimate must clear the fmod wraps at |theta| of
// pi/2 and pi by 1e-5 rad and every half degree by 1e-3 deg; otherwise, or for
// inputs that Float32 would flush, the F64 expression is evaluated.
__device__ __forceinline__ int lut_angle(double dx,double dy){
  const float fx=float(dx),fy=float(dy),ax=fabsf(fx),ay=fabsf(fy);
  const bool representable=isfinite(fx) && isfinite(fy) && (dx==0 || ax>=1e-30f) && (dy==0 || ay>=1e-30f);
  if(representable){
    const float theta=atan2f(fy,fx),magnitude=fabsf(theta);
    if(fabsf(magnitude-1.57079637f)>1e-5f && 3.14159274f-magnitude>1e-5f){
      const float wrapped=magnitude<1.57079637f?theta:theta-copysignf(1.57079637f,theta);
      const float degrees=wrapped*57.2957795f,fraction=degrees-floorf(degrees);
      if(fabsf(fraction-.5f)>1e-3f){int ai=__float2int_rn(degrees);if(ai<0)ai+=90;return ai;}
    }
  }
  const double theta=fmod(atan2(dy,dx),1.57079632679489661923);
  int ai=__double2int_rn(theta*57.2957795130823208768);if(ai<0)ai+=90;
  return ai;
}
// Fast drizzle quantizes a drop to integer sub-pixel/angle/length indices.
struct LutIndex { int bx, by, ix, iy, angle, length; };
__device__ LutIndex lut_index(P center,P side,double lo,double extent,double length_scale){
  LutIndex k;
  k.bx=int(floor(center.x));k.by=int(floor(center.y));
  k.ix=int(floor((center.x-floor(center.x))*100));
  k.iy=int(floor((center.y-floor(center.y))*100));
  double dx=side.x-center.x,dy=side.y-center.y;
  k.angle=lut_angle(dx,dy);
  double length=2*sqrt(fma(dy,dy,dx*dx));
  k.length=__double2int_rn(fmax(0.0,fmin(length-lo,extent))*length_scale);
  return k;
}
// Selectable-precision form (glass_real, component "di"). Float32 and df64
// quantize the angle from a Float32 atan2 without the F64 fallback.
template<class Real>
__device__ LutIndex lut_index_r(Real cx,Real cy,Real sx,Real sy,Real lo,Real extent,Real length_scale){
  if constexpr(std::is_same<Real,double>::value)return lut_index(P{cx,cy},P{sx,sy},lo,extent,length_scale);
  else{
    using namespace glass_real;
    LutIndex k;
    const Real fx=floor_(cx),fy=floor_(cy);
    k.bx=to_int(fx);k.by=to_int(fy);
    k.ix=to_int(floor_((cx-fx)*Real(100.0)));
    k.iy=to_int(floor_((cy-fy)*Real(100.0)));
    const Real dx=sx-cx,dy=sy-cy;
    const float theta=fmodf(atan2f(to_float(dy),to_float(dx)),1.57079637f);
    int ai=__float2int_rn(theta*57.2957795f);if(ai<0)ai+=90;k.angle=ai;
    const Real length=Real(2.0)*sqrt_(fma_rn(dy,dy,dx*dx));
    k.length=to_int(rint_(max_(Real(0.0),min_(length-lo,extent))*length_scale));
    return k;
  }
}
// The quantized drop depends only on its four indices and the scale.
__device__ Polygon lut_shape(int ix,int iy,int ai,int li,double lo,double extent){
  double angle=-0.01745329251994329577;for(int i=0;i<=ai;++i)angle+=0.01745329251994329577;
  double step=extent*.1,l=lo-step;for(int i=0;i<=li;++i)l+=step;
  double cx=(ix+.5)*.01,cy=(iy+.5)*.01;
  double x=(cx-l*.5)-cx,y=(cy-l*.5)-cy;
  double s,c;glass_wbpp_psf_sincos(angle,s,c);
  Polygon q;P p{fma(-s,y,fma(c,x,cx)),fma(c,y,fma(s,x,cy))};q.add(p);
  for(int i=0;i<3;++i){double px=p.x-cx,py=p.y-cy;p={fma(px,6.123233995736766e-17,cx)-py,fma(py,6.123233995736766e-17,px+cy)};q.add(p);}
  return q;
}
__device__ Polygon lut_quad(P center,P side,double scale,int& bx,int& by){
  double lo=.9/scale,extent=1.1/scale-lo;
  LutIndex k=lut_index(center,side,lo,extent,10/extent);
  bx=k.bx;by=k.by;
  return lut_shape(k.ix,k.iy,k.angle,k.length,lo,extent);
}
__device__ R quad_bounds(const Polygon& q){
  R bounds{q.p[0].x,q.p[0].y,q.p[0].x,q.p[0].y};
  for(int i=1;i<4;++i){bounds.x0=fmin(bounds.x0,q.p[i].x);bounds.x1=fmax(bounds.x1,q.p[i].x);bounds.y0=fmin(bounds.y0,q.p[i].y);bounds.y1=fmax(bounds.y1,q.p[i].y);}
  bounds.x0-=1e-5;bounds.y0-=1e-5;bounds.x1+=1e-5;bounds.y1+=1e-5;
  return bounds;
}
// Overlap-area table for fast drizzle: every (ix,iy,angle,length) drop and
// each of its 3x3 candidate source pixels, evaluated once by the same F64
// geometry the per-pixel path uses. Layout after a four-double header
// (lo, extent, 10/extent, 0): [angle][length][iy][ix][candidate].
constexpr int kLutSub=101,kLutAngles=91,kLutLengths=11,kLutCandidates=9,kLutHeader=4;
constexpr std::size_t kLutQuads=std::size_t(kLutSub)*kLutSub*kLutAngles*kLutLengths;
__global__ void build_overlap_lut(double* lut,double scale,double shrink,int kernel,std::size_t first,std::size_t count){
  std::size_t local=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x,id=first+local;
  double lo=.9/scale,extent=1.1/scale-lo;
  if(id==0){lut[0]=lo;lut[1]=extent;lut[2]=10/extent;lut[3]=0;}
  if(local>=count || id>=kLutQuads)return;
  int ix=int(id%kLutSub);std::size_t t=id/kLutSub;
  int iy=int(t%kLutSub);t/=kLutSub;
  int li=int(t%kLutLengths);int ai=int(t/kLutLengths);
  Polygon q=lut_shape(ix,iy,ai,li,lo,extent);
  R bounds=quad_bounds(q);
  double d0=fma(-shrink,.5,.5),d1=1-d0;
  double* out=lut+kLutHeader+id*kLutCandidates;
  for(int a=-1;a<=1;++a)for(int b=-1;b<=1;++b){
    double rx=a,ry=b;R r{rx+d0,ry+d0,rx+d1,ry+d1};
    out[(a+1)*3+(b+1)]=(bounds.x0<r.x1 && bounds.x1>r.x0 && bounds.y0<r.y1 && bounds.y1>r.y0)?kernel_area(q,r,kernel,16):0.0;
  }
}
template<class Real>__device__ Real bspline(Real d){
  using namespace glass_real;const Real a=abs_(d);
  if(a<Real(1.0))return (Real(4.0)+a*a*(Real(3.0)*a-Real(6.0)))/Real(6.0);
  if(a<Real(2.0)){const Real b=Real(2.0)-a;return b*b*b/Real(6.0);}return Real(0.0);
}
template<class Real>__device__ Real surface(const double* g,int w,int h,Real x,Real y){
  using namespace glass_real;
  int bx=to_int(x),by=to_int(y);Real r(0.0);
  for(int dy=-1;dy<=2;++dy){int row=max(0,min(h-1,by+dy));Real v(0.0);
    for(int dx=-1;dx<=2;++dx){int col=bx==w-1&&dx==2?max(0,w-2):max(0,min(w-1,bx+dx));v+=Real(g[row*w+col])*bspline(x-Real(bx+dx));}
    r+=v*bspline(y-Real(by+dy));}return r;
}
template<class Real>
__global__ void accumulate(const float* source,const double* h,const double* vertices,const double* centers,const double* edges,
    const std::uint8_t* reject,const int* cfa,const double* norm,const double* la,const double* lb,
    float* output,float* weight,const double* overlap_lut,const double* ln_rows,int ln_first,int ln_count,
    WbppDrizzleConfig cfg) {
  using namespace glass_real;
  std::size_t idx=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  std::size_t opix=std::size_t(cfg.output_width)*cfg.output_height;
  std::size_t active=std::size_t(cfg.output_width)*(cfg.output_rows?cfg.output_rows:cfg.output_height);if(idx>=active)return;
  int ox=idx%cfg.output_width,local_y=idx/cfg.output_width,oy=local_y+cfg.output_origin_y;
  std::size_t output_index=std::size_t(oy)*cfg.output_width+ox;
  double pixel=1/cfg.scale,x0=ox*pixel,y0=oy*pixel,x1=x0+pixel,y1=y0+pixel;
  int qx=int(x0+1e-5),qy=int(y0+1e-5);std::size_t rp=std::size_t(cfg.reference_width)*cfg.reference_height;
  std::size_t ri=std::size_t(qy)*cfg.reference_width+qx,sp=std::size_t(cfg.source_width)*cfg.source_height;
  Polygon q;R bounds{};
  int fast_x=0,fast_y=0;
  // Fast mode with a table reads each candidate's precomputed overlap area;
  // otherwise the drop is built and clipped per pixel as before.
  const double* areas=nullptr;
  if(cfg.use_lut){
    P center,side;
    if(cfg.has_fast_mapping){center={centers[idx*2],centers[idx*2+1]};side={edges[idx*2],edges[idx*2+1]};}
    else {center=transform(h,fma(.5,pixel,x0-cfg.origin_x),fma(.5,pixel,y0-cfg.origin_y));
      side=transform(h,x1-cfg.origin_x,fma(.5,pixel,y0-cfg.origin_y));
      center.x+=cfg.origin_x;center.y+=cfg.origin_y;side.x+=cfg.origin_x;side.y+=cfg.origin_y;}
    if(overlap_lut && isfinite(center.x) && isfinite(center.y) && isfinite(side.x) && isfinite(side.y)){
      LutIndex k=lut_index_r(Real(center.x),Real(center.y),Real(side.x),Real(side.y),Real(overlap_lut[0]),Real(overlap_lut[1]),Real(overlap_lut[2]));
      if(k.ix>=0 && k.ix<kLutSub && k.iy>=0 && k.iy<kLutSub && k.angle>=0 && k.angle<kLutAngles && k.length>=0 && k.length<kLutLengths){
        fast_x=k.bx;fast_y=k.by;
        areas=overlap_lut+kLutHeader+(((std::size_t(k.angle)*kLutLengths+k.length)*kLutSub+k.iy)*kLutSub+k.ix)*kLutCandidates;
      }
    }
    if(!areas){q=lut_quad(center,side,cfg.scale,fast_x,fast_y);bounds=quad_bounds(q);}
  }else{
    P points[4]={{x0,y1},{x0,y0},{x1,y0},{x1,y1}};
    for(int i=0;i<4;++i){P p;
      if(cfg.has_vertices){int vx=ox+(i>=2),vy=local_y+(i==0 || i==3);std::size_t vi=cfg.has_quads?(idx*4+i)*2:(std::size_t(vy)*(cfg.output_width+1)+vx)*2;p={vertices[vi],vertices[vi+1]};}
      else {p=transform(h,points[i].x-cfg.origin_x,points[i].y-cfg.origin_y);p.x+=cfg.origin_x;p.y+=cfg.origin_y;}q.add(p);}
    bounds=quad_bounds(q);
  }
  double d0=cfg.use_lut?fma(-cfg.shrink,.5,.5):fmax(1e-8,(1-cfg.shrink)/2),d1=1-d0;
  // The monochrome LN surfaces depend on the reference pixel, not on the
  // overlapping source drop. Evaluate the identical F64 spline once; keep
  // each source sample's normalization and F32 accumulation in its old order.
  Real mono_a(0.0),mono_b(0.0);
  if(cfg.has_ln && cfg.channels==1){
    // Rows cached for this launch hold the same per-reference-pixel values.
    if(ln_rows && qy>=ln_first && qy<ln_first+ln_count && qx>=0 && qx<cfg.reference_width){
      std::size_t li=(std::size_t(qy-ln_first)*cfg.reference_width+qx)*2;mono_a=Real(ln_rows[li]);mono_b=Real(ln_rows[li+1]);
    }else{
      Real gx=(Real(double(cfg.ln_width))/Real(cfg.reference_width))*Real(qx),gy=(Real(double(cfg.ln_height))/Real(cfg.reference_height))*Real(qy);
      mono_a=surface(la,cfg.ln_width,cfg.ln_height,gx,gy);mono_b=surface(lb,cfg.ln_width,cfg.ln_height,gx,gy);
    }
  }
  // This thread owns its output pixel in every channel: keep the running F32
  // values in registers and apply the identical update sequence.
  float out_v[3],weight_v[3];bool touched[3]={false,false,false};
  int amin=cfg.use_lut?-1:max(0,int(bounds.y0)),amax=cfg.use_lut?1:min(cfg.source_height-1,int(bounds.y1));
  int bmin=cfg.use_lut?-1:max(0,int(bounds.x0)),bmax=cfg.use_lut?1:min(cfg.source_width-1,int(bounds.x1));
  for(int ai=amin;ai<=amax;++ai)for(int bi=bmin;bi<=bmax;++bi){
      int sx=cfg.use_lut?fast_x+ai:bi,sy=cfg.use_lut?fast_y+bi:ai;
      if(sx<0 || sx>=cfg.source_width || sy<0 || sy>=cfg.source_height)continue;
      double area_value;
      if(areas)area_value=areas[(ai+1)*3+(bi+1)];
      else{double rx=cfg.use_lut?ai:sx,ry=cfg.use_lut?bi:sy;
        R r{rx+d0,ry+d0,rx+d1,ry+d1};if(!(bounds.x0<r.x1 && bounds.x1>r.x0 && bounds.y0<r.y1 && bounds.y1>r.y0))continue;
        area_value=kernel_area(q,r,cfg.kernel,cfg.use_lut?16:cfg.grid_size);}
      if(area_value<= (cfg.use_lut?1e-16:0))continue;
      const Real a(area_value);
      #pragma unroll
      for(int c=0;c<3;++c){
        if(c>=cfg.channels)break;
        if(cfg.cfa_size && cfa[(sy%cfg.cfa_size)*cfg.cfa_size+sx%cfg.cfa_size]!=(cfg.cfa_channel<0?c:cfg.cfa_channel))continue;
        if(cfg.has_rejection && reject[c*rp+ri])continue;
        const Real value(__fsub_rn(source[(cfg.cfa_size?0:c)*sp+std::size_t(sy)*cfg.source_width+sx],float(norm[c*9+8])));if(!cfg.use_lut && abs_(value)<=Real(2.2204460492503131e-16))continue;
        Real normalized;
        if(cfg.has_ln){std::size_t gp=std::size_t(cfg.ln_width)*cfg.ln_height;Real gx=(Real(double(cfg.ln_width))/Real(cfg.reference_width))*Real(qx),gy=(Real(double(cfg.ln_height))/Real(cfg.reference_height))*Real(qy);
          Real av=cfg.channels==1?mono_a:surface(la+c*gp,cfg.ln_width,cfg.ln_height,gx,gy),bv=cfg.channels==1?mono_b:surface(lb+c*gp,cfg.ln_width,cfg.ln_height,gx,gy);
          normalized=((av*(value-Real(norm[c*9+4]))+bv)-Real(norm[c*9+5]))*Real(norm[c*9+6])+Real(norm[c*9+7]);
        }else normalized=fma_rn(value-Real(norm[c*9+1]),Real(norm[c*9+2]),Real(norm[c*9+3]));
        const Real wa=a*Real(norm[c*9]);
        if(!touched[c]){std::size_t oi=c*opix+output_index;out_v[c]=output[oi];weight_v[c]=weight[oi];touched[c]=true;}
        out_v[c]=to_float(fma_rn(wa,normalized,Real(out_v[c])));weight_v[c]=to_float(Real(weight_v[c])+wa);
      }
    }
  #pragma unroll
  for(int c=0;c<3;++c)if(c<cfg.channels && touched[c]){std::size_t oi=c*opix+output_index;output[oi]=out_v[c];weight[oi]=weight_v[c];}
}
// Mono LN surfaces for the reference rows one accumulate launch can touch.
template<class Real>
__global__ void ln_rows_fill(const double* la,const double* lb,double* rows,int first,int count,WbppDrizzleConfig cfg){
  using namespace glass_real;
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=std::size_t(count)*cfg.reference_width)return;
  int qx=int(i%cfg.reference_width),qy=first+int(i/cfg.reference_width);
  Real gx=(Real(double(cfg.ln_width))/Real(cfg.reference_width))*Real(qx),gy=(Real(double(cfg.ln_height))/Real(cfg.reference_height))*Real(qy);
  rows[i*2]=to_double(surface(la,cfg.ln_width,cfg.ln_height,gx,gy));rows[i*2+1]=to_double(surface(lb,cfg.ln_width,cfg.ln_height,gx,gy));
}
// Fast-mode TPS geometry in one pass: the reference center and right-edge
// queries, both grid channels and the origin offset, with the arithmetic of
// reference_coordinates, evaluate_points and offset_coordinates.
template<class Real>
__global__ void fast_geometry(const double* padded,double* centers,double* edges,int width,int origin,int rows,
    double scale,double origin_x,double origin_y,std::uint32_t* invalid,WbppCoordinateGrid grid){
  using namespace glass_real;
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i>=std::size_t(width)*rows)return;
  int ox=int(i%width),oy=origin+int(i/width);
  const Real ax(origin_x),ay(origin_y);
  Real pixel=Real(1.0)/Real(scale),x0=Real(ox)*pixel,y0=Real(oy)*pixel,x1=x0+pixel;
  Real qy=fma_rn(Real(.5),pixel,y0-ay),cx,cy,ex,ey;
  glass_warp_grid::grid_sample_xy_r(padded,fma_rn(Real(.5),pixel,x0-ax),qy,invalid,grid,cx,cy);
  glass_warp_grid::grid_sample_xy_r(padded,x1-ax,qy,invalid,grid,ex,ey);
  centers[i*2]=to_double(cx+ax);centers[i*2+1]=to_double(cy+ay);edges[i*2]=to_double(ex+ax);edges[i*2+1]=to_double(ey+ay);
}
__global__ void finish(float* out,float* weight,std::size_t n,double shrink,double wm) {
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;
  double invs2=1.0/double(float(float(shrink)*float(shrink)));
  double ws=double(weight[i])*invs2;if(ws!=0)out[i]=float(double(out[i])/ws);
  weight[i]=wm>0?weight[i]*(1.0f/float(wm)):0;
}
__global__ void range(float* out,std::size_t n,float lo,float hi,bool trunc) {
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=n)return;
  if(trunc)out[i]=fminf(1,fmaxf(0,out[i]));
  else if(lo<0){if(hi==lo)out[i]=fminf(1,fmaxf(0,lo));else out[i]=float(double(__fsub_rn(out[i],lo))*(1/(double(hi)-lo)));}
  else out[i]=__fdiv_rn(out[i],hi);
}
void check(cudaError_t status){if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));}
__global__ void offset_coordinates(double* xy,std::size_t count,double ox,double oy){
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=count)return;
  xy[i*2]+=ox;xy[i*2+1]+=oy;
}
__global__ void reference_coordinates(double* xy,int width,int first_row,int rows,
    double scale,double origin_x,double origin_y,int kind){
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  int per_pixel=kind==0?4:1;
  if(i>=std::size_t(width)*rows*per_pixel)return;
  std::size_t pixel_index=i/per_pixel;int corner=i%per_pixel;
  int ox=pixel_index%width,oy=first_row+pixel_index/width;
  double pixel=1/scale,x0=ox*pixel,y0=oy*pixel,x1=x0+pixel,y1=y0+pixel;
  if(kind==0){xy[i*2]=(corner>=2?x1:x0)-origin_x;xy[i*2+1]=(corner==0||corner==3?y1:y0)-origin_y;}
  else{xy[i*2]=kind==2?x1-origin_x:fma(.5,pixel,x0-origin_x);xy[i*2+1]=fma(.5,pixel,y0-origin_y);}
}
template<class T>__global__ void validate_samples(const T* x,std::size_t n,std::uint32_t* invalid){
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<n && !isfinite(x[i]))atomicOr(invalid,1U);
}
__global__ void promote_f32(const float* source,double* destination,std::size_t count){
  std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(i<count)destination[i]=double(source[i]);
}
}
void glass_wbpp_drizzle_promote_f32(const float* source,double* destination,std::size_t count){
  if(count)promote_f32<<<unsigned((count+255)/256),256>>>(source,destination,count);check(cudaGetLastError());
}
void glass_wbpp_drizzle_reference_coordinates(double* coordinates,int width,int origin_y,int rows,
    double scale,double origin_x,double origin_y_alignment,int kind){
  std::size_t n=std::size_t(width)*rows*(kind==0?4:1);
  reference_coordinates<<<unsigned((n+255)/256),256>>>(coordinates,width,origin_y,rows,scale,origin_x,origin_y_alignment,kind);check(cudaGetLastError());
}
void glass_wbpp_drizzle_validate_device(const void* samples,std::size_t n,bool fp64,std::uint32_t* invalid){
  if(n){if(fp64)validate_samples<<<unsigned((n+255)/256),256>>>(static_cast<const double*>(samples),n,invalid);
        else validate_samples<<<unsigned((n+255)/256),256>>>(static_cast<const float*>(samples),n,invalid);check(cudaGetLastError());}
}
void glass_wbpp_drizzle_offset_coordinates(double* coordinates,std::size_t count,double offset_x,double offset_y){
  if(count)offset_coordinates<<<unsigned((count+255)/256),256>>>(coordinates,count,offset_x,offset_y);check(cudaGetLastError());
}
void glass_wbpp_drizzle_accumulate(const float* source,const double* matrix,const double* vertices,const double* centers,const double* edges,
 const std::uint8_t* rejection,const int* cfa,const double* normalization,const double* local_a,const double* local_b,
 float* output,float* weights,WbppDrizzleConfig config,WbppDrizzleAcceleration acceleration){
  int rows=config.output_rows?config.output_rows:config.output_height;
  std::size_t n=std::size_t(config.output_width)*rows;
  int ln_first=0,ln_count=0;
  if(acceleration.ln_rows && config.has_ln && config.channels==1 && local_a && local_b){
    // One-row margins; the kernel re-evaluates any reference row outside.
    double pixel=1/config.scale;
    int first=std::max(0,int(config.output_origin_y*pixel+1e-5)-1);
    int last=std::min(config.reference_height-1,int((config.output_origin_y+rows-1)*pixel+1e-5)+1);
    if(last>=first && std::size_t(last-first+1)*config.reference_width*2<=acceleration.ln_rows_elements){
      ln_first=first;ln_count=last-first+1;
      std::size_t cells=std::size_t(ln_count)*config.reference_width;
      glass_real::dispatch(glass_real::Component::di,[&](auto tag){using Real=decltype(tag);
        ln_rows_fill<Real><<<unsigned((cells+255)/256),256>>>(local_a,local_b,acceleration.ln_rows,ln_first,ln_count,config);});
      check(cudaGetLastError());
    }
  }
  glass_real::dispatch(glass_real::Component::di,[&](auto tag){using Real=decltype(tag);
    accumulate<Real><<<unsigned((n+127)/128),128>>>(source,matrix,vertices,centers,edges,rejection,cfa,normalization,local_a,local_b,output,weights,
      config.use_lut?acceleration.overlap_lut:nullptr,ln_count?acceleration.ln_rows:nullptr,ln_first,ln_count,config);});
  check(cudaGetLastError());
}
void glass_wbpp_drizzle_fast_geometry(const double* padded,double* centers,double* edges,int width,int origin,int rows,
    double scale,double origin_x,double origin_y,std::uint32_t* invalid,const WbppCoordinateGrid& grid){
  std::size_t n=std::size_t(width)*rows;
  if(n)glass_real::dispatch(glass_real::Component::di,[&](auto tag){using Real=decltype(tag);
    fast_geometry<Real><<<unsigned((n+127)/128),128>>>(padded,centers,edges,width,origin,rows,scale,origin_x,origin_y,invalid,grid);});
  check(cudaGetLastError());
}
std::size_t glass_wbpp_drizzle_ln_rows_elements(const WbppDrizzleConfig& config){
  if(!(config.has_ln && config.channels==1) || !(config.scale>0))return 0;
  int rows=config.output_rows?config.output_rows:config.output_height;
  return std::size_t(2)*config.reference_width*(std::size_t(rows/config.scale)+4);
}
std::size_t glass_wbpp_drizzle_overlap_lut_elements(){
  return kLutHeader+kLutQuads*kLutCandidates;
}
void glass_wbpp_drizzle_build_overlap_lut(double* lut,double scale,double shrink,int kernel){
  // One launch per angle keeps each launch short (smooth kernels evaluate a
  // 16x16 sample grid per candidate) on display GPUs with a watchdog.
  std::size_t per_angle=kLutQuads/kLutAngles;
  for(int angle=0;angle<kLutAngles;++angle){
    build_overlap_lut<<<unsigned((per_angle+127)/128),128>>>(lut,scale,shrink,kernel,std::size_t(angle)*per_angle,per_angle);
    check(cudaGetLastError());
  }
}
void glass_wbpp_drizzle_finalize(float* output,float* weights,std::size_t count,double shrink,bool truncate){
  thrust::device_ptr<float> w(weights),r(output);float wm=*thrust::max_element(w,w+count);
  finish<<<unsigned((count+255)/256),256>>>(output,weights,count,shrink,wm);check(cudaGetLastError());
  auto pair=thrust::minmax_element(r,r+count);float lo=*pair.first,hi=*pair.second;
  if(lo<0 || hi>1)range<<<unsigned((count+255)/256),256>>>(output,count,lo,hi,truncate);check(cudaGetLastError());
}

// Host-only audit uses the same selection singleton as CUDA dispatch.
std::string glass_wbpp_precision_summary(){return glass_real::summary();}
