// Independent reconstruction of the audited UCRT FMA atan2 arithmetic.
// Production CUDA has no native-library dependency. Explicit __fma_rn calls
// preserve the native contraction sites; compile other operations with
// --fmad=false. Tables are reproducible through the companion Decimal tool.
// Includes signed zero, infinities, NaN quieting, and finite subnormal handling.
#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define GLASS_PSF_ATAN_DEVICE __device__ __forceinline__
#define GLASS_PSF_ATAN_TABLE static __device__ const
#else
#include <cstring>
#include <cmath>
#define GLASS_PSF_ATAN_DEVICE inline
#define GLASS_PSF_ATAN_TABLE static const
#endif
namespace glass_wbpp_psf_atan_math {
GLASS_PSF_ATAN_DEVICE uint64_t bits(double a) {
#if defined(__CUDACC__)
 return (uint64_t)__double_as_longlong(a);
#else
 uint64_t v;std::memcpy(&v,&a,8);return v;
#endif
}
GLASS_PSF_ATAN_DEVICE double val(uint64_t a) {
#if defined(__CUDACC__)
 return __longlong_as_double((long long)a);
#else
 double v;std::memcpy(&v,&a,8);return v;
#endif
}
GLASS_PSF_ATAN_DEVICE double fm(double a,double b,double c) {
#if defined(__CUDACC__)
 return __fma_rn(a,b,c);
#else
 return std::fma(a,b,c);
#endif
}
#include "wbpp_psf_atan2_tables.cuh"
GLASS_PSF_ATAN_DEVICE double atan2(double y,double x) {
 const uint64_t sign=0x8000000000000000ULL,mask=0x7fffffffffffffffULL,inf=0x7ff0000000000000ULL;
 uint64_t uy=bits(y),ux=bits(x),ay=uy&mask,ax=ux&mask,sy=uy&sign;
 if(ax>inf)return val(ux|0x8000000000000ULL);
 if(ay>inf)return val(uy|0x8000000000000ULL);
 if(ay==0)return (ux&sign)?val(bits(0x1.921fb54442d18p1)|sy):y;
 if(ax==0)return val(bits(0x1.921fb54442d18p0)|sy);
 int ey=int(ay>>52),ex=int(ax>>52),diff=ey-ex;
 if(ex<1021&&ey<1021){
  if(ex==0)x=val(ux|0x4010000000000000ULL)+((ux&sign)?4.:-4.);
  else x=val(ux+0x4000000000000000ULL);
  if(ey==0)y=val(uy|0x4010000000000000ULL)+((uy&sign)?4.:-4.);
  else y=val(uy+0x4000000000000000ULL);
  diff=int((bits(y)>>52)&2047)-int((bits(x)>>52)&2047);
 }
 if(diff>56)return val(bits(0x1.921fb54442d18p0)|sy);
 if(diff < -28 && !(ux&sign)){
  if(diff < -1074)return val(sy);
  if(diff < -1022){
   double z=(0x1p100*y)/x;
   uint64_t u=bits(z),a=u&mask,sg=u&sign;
   int e=int(a>>52);uint64_t out;
   if(e>100)out=((uint64_t)(e-100)<<52)|(a&0xfffffffffffffULL);
   else{
    a=(a&0x1fffffffffffffULL)|0x10000000000000ULL;
    if(101-e>54)out=0;
    else{a>>=(100-e);out=(a>>1)+(a&1);}
   }
   return val(out|sg);
  }
  return y/x;
 }
 if(diff < -56 && (ux&sign))return val(bits(0x1.921fb54442d18p1)|sy);
 if(ay==inf&&ax==inf)return val(bits((ux&sign)?0x1.2d97c7f3321d2p1:0x1.921fb54442d18p-1)|sy);
 double a=val(bits(y)&mask),b=val(bits(x)&mask);
 bool swap=a>b;double hi=swap?a:b,lo=swap?b:a,q=lo/hi,head=0,tail=q;
 if(q>0.0625){
  int index=(int)fm(256.,q,.5);
  head=atan_knots[index-16][0];q=index*0.00390625;
  int e=1023-int((bits(hi)>>52)&2047),e0=e/2,e1=e-e0;
  double s0=val((uint64_t)(e0+1023)<<52),s1=val((uint64_t)(e1+1023)<<52);
  hi=(hi*s0)*s1;lo=(lo*s0)*s1;
  double h=val(bits(hi)&0xfffffffff8000000ULL);
  double r=fm(-h,q,lo);r=fm(-q,hi-h,r);
  double d=r/fm(lo,q,hi);tail=d+atan_knots[index-16][1];
  double d2=d*d;
  double p=fm(-0x1.99992b9802d7dp-3,d2,0x1.5555555550877p-2);
  p=p*d2;tail=fm(-d,p,tail);
 }else if(q>=1e-8){
  double q2=q*q,h=val(bits(hi)&0xffffffff00000000ULL),qh=val(bits(q)&0xffffffff00000000ULL);
  double r=fm(-h,qh,lo);r=fm(-qh,hi-h,r);r=fm(-hi,q-qh,r);
  double p=fm(-0x1.70c3192d751c2p-4,q2,0x1.c718839b8c4ebp-4);
  p=fm(-p,q2,0x1.2492482bd6be1p-3);
  p=fm(-p,q2,0x1.99999999643a3p-3);
  p=fm(-p,q2,0x1.5555555555538p-2);
  tail=q+fm(-(q2*q),p,r/hi);
 }
 if(swap){head=0x1.921fb54442d18p0-head;tail=0x1.1a62633145c07p-54-tail;}
 if(ux&sign){head=0x1.921fb50000000p1-head;tail=0x1.110b4611a6263p-25-tail;}
 return val(bits(head+tail)^sy);
}
}
GLASS_PSF_ATAN_DEVICE double glass_wbpp_psf_atan2(double y,double x){return glass_wbpp_psf_atan_math::atan2(y,x);}
#undef GLASS_PSF_ATAN_DEVICE
#undef GLASS_PSF_ATAN_TABLE


