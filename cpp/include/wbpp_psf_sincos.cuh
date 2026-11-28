// Independent reconstruction of the MSVC merged sine/cosine arithmetic used
// by the audited native PSF compiler. Finite binary64 inputs are supported.
// IMPORTANT: cos lane is sin(round64(abs(x)+pi/2)), deliberately preserving
// the native large-angle rounding. It is not interchangeable with std::cos.
// CUDA translation unit must be compiled with --fmad=false (no contraction).
#pragma once
#include <cstdint>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#define GLASS_PSF_SC_DEVICE __device__ __forceinline__
#define GLASS_PSF_SC_TABLE static __device__ const
#else
#include <cstring>
#define GLASS_PSF_SC_DEVICE inline
#define GLASS_PSF_SC_TABLE static const
#endif
namespace glass_wbpp_psf_math {
GLASS_PSF_SC_DEVICE uint64_t bits(double a) {
#if defined(__CUDACC__)
return (uint64_t)__double_as_longlong(a);
#else
uint64_t v;std::memcpy(&v,&a,8);return v;
#endif
}
GLASS_PSF_SC_DEVICE double val(uint64_t a) {
#if defined(__CUDACC__)
return __longlong_as_double((long long)a);
#else
double v;std::memcpy(&v,&a,8);return v;
#endif
}
#include "wbpp_psf_sincos_tables.cuh"
GLASS_PSF_SC_DEVICE double independent_sin(double input){
 const uint64_t sign=bits(input)&0x8000000000000000ULL;
 double x=val(bits(input)&0x7fffffffffffffffULL);
 if(x<=0x1p24){
  double n=x*0x1.45f306dc9c883p-2+0x1.8p52;
  uint64_t odd=(bits(n)<<63)^sign;
  n=n-0x1.8p52;
  double y=x-0x1.921fb40000000p1*n;
  y=y-0x1.4442d00000000p-23*n;
  y=y-0x1.8469880000000p-47*n;
  y=y-0x1.8cc51701b839ap-71*n;
  double y2=y*y; y=val(bits(y)^odd);
  double p=-0x1.9f1517e9f65f0p-41*y2+0x1.60e6bee01d83ep-33;
  p=p*y2-0x1.ae6355aaa4a53p-26;
  p=p*y2+0x1.71de3806add1ap-19;
  p=p*y2-0x1.a01a019a659ddp-13;
  p=p*y2+0x1.111111110a573p-7;
  p=p*y2-0x1.55555555554a8p-3;
  return y+(y2*p)*y;
 }
 if(((bits(x)>>52)&2047)==2047)return input-input;
 const uint64_t mask=0xffffffffULL;
 const uint64_t* t=reduction[((bits(x)>>52)&2047)-1047];
 uint64_t a=bits(x)&mask,b=((bits(x)&0xfffffffffffffULL)|0x10000000000000ULL)>>32;
 uint64_t r0=b*(t[2]>>32),r5=(a*(t[2]>>32))>>32;
 uint64_t r12=(b*(t[2]&mask))>>32,r8=a*(t[1]&mask),r10=b*(t[1]&mask);
 r0+=r5;
 uint64_t r9=a*(t[1]>>32),r7=(r8&mask)+r0,r11=b*(t[1]>>32);
 r12+=r7; r10+=r8>>32;
 uint64_t r15=a*(t[0]&mask),r4=b*(t[0]&mask);
 r5=(r9&mask)+r10; r0=r12>>32; r0+=r5; r11+=r9>>32;
 uint64_t r3=a*(t[0]>>32);r8=(r15&mask)+r11;
 r10=(r0>>32)+r8;r4+=r15>>32;r3=(r3&mask)+r4;
 r7=((r10>>32)+r3)<<32;r7+=r10&mask;
 r0=(r0<<32)+(r12&mask);
 double d4=val((r7>>12)|0x3ff0000000000000ULL);
 double d6=0x1.8p43+d4;
 double d12=d6-0x1.8p43;
 double d3=val(((r7&4095)<<40)|(r0>>24)|0x3cb0000000000000ULL)-0x1p-52;
 double d5=val(((r0&0xffffff)<<28)|0x3970000000000000ULL)-0x1p-104;
 d4=d4-d12;
 double d0=d4+d3;d4=d4-d0;d3=d3+d4;d5=d5+d3;
 double d7=val(bits(d0)&0xfffffffff8000000ULL);
 d0=d0-d7;
 d5=d5*0x1.921fb54442d18p2;
 double d15=0x1.921fb54000000p2;
 d4=0x1.10b4611a62633p-28;
 double d8=d15*d7;d15=d15*d0;d7=d7*d4;d4=d4*d0;
 d15=d15+d7;d5=d5+d4;d15=d15+d5;
 unsigned idx=bits(d6)&511;
 double d9=d15+d8;d8=d8-d9;d15=d15+d8;
 d3=d9;d4=d15;
 const double* z=phase[idx];
 d5=z[0];d12=z[1];d7=d3*d12;d0=z[2];double d10=d0+d7;
 d6=d0-d10;d7=d7+d6;d6=d3*d3;double d11=d3*d5;
 d5=d5+d12;double d1=d10+d11;
 double d13=0x1.1110fabb3551cp-7*d6;
 d10=d10-d1;d13=d13-0x1.5555555554448p-3;
 d11=d11+d10;d13=d13*d6;d7=d7+d11;d13=d13*d3;
 d3=d3*d0;d13=d13*d5;d5=d5-d3;d7=d7+d13;d4=d4*d5;
 d12=-0x1.6c16ab163b2d7p-10*d6;
 d12=d12+0x1.5555555554ccfp-5;d12=d12*d6;d12=d12-0.5;
 d6=d6*d12;d6=d6*d0;d7=d7+d6;d3=z[3]+d4;d7=d7+d3;d1=d1+d7;
 return val(bits(d1)^sign);
}
GLASS_PSF_SC_DEVICE void sincos(double x,double* s,double* c){
 double a=val(bits(x)&0x7fffffffffffffffULL);
 if(a<0x1p-27){*s=x;*c=1.-(a*a)*.5;return;}
 *s=independent_sin(x);*c=independent_sin(a+0x1.921fb54442d18p0);
}

} // namespace glass_wbpp_psf_math
GLASS_PSF_SC_DEVICE void glass_wbpp_psf_sincos(double angle,double& sine,double& cosine) {
  glass_wbpp_psf_math::sincos(angle,&sine,&cosine);
}
#undef GLASS_PSF_SC_DEVICE
#undef GLASS_PSF_SC_TABLE
