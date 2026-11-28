#pragma once
#include "wbpp_psf_atan2.cuh"

namespace wbpp_polygon_math {
// Native CRT helper0x5a1f30 uses packed sine(x,abs(x)+pi/2), not cos(x).
// Its tiny-angle branch returns x and 1-x*x/2 directly.
// Descriptor angles are bounded by 9*pi/4; both lanes stay below 9 radians.
// This is the already-audited PSF merged-sine polynomial's |x|<=2^24 branch.
static __device__ __forceinline__ double polygon_sin_bounded(double input){
  unsigned long long sign=(unsigned long long)__double_as_longlong(input)&0x8000000000000000ULL;
  double x=fabs(input),n=x*0x1.45f306dc9c883p-2+0x1.8p52;
  unsigned long long odd=((unsigned long long)__double_as_longlong(n)<<63)^sign;
  n=n-0x1.8p52;
  double y=x-0x1.921fb40000000p1*n;
  y=y-0x1.4442d00000000p-23*n;y=y-0x1.8469880000000p-47*n;y=y-0x1.8cc51701b839ap-71*n;
  double y2=y*y;y=__longlong_as_double(__double_as_longlong(y)^odd);
  double p=-0x1.9f1517e9f65f0p-41*y2+0x1.60e6bee01d83ep-33;
  p=p*y2-0x1.ae6355aaa4a53p-26;p=p*y2+0x1.71de3806add1ap-19;
  p=p*y2-0x1.a01a019a659ddp-13;p=p*y2+0x1.111111110a573p-7;
  p=p*y2-0x1.55555555554a8p-3;return y+(y2*p)*y;
}
static __device__ __forceinline__ void polygon_sincos(double x,double&s,double&c){
  double a=fabs(x);if(a<7.450580596923828125e-9){s=x;c=1.0-(a*a)*0.5;}
  else{s=polygon_sin_bounded(x);c=polygon_sin_bounded(a+1.570796326794896619231321691639751442);}
}
}
