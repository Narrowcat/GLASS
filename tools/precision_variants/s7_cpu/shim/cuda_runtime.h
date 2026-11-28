#pragma once
#include <cmath>
#define __host__
#define __device__
using std::isfinite;
using std::isnan;
inline double __fma_rn(double a,double b,double c){return std::fma(a,b,c);}
inline float __fmaf_rn(float a,float b,float c){return std::fma(a,b,c);}
inline double __dadd_rn(double a,double b){return a+b;}
inline double __dsub_rn(double a,double b){return a-b;}
inline double __dmul_rn(double a,double b){return a*b;}
inline double __ddiv_rn(double a,double b){return a/b;}
inline float __fadd_rn(float a,float b){return a+b;}
inline float __fsub_rn(float a,float b){return a-b;}
inline float __fmul_rn(float a,float b){return a*b;}
inline float __fdiv_rn(float a,float b){return a/b;}

template<class T> inline T max(T a,T b){return a>b?a:b;}
template<class T> inline T min(T a,T b){return a<b?a:b;}
inline int __double2int_rn(double a){return int(std::nearbyint(a));}

#define __global__
struct S7Dim{unsigned x=0,y=0,z=0;};
inline S7Dim blockIdx,threadIdx,blockDim{128,1,1};
template<class T,class U> inline T atomicAdd(T* target,U value){T old=*target;*target+=T(value);return old;}
