#include "wbpp_registration_precision.cuh"
#include <cassert>
#include <cstdio>
using namespace wbpp_registration_precision;
template<class Real>void boundaries(double expected){
 static_assert(!std::is_convertible<Scalar<Real>,double>::value,"No implicit FP64 arithmetic escape");
 static_assert(!std::is_convertible<double*,Reference<Real>>::value,"A pointer cannot become a numeric ternary arm implicitly");
 double a[]={1073741824.,1.,0.,0.};Buffer<Real>b(a);ConstBuffer<Real>c(b);
 b[2]=c[0]+c[1];assert(a[2]==expected);
 b[3]=b[2];assert(a[3]==expected); // Copies the value, never the proxy address.
 b[3]=false?Scalar<Real>(b[2]):Scalar<Real>(0);assert(a[3]==0.);
 b[3]=true?Scalar<Real>(b[2]):Scalar<Real>(0);assert(a[3]==expected);
 b[2]+=c[1];assert(a[2]==(std::is_same<Real,float>::value?1073741824.:1073741826.));
 double x[]={3.5,2.,0.};Buffer<Real>v(x);v[2]=(v[0]-v[1])*v[1]/v[0];
 assert(std::abs(x[2]-6./7.)<(std::is_same<Real,float>::value?1e-6:1e-12));
 assert(sizeof(Scalar<Real>)==sizeof(Real));
}
int main(){boundaries<double>(1073741825.);boundaries<glass_real::df64>(1073741825.);boundaries<float>(1073741824.);std::puts("registration scalar/buffer CPU boundaries passed");}
