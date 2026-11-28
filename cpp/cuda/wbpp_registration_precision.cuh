#pragma once
#include "wbpp_real.cuh"
#include <type_traits>

// Registration keeps Float64 catalogs, coefficient arrays and scratch buffers.
// This adapter rounds loads/stores at those boundaries while every expression
// between them uses the selected Real, including compound updates to scratch.
// Scalar intentionally has no implicit conversion to double: an accidental
// call to a Float64-only helper must fail compilation instead of hiding an
// unconverted portion of a low-precision experiment.
namespace wbpp_registration_precision {
template<class Real> struct Scalar {
  Real value;
  Scalar() = default;
  __host__ __device__ Scalar(Real x):value(x){}
  template<class T,typename std::enable_if<!std::is_base_of<Scalar,T>::value,int>::type=0>
  __host__ __device__ Scalar(T x):value(Real(x)){}
  __host__ __device__ explicit operator double()const{return glass_real::to_double(value);}
  __host__ __device__ explicit operator float()const{return glass_real::to_float(value);}
  __host__ __device__ explicit operator int()const{return glass_real::to_int(value);}
  __host__ __device__ Scalar operator-()const{return Scalar(-value);}
  __host__ __device__ Scalar operator+()const{return *this;}
  __host__ __device__ Scalar& operator++(){value+=Real(1);return *this;}
  __host__ __device__ Scalar& operator+=(Scalar b){value+=b.value;return *this;}
  __host__ __device__ Scalar& operator-=(Scalar b){value-=b.value;return *this;}
  __host__ __device__ Scalar& operator*=(Scalar b){value*=b.value;return *this;}
  __host__ __device__ Scalar& operator/=(Scalar b){value/=b.value;return *this;}
#define WBPP_REG_BINARY(op) \
  __host__ __device__ friend Scalar operator op(Scalar a,Scalar b){return Scalar(a.value op b.value);} \
  template<class T,typename std::enable_if<!std::is_base_of<Scalar,T>::value,int>::type=0> __host__ __device__ friend Scalar operator op(Scalar a,T b){return a op Scalar(b);} \
  template<class T,typename std::enable_if<!std::is_base_of<Scalar,T>::value,int>::type=0> __host__ __device__ friend Scalar operator op(T a,Scalar b){return Scalar(a) op b;}
  WBPP_REG_BINARY(+) WBPP_REG_BINARY(-) WBPP_REG_BINARY(*) WBPP_REG_BINARY(/)
#undef WBPP_REG_BINARY
#define WBPP_REG_COMPARE(op) \
  __host__ __device__ friend bool operator op(Scalar a,Scalar b){return a.value op b.value;} \
  template<class T,typename std::enable_if<!std::is_base_of<Scalar,T>::value,int>::type=0> __host__ __device__ friend bool operator op(Scalar a,T b){return a op Scalar(b);} \
  template<class T,typename std::enable_if<!std::is_base_of<Scalar,T>::value,int>::type=0> __host__ __device__ friend bool operator op(T a,Scalar b){return Scalar(a) op b;}
  WBPP_REG_COMPARE(<) WBPP_REG_COMPARE(>) WBPP_REG_COMPARE(<=)
  WBPP_REG_COMPARE(>=) WBPP_REG_COMPARE(==) WBPP_REG_COMPARE(!=)
#undef WBPP_REG_COMPARE
};
template<class Real> struct Reference:Scalar<Real>{
  double* address;
  // A literal numeric zero must never convert to Reference(nullptr), e.g.
  // in `condition ? buffer[i] : 0`. Such mixed ternaries must name Scalar.
  __host__ __device__ explicit Reference(double*p):Scalar<Real>(*p),address(p){}
  __host__ __device__ Reference& operator=(Scalar<Real> x){*address=double(x);this->value=x.value;return *this;}
  __host__ __device__ Reference& operator=(const Reference& x){return *this=Scalar<Real>(x);}
  template<class T> __host__ __device__ Reference& operator=(T x){return *this=Scalar<Real>(x);}
  __host__ __device__ Reference& operator+=(Scalar<Real>x){return *this=Scalar<Real>(*this)+x;}
  __host__ __device__ Reference& operator-=(Scalar<Real>x){return *this=Scalar<Real>(*this)-x;}
  __host__ __device__ Reference& operator*=(Scalar<Real>x){return *this=Scalar<Real>(*this)*x;}
  __host__ __device__ Reference& operator/=(Scalar<Real>x){return *this=Scalar<Real>(*this)/x;}
  __host__ __device__ Reference& operator++(){return *this=Scalar<Real>(*this)+1;}
};
template<class Real,bool ReadOnly=false> struct Buffer {
  using Pointer=typename std::conditional<ReadOnly,const double*,double*>::type;
  Pointer raw;
  __host__ __device__ Buffer(Pointer p):raw(p){}
  template<bool B=ReadOnly,typename std::enable_if<B,int>::type=0>
  __host__ __device__ Buffer(const Buffer<Real,false>& b):raw(b.raw){}
  __host__ __device__ auto operator[](size_t i)const {
    if constexpr(ReadOnly)return Scalar<Real>(raw[i]);
    else return Reference<Real>(raw+i);
  }
  __host__ __device__ auto operator*()const{return (*this)[0];}
  __host__ __device__ Buffer operator+(size_t n)const{return Buffer(raw+n);}
  __host__ __device__ Buffer operator-(size_t n)const{return Buffer(raw-n);}
  __device__ Buffer& operator--(){--raw;return *this;}
};
template<class Real>using ConstBuffer=Buffer<Real,true>;
template<class Real>struct Math{
  using S=Scalar<Real>;
  template<class A,class B,class C>__device__ static S fma(A a,B b,C c){return S(glass_real::fma_rn(S(a).value,S(b).value,S(c).value));}
  template<class A>__device__ static S sqrt(A a){return S(glass_real::sqrt_(S(a).value));}
  template<class A>__device__ static S abs(A a){return S(glass_real::abs_(S(a).value));}
  template<class A,class B>__device__ static S min(A a,B b){return S(glass_real::min_(S(a).value,S(b).value));}
  template<class A,class B>__device__ static S max(A a,B b){return S(glass_real::max_(S(a).value,S(b).value));}
  template<class A>__device__ static S log(A a){return S(glass_real::log_(S(a).value));}
  template<class A>__device__ static S log10(A a){
    if constexpr(std::is_same<Real,float>::value)return S(log10f(float(S(a))));
    else return S(::log10(double(S(a))));
  }
#define WBPP_REG_MATH_BINARY(name) \
  template<class A,class B>__device__ static S name(A a,B b){return S(glass_real::name##_rn(S(a).value,S(b).value));}
  WBPP_REG_MATH_BINARY(add) WBPP_REG_MATH_BINARY(sub) WBPP_REG_MATH_BINARY(mul) WBPP_REG_MATH_BINARY(div)
#undef WBPP_REG_MATH_BINARY
  template<class A,class B>__device__ static S atan2(A a,B b){return S(glass_real::atan2_(S(a).value,S(b).value));}
  template<class A>__device__ static S sin(A a){return S(glass_real::sin_(S(a).value));}
  template<class A>__device__ static S cos(A a){return S(glass_real::cos_(S(a).value));}
  template<class A>__device__ static int round_int(A a){return glass_real::to_int(glass_real::rint_(S(a).value));}
  template<class A>__device__ static bool isnan(A a){return glass_real::isnan_(S(a).value);}
  template<class A>__device__ static bool isfinite(A a){return glass_real::isfinite_(S(a).value);}
  __device__ static S shuffle(unsigned mask,S a,int delta){
    if constexpr(std::is_same<Real,glass_real::df64>::value)
      return S(Real(__shfl_down_sync(mask,a.value.hi,delta),__shfl_down_sync(mask,a.value.lo,delta)));
    else return S(__shfl_down_sync(mask,a.value,delta));
  }
};
} // namespace wbpp_registration_precision
namespace reg_real=wbpp_registration_precision;

// Only launch selection changes on the reference route. No reference device
// body is rewritten; its operation order, explicit FMA and conditionals remain.
#define WBPP_REGISTRATION_UNPACK(...) __VA_ARGS__
#define WBPP_REGISTRATION_LAUNCH(reference,selected,configuration,arguments) \
 glass_real::dispatch(glass_real::Component::registration,[&](auto tag){ \
   using Real=decltype(tag); \
   if constexpr(std::is_same<Real,double>::value) reference<<<WBPP_REGISTRATION_UNPACK configuration>>>arguments; \
   else selected<Real><<<WBPP_REGISTRATION_UNPACK configuration>>>arguments; \
 })

// Final model sampling has its own precision choice. Matching, fitting and
// residual-spline correction continue to use WBPP_REGISTRATION_LAUNCH.
// Applies to final grid/point/tile consumers of the existing TPS evaluators;
// Float64 coordinate-grid padding/interpolation remains its original path.
#define WBPP_TPS_LAUNCH(reference,selected,configuration,arguments) \
 glass_real::dispatch(glass_real::Component::tps,[&](auto tag){ \
   using Real=decltype(tag); \
   if constexpr(std::is_same<Real,double>::value) reference<<<WBPP_REGISTRATION_UNPACK configuration>>>arguments; \
   else selected<Real><<<WBPP_REGISTRATION_UNPACK configuration>>>arguments; \
 })
