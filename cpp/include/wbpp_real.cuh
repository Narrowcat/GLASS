#pragma once
// Selectable arithmetic for FP64-heavy kernels. Each component chooses, at run
// time, FP64 (the reference arithmetic), double-float (df64: an unevaluated
// sum of two Float32 values, about 48 significant bits, Float32 exponent
// range) or Float32. Kernels are templated on the Real type and launched
// through dispatch(); selecting fp64 everywhere must reproduce the reference
// bit for bit.
//
//   GLASS_WBPP_PRECISION="all=df64,di=fp32,registration=fp64"
//
// Entries apply left to right; unnamed components stay fp64. Unknown names
// or values are errors. summary() records the active choice for audits.
#include <cuda_runtime.h>
#include <algorithm>
#include <type_traits>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace glass_real {

enum class Precision : int { fp64 = 0, df64 = 1, fp32 = 2 };
enum class Component : int {
  lps, di, dark, ic_moments, psf_fixed, psf_sa, rcr, registration, ln, integration, detection, masters, warp, tps, count
};

inline const char* component_name(Component c) {
  static const char* names[] = {"lps", "di", "dark", "ic_moments", "psf_fixed", "psf_sa",
                                "rcr", "registration", "ln", "integration", "detection", "masters", "warp", "tps"};
  return names[int(c)];
}
inline const char* precision_name(Precision p) {
  return p == Precision::df64 ? "df64" : p == Precision::fp32 ? "fp32" : "fp64";
}

struct Selection { Precision value[int(Component::count)]; };

inline Selection parse_selection(const char* text) {
  Selection s;
  for (auto& v : s.value) v = Precision::fp64;
  if (!text) return s;
  const std::string all(text);
  std::size_t start = 0;
  while (start <= all.size()) {
    const std::size_t end = std::min(all.find(',', start), all.size());
    const std::string item = all.substr(start, end - start);
    start = end + 1;
    if (item.empty()) continue;
    const std::size_t eq = item.find('=');
    if (eq == std::string::npos) throw std::invalid_argument("GLASS_WBPP_PRECISION entry lacks '=': " + item);
    const std::string key = item.substr(0, eq), value = item.substr(eq + 1);
    Precision p;
    if (value == "fp64") p = Precision::fp64;
    else if (value == "df64") p = Precision::df64;
    else if (value == "fp32") p = Precision::fp32;
    else throw std::invalid_argument("GLASS_WBPP_PRECISION value must be fp64, df64 or fp32: " + item);
    bool found = key == "all";
    for (int c = 0; c < int(Component::count); ++c)
      if (key == "all" || key == component_name(Component(c))) { s.value[c] = p; found = true; }
    if (!found) throw std::invalid_argument("GLASS_WBPP_PRECISION unknown component: " + key);
  }
  return s;
}
// Parsed once per process; inline-function statics are shared by every
// translation unit.
inline const Selection& selection() {
  static const Selection s = parse_selection(std::getenv("GLASS_WBPP_PRECISION"));
  return s;
}
inline Precision precision(Component c) { return selection().value[int(c)]; }
inline std::string summary() {
  std::string text;
  for (int c = 0; c < int(Component::count); ++c) {
    if (c) text += ',';
    text += component_name(Component(c));
    text += '=';
    text += precision_name(selection().value[c]);
  }
  return text;
}

// ---------------------------------------------------------------- df64 type
// Normalized pair: |lo| <= ulp(hi)/2. Every Float32 operation below is an
// explicit, separately rounded operation or an explicit fmaf, so the error-free
// transformations hold with or without --fmad.
struct df64 {
  float hi, lo;
  df64() = default;
  __host__ __device__ constexpr df64(float h, float l) : hi(h), lo(l) {}
  __host__ __device__ df64(float f) : hi(f), lo(0.f) {}
  // A non-finite or out-of-Float32-range value keeps lo = 0: inf - inf
  // would otherwise turn an infinity into NaN.
  __host__ __device__ df64(double d) : hi(float(d)), lo(0.f) { if (isfinite(hi)) lo = float(d - double(hi)); }
  __host__ __device__ df64(int i) : df64(double(i)) {}
  __host__ __device__ df64(long long i) : df64(double(i)) {}
  __host__ __device__ df64(unsigned i) : df64(double(i)) {}
  __host__ __device__ df64(unsigned long long i) : df64(double(i)) {}
  __host__ __device__ explicit operator double() const { return double(hi) + double(lo); }
  __host__ __device__ explicit operator float() const { return hi + lo; }
};

// Error-free transformations. A non-finite result carries lo = 0, so
// infinities propagate as infinities instead of inf - inf = NaN.
__host__ __device__ inline df64 two_sum(float a, float b) {
  const float s = a + b;
  if (!isfinite(s)) return {s, 0.f};
  const float bb = s - a;
  return {s, (a - (s - bb)) + (b - bb)};
}
__host__ __device__ inline df64 quick_two_sum(float a, float b) {
  const float s = a + b;
  if (!isfinite(s)) return {s, 0.f};
  return {s, b - (s - a)};
}
__host__ __device__ inline df64 two_prod(float a, float b) {
  const float p = a * b;
  if (!isfinite(p)) return {p, 0.f};
  return {p, fmaf(a, b, -p)};
}
__host__ __device__ inline df64 operator-(df64 a) { return {-a.hi, -a.lo}; }
__host__ __device__ inline df64 operator+(df64 a, df64 b) {
  df64 s = two_sum(a.hi, b.hi);
  if (!isfinite(s.hi)) return s;
  const df64 t = two_sum(a.lo, b.lo);
  s.lo += t.hi;
  s = quick_two_sum(s.hi, s.lo);
  s.lo += t.lo;
  return quick_two_sum(s.hi, s.lo);
}
__host__ __device__ inline df64 operator-(df64 a, df64 b) { return a + (-b); }
__host__ __device__ inline df64 operator*(df64 a, df64 b) {
  df64 p = two_prod(a.hi, b.hi);
  if (!isfinite(p.hi)) return p;
  p.lo = fmaf(a.hi, b.lo, fmaf(a.lo, b.hi, p.lo));
  return quick_two_sum(p.hi, p.lo);
}
__host__ __device__ inline df64 operator/(df64 a, df64 b) {
  const float q1 = a.hi / b.hi;
  if (!isfinite(q1) || !isfinite(b.hi)) return {q1, 0.f};
  df64 r = a - b * df64(q1, 0.f);
  const float q2 = r.hi / b.hi;
  r = r - b * df64(q2, 0.f);
  const float q3 = r.hi / b.hi;
  return quick_two_sum(q1, q2) + df64(q3, 0.f);
}
__host__ __device__ inline df64& operator+=(df64& a, df64 b) { return a = a + b; }
__host__ __device__ inline df64& operator-=(df64& a, df64 b) { return a = a - b; }
__host__ __device__ inline df64& operator*=(df64& a, df64 b) { return a = a * b; }
__host__ __device__ inline df64& operator/=(df64& a, df64 b) { return a = a / b; }
__host__ __device__ inline bool operator<(df64 a, df64 b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
__host__ __device__ inline bool operator>(df64 a, df64 b) { return b < a; }
__host__ __device__ inline bool operator<=(df64 a, df64 b) { return !(b < a) && a.hi == a.hi && b.hi == b.hi; }
__host__ __device__ inline bool operator>=(df64 a, df64 b) { return b <= a; }
__host__ __device__ inline bool operator==(df64 a, df64 b) { return a.hi == b.hi && a.lo == b.lo; }
__host__ __device__ inline bool operator!=(df64 a, df64 b) { return !(a == b); }

// ------------------------------------------------ uniform operation helpers
// Explicitly rounded operations as the reference code writes them, mapped to
// each Real type. df64 rounds every operation to its pair (no single-rounding
// FMA).
__device__ inline double fma_rn(double a, double b, double c) { return __fma_rn(a, b, c); }
__device__ inline float fma_rn(float a, float b, float c) { return __fmaf_rn(a, b, c); }
__host__ __device__ inline df64 fma_rn(df64 a, df64 b, df64 c) { return a * b + c; }
__device__ inline double add_rn(double a, double b) { return __dadd_rn(a, b); }
__device__ inline float add_rn(float a, float b) { return __fadd_rn(a, b); }
__host__ __device__ inline df64 add_rn(df64 a, df64 b) { return a + b; }
__device__ inline double sub_rn(double a, double b) { return __dsub_rn(a, b); }
__device__ inline float sub_rn(float a, float b) { return __fsub_rn(a, b); }
__host__ __device__ inline df64 sub_rn(df64 a, df64 b) { return a - b; }
__device__ inline double mul_rn(double a, double b) { return __dmul_rn(a, b); }
__device__ inline float mul_rn(float a, float b) { return __fmul_rn(a, b); }
__host__ __device__ inline df64 mul_rn(df64 a, df64 b) { return a * b; }
__device__ inline double div_rn(double a, double b) { return __ddiv_rn(a, b); }
__device__ inline float div_rn(float a, float b) { return __fdiv_rn(a, b); }
__host__ __device__ inline df64 div_rn(df64 a, df64 b) { return a / b; }

__host__ __device__ inline double sqrt_(double a) { return sqrt(a); }
__host__ __device__ inline float sqrt_(float a) { return sqrtf(a); }
__host__ __device__ inline df64 sqrt_(df64 a) {
  if (!(a.hi > 0.f)) return {sqrtf(a.hi), 0.f};
  const float s = sqrtf(a.hi);
  if (!isfinite(s)) return {s, 0.f};
  const df64 e = a - two_prod(s, s);
  return quick_two_sum(s, e.hi / (s + s));
}
__host__ __device__ inline double abs_(double a) { return fabs(a); }
__host__ __device__ inline float abs_(float a) { return fabsf(a); }
__host__ __device__ inline df64 abs_(df64 a) { return a.hi < 0.f ? -a : a; }
__host__ __device__ inline double min_(double a, double b) { return fmin(a, b); }
__host__ __device__ inline float min_(float a, float b) { return fminf(a, b); }
__host__ __device__ inline df64 min_(df64 a, df64 b) { return a.hi != a.hi ? b : b.hi != b.hi ? a : (b < a ? b : a); }
__host__ __device__ inline double max_(double a, double b) { return fmax(a, b); }
__host__ __device__ inline float max_(float a, float b) { return fmaxf(a, b); }
__host__ __device__ inline df64 max_(df64 a, df64 b) { return a.hi != a.hi ? b : b.hi != b.hi ? a : (a < b ? b : a); }
__host__ __device__ inline double floor_(double a) { return floor(a); }
__host__ __device__ inline float floor_(float a) { return floorf(a); }
__host__ __device__ inline df64 floor_(df64 a) {
  const float f = floorf(a.hi);
  return f == a.hi ? quick_two_sum(f, floorf(a.lo)) : df64(f, 0.f);
}
__host__ __device__ inline double trunc_(double a) { return trunc(a); }
__host__ __device__ inline float trunc_(float a) { return truncf(a); }
__host__ __device__ inline df64 trunc_(df64 a) { return a.hi < 0.f ? -floor_(-a) : floor_(a); }
__host__ __device__ inline double rint_(double a) { return nearbyint(a); }
__host__ __device__ inline float rint_(float a) { return rintf(a); }
__host__ __device__ inline df64 rint_(df64 a) {
  // Round half to even on the exact pair value.
  const df64 f = floor_(a), d = a - f;
  const df64 half(0.5f, 0.f);
  if (d < half) return f;
  if (half < d) return f + df64(1.f, 0.f);
  const df64 two(2.f, 0.f);
  const df64 parity = f - two * floor_(f / two);
  return parity == df64(0.f, 0.f) ? f : f + df64(1.f, 0.f);
}
// Additional component maths: df64 special functions retain FP64 evaluation.
__host__ __device__ inline double sin_(double a) { return sin(a); }
__host__ __device__ inline float sin_(float a) { return sinf(a); }
__host__ __device__ inline df64 sin_(df64 a) { return df64(sin(double(a))); }
__host__ __device__ inline double cos_(double a) { return cos(a); }
__host__ __device__ inline float cos_(float a) { return cosf(a); }
__host__ __device__ inline df64 cos_(df64 a) { return df64(cos(double(a))); }
__host__ __device__ inline double tan_(double a) { return tan(a); }
__host__ __device__ inline float tan_(float a) { return tanf(a); }
__host__ __device__ inline df64 tan_(df64 a) { return df64(tan(double(a))); }
__host__ __device__ inline double asin_(double a) { return asin(a); }
__host__ __device__ inline float asin_(float a) { return asinf(a); }
__host__ __device__ inline df64 asin_(df64 a) { return df64(asin(double(a))); }
__host__ __device__ inline double acos_(double a) { return acos(a); }
__host__ __device__ inline float acos_(float a) { return acosf(a); }
__host__ __device__ inline df64 acos_(df64 a) { return df64(acos(double(a))); }
__host__ __device__ inline double atan_(double a) { return atan(a); }
__host__ __device__ inline float atan_(float a) { return atanf(a); }
__host__ __device__ inline df64 atan_(df64 a) { return df64(atan(double(a))); }
__host__ __device__ inline double erf_(double a) { return erf(a); }
__host__ __device__ inline float erf_(float a) { return erff(a); }
__host__ __device__ inline df64 erf_(df64 a) { return df64(erf(double(a))); }
__host__ __device__ inline double erfc_(double a) { return erfc(a); }
__host__ __device__ inline float erfc_(float a) { return erfcf(a); }
__host__ __device__ inline df64 erfc_(df64 a) { return df64(erfc(double(a))); }
__host__ __device__ inline double expm1_(double a) { return expm1(a); }
__host__ __device__ inline float expm1_(float a) { return expm1f(a); }
__host__ __device__ inline df64 expm1_(df64 a) { return df64(expm1(double(a))); }
__host__ __device__ inline double log1p_(double a) { return log1p(a); }
__host__ __device__ inline float log1p_(float a) { return log1pf(a); }
__host__ __device__ inline df64 log1p_(df64 a) { return df64(log1p(double(a))); }
__host__ __device__ inline double atan2_(double y,double x) { return atan2(y,x); }
__host__ __device__ inline float atan2_(float y,float x) { return atan2f(y,x); }
__host__ __device__ inline df64 atan2_(df64 y,df64 x) { return df64(atan2(double(y),double(x))); }
// Transcendentals in df64 evaluate through FP64; keep them out of hot loops.
__host__ __device__ inline double exp_(double a) { return exp(a); }
__host__ __device__ inline float exp_(float a) { return expf(a); }
__host__ __device__ inline df64 exp_(df64 a) { return df64(exp(double(a))); }
__host__ __device__ inline double log_(double a) { return log(a); }
__host__ __device__ inline float log_(float a) { return logf(a); }
__host__ __device__ inline df64 log_(df64 a) { return df64(log(double(a))); }
__host__ __device__ inline double pow_(double a, double b) { return pow(a, b); }
__host__ __device__ inline float pow_(float a, float b) { return powf(a, b); }
__host__ __device__ inline df64 pow_(df64 a, df64 b) { return df64(pow(double(a), double(b))); }
__host__ __device__ inline bool isfinite_(double a) { return isfinite(a); }
__host__ __device__ inline bool isfinite_(float a) { return isfinite(a); }
__host__ __device__ inline bool isfinite_(df64 a) { return isfinite(a.hi); }
__host__ __device__ inline bool isnan_(double a) { return isnan(a); }
__host__ __device__ inline bool isnan_(float a) { return isnan(a); }
__host__ __device__ inline bool isnan_(df64 a) { return isnan(a.hi); }

__host__ __device__ inline double to_double(double a) { return a; }
__host__ __device__ inline double to_double(float a) { return double(a); }
__host__ __device__ inline double to_double(df64 a) { return double(a); }
__host__ __device__ inline float to_float(double a) { return float(a); }
__host__ __device__ inline float to_float(float a) { return a; }
__host__ __device__ inline float to_float(df64 a) { return a.hi + a.lo; }
// Truncation toward zero, as a C cast of the reference double would do.
__host__ __device__ inline int to_int(double a) { return int(a); }
__host__ __device__ inline int to_int(float a) { return int(a); }
__host__ __device__ inline int to_int(df64 a) { return int(double(trunc_(a))); }
template<class Real> __host__ __device__ inline Real from_double(double a) { return Real(a); }
template<> __host__ __device__ inline float from_double<float>(double a) { return float(a); }

// Smallest relative spacing each type resolves; tolerances and convergence
// tests written against DBL_EPSILON use this instead.
template<class Real> __host__ __device__ constexpr double epsilon();
template<> __host__ __device__ constexpr double epsilon<double>() { return DBL_EPSILON; }
template<> __host__ __device__ constexpr double epsilon<float>() { return FLT_EPSILON; }
template<> __host__ __device__ constexpr double epsilon<df64>() { return 1.4210854715202004e-14; }  // 2^-46
// A finite sentinel well inside each type's range (reference code uses 1e150).
template<class Real> __host__ __device__ constexpr double huge();
template<> __host__ __device__ constexpr double huge<double>() { return 1e150; }
template<> __host__ __device__ constexpr double huge<float>() { return 1e30; }
template<> __host__ __device__ constexpr double huge<df64>() { return 1e30; }

// Host: run f(Real{}) with the component's selected type.
template<class F> auto dispatch(Component c, F&& f) -> decltype(f(double{})) {
  switch (precision(c)) {
    case Precision::df64: return f(df64{});
    case Precision::fp32: return f(float{});
    default: return f(double{});
  }
}

}  // namespace glass_real
