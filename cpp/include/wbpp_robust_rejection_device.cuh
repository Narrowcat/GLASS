#pragma once

#include <cuda_runtime.h>
#include "wbpp_real.cuh"
#include <cstddef>
#include <cstdint>
#include <cmath>

// Independently implemented rank-line and Chauvenet rejection mathematics.
// All large workspaces are caller-owned strided device arrays; there is no
// frame-count-sized local allocation and no CPU image-statistics path.
namespace glass_wbpp_robust_rejection {

__device__ inline void exchange(double& a, double& b) {
  const double t = a; a = b; b = t;
}

__device__ inline double select_rank(double* p, int n, int rank, std::size_t s) {
  int left = 0, right = n - 1;
  while (left < right) {
    const double pivot = p[static_cast<std::size_t>((left + right) / 2) * s];
    int lo = left, hi = right;
    do {
      while (p[static_cast<std::size_t>(lo) * s] < pivot) ++lo;
      while (p[static_cast<std::size_t>(hi) * s] > pivot) --hi;
      if (lo <= hi) {
        exchange(p[static_cast<std::size_t>(lo) * s], p[static_cast<std::size_t>(hi) * s]);
        ++lo; --hi;
      }
    } while (lo <= hi);
    if (rank <= hi) right = hi;
    else if (rank >= lo) left = lo;
    else break;
  }
  return p[static_cast<std::size_t>(rank) * s];
}

template<class Real = double>
__device__ inline Real median_work(double* p, int n, std::size_t s) {
  using namespace glass_real;
  const Real upper = select_rank(p, n, n / 2, s);
  return n & 1 ? upper : (upper + Real(select_rank(p, n, n / 2 - 1, s))) * Real(.5);
}

__device__ inline void sort_work(double* p, int n, std::size_t s) {
  // Shell sorting has bounded storage and performs well on these short,
  // one-column workspaces. Equal values need not retain their order.
  for (int gap = n / 2; gap; gap /= 2)
    for (int i = gap; i < n; ++i) {
      const double value = p[static_cast<std::size_t>(i) * s];
      int j = i;
      while (j >= gap && p[static_cast<std::size_t>(j-gap) * s] > value) {
        p[static_cast<std::size_t>(j) * s] = p[static_cast<std::size_t>(j-gap) * s];
        j -= gap;
      }
      p[static_cast<std::size_t>(j) * s] = value;
    }
}

template<class Real = double>
__device__ inline Real gaussian_quantile(int index, int population) {
  using namespace glass_real;
  // Only the central inverse-erf branch is needed: RCR fits <=68.3% of
  // ordered absolute deviations. A generic erfinv differs by a few ULP;
  // medfit's sign objective can amplify this into a different rejection.
  // Pin the rational approximation's paired-polynomial evaluation and FMA
  // rounding verified at ImageIntegration 1.9.5 module RVA 0x87278..0x873bd.
  const Real x=(static_cast<Real>(index)+Real(1.0)-Real(.317))*(Real(1.0)/population);
  const Real weighted_x=x*Real(.04515625);
  const Real square=x*x;
  const Real fourth=(square*Real(.0625))*square;
  const Real negative_part=fma_rn(x,weighted_x,-fourth);
  const Real positive_part=fma_rn(-x,weighted_x,Real(.032625390625));
  Real numerator=fma_rn(-(x*Real(221.7735174063638)),x,Real(160.23136632609786))+Real(11819.493347062295);
  numerator=(fma_rn(positive_part,numerator,-(numerator*negative_part))+
      fma_rn(-(x*Real(5945.510345528596)),x,Real(4295.631224644411)))+Real(16235.862515167575);
  numerator=(fma_rn(positive_part,numerator,-(numerator*negative_part))+
      fma_rn(-(x*Real(1213.721722346097)),x,Real(876.9139443950552)))+Real(697.062665343896);
  numerator=(fma_rn(positive_part,numerator,-(numerator*negative_part))+
      fma_rn(-(x*Real(11.768172028095995)),x,Real(8.502504290299356)))+Real(1.1975323115670913);
  Real denominator=fma_rn(-(x*Real(1306.6238197132136)),x,Real(944.0357097427968))+Real(28729.085735721943);
  denominator=(fma_rn(positive_part,denominator,-(denominator*negative_part))+
      fma_rn(-(x*Real(9826.973950023177)),x,Real(7099.988678891746)))+Real(21213.794301586597);
  denominator=(fma_rn(positive_part,denominator,-(denominator*negative_part))+
      fma_rn(-(x*Real(1348.5490053561878)),x,Real(974.3266563698458)))+Real(687.1870074920579);
  denominator=(fma_rn(positive_part,denominator,-(denominator*negative_part))+
      fma_rn(-(x*Real(10.578332675400228)),x,Real(7.642845357976665)))+Real(1.0);
  return ((numerator*x)/denominator)*Real(1.4142135623730950488016887242097);
}

template<class Real = double>
struct LineDataT {
  const double* y;
  std::size_t stride;
  int population;  // zero: Float32 rank abscissae; positive: RCR quantiles
  const double* quantiles = nullptr; // optional row for this population
  __device__ Real x(int i) const {
    return quantiles ? Real(quantiles[i]) : population ? gaussian_quantile<Real>(i,population) : static_cast<Real>(i);
  }
  __device__ Real value(int i) const { return Real(y[static_cast<std::size_t>(i) * stride]); }
  __device__ Real product(Real x, Real y) const {
    return population ? x*y : static_cast<Real>(__fmul_rn(static_cast<float>(x), static_cast<float>(y)));
  }
};

template<class Real = double>
struct LineModelT {
  Real intercept = 0, slope = 0, deviation = 0;
  bool valid = true, converged = true;
};

using LineData = LineDataT<double>;
using LineModel = LineModelT<double>;

// Four-lane summation explicitly models the public arithmetic contract of
// current PCL. Float data first rounds each product to Float32. Double data
// accumulates products with FMA; both collapse lanes in the same order.
template<class Real = double>
__device__ inline void line_sums(const LineDataT<Real>& d, int n, Real* sums) {
  using namespace glass_real;
  Real lanes[4][4] = {};
  int i = 0;
  const int block = d.population ? 4 : 8;
  for (; n-i >= block; i += block)
    for (int k = 0; k < 4; ++k) {
      const Real x = d.x(i+k), y = d.value(i+k);
      if (d.population) {
        lanes[0][k] += x; lanes[1][k] += y;
        lanes[2][k] = fma_rn(x, y, lanes[2][k]);
        lanes[3][k] = fma_rn(x, x, lanes[3][k]);
      } else {
        const Real xx = d.x(i+k+4), yy = d.value(i+k+4);
        lanes[0][k] += x+xx; lanes[1][k] += y+yy;
        lanes[2][k] += d.product(x,y)+d.product(xx,yy);
        lanes[3][k] += d.product(x,x)+d.product(xx,xx);
      }
    }
  Real half[4][2];
  for (int j = 0; j < 4; ++j) {
    half[j][0] = lanes[j][0]+lanes[j][2];
    half[j][1] = lanes[j][1]+lanes[j][3];
  }
  if ((!d.population && n-i >= 4) || (d.population && n-i == 3)) {
    for (int k = 0; k < 2; ++k) {
      const Real x = d.x(i+k), y = d.value(i+k);
      if (d.population) {
        half[0][k] += x; half[1][k] += y;
        half[2][k] = fma_rn(x,y,half[2][k]);
        half[3][k] = fma_rn(x,x,half[3][k]);
      } else {
        const Real xx = d.x(i+k+2), yy = d.value(i+k+2);
        half[0][k] += x+xx; half[1][k] += y+yy;
        half[2][k] += d.product(x,y)+d.product(xx,yy);
        half[3][k] += d.product(x,x)+d.product(xx,xx);
      }
    }
    i += d.population ? 2 : 4;
  }
  for (int j = 0; j < 4; ++j) sums[j] = half[j][0]+half[j][1];
  for (; i < n; ++i) {
    const Real x = d.x(i), y = d.value(i);
    sums[0] += x; sums[1] += y; sums[2] += d.product(x,y);
    sums[3] = d.population ? fma_rn(x,x,sums[3]) : sums[3]+d.product(x,x);
  }
}

template<class Real = double>
__device__ inline Real line_chisq(const LineDataT<Real>& d, int n, Real a, Real b) {
  using namespace glass_real;
  Real c[4] = {};
  int i = 0;
  const int block = d.population ? 4 : 8;
  for (; n-i >= block; i += block)
    for (int k = 0; k < 4; ++k) {
      const Real t = fma_rn(-b,d.x(i+k),d.value(i+k)-a);
      if (d.population) c[k] = fma_rn(t,t,c[k]);
      else {
        const Real u = fma_rn(-b,d.x(i+k+4),d.value(i+k+4)-a);
        c[k] += fma_rn(t,t,u*u);
      }
    }
  Real h[2] = {c[0]+c[2], c[1]+c[3]};
  if ((!d.population && n-i >= 4) || (d.population && n-i >= 2)) {
    for (int k = 0; k < 2; ++k) {
      const Real t = fma_rn(-b,d.x(i+k),d.value(i+k)-a);
      if (d.population) h[k] = fma_rn(t,t,h[k]);
      else {
        const Real u = fma_rn(-b,d.x(i+k+2),d.value(i+k+2)-a);
        h[k] += fma_rn(t,t,u*u);
      }
    }
    i += d.population ? 2 : 4;
  }
  Real result = h[0]+h[1];
  for (; i < n; ++i) {
    const Real t = fma_rn(-b,d.x(i),d.value(i)-a);
    result = fma_rn(t,t,result);
  }
  return result;
}

template<class Real = double>
__device__ inline Real line_objective(const LineDataT<Real>& d, int n, Real b,
                                        double* work, Real& a) {
  using namespace glass_real;
  for (int i = 0; i < n; ++i) {
    const Real residual = fma_rn(-b,d.x(i),d.value(i));
    work[static_cast<std::size_t>(i)*d.stride] = to_double(d.population ? residual : Real(static_cast<float>(residual)));
  }
  a = median_work<Real>(work,n,d.stride);
  Real sum = 0;
  for (int i = 0; i < n; ++i) {
    const Real y = d.value(i), x = d.x(i);
    Real residual = fma_rn(-b,x,y-a);
    if (y != 0) residual /= abs_(y);
    if (to_double(abs_(residual)) > 2.5e-16) sum += residual >= 0 ? x : -x;
  }
  return sum;
}

template<class Real = double>
__device__ inline LineModelT<Real> robust_line(const LineDataT<Real>& d, int n, double* work) {
  using namespace glass_real;
  LineModelT<Real> m;
  Real sums[4]; line_sums(d,n,sums);
  const Real sx=sums[0], sy=sums[1], sxy=sums[2], sxx=sums[3];
  const Real det = fma_rn(sxx,static_cast<Real>(n),-(sx*sx));
  m.intercept = fma_rn(-sx,sxy,sxx*sy)/det;
  m.slope = fma_rn(-sx,sy,n*sxy)/det;
  const Real variance = line_chisq(d,n,m.intercept,m.slope)*(Real(1.0)/det);
  if (variance > 0) {
    const Real error = sqrt_(variance);
    Real last = m.slope;
    Real f1 = line_objective(d,n,last,work,m.intercept);
    Real b1 = m.slope, b2 = m.slope + (f1 >= 0 ? 3*error : -3*error);
    if (isfinite_(b2) && b2 != m.slope) {
      last = b2;
      Real f2 = line_objective(d,n,last,work,m.intercept);
      Real step = b2-b1;
      int iterations = 0;
      while (f1*f2 > 0) {
        if (++iterations > 1024) { m.valid=false; m.converged=false; return m; }
        step = (b2-b1)*Real(1.6);
        m.slope = step+b2; b1=b2; f1=f2; b2=m.slope; last=b2;
        f2 = line_objective(d,n,last,work,m.intercept);
      }
      for (Real tolerance = error*Real(.01); abs_(step) > tolerance;) {
        if (++iterations > 2048) { m.valid=false; m.converged=false; return m; }
        m.slope = fma_rn(step,Real(.5),b1);
        if (!isfinite_(m.slope) || m.slope == b1 || m.slope == b2) break;
        last = m.slope;
        const Real f = line_objective(d,n,last,work,m.intercept);
        if (f*f1 >= 0) { f1=f; b1=m.slope; } else b2=m.slope;
        step=b2-b1;
      }
    }
    for (int i = 0; i < n; ++i)
      m.deviation += abs_(fma_rn(-last,d.x(i),d.value(i)-m.intercept));
  }
  m.deviation /= n;
  m.valid = isfinite_(m.slope) && isfinite_(m.intercept) && isfinite_(m.deviation);
  return m;
}

template<class Real = double>
__device__ inline bool linear_fit(double* sorted, int* indices, std::uint8_t* flags,
    int count, std::size_t stride, double* scratch0, double* scratch1,
    float low, float high, bool clip_low, bool clip_high, float* slope) {
  using namespace glass_real;
  (void)scratch1;
  if (count < 0 || count > 4096 || !stride || !isfinite_(low) || !isfinite_(high) || low < 0 || high < 0) return false;
  if (slope) *slope = 0;
  if (count < 5 || (!clip_low && !clip_high)) return true;
  int n=count;
  while (n >= 3) {
    const LineModelT<Real> m = robust_line<Real>({sorted,stride,0},n,scratch0);
    if (!m.converged) return false;
    if (!m.valid) {
      for (int i=0;i<n;++i) flags[static_cast<std::size_t>(indices[static_cast<std::size_t>(i)*stride])*stride] |= 3;
      return true;
    }
    const Real scale = 2*m.deviation*sqrt_(1+m.slope*m.slope);
    if (1.0 + to_double(scale) == 1.0) return true;
    int keep=0;
    for (int i=0;i<n;++i) {
      const std::size_t k=static_cast<std::size_t>(i)*stride;
      const Real value=Real(sorted[k]), fit=m.intercept+m.slope*i;
      const bool reject_low=value<fit && clip_low && (fit-value)/scale>=low;
      const bool reject_high=value>=fit && clip_high && (value-fit)/scale>=high;
      if (reject_low || reject_high)
        flags[static_cast<std::size_t>(indices[k])*stride] |= reject_low ? 1 : 2;
      else {
        sorted[static_cast<std::size_t>(keep)*stride]=sorted[k];
        indices[static_cast<std::size_t>(keep)*stride]=indices[k]; ++keep;
      }
    }
    if (keep == n) {
      if (slope) *slope=static_cast<float>(m.slope<=0 ? Real(0) : (m.slope<Real(1e7) ? atan_(m.slope)/Real(.78539816339744830961566084581988) : Real(1)));
      return true;
    }
    n=keep;
  }
  return true;
}

template<class Real = double>
__device__ inline Real rcr_correction(int n) {
  using namespace glass_real;
  return Real(1.0)/fma_rn(-Real(2.9442),pow_(static_cast<Real>(n),-Real(1.073)),Real(1.0));
}

template<class Real = double>
__device__ inline Real rcr_scale(Real raw, int n) {
  using namespace glass_real;
  // Native scales divide by the fused finite-population denominator. Forming
  // its reciprocal first introduces an additional rounding.
  return raw/fma_rn(-Real(2.9442),pow_(static_cast<Real>(n),-Real(1.073)),Real(1.0));
}

template<class Real = double>
__device__ inline bool rcr(double* sorted, int* indices, std::uint8_t* flags,
    int count, std::size_t stride, double* scratch0, double* scratch1,
    float limit, bool clip_low, bool clip_high, const double* quantiles = nullptr) {
  using namespace glass_real;
  if (count<0 || count>4096 || !stride || !isfinite_(limit) || limit<0) return false;
  if (!clip_low && !clip_high) return true;
  int first=0, last=count;
  for (int phase=0;phase<3;++phase) {
    while (last-first >= 3) {
      const int n=last-first;
      Real center=0, scale=0;
      if (phase<2) {
        const int middle=first+n/2;
        center=Real(sorted[static_cast<std::size_t>(middle)*stride]);
        if (!(n&1)) center=static_cast<Real>(__fmul_rn(__fadd_rn(static_cast<float>(center),
            static_cast<float>(Real(sorted[static_cast<std::size_t>(middle-1)*stride]))),.5f));
        for (int i=0;i<n;++i) scratch0[static_cast<std::size_t>(i)*stride]=to_double(abs_(Real(sorted[static_cast<std::size_t>(first+i)*stride])-center));
        const int fit_count=static_cast<int>(__fma_rn(.683,static_cast<double>(n),.317));
        if (!phase && fit_count>=8) {
          sort_work(scratch0,n,stride);
          const double* row=quantiles ? quantiles+static_cast<std::size_t>(n)*(n-1)/2 : nullptr;
          const LineModelT<Real> m=robust_line<Real>({scratch0,stride,n,row},fit_count,scratch1);
          if (!m.converged) return false;
          scale=m.valid ? rcr_scale<Real>(m.intercept+m.slope,n) :
              rcr_scale<Real>(scratch0[static_cast<std::size_t>(static_cast<int>(.683*n))*stride],n);
        } else scale=rcr_scale<Real>(select_rank(scratch0,n,static_cast<int>(.683*n),stride),n);
      } else {
        for (int i=first;i<last;++i) center+=Real(sorted[static_cast<std::size_t>(i)*stride]);
        center/=n;
        Real squares=0, residuals=0;
        for (int i=first;i<last;++i) {
          const Real residual=Real(sorted[static_cast<std::size_t>(i)*stride])-center;
          squares+=residual*residual; residuals+=residual;
        }
        scale=sqrt_((squares-residuals*residuals/n)/(n-1));
      }
      if (!isfinite_(center) || !isfinite_(scale)) return false;
      if (1.0 + to_double(scale) == 1.0) return true;
      const Real low=clip_low ? (Real(n)*Real(.5))*(1-erf_((center-Real(sorted[static_cast<std::size_t>(first)*stride]))/scale/Real(1.4142135623730950488016887242097))) : Real(0);
      const Real high=clip_high ? (Real(n)*Real(.5))*(1-erf_((Real(sorted[static_cast<std::size_t>(last-1)*stride])-center)/scale/Real(1.4142135623730950488016887242097))) : 0;
      const bool lower=clip_low && low<limit, upper=clip_high && high<limit;
      if (!lower && !upper) break;
      if (upper && (!lower || high<low)) {
        --last; flags[static_cast<std::size_t>(indices[static_cast<std::size_t>(last)*stride])*stride] |= 2;
      } else {
        flags[static_cast<std::size_t>(indices[static_cast<std::size_t>(first)*stride])*stride] |= 1; ++first;
      }
    }
  }
  return true;
}

}  // namespace glass_wbpp_robust_rejection
