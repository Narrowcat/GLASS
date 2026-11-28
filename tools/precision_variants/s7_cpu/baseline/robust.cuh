#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cmath>

// Independently implemented rank-line and Chauvenet rejection mathematics.
// All large workspaces are caller-owned strided device arrays; there is no
// frame-count-sized local allocation and no CPU image-statistics path.
namespace s7_baseline_robust {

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

__device__ inline double median_work(double* p, int n, std::size_t s) {
  const double upper = select_rank(p, n, n / 2, s);
  return n & 1 ? upper : (upper + select_rank(p, n, n / 2 - 1, s)) * .5;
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

__device__ inline double gaussian_quantile(int index, int population) {
  // Only the central inverse-erf branch is needed: RCR fits <=68.3% of
  // ordered absolute deviations. A generic erfinv differs by a few ULP;
  // medfit's sign objective can amplify this into a different rejection.
  // Pin the rational approximation's paired-polynomial evaluation and FMA
  // rounding verified at ImageIntegration 1.9.5 module RVA 0x87278..0x873bd.
  const double x=(static_cast<double>(index)+1.0-.317)*(1.0/population);
  const double weighted_x=x*.04515625;
  const double square=x*x;
  const double fourth=(square*.0625)*square;
  const double negative_part=__fma_rn(x,weighted_x,-fourth);
  const double positive_part=__fma_rn(-x,weighted_x,.032625390625);
  double numerator=__fma_rn(-(x*221.7735174063638),x,160.23136632609786)+11819.493347062295;
  numerator=(__fma_rn(positive_part,numerator,-(numerator*negative_part))+
      __fma_rn(-(x*5945.510345528596),x,4295.631224644411))+16235.862515167575;
  numerator=(__fma_rn(positive_part,numerator,-(numerator*negative_part))+
      __fma_rn(-(x*1213.721722346097),x,876.9139443950552))+697.062665343896;
  numerator=(__fma_rn(positive_part,numerator,-(numerator*negative_part))+
      __fma_rn(-(x*11.768172028095995),x,8.502504290299356))+1.1975323115670913;
  double denominator=__fma_rn(-(x*1306.6238197132136),x,944.0357097427968)+28729.085735721943;
  denominator=(__fma_rn(positive_part,denominator,-(denominator*negative_part))+
      __fma_rn(-(x*9826.973950023177),x,7099.988678891746))+21213.794301586597;
  denominator=(__fma_rn(positive_part,denominator,-(denominator*negative_part))+
      __fma_rn(-(x*1348.5490053561878),x,974.3266563698458))+687.1870074920579;
  denominator=(__fma_rn(positive_part,denominator,-(denominator*negative_part))+
      __fma_rn(-(x*10.578332675400228),x,7.642845357976665))+1.0;
  return ((numerator*x)/denominator)*1.4142135623730950488016887242097;
}

struct LineData {
  const double* y;
  std::size_t stride;
  int population;  // zero: Float32 rank abscissae; positive: RCR quantiles
  const double* quantiles = nullptr; // optional row for this population
  __device__ double x(int i) const {
    return quantiles ? quantiles[i] : population ? gaussian_quantile(i,population) : static_cast<double>(i);
  }
  __device__ double value(int i) const { return y[static_cast<std::size_t>(i) * stride]; }
  __device__ double product(double x, double y) const {
    return population ? x*y : static_cast<double>(__fmul_rn(static_cast<float>(x), static_cast<float>(y)));
  }
};

struct LineModel {
  double intercept = 0, slope = 0, deviation = 0;
  bool valid = true, converged = true;
};

// Four-lane summation explicitly models the public arithmetic contract of
// current PCL. Float data first rounds each product to Float32. Double data
// accumulates products with FMA; both collapse lanes in the same order.
__device__ inline void line_sums(const LineData& d, int n, double* sums) {
  double lanes[4][4] = {};
  int i = 0;
  const int block = d.population ? 4 : 8;
  for (; n-i >= block; i += block)
    for (int k = 0; k < 4; ++k) {
      const double x = d.x(i+k), y = d.value(i+k);
      if (d.population) {
        lanes[0][k] += x; lanes[1][k] += y;
        lanes[2][k] = __fma_rn(x, y, lanes[2][k]);
        lanes[3][k] = __fma_rn(x, x, lanes[3][k]);
      } else {
        const double xx = d.x(i+k+4), yy = d.value(i+k+4);
        lanes[0][k] += x+xx; lanes[1][k] += y+yy;
        lanes[2][k] += d.product(x,y)+d.product(xx,yy);
        lanes[3][k] += d.product(x,x)+d.product(xx,xx);
      }
    }
  double half[4][2];
  for (int j = 0; j < 4; ++j) {
    half[j][0] = lanes[j][0]+lanes[j][2];
    half[j][1] = lanes[j][1]+lanes[j][3];
  }
  if ((!d.population && n-i >= 4) || (d.population && n-i == 3)) {
    for (int k = 0; k < 2; ++k) {
      const double x = d.x(i+k), y = d.value(i+k);
      if (d.population) {
        half[0][k] += x; half[1][k] += y;
        half[2][k] = __fma_rn(x,y,half[2][k]);
        half[3][k] = __fma_rn(x,x,half[3][k]);
      } else {
        const double xx = d.x(i+k+2), yy = d.value(i+k+2);
        half[0][k] += x+xx; half[1][k] += y+yy;
        half[2][k] += d.product(x,y)+d.product(xx,yy);
        half[3][k] += d.product(x,x)+d.product(xx,xx);
      }
    }
    i += d.population ? 2 : 4;
  }
  for (int j = 0; j < 4; ++j) sums[j] = half[j][0]+half[j][1];
  for (; i < n; ++i) {
    const double x = d.x(i), y = d.value(i);
    sums[0] += x; sums[1] += y; sums[2] += d.product(x,y);
    sums[3] = d.population ? __fma_rn(x,x,sums[3]) : sums[3]+d.product(x,x);
  }
}

__device__ inline double line_chisq(const LineData& d, int n, double a, double b) {
  double c[4] = {};
  int i = 0;
  const int block = d.population ? 4 : 8;
  for (; n-i >= block; i += block)
    for (int k = 0; k < 4; ++k) {
      const double t = __fma_rn(-b,d.x(i+k),d.value(i+k)-a);
      if (d.population) c[k] = __fma_rn(t,t,c[k]);
      else {
        const double u = __fma_rn(-b,d.x(i+k+4),d.value(i+k+4)-a);
        c[k] += __fma_rn(t,t,u*u);
      }
    }
  double h[2] = {c[0]+c[2], c[1]+c[3]};
  if ((!d.population && n-i >= 4) || (d.population && n-i >= 2)) {
    for (int k = 0; k < 2; ++k) {
      const double t = __fma_rn(-b,d.x(i+k),d.value(i+k)-a);
      if (d.population) h[k] = __fma_rn(t,t,h[k]);
      else {
        const double u = __fma_rn(-b,d.x(i+k+2),d.value(i+k+2)-a);
        h[k] += __fma_rn(t,t,u*u);
      }
    }
    i += d.population ? 2 : 4;
  }
  double result = h[0]+h[1];
  for (; i < n; ++i) {
    const double t = __fma_rn(-b,d.x(i),d.value(i)-a);
    result = __fma_rn(t,t,result);
  }
  return result;
}

__device__ inline double line_objective(const LineData& d, int n, double b,
                                        double* work, double& a) {
  for (int i = 0; i < n; ++i) {
    const double residual = __fma_rn(-b,d.x(i),d.value(i));
    work[static_cast<std::size_t>(i)*d.stride] = d.population ? residual : static_cast<double>(static_cast<float>(residual));
  }
  a = median_work(work,n,d.stride);
  double sum = 0;
  for (int i = 0; i < n; ++i) {
    const double y = d.value(i), x = d.x(i);
    double residual = __fma_rn(-b,x,y-a);
    if (y != 0) residual /= fabs(y);
    if (fabs(residual) > 2.5e-16) sum += residual >= 0 ? x : -x;
  }
  return sum;
}

__device__ inline LineModel robust_line(const LineData& d, int n, double* work) {
  LineModel m;
  double sums[4]; line_sums(d,n,sums);
  const double sx=sums[0], sy=sums[1], sxy=sums[2], sxx=sums[3];
  const double det = __fma_rn(sxx,static_cast<double>(n),-(sx*sx));
  m.intercept = __fma_rn(-sx,sxy,sxx*sy)/det;
  m.slope = __fma_rn(-sx,sy,n*sxy)/det;
  const double variance = line_chisq(d,n,m.intercept,m.slope)*(1.0/det);
  if (variance > 0) {
    const double error = sqrt(variance);
    double last = m.slope;
    double f1 = line_objective(d,n,last,work,m.intercept);
    double b1 = m.slope, b2 = m.slope + (f1 >= 0 ? 3*error : -3*error);
    if (isfinite(b2) && b2 != m.slope) {
      last = b2;
      double f2 = line_objective(d,n,last,work,m.intercept);
      double step = b2-b1;
      int iterations = 0;
      while (f1*f2 > 0) {
        if (++iterations > 1024) { m.valid=false; m.converged=false; return m; }
        step = (b2-b1)*1.6;
        m.slope = step+b2; b1=b2; f1=f2; b2=m.slope; last=b2;
        f2 = line_objective(d,n,last,work,m.intercept);
      }
      for (double tolerance = error*.01; fabs(step) > tolerance;) {
        if (++iterations > 2048) { m.valid=false; m.converged=false; return m; }
        m.slope = __fma_rn(step,.5,b1);
        if (!isfinite(m.slope) || m.slope == b1 || m.slope == b2) break;
        last = m.slope;
        const double f = line_objective(d,n,last,work,m.intercept);
        if (f*f1 >= 0) { f1=f; b1=m.slope; } else b2=m.slope;
        step=b2-b1;
      }
    }
    for (int i = 0; i < n; ++i)
      m.deviation += fabs(__fma_rn(-last,d.x(i),d.value(i)-m.intercept));
  }
  m.deviation /= n;
  m.valid = isfinite(m.slope) && isfinite(m.intercept) && isfinite(m.deviation);
  return m;
}

__device__ inline bool linear_fit(double* sorted, int* indices, std::uint8_t* flags,
    int count, std::size_t stride, double* scratch0, double* scratch1,
    float low, float high, bool clip_low, bool clip_high, float* slope) {
  (void)scratch1;
  if (count < 0 || count > 4096 || !stride || !isfinite(low) || !isfinite(high) || low < 0 || high < 0) return false;
  if (slope) *slope = 0;
  if (count < 5 || (!clip_low && !clip_high)) return true;
  int n=count;
  while (n >= 3) {
    const LineModel m = robust_line({sorted,stride,0},n,scratch0);
    if (!m.converged) return false;
    if (!m.valid) {
      for (int i=0;i<n;++i) flags[static_cast<std::size_t>(indices[static_cast<std::size_t>(i)*stride])*stride] |= 3;
      return true;
    }
    const double scale = 2*m.deviation*sqrt(1+m.slope*m.slope);
    if (1+scale == 1) return true;
    int keep=0;
    for (int i=0;i<n;++i) {
      const std::size_t k=static_cast<std::size_t>(i)*stride;
      const double value=sorted[k], fit=m.intercept+m.slope*i;
      const bool reject_low=value<fit && clip_low && (fit-value)/scale>=low;
      const bool reject_high=value>=fit && clip_high && (value-fit)/scale>=high;
      if (reject_low || reject_high)
        flags[static_cast<std::size_t>(indices[k])*stride] |= reject_low ? 1 : 2;
      else {
        sorted[static_cast<std::size_t>(keep)*stride]=value;
        indices[static_cast<std::size_t>(keep)*stride]=indices[k]; ++keep;
      }
    }
    if (keep == n) {
      if (slope) *slope=static_cast<float>(m.slope<=0 ? 0 : (m.slope<1e7 ? atan(m.slope)/.78539816339744830961566084581988 : 1));
      return true;
    }
    n=keep;
  }
  return true;
}

__device__ inline double rcr_correction(int n) {
  return 1.0/__fma_rn(-2.9442,pow(static_cast<double>(n),-1.073),1.0);
}

__device__ inline double rcr_scale(double raw, int n) {
  // Native scales divide by the fused finite-population denominator. Forming
  // its reciprocal first introduces an additional rounding.
  return raw/__fma_rn(-2.9442,pow(static_cast<double>(n),-1.073),1.0);
}

__device__ inline bool rcr(double* sorted, int* indices, std::uint8_t* flags,
    int count, std::size_t stride, double* scratch0, double* scratch1,
    float limit, bool clip_low, bool clip_high, const double* quantiles = nullptr) {
  if (count<0 || count>4096 || !stride || !isfinite(limit) || limit<0) return false;
  if (!clip_low && !clip_high) return true;
  int first=0, last=count;
  for (int phase=0;phase<3;++phase) {
    while (last-first >= 3) {
      const int n=last-first;
      double center=0, scale=0;
      if (phase<2) {
        const int middle=first+n/2;
        center=sorted[static_cast<std::size_t>(middle)*stride];
        if (!(n&1)) center=static_cast<double>(__fmul_rn(__fadd_rn(static_cast<float>(center),
            static_cast<float>(sorted[static_cast<std::size_t>(middle-1)*stride])),.5f));
        for (int i=0;i<n;++i) scratch0[static_cast<std::size_t>(i)*stride]=fabs(sorted[static_cast<std::size_t>(first+i)*stride]-center);
        const int fit_count=static_cast<int>(__fma_rn(.683,static_cast<double>(n),.317));
        if (!phase && fit_count>=8) {
          sort_work(scratch0,n,stride);
          const double* row=quantiles ? quantiles+static_cast<std::size_t>(n)*(n-1)/2 : nullptr;
          const LineModel m=robust_line({scratch0,stride,n,row},fit_count,scratch1);
          if (!m.converged) return false;
          scale=m.valid ? rcr_scale(m.intercept+m.slope,n) :
              rcr_scale(scratch0[static_cast<std::size_t>(static_cast<int>(.683*n))*stride],n);
        } else scale=rcr_scale(select_rank(scratch0,n,static_cast<int>(.683*n),stride),n);
      } else {
        for (int i=first;i<last;++i) center+=sorted[static_cast<std::size_t>(i)*stride];
        center/=n;
        double squares=0, residuals=0;
        for (int i=first;i<last;++i) {
          const double residual=sorted[static_cast<std::size_t>(i)*stride]-center;
          squares+=residual*residual; residuals+=residual;
        }
        scale=sqrt((squares-residuals*residuals/n)/(n-1));
      }
      if (!isfinite(center) || !isfinite(scale)) return false;
      if (1+scale==1) return true;
      const double low=clip_low ? n*.5*(1-erf((center-sorted[static_cast<std::size_t>(first)*stride])/scale/1.4142135623730950488016887242097)) : 0;
      const double high=clip_high ? n*.5*(1-erf((sorted[static_cast<std::size_t>(last-1)*stride]-center)/scale/1.4142135623730950488016887242097)) : 0;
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

}  // namespace s7_baseline_robust
