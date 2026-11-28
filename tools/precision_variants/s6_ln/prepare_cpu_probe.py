"""Extract the actual scalar bodies and shared Real arithmetic for CPU review.

Host libm and explicit rounded host operators replace CUDA intrinsics. This
checks formulas/boundaries, not CUDA synchronization or GPU library functions.
"""
from pathlib import Path
import re
from source_check import ROOT,function
HERE=Path(__file__).parent
t=(ROOT/'cpp/cuda/wbpp_ln_estimator_kernels.cu').read_text()
real=(ROOT/'cpp/include/wbpp_real.cuh').read_text().replace('#include <cuda_runtime.h>','')
code='''#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <array>
#include <algorithm>
#include <random>
#include <limits>
using std::min;using std::max;using std::isfinite;using std::isnan;
#define CUDART_NAN (std::numeric_limits<double>::quiet_NaN())
template<class T>T cpu_add(T a,T b){return a+b;}
template<class T>T cpu_sub(T a,T b){return a-b;}
template<class T>T cpu_mul(T a,T b){return a*b;}
template<class T>T cpu_div(T a,T b){return a/b;}
struct ProbeCounts {int evaluations=0,expansions=0,bisections=0,expansion_cap=0,bisection_cap=0;};
ProbeCounts probe_counts;
'''+real+'\n'+function(t,'ln_cast_int')+'\n'
names=['select_k','median_work','sorted_median','l1_objective','l1_at_one','vector_moments','broad_bspline','extrapolate','process_spline_weights','process_spline']
for name in names:
    def instrument(body):
        if name=='l1_objective':
            b=body.index('{');body=body[:b+1]+'\n++probe_counts.evaluations;'+body[b+1:]
        if name=='l1_at_one':
            body=body.replace('++expand) {','++expand) {\n++probe_counts.expansions;if(expand==255)probe_counts.expansion_cap=1;')
            body=body.replace('++iteration) {','++iteration) {\n++probe_counts.bisections;if(iteration==255)probe_counts.bisection_cap=1;')
        return body
    code+=instrument(function(t,name))+'\n'
    if name!='select_k':code+='template<class Real>\n'+instrument(function(t,name+'_r'))+'\n'
start=t.index('namespace glass_ln_fill_math {')
end=t.index('}  // namespace glass_ln_fill_math',start)+len('}  // namespace glass_ln_fill_math')
code+=t[start:end]+'\n'
test=r'''
struct Stats {int cases=0,diff=0,nonfinite=0,evaluations=0,expansions=0,bisections=0,expansion_cap=0,bisection_cap=0;double abs=0,rel=0;};
void record(Stats& s,double expected,double value){
  ++s.cases;if(!isfinite(value)||!isfinite(expected)){++s.nonfinite;return;}
  if(std::memcmp(&expected,&value,sizeof(double)))++s.diff;
  double a=std::fabs(value-expected);s.abs=max(s.abs,a);
  if(expected!=0)s.rel=max(s.rel,a/std::fabs(expected));
}
template<class Real> std::array<Stats,6> run(){
  std::array<Stats,6> s;std::mt19937_64 rng(6606);std::uniform_real_distribution<double> d(-1,1);
  for(int c=0;c<2000;++c){
    double x=d(rng)*2,y=d(rng)*2;
    record(s[0],broad_bspline(x),glass_real::to_double(broad_bspline_r<Real>(Real(x))));
    double grid[16];for(auto& a:grid)a=d(rng);
    double fx=(d(rng)+1)/2,fy=(d(rng)+1)/2;
    record(s[1],glass_ln_fill_math::interpolate(grid,4,fx,fy),
      glass_real::to_double(glass_ln_fill_math::interpolate_r<Real>(grid,4,Real(fx),Real(fy))));
    float model[80];for(auto& a:model)a=float(d(rng));
    double qx=(d(rng)+1)*4.5,qy=(d(rng)+1)*3.5;
    record(s[2],process_spline(model,10,8,qx,qy),
      glass_real::to_double(process_spline_r<Real>(model,10,8,Real(qx),Real(qy))));
    record(s[3],extrapolate(x,y,fx,2),glass_real::to_double(extrapolate_r<Real>(Real(x),Real(y),Real(fx),2)));
  }
  const int sizes[]={1,2,3,7,8,15,16,17,63,64,65,257,65535,65536,65537};
  for(int n:sizes)for(int c=0;c<4;++c){
    std::vector<double> values(n);for(auto& a:values)a=0.4+0.05*d(rng);
    double center=c==0?0:c==1?0.4:c==2?0.40000000001:1.0;
    double sum=0,sq=0;Real rsum=0,rsq=0;
    vector_moments(values.data(),n,center,sum,sq);
    vector_moments_r<Real>(values.data(),n,Real(center),rsum,rsq);
    record(s[4],sum,glass_real::to_double(rsum));record(s[4],sq,glass_real::to_double(rsq));
  }
  for(int n:{7,8,31,32,63,64,127,128})for(int c=0;c<25;++c){
    std::vector<double> x(n),y(n),work(n),rwork(n);
    // Quantiles and sorted deviations are both increasing in the real fit.
    for(int i=0;i<n;++i){x[i]=0.01+i*0.02;y[i]=0.05+0.8*x[i]+d(rng)*0.003;}
    const double expected=l1_at_one(x.data(),y.data(),n,work.data());probe_counts={};
    const double value=glass_real::to_double(l1_at_one_r<Real>(x.data(),y.data(),n,rwork.data()));
    record(s[5],expected,value);
    s[5].evaluations+=probe_counts.evaluations;s[5].expansions+=probe_counts.expansions;s[5].bisections+=probe_counts.bisections;
    s[5].expansion_cap+=probe_counts.expansion_cap;s[5].bisection_cap+=probe_counts.bisection_cap;
  }
  return s;
}
void print(const char* mode,Stats s){printf("\"%s\":{\"cases\":%d,\"different\":%d,\"nonfinite\":%d,\"max_abs\":%.17g,\"max_rel\":%.17g,\"evaluations\":%d,\"expansions\":%d,\"bisections\":%d,\"expansion_cap_cases\":%d,\"bisection_cap_cases\":%d}",mode,s.cases,s.diff,s.nonfinite,s.abs,s.rel,s.evaluations,s.expansions,s.bisections,s.expansion_cap,s.bisection_cap);}
void print_groups(const char* mode,std::array<Stats,6> s){
  const char* names[]={"broad_bspline","repair_spline","process_spline","extrapolation","moments","l1_fit"};
  printf("\"%s\":{",mode);for(int i=0;i<6;++i){if(i)printf(",");print(names[i],s[i]);}printf("}");
}
int main(){auto d=run<double>(),df=run<glass_real::df64>(),f=run<float>();printf("{");print_groups("fp64",d);printf(",");print_groups("df64",df);printf(",");print_groups("fp32",f);printf("}\n");for(auto s:d)if(s.diff||s.nonfinite)return 1;return 0;}
'''
code+=test
for name in ['__host__','__device__','__forceinline__']:code=code.replace(name,'')
for old,new in {'__dadd_rn':'cpu_add','__fadd_rn':'cpu_add','__dsub_rn':'cpu_sub','__fsub_rn':'cpu_sub','__dmul_rn':'cpu_mul','__fmul_rn':'cpu_mul','__ddiv_rn':'cpu_div','__fdiv_rn':'cpu_div','__fma_rn':'std::fma','__fmaf_rn':'std::fma','__dsqrt_rn':'std::sqrt'}.items():code=code.replace(old,new)
(HERE/'cpu_probe.cpp').write_text(code)
