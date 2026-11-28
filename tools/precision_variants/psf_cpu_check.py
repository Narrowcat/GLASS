"""CPU source-order check against frozen 1abcee21; no CUDA runtime is used.

This checks arithmetic/refactoring, not GPU code generation or synchronization.
Generated inputs are explicit synthetic cases, never presented as real catalogs.
"""
import argparse, json, os, re, subprocess
from pathlib import Path

root=Path(__file__).resolve().parents[2]
ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=root/'build/precision_s3_cpu');args=ap.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
def frozen(path):return subprocess.check_output(['git','show','1abcee21:'+path],cwd=root,text=True)
mock=r'''#pragma once
#include <cmath>
#include <cstring>
#include <barrier>
#define __host__
#define __device__
struct CpuDim {int x;};
thread_local CpuDim threadIdx;
std::barrier<>* cpu_barrier=nullptr;
inline void __syncthreads(){cpu_barrier->arrive_and_wait();}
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
inline long long __double_as_longlong(double d){long long q;std::memcpy(&q,&d,8);return q;}
inline double __longlong_as_double(long long q){double d;std::memcpy(&d,&q,8);return d;}
'''
(args.output/'cuda_runtime.h').write_text(mock)
def scalar_source(source,namespace,baseline):
    source=source[:source.index('#include "wbpp_psf_sa.cuh"')]
    variable=frozen('cpp/include/wbpp_psf_variable.cuh') if baseline else (root/'cpp/include/wbpp_psf_variable.cuh').read_text()
    source=source.replace('#include "wbpp_psf_variable.cuh"',variable)
    return source.replace('namespace {',f'namespace {namespace} {{',1)+'\n}\n'
prefix='''#include <algorithm>
#include <cmath>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <thread>
using std::min;using std::max;using std::isfinite;
'''
main=r'''
long long compared=0,mismatches=0;
long long cooperative_compared=0,cooperative_mismatches=0;
void check(double a,double b){++compared;if(__double_as_longlong(a)!=__double_as_longlong(b))++mismatches;}
void cooperative_check(double a,double b){++cooperative_compared;if(__double_as_longlong(a)!=__double_as_longlong(b))++cooperative_mismatches;}
template<class Real> void cooperative_cases(){
 const int widths[]={7,17,31},heights[]={9,19,5};
 for(int test=0;test<3;++test)for(int family=0;family<8;++family){
  int w=widths[test],h=heights[test];double p[8]={.02,.71,.37,-.19,2.17,1.31,.23,3.4};
  std::vector<double> samples(w*h);for(int k=0;k<w*h;++k)samples[k]=double(float(.02+.07*std::sin(double(k))));
  double reference_h[49],reference_g[7];candidate::normal_system<Real>(samples.data(),w,h,p,family,reference_h,reference_g);
  double reference_norm=candidate::residual_norm<Real>(samples.data(),w,h,p,family);
  for(bool prepared:{false,true}){
   candidate::cooperative_fixed::State<Real> a;candidate::cooperative_fixed_legacy::State<Real> b;double norm=0;
   std::barrier barrier(64);cpu_barrier=&barrier;std::vector<std::thread> lanes;
   for(int lane=0;lane<64;++lane)lanes.emplace_back([&,lane]{threadIdx.x=lane;
    if(prepared){candidate::cooperative_fixed::normal_cooperative(samples.data(),w,h,p,family,a);double value=candidate::cooperative_fixed::residual_norm_cooperative(samples.data(),w,h,p,family,a);if(lane==0)norm=value;}
    else {candidate::cooperative_fixed_legacy::normal_cooperative(samples.data(),w,h,p,family,b);double value=candidate::cooperative_fixed_legacy::residual_norm_cooperative(samples.data(),w,h,p,family,b);if(lane==0)norm=value;}
   });
   for(auto& lane:lanes)lane.join();auto actual_h=prepared?a.h:b.h,actual_g=prepared?a.g:b.g;
   for(int i=0;i<49;++i)cooperative_check(reference_h[i],actual_h[i]);for(int i=0;i<7;++i)cooperative_check(reference_g[i],actual_g[i]);cooperative_check(reference_norm,norm);
  }
  if(family==0){
   candidate::cooperative_circular::State<Real> state;double norm=0,hs[25],gs[5];
   candidate::circular_gaussian::normal_system<Real>(samples.data(),w,h,p,0,hs,gs);double rn=candidate::circular_gaussian::residual_norm<Real>(samples.data(),w,h,p,0);
   std::barrier barrier(256);cpu_barrier=&barrier;std::vector<std::thread> lanes;
   for(int lane=0;lane<256;++lane)lanes.emplace_back([&,lane]{threadIdx.x=lane;
    candidate::cooperative_circular::normal_cooperative(samples.data(),w,h,p,0,state);double value=candidate::cooperative_circular::residual_norm_cooperative(samples.data(),w,h,p,0,state);if(lane==0)norm=value;
   });
   for(auto& lane:lanes)lane.join();for(int i=0;i<25;++i)cooperative_check(hs[i],state.h[i]);for(int i=0;i<5;++i)cooperative_check(gs[i],state.g[i]);cooperative_check(rn,norm);
  }
 }
}
template<class Real> void variant(const char* name){
 double peak=0;int failures=0,evals=0,iterations=0;
 for(int family=0;family<8;++family){
  const int w=17,h=19;double p[8]={.02,.7,.27,-.19,2.1,1.7,.23,3};
  baseline::OrderedPSF source(p,family);std::vector<double> samples(w*h);
  for(int k=0;k<w*h;++k)samples[k]=double(float(p[0]+p[1]*source.kernel(k%w-(.5*(w-1)+p[2]),k/w-(.5*(h-1)+p[3]),k>=((w*h)&~3))+1e-5*std::sin(double(k))));
  double a[8],b[8];std::copy(p,p+8,a);std::copy(p,p+8,b);a[4]*=1.1;b[4]*=1.1;
  int e0,i0,e1,i1;int c0=baseline::fit(samples.data(),w,h,a,family,1e-8,e0,i0);
  int c1=candidate::fit<Real>(samples.data(),w,h,b,family,1e-8,e1,i1);
  for(int i=0;i<7;++i)peak=max(peak,std::fabs(a[i]-b[i]));
  if(c1<1||c1>3)++failures;evals+=e1;iterations+=i1;
 }
 std::printf("\"%s\":{\"max_parameter_abs_diff\":%.17g,\"failed_fits\":%d,\"evaluations\":%d,\"iterations\":%d}",name,peak,failures,evals,iterations);
}
int main(){
 const int widths[]={1,3,7,8,9,15,16,17,31,33},heights[]={1,3,5,7,9};
 for(int family=0;family<8;++family)for(int w:widths)for(int h:heights){
  double p[8]={.02,.71,.37,-.19,2.17,1.31,.23,3.4};
  baseline::OrderedPSF a(p,family);candidate::OrderedPSF<double> b(p,family);
  std::vector<double> samples(w*h);
  for(int k=0;k<w*h;++k){double dx=k%w-(.5*(w-1)+p[2]),dy=k/w-(.5*(h-1)+p[3]);bool tail=k>=((w*h)&~3);
   double ka=a.kernel(dx,dy,tail),kb=b.kernel(dx,dy,tail);check(ka,kb);
   double ja[7],jb[7];a.jac(dx,dy,tail,ka,ja);b.jac(dx,dy,tail,kb,jb);for(int i=0;i<7;++i)check(ja[i],jb[i]);
   samples[k]=double(float(.02+.7*ka+1e-5*std::sin(double(k))));
  }
  double ha[49],hb[49],ga[7],gb[7];baseline::normal_system(samples.data(),w,h,p,family,ha,ga);candidate::normal_system<double>(samples.data(),w,h,p,family,hb,gb);
  for(int i=0;i<49;++i)check(ha[i],hb[i]);for(int i=0;i<7;++i)check(ga[i],gb[i]);
  check(baseline::residual_norm(samples.data(),w,h,p,family),candidate::residual_norm<double>(samples.data(),w,h,p,family));
  double ca[25],cb[25],cg[5],dg[5];baseline::circular_gaussian::normal_system(samples.data(),w,h,p,0,ca,cg);candidate::circular_gaussian::normal_system<double>(samples.data(),w,h,p,0,cb,dg);
  for(int i=0;i<25;++i)check(ca[i],cb[i]);for(int i=0;i<5;++i)check(cg[i],dg[i]);
  check(baseline::circular_gaussian::residual_norm(samples.data(),w,h,p,0),candidate::circular_gaussian::residual_norm<double>(samples.data(),w,h,p,0));
  double va[64],vb[64],vg[8],vr[8];baseline::variable_moffat::normal_system(samples.data(),w,h,p,8,va,vg);candidate::variable_moffat::normal_system<double>(samples.data(),w,h,p,8,vb,vr);
  for(int i=0;i<64;++i)check(va[i],vb[i]);for(int i=0;i<8;++i)check(vg[i],vr[i]);
  check(baseline::variable_moffat::residual_norm(samples.data(),w,h,p,8),candidate::variable_moffat::residual_norm<double>(samples.data(),w,h,p,8));
 }
 // All public science fields and solver counters on explicit synthetic crops.
 for(int model=0;model<9;++model)for(bool circular:{false,true}){
  const int w=33,h=31,capacity=32768;std::vector<float> image(w*h);std::vector<double> wa(capacity*2),wb(capacity*2);
  double p[8]={.02,.7,.27,-.19,2.1,1.7,.23,3};baseline::OrderedPSF f(p,model==8?2:model);
  for(int k=0;k<w*h;++k)image[k]=float(.02+.7*f.kernel(k%w-(.5*(w-1)+p[2]),k/w-(.5*(h-1)+p[3]),k>=((w*h)&~3))+1e-5*std::sin(double(k)));
  const double star[6]={16.5,15.5,8,7,25,24};double a[GLASS_PSF_COLUMNS],b[GLASS_PSF_COLUMNS];
  baseline::fit_source(image.data(),w,h,star,0,a,wa.data(),capacity,model,true,1.,1e-8,1.5,.1,0.,false,circular);
  candidate::fit_source<double>(image.data(),w,h,star,0,b,wb.data(),capacity,model,true,1.,1e-8,1.5,.1,0.,false,circular);
  for(int i=0;i<GLASS_PSF_COLUMNS;++i)check(a[i],b[i]);
 }
 cooperative_cases<double>();cooperative_cases<glass_real::df64>();cooperative_cases<float>();
 std::printf("{\"gpu_executed\":false,\"synthetic\":true,\"double_comparisons\":%lld,\"double_bit_mismatches\":%lld,\"cooperative_host_barrier_comparisons\":%lld,\"cooperative_bit_mismatches\":%lld,",compared,mismatches,cooperative_compared,cooperative_mismatches);
 variant<double>("fp64");std::printf(",");variant<glass_real::df64>("df64");std::printf(",");variant<float>("fp32");
 std::printf(",\"state_bytes\":{\"prepared64_fp64\":%zu,\"prepared64_fp32\":%zu,\"legacy64_fp64\":%zu,\"legacy64_fp32\":%zu,\"circular256_fp64\":%zu,\"circular256_fp32\":%zu}}\n",
  sizeof(candidate::cooperative_fixed::State<double>),sizeof(candidate::cooperative_fixed::State<float>),
  sizeof(candidate::cooperative_fixed_legacy::State<double>),sizeof(candidate::cooperative_fixed_legacy::State<float>),
  sizeof(candidate::cooperative_circular::State<double>),sizeof(candidate::cooperative_circular::State<float>));
 return mismatches||cooperative_mismatches?1:0;
}
'''
source=prefix+scalar_source(frozen('cpp/cuda/wbpp_psf_kernels.cu'),'baseline',True)+scalar_source((root/'cpp/cuda/wbpp_psf_kernels.cu').read_text(),'candidate',False)+main
layouts=''
for filename in ['wbpp_psf_cooperative.cuh','wbpp_psf_cooperative_legacy.cuh','wbpp_psf_circular_cooperative.cuh']:
    ns={'wbpp_psf_cooperative.cuh':'cooperative_fixed','wbpp_psf_cooperative_legacy.cuh':'cooperative_fixed_legacy','wbpp_psf_circular_cooperative.cuh':'cooperative_circular'}[filename]
    for baseline in [True,False]:
        text=frozen('cpp/include/'+filename) if baseline else (root/'cpp/include'/filename).read_text()
        begin=text.index('namespace '+ns)
        begin_state=text.index('struct State',begin);end_state=text.index('\n};',begin_state)+3
        # Includes the SAMPLE_WINDOW and sampling-state declarations as well.
        state_prefix=text[begin:end_state]
        if not baseline:
            begin_functions=text.index('__device__ double residual_norm_cooperative')
            begin_functions=text.rfind('template<class Real>',end_state,begin_functions)
            end_functions=text.index('template<class Real>\n__device__ int fit_cooperative',begin_functions)
            functions=text[begin_functions:end_functions]
            if 'ordered_dot_strided' in text:
                begin_dot=text.index('template<int stride_a')
                functions=text[begin_dot:begin_functions]+functions
            text=state_prefix+'\n'+functions
        else:text=state_prefix
        outer='baseline' if baseline else 'candidate'
        layouts+='namespace '+outer+' {\n'+text+'\n}}\n'
    layouts+=f'static_assert(sizeof(baseline::{ns}::State)==sizeof(candidate::{ns}::State<double>),"Double layout changed");\n'
source=source[:source.index('long long compared=')]+layouts+source[source.index('long long compared='):]
cpp=args.output/'psf_cpu.cpp';cpp.write_text(source)
vswhere=Path(os.environ.get('ProgramFiles(x86)','C:/Program Files (x86)'))/'Microsoft Visual Studio/Installer/vswhere.exe'
vs=Path(subprocess.check_output([str(vswhere),'-latest','-products','*','-property','installationPath'],text=True).strip())
script=args.output/'compile_cpu.cmd';script.write_text(f'@echo off\ncall "{vs / "VC/Auxiliary/Build/vcvars64.bat"}" >nul\ncl /nologo /std:c++20 /O2 /fp:strict /EHsc /I"{args.output}" /I"{root / "cpp/include"}" "{cpp}" /Fe:"{args.output / "psf_cpu.exe"}" /Fo:"{args.output / "psf_cpu.obj"}"\n')
r=subprocess.run(['cmd','/d','/c',str(script)],capture_output=True,text=True,errors='replace');(args.output/'compile.log').write_text(r.stdout+r.stderr,encoding='utf-8')
if r.returncode:print(r.stdout+r.stderr);raise SystemExit(r.returncode)
r=subprocess.run([str(args.output/'psf_cpu.exe')],capture_output=True,text=True,errors='replace');print(r.stdout+r.stderr)
(args.output/'results.json').write_text(r.stdout)
raise SystemExit(r.returncode)
