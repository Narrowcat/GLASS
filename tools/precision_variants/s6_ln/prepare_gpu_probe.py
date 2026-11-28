"""Create a bounded isolated GPU harness from actual production functions.

Preparing/compiling is CPU-only. Execute gpu_probe.exe only in the GPU window
allocated by the root agent. No native module or raw image is loaded.
"""
from pathlib import Path
from source_check import ROOT,function
HERE=Path(__file__).parent
t=(ROOT/'cpp/cuda/wbpp_ln_estimator_kernels.cu').read_text()
private=t[t.index('namespace {',t.index('namespace glass_ln_fill_math')):]
ms=(ROOT/'cpp/cuda/wbpp_ln_multiscale.cuh').read_text()
def struct(text,name):
    start=text.index('struct '+name+' {');i=text.index('{',start)+1;depth=1
    while depth:
        if text[i]=='{':depth+=1
        elif text[i]=='}':depth-=1
        i+=1
    return text[start:i+1]
code='''#include <cuda_runtime.h>
#include <math_constants.h>
#include "wbpp_real.cuh"
#include "wbpp_ln_estimator.hpp"
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <vector>
#include <random>
#include <stdexcept>
using std::min;using std::max;
'''
for n in ['ln_int_rn','ln_cast_int','ln_ceil','ln_erf','ln_erfinv']:
    code+=function(t,n)+'\n'
code+='template<class Real>\n'+struct(t,'LNArithmeticResult')+'\n'
start=t.index('namespace glass_ln_fill_math {');end=t.index('}  // namespace glass_ln_fill_math',start)+len('}  // namespace glass_ln_fill_math')
code+=t[start:end]+'\n'
for n in ['select_k','median_work','sorted_median','heap_sort','correction','l1_objective','l1_at_one','robust_deviation','probability','vector_moments','robust_kernel','mirror','broad_bspline','model_horizontal','model_vertical','select_float','sampling_nodes','sampling_geometry','sampling_geometry_cooperative','shepard_grid','extrapolate','pad_grid_x','pad_grid_y','interpolate_zeros','process_spline_weights','process_spline','apply_process_kernel']:
    code+=function(private,n)+'\n'
    if n not in ['select_k','heap_sort','mirror','select_float']:
        code+='template<class Real>\n'+function(private,n+'_r')+'\n'
code+='namespace glass_ln_multiscale {\n'
for n in ['FitControl','MedianScratch','CooperativeState']:code+=struct(ms,n)+'\n'
code+='template<class Real>\n'+struct(ms,'FitControlR')+'\n'
for n in ['multiscale_probability','advance_l1_bisection','advance_l1_bracket','begin_robust_iteration','advance_l1_objective','reject_robust_tails','ordered_key','ordered_value','cooperative_median','cooperative_deviations','cooperative_ordered_sum','cooperative_fit_initial','cooperative_initialize','cooperative_robust_kernel']:
    code+=function(ms,n)+'\n'
    if n not in ['ordered_key','ordered_value','cooperative_initialize']:
        code+='template<class Real>\n'+function(ms,n+'_r')+'\n'
code+='}\n'
code+=r'''
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Buffer {
  T* p=nullptr;std::size_t n;Buffer(std::size_t count):n(count){check(cudaMalloc(&p,n*sizeof(T)));}
  ~Buffer(){cudaFree(p);}void put(const std::vector<T>& v){check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
  std::vector<T> get(){std::vector<T> v(n);check(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
template<class T>void compare(const char* mode,const char* name,const std::vector<T>& a,const std::vector<T>& b){
  int changed=0,nonfinite=0;double abs=0,rel=0;
  for(std::size_t i=0;i<a.size();++i){if(std::memcmp(&a[i],&b[i],sizeof(T)))++changed;
    if(!std::isfinite(double(b[i]))){++nonfinite;continue;}double err=std::fabs(double(a[i])-double(b[i]));abs=max(abs,err);if(a[i]!=0)rel=max(rel,err/std::fabs(double(a[i])));}
  printf("{\"mode\":\"%s\",\"scope\":\"%s\",\"count\":%llu,\"different\":%d,\"nonfinite\":%d,\"max_abs\":%.17g,\"max_rel\":%.17g}\n",mode,name,(unsigned long long)a.size(),changed,nonfinite,abs,rel);
  if(!strcmp(mode,"fp64")&&changed)throw std::runtime_error("FP64 mismatch");
}
template<class Real>void run(const char* mode){
  constexpr int w=129,h=97,gw=9,gh=7,n=w*h;
  std::vector<float> reference(n),target(n);std::mt19937 rng(6606);std::uniform_real_distribution<float> d(0,1);
  for(int i=0;i<n;++i){target[i]=.12f+.03f*d(rng);reference[i]=1.017f*target[i]+.001f+float(i%w)*.000001f;}
  Buffer<float> ref(n),tar(n),a(gw*gh),b(gw*gh),ra(gw*gh),rb(gw*gh);ref.put(reference);tar.put(target);
  Buffer<double> mid(gw*h),weights(gw),rmid(gw*h),rweights(gw);
  model_horizontal<<<(gw*h+127)/128,128>>>(ref.p,tar.p,w,h,gw,32,1.017f,false,mid.p,weights.p);
  model_vertical<<<(gw*gh+127)/128,128>>>(mid.p,weights.p,h,gw,gh,32,1.017f,a.p,b.p);
  if constexpr(std::is_same<Real,double>::value){
    model_horizontal<<<(gw*h+127)/128,128>>>(ref.p,tar.p,w,h,gw,32,1.017f,false,rmid.p,rweights.p);
    model_vertical<<<(gw*gh+127)/128,128>>>(rmid.p,rweights.p,h,gw,gh,32,1.017f,ra.p,rb.p);
  }else{
    model_horizontal_r<Real><<<(gw*h+127)/128,128>>>(ref.p,tar.p,w,h,gw,32,1.017f,false,rmid.p,rweights.p);
    model_vertical_r<Real><<<(gw*gh+127)/128,128>>>(rmid.p,rweights.p,h,gw,gh,32,1.017f,ra.p,rb.p);
  }
  check(cudaGetLastError());compare(mode,"model_mid",mid.get(),rmid.get());compare(mode,"model_offset",b.get(),rb.get());
  Buffer<float> applied(n),rapplied(n);
  apply_process_kernel<<<(n+255)/256,256>>>(tar.p,applied.p,a.p,b.p,w,h,gw,gh,0,false);
  if constexpr(std::is_same<Real,double>::value)apply_process_kernel<<<(n+255)/256,256>>>(tar.p,rapplied.p,ra.p,rb.p,w,h,gw,gh,0,false);
  else apply_process_kernel_r<Real><<<(n+255)/256,256>>>(tar.p,rapplied.p,ra.p,rb.p,w,h,gw,gh,0,false);
  compare(mode,"model_apply",applied.get(),rapplied.get());
  constexpr int cols=9,rows=7,nodes_n=cols*rows,delta=16,side=17;
  Buffer<float> node_scratch(nodes_n*side*side),rnode_scratch(nodes_n*side*side);
  Buffer<double> nodes(nodes_n*3),rnodes(nodes_n*3),geo(4),rgeo(4),grid((gw+4)*(gh+4)),rgrid((gw+4)*(gh+4)),filled(n),rfilled(n);
  sampling_nodes<<<1,128>>>(tar.p,w,h,delta,cols,rows,node_scratch.p,nodes.p);
  sampling_geometry_cooperative<<<1,256>>>(nodes.p,nodes_n,geo.p);
  if constexpr(std::is_same<Real,double>::value){sampling_nodes<<<1,128>>>(tar.p,w,h,delta,cols,rows,rnode_scratch.p,rnodes.p);sampling_geometry_cooperative<<<1,256>>>(rnodes.p,nodes_n,rgeo.p);}
  else{sampling_nodes_r<Real><<<1,128>>>(tar.p,w,h,delta,cols,rows,rnode_scratch.p,rnodes.p);sampling_geometry_cooperative_r<Real><<<1,256>>>(rnodes.p,nodes_n,rgeo.p);}
  compare(mode,"nodes",nodes.get(),rnodes.get());compare(mode,"geometry",geo.get(),rgeo.get());
  shepard_grid<<<1,128>>>(nodes.p,geo.p,cols,rows,w,h,delta,gw,gh,grid.p);pad_grid_x<<<1,128>>>(grid.p,gw,gh);pad_grid_y<<<1,128>>>(grid.p,gw,gh);
  interpolate_zeros<<<(n+255)/256,256>>>(tar.p,w,h,grid.p,gw,filled.p);
  if constexpr(std::is_same<Real,double>::value){shepard_grid<<<1,128>>>(rnodes.p,rgeo.p,cols,rows,w,h,delta,gw,gh,rgrid.p);pad_grid_x<<<1,128>>>(rgrid.p,gw,gh);pad_grid_y<<<1,128>>>(rgrid.p,gw,gh);interpolate_zeros<<<(n+255)/256,256>>>(tar.p,w,h,rgrid.p,gw,rfilled.p);}
  else{shepard_grid_r<Real><<<1,128>>>(rnodes.p,rgeo.p,cols,rows,w,h,delta,gw,gh,rgrid.p);pad_grid_x_r<Real><<<1,128>>>(rgrid.p,gw,gh);pad_grid_y_r<Real><<<1,128>>>(rgrid.p,gw,gh);interpolate_zeros_r<Real><<<(n+255)/256,256>>>(tar.p,w,h,rgrid.p,gw,rfilled.p);}
  compare(mode,"repair",filled.get(),rfilled.get());
  for(int count:{63,64,65,257,1024}){
    std::vector<double> values(count);for(int i=0;i<count;++i)values[i]=.98+.04*(i+0.5)/count+0.00001*d(rng);
    values.front()=.35;values.back()=2.5;std::sort(values.begin(),values.end());
    Buffer<double> input(count),scratch(3*count),rscratch(3*count);input.put(values);Buffer<GlassLNRobustResult> out(1),rout(1);
    robust_kernel<<<1,1>>>(input.p,count,.5,20000,scratch.p,out.p);
    if constexpr(std::is_same<Real,double>::value)robust_kernel<<<1,1>>>(input.p,count,.5,20000,rscratch.p,rout.p);
    else robust_kernel_r<Real><<<1,1>>>(input.p,count,.5,20000,rscratch.p,rout.p);
    auto base=out.get()[0],result=rout.get()[0];
    printf("{\"mode\":\"%s\",\"scope\":\"serial_robust\",\"count\":%d,\"base_begin\":%d,\"begin\":%d,\"base_end\":%d,\"end\":%d,\"base_iterations\":%d,\"iterations\":%d,\"base_status\":%d,\"status\":%d,\"base_location\":%.17g,\"location\":%.17g,\"base_scale\":%.17g,\"scale\":%.17g}\n",mode,count,base.begin,result.begin,base.end,result.end,base.iterations,result.iterations,base.status,result.status,base.location,result.location,base.scale,result.scale);
    compare(mode,"robust_coefficients",std::vector<double>{base.location,base.scale},std::vector<double>{result.location,result.scale});
    Buffer<double> ms_scratch(4*count),rms_scratch(4*count);Buffer<unsigned long long> keys(count),rkeys(count);
    Buffer<glass_ln_multiscale::CooperativeState> state(1),rstate(1);
    glass_ln_multiscale::cooperative_initialize<<<1,1>>>(state.p,count);glass_ln_multiscale::cooperative_initialize<<<1,1>>>(rstate.p,count);
    auto run_ms=[&](bool lower){int done=0;while(!done){
      double* work=lower?rms_scratch.p:ms_scratch.p;auto* st=lower?rstate.p:state.p;auto* key=lower?rkeys.p:keys.p;
      if constexpr(std::is_same<Real,double>::value)glass_ln_multiscale::cooperative_robust_kernel<<<1,256>>>(input.p,.5,work,work+count,work+2*count,work+3*count,key,st);
      else if(lower)glass_ln_multiscale::cooperative_robust_kernel_r<Real><<<1,256>>>(input.p,.5,work,work+count,work+2*count,work+3*count,key,st);
      else glass_ln_multiscale::cooperative_robust_kernel<<<1,256>>>(input.p,.5,work,work+count,work+2*count,work+3*count,key,st);
      check(cudaGetLastError());check(cudaMemcpy(&done,&st->done,sizeof(done),cudaMemcpyDeviceToHost));}};
    run_ms(false);run_ms(true);base=state.get()[0].result;result=rstate.get()[0].result;
    printf("{\"mode\":\"%s\",\"scope\":\"multiscale_robust\",\"count\":%d,\"base_begin\":%d,\"begin\":%d,\"base_end\":%d,\"end\":%d,\"base_iterations\":%d,\"iterations\":%d,\"base_status\":%d,\"status\":%d}\n",mode,count,base.begin,result.begin,base.end,result.end,base.iterations,result.iterations,base.status,result.status);
    compare(mode,"multiscale_coefficients",std::vector<double>{base.location,base.scale},std::vector<double>{result.location,result.scale});
  }
}
int main(){try{printf("{\"precision_summary\":\"%s\",\"probe\":\"S6 isolated arithmetic\"}\n",glass_real::summary().c_str());run<double>("fp64");run<glass_real::df64>("df64");run<float>("fp32");check(cudaDeviceSynchronize());return 0;}catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}}
'''
(HERE/'gpu_probe.cu').write_text(code)
