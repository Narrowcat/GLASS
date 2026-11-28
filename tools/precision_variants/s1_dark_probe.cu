#include "wbpp_dark_optimization_kernels.cu"
#include "wbpp_real.cuh"
#include <cstdio>
#include <cstring>
#include <random>

// The host-input probe exercises production statistics and all three objective
// schedules; these device-input workspace methods are never called.
std::unique_lock<std::mutex> WbppCalibrationWorkspace::acquire(){std::abort();}
char* WbppCalibrationWorkspace::allocate(std::size_t){std::abort();}
void WbppCalibrationWorkspace::deallocate(char*,std::size_t) noexcept {std::abort();}
int WbppCalibrationWorkspace::device_id()const{std::abort();}
void WbppCalibrationWorkspace::record_transfer(std::size_t,std::size_t,std::size_t)const{std::abort();}
static unsigned long long bits(double v){unsigned long long b;std::memcpy(&b,&v,8);return b;}
static unsigned bits(float v){unsigned b;std::memcpy(&b,&v,4);return b;}
int main(){
 std::printf("{\"precision\":\"%s\"}\n",glass_real::summary().c_str());
 struct Case{int w,h,c,bin,window,kind;float threshold;};
 const Case cases[]={{321,213,1,1,0,0,0},{320,214,1,2,0,1,0},{73,49,3,1,0,0,0},
  {333,222,1,1,0,2,0},{64,48,1,1,0,0,.5f},{2,1,1,1,0,0,0},{321,213,1,1,1,0,0},
  {321,213,1,1,65,0,0},{321,214,3,2,0,0,.002f}};
 int failures=0;
 for(int k=0;k<9;++k){const auto g=cases[k];const std::size_t n=std::size_t(g.w)*g.h*g.c;
  std::vector<float> light(n),dark(n);std::mt19937 rng(217+k);
  for(std::size_t i=0;i<n;++i){const double u=double(rng())/4294967296.0,v=double(rng())/4294967296.0;
   double d=(u-.5)*.001+(i%137==0?.04:0);
   if(g.kind==1)d=std::nearbyint(d*65535)/65535;
   if(g.kind==2)d=i%197?.001:.003;
   dark[i]=float(d);light[i]=float(.12+(v-.5)*.006+.97*d);
  }
  for(int schedule=0;schedule<3;++schedule){const unsigned csr=_mm_getcsr();
   if(schedule==2)_mm_setcsr(csr|0x8040u);
   try{const auto r=glass_wbpp_dark_optimization(light.data(),dark.data(),g.w,g.h,g.c,g.c,3.f,g.threshold,g.window,g.bin,schedule!=0);
    _mm_setcsr(csr);
    std::printf("{\"case\":%d,\"schedule\":%d,\"combination\":\"%s\",\"disabled\":%s,\"channels\":[",k,schedule,r.row_combination.c_str(),r.disabled?"true":"false");
    for(int c=0;c<g.c;++c){if(c)std::printf(",");std::printf("{\"factor\":%.9g,\"factor_bits\":\"%08x\",\"evaluations\":%d,\"median\":%.17g,\"mad\":%.17g,\"threshold\":%.17g,\"median_bits\":\"%016llx\",\"mad_bits\":\"%016llx\",\"threshold_bits\":\"%016llx\",\"retained\":%llu}",r.factors[c],bits(r.factors[c]),r.evaluations[c],r.medians[c],r.mads[c],r.thresholds[c],bits(r.medians[c]),bits(r.mads[c]),bits(r.thresholds[c]),(unsigned long long)r.retained[c]);}
    std::printf("]}\n");
   }catch(const std::exception& e){_mm_setcsr(csr);++failures;std::printf("{\"case\":%d,\"schedule\":%d,\"failure\":\"%s\"}\n",k,schedule,e.what());}
  }
 }
 std::printf("{\"failures\":%d}\n",failures);return failures?1:0;
}
