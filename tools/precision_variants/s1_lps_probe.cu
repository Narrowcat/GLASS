// Build twice: frozen 1abcee21 sources first on include path, and current
// sources with -DS1_VARIANT. Each process records its precision selection.
#include "wbpp_linear_pattern_kernels.cu"
#include "wbpp_real.cuh"
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <random>

void glass_wbpp_measurement_normalize_xisf_device(const float*,std::size_t,float*){std::abort();}
using namespace glass_wbpp::lps_detail;
#ifdef S1_VARIANT
#define S1_LAUNCH(name,grid,block,args) glass_real::dispatch(glass_real::Component::lps,[&](auto tag){name<decltype(tag)><<<grid,block>>>args;})
#else
#define S1_LAUNCH(name,grid,block,args) name<<<grid,block>>>args
#endif

static void ck(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
static std::string prefix;
template<class T> static void dump(const char* name,const T* device,std::size_t n){
 std::vector<T> host(n);ck(cudaGetLastError());ck(cudaMemcpy(host.data(),device,n*sizeof(T),cudaMemcpyDeviceToHost));
 const std::string file=prefix+"."+name+(sizeof(T)==4?".f32":".f64");
 FILE* out=nullptr;fopen_s(&out,file.c_str(),"wb");if(!out)throw std::runtime_error("open output");
 if(fwrite(host.data(),sizeof(T),n,out)!=n)throw std::runtime_error("write output");fclose(out);
 std::printf("{\"field\":\"%s\",\"elements\":%zu}\n",name,n);
}
static std::vector<float> samples(std::size_t n,int kind){
 std::vector<float> v(n);std::mt19937 rng(973+kind);
 for(std::size_t i=0;i<n;++i){const double u=double(rng())/4294967296.0;
  double x=.12+(u-.5)*.008+(i%137==0?.6:0);
  if(kind==1)x=(u-.5)*.02;
  if(kind==2)x=std::nearbyint((u-.5)*300)/65535;
  if(kind==3)x=u<.3?-.2:u<.7?0:.3;
  v[i]=float(x);if(kind==3&&x==0&&i%2)v[i]=-0.f;
 }return v;
}
int main(int argc,char** argv){
 if(argc!=2)return 2;prefix=argv[1];
 std::printf("{\"precision\":\"%s\"}\n",glass_real::summary().c_str());
 try{
  const std::size_t ns[]={1,2,3,777,778,16385};
  for(std::size_t n:ns)for(int kind=0;kind<4;++kind){
   auto v=samples(n,kind);thrust::device_vector<float> d(v.begin(),v.end());thrust::device_vector<double> out(2);
   statistics(ptr(d),n,ptr(out));
   const std::string label="stats_"+std::to_string(n)+"_"+std::to_string(kind);dump(label.c_str(),ptr(out),2);
  }
  struct Shape{int sw,sh,tw,th,c,r;};
  const Shape shapes[]={{137,91,321,213,1,2},{137,91,73,49,2,5},{3,2,7,5,1,1},
   {1,1,5,7,1,1},{71,13,17,5,1,20},{321,213,41,27,1,42},{43,43,4,4,1,42}};
  for(int k=0;k<7;++k)for(int kind=0;kind<3;++kind){const auto g=shapes[k];
   auto v=samples(std::size_t(g.sw)*g.sh*g.c,kind);thrust::device_vector<float> in(v.begin(),v.end()),out(std::size_t(g.tw)*g.th*g.c);
   keys_resample(ptr(in),ptr(out),g.sw,g.sh,g.tw,g.th,g.c);
   std::string label="keys_"+std::to_string(k)+"_"+std::to_string(kind);dump(label.c_str(),ptr(out),out.size());
   mitchell_resample(ptr(in),ptr(out),g.sw,g.sh,g.tw,g.th,g.c,g.r);
   label="mitchell_"+std::to_string(k)+"_"+std::to_string(kind);dump(label.c_str(),ptr(out),out.size());
  }
  for(int w:{73,641,642}){const int h=9,channels=2,count=3;const std::size_t n=std::size_t(w)*h*channels;
   auto v=samples(n,0);thrust::device_vector<float> in(v.begin(),v.end()),model(n);
   const int lines[]={1,0,w-1,3,1,w-2,5,0,w/2};thrust::device_vector<int> table(lines,lines+count*3);
   thrust::device_vector<double> work(std::size_t(count)*w*channels),values(count*3);
   S1_LAUNCH(line_statistics,1,128,(ptr(in),ptr(model),ptr(table),count,w,h,false,5,ptr(work),ptr(values),channels));
   std::string label="serial_lines_"+std::to_string(w);dump(label.c_str(),ptr(values),values.size());
   S1_LAUNCH(line_statistics_cooperative,count,128,(ptr(in),ptr(model),ptr(table),count,w,h,false,5,ptr(work),ptr(values),channels));
   label="cooperative_lines_"+std::to_string(w);dump(label.c_str(),ptr(values),values.size());
   label="line_model_"+std::to_string(w);dump(label.c_str(),ptr(model),model.size());
  }
  const std::size_t n=1027;auto v=samples(n,0),other=samples(n,1);
  thrust::device_vector<float> in(v.begin(),v.end()),large(other.begin(),other.end()),out(n);
  const double hstats[]={.123456789,.003210987};thrust::device_vector<double> stats(hstats,hstats+2);
  S1_LAUNCH(reject_wavelet,blocks(n),128,(ptr(in),ptr(large),ptr(large),ptr(out),n,ptr(stats)));dump("reject",ptr(out),n);
  S1_LAUNCH(prepare_small_scale,blocks(n),128,(ptr(in),ptr(large),ptr(out),n,ptr(stats),7,n));dump("prepare",ptr(out),n);
  S1_LAUNCH(binarize,blocks(n),128,(ptr(in),ptr(out),n,ptr(stats),5.0,true));dump("binarize",ptr(out),n);
  ck(cudaDeviceSynchronize());return 0;
 }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
