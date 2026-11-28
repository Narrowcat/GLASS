// Run only in the root's scheduled serial GPU window. No timing is performed.
#include "build/extracted_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

void check(cudaError_t result) {
  if(result!=cudaSuccess){std::fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(result));std::exit(2);}
}
template<class T> struct Device {
  T* p=nullptr; std::size_t n;
  explicit Device(std::size_t count):n(count){check(cudaMalloc(&p,n*sizeof(T)));}
  ~Device(){cudaFree(p);}
  void set(const std::vector<T>& v){check(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
  std::vector<T> get(){std::vector<T> v(n);check(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
int cases=0;
long long mismatches[3]={};
double maximum[3]={};
long long mrs_mask_flips[3]={};
long long nonfinite[3]={},reference_nonfinite[3]={},detector_flag_flips[3]={};
double maximum_relative[3]={};
const char* precisions[3]={"fp64","df64","fp32"};
FILE* evidence=nullptr;
void values_json(const std::vector<double>& v){
  std::fputc('[',evidence);for(std::size_t i=0;i<v.size();++i){if(i)std::fputc(',',evidence);
    if(std::isfinite(v[i]))std::fprintf(evidence,"%.17g",v[i]);else std::fprintf(evidence,"\"%s\"",std::isnan(v[i])?"NaN":v[i]>0?"+Inf":"-Inf");}
  std::fputc(']',evidence);
}
void bits_json(const std::vector<double>& v){
  std::fputc('[',evidence);for(std::size_t i=0;i<v.size();++i){if(i)std::fputc(',',evidence);std::uint64_t raw;std::memcpy(&raw,&v[i],sizeof(raw));std::fprintf(evidence,"\"%016llx\"",static_cast<unsigned long long>(raw));}
  std::fputc(']',evidence);
}
void compare(const std::vector<double>& reference,const std::vector<double>& actual,int mode,const char* label) {
  std::fprintf(evidence,"{\"case\":%d,\"actual_precision\":\"%s\",\"label\":\"%s\",\"reference\":",cases,precisions[mode],label);values_json(reference);
  std::fprintf(evidence,",\"actual\":");values_json(actual);std::fprintf(evidence,",\"reference_fp64_bits\":");bits_json(reference);
  std::fprintf(evidence,",\"actual_stored_fp64_bits\":");bits_json(actual);std::fprintf(evidence,"}\n");
  for(std::size_t i=0;i<reference.size();++i){
    nonfinite[mode]+=!std::isfinite(actual[i]);reference_nonfinite[mode]+=!std::isfinite(reference[i]);
    if(std::memcmp(&reference[i],&actual[i],sizeof(double))) {
      ++mismatches[mode];
      if(mode==0){std::fprintf(stderr,"FP64 mismatch %s [%zu]: %.17g / %.17g\n",label,i,reference[i],actual[i]);std::exit(3);}
      if(std::isfinite(reference[i])&&std::isfinite(actual[i])){const double delta=std::fabs(reference[i]-actual[i]);maximum[mode]=std::max(maximum[mode],delta);
        if(reference[i]!=0)maximum_relative[mode]=std::max(maximum_relative[mode],delta/std::fabs(reference[i]));}
    }
  }
}
template<class Real,class T> void vector_case(const std::vector<T>& input,double center,int mode){
  int n=int(input.size()),chunks=(n+65535)/65536;
  Device<T> v(n);v.set(input);Device<double> old_parts(2*chunks),new_parts(2*chunks),a(2),b(2);
  mom_old::precise_moments<<<chunks,16>>>(v.p,n,center,old_parts.p);
  mom_old::precise_finish<<<1,1>>>(old_parts.p,chunks,a.p);
  mom_new::precise_moments<Real><<<chunks,16>>>(v.p,n,center,new_parts.p);
  mom_new::precise_finish<Real><<<1,1>>>(new_parts.p,chunks,b.p);
  check(cudaGetLastError());compare(old_parts.get(),new_parts.get(),mode,"vector parts");compare(a.get(),b.get(),mode,"vector finish");++cases;
}
template<class Real> void rows_case(int width,int height,double center,bool absolute,int mode){
  std::vector<float> input(width*height);unsigned state=12345;
  for(float& v:input){state=1664525u*state+1013904223u;v=float(state>>8)/16777216.f;}
  const float lo=.125f,hi=.875f;
  if(input.size()>6){input[0]=lo;input[1]=hi;input[2]=std::nextafter(lo,1.f);input[3]=std::nextafter(hi,0.f);input[4]=std::numeric_limits<float>::quiet_NaN();input[5]=std::numeric_limits<float>::infinity();}
  Device<float> v(input.size());v.set(input);Device<double> old_parts(3*height),new_parts(3*height),a(3),b(3);
  mom_old::image_moment_rows<<<height,16>>>(v.p,width,lo,hi,center,absolute,old_parts.p);
  mom_old::image_moment_finish<<<1,3>>>(old_parts.p,height,a.p);
  mom_new::image_moment_rows<Real><<<height,16>>>(v.p,width,lo,hi,center,absolute,new_parts.p);
  mom_new::image_moment_finish<Real><<<1,3>>>(new_parts.p,height,b.p);
  check(cudaGetLastError());const auto reference=a.get(),actual=b.get();
  if(reference[2]!=actual[2]){std::fprintf(stderr,"count mismatch\n");std::exit(4);}
  compare(old_parts.get(),new_parts.get(),mode,"row parts");compare(reference,actual,mode,"row finish");++cases;
}
template<class Real> void count_case(int mode){
  const int height=2049,width=8193;std::vector<double> parts(3*height,0);
  for(int i=0;i<height;++i)parts[3*i+2]=width;
  Device<double> p(parts.size());p.set(parts);Device<double> a(3),b(3);
  mom_old::image_moment_finish<<<1,3>>>(p.p,height,a.p);
  mom_new::image_moment_finish<Real><<<1,3>>>(p.p,height,b.p);
  check(cudaGetLastError());const auto actual=b.get();
  if(actual[2]!=double(height)*width){std::fprintf(stderr,"large count rounded in mode %d\n",mode);std::exit(5);}
  compare(a.get(),actual,mode,"count above 2^24");++cases;
}
template<class Real> void detector_case(int n,int mode){
  std::vector<float> input(n);for(int i=0;i<n;++i)input[i]=float((i*79)%1024)/1048576.f;
  Device<float> v(n);v.set(input);int nb=std::min(4096,(n+255)/256);
  Device<double> old_parts(2*nb),new_parts(2*nb),a(9),b(9);a.set(std::vector<double>(9,0));b.set(std::vector<double>(9,0));
  for(int centered=0;centered<2;++centered){
    det_old::moment_blocks<<<nb,256>>>(v.p,n,old_parts.p,a.p,bool(centered));
    det_old::finish_moments<<<1,1>>>(old_parts.p,nb,n,a.p,bool(centered),0);
    det_new::moment_blocks<Real><<<nb,256>>>(v.p,n,new_parts.p,b.p,bool(centered));
    det_new::finish_moments<Real><<<1,1>>>(new_parts.p,nb,n,b.p,bool(centered),0);
    check(cudaGetLastError());compare(old_parts.get(),new_parts.get(),mode,"detector parts");const auto reference=a.get(),actual=b.get();
    if(centered&&reference[6]!=actual[6])++detector_flag_flips[mode];compare(reference,actual,mode,"detector finish");
  }++cases;
}
template<class Real> void mrs_case(int layers,int mode){
  constexpr int n=257;const double sigma=.010000000000000002;
  const float kj[4]={.8907F,.2007F,.0856F,.0413F};
  std::vector<float> image(n,.5f),smooth(n,.49f),detail(n);
  image[0]=.00002f;image[1]=.99998f;
  Device<float> v(n),s(n),c0(n),c1(n),c2(n),c3(n),a(n),b(n);v.set(image);s.set(smooth);
  Device<float>* cs[4]={&c0,&c1,&c2,&c3};
  for(int j=0;j<4;++j){for(int i=0;i<n;++i){float t=float(3*sigma*double(kj[j]));
      if(i%3==0)t=std::nextafter(t,0.f);else if(i%3==2)t=std::nextafter(t,1.f);detail[i]=i%2?t:-t;
    }cs[j]->set(detail);}
  mom_old::mrs_samples<<<2,256>>>(v.p,c0.p,c1.p,c2.p,c3.p,s.p,n,layers,sigma,a.p);
  mom_new::mrs_samples<Real><<<2,256>>>(v.p,c0.p,c1.p,c2.p,c3.p,s.p,n,layers,sigma,b.p);
  check(cudaGetLastError());auto reference=a.get(),actual=b.get();
  for(int i=0;i<n;++i){if(std::isfinite(reference[i])!=std::isfinite(actual[i]))++mrs_mask_flips[mode];
    if(mode==0&&std::memcmp(&reference[i],&actual[i],sizeof(float))){std::fprintf(stderr,"FP64 MRS mask/value mismatch\n");std::exit(6);}}
  compare(std::vector<double>(reference.begin(),reference.end()),std::vector<double>(actual.begin(),actual.end()),mode,"MRS output values and masks");
  ++cases;
}
template<class Real> void run(int mode){
  for(int n:{1,15,16,17,65535,65536,65537,131073}){
    std::vector<float> v(n);for(int i=0;i<n;++i)v[i]=float((i*13)%4096)/4096.f;
    for(double center:{0.,.50000000000000011,.12345678901234567})vector_case<Real>(v,center,mode);
  }
  std::vector<double> doubles(17);for(int i=0;i<17;++i)doubles[i]=.5+double(i-8)/1048576.+std::numeric_limits<double>::epsilon();
  for(double center:{0.,.50000000000000011,.12345678901234567})vector_case<Real>(doubles,center,mode);
  for(int width:{1,15,16,17,255,1025})for(double center:{0.,.50000000000000011,.12345678901234567})for(bool absolute:{false,true})rows_case<Real>(width,7,center,absolute,mode);
  count_case<Real>(mode);for(int n:{1,17,255,257,65537})detector_case<Real>(n,mode);
  for(int layers:{1,2,3,4})mrs_case<Real>(layers,mode);
}
int main(){
  evidence=std::fopen("tools/precision_s2_measurement/build/probe_values.jsonl","wb");if(!evidence){std::fprintf(stderr,"Cannot open scoped evidence path\n");return 7;}
  run<double>(0);run<glass_real::df64>(1);run<float>(2);check(cudaDeviceSynchronize());
  std::fclose(evidence);
  std::printf("{\"cases\":%d,\"actual_precisions\":[\"fp64\",\"df64\",\"fp32\"],\"fp64_bitwise\":true,\"large_count_exact\":true,\"mismatches\":[%lld,%lld,%lld],\"max_abs\":[%.17g,%.17g,%.17g],\"max_relative_to_fp64_nonzero\":[%.17g,%.17g,%.17g],\"mrs_mask_flips\":[%lld,%lld,%lld],\"detector_convergence_flag_flips\":[%lld,%lld,%lld],\"actual_nonfinite\":[%lld,%lld,%lld],\"reference_nonfinite\":[%lld,%lld,%lld]}\n",cases,mismatches[0],mismatches[1],mismatches[2],maximum[0],maximum[1],maximum[2],maximum_relative[0],maximum_relative[1],maximum_relative[2],mrs_mask_flips[0],mrs_mask_flips[1],mrs_mask_flips[2],detector_flag_flips[0],detector_flag_flips[1],detector_flag_flips[2],nonfinite[0],nonfinite[1],nonfinite[2],reference_nonfinite[0],reference_nonfinite[1],reference_nonfinite[2]);
}
