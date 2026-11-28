#include "wbpp_real.cuh"
#include "wbpp_rejection_device.cuh"
#include "wbpp_robust_rejection_device.cuh"
#include "baseline/rejection.cuh"
#include "baseline/robust.cuh"
#include "baseline/warp.cuh"
#include "baseline/integration.cuh"
#include "baseline/expanded.cuh"
#include "baseline/masters.cuh"
#include "baseline/parity.cuh"
#include "generated_helpers.cuh"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
static bool same(double a,double b){return std::memcmp(&a,&b,sizeof(a))==0;}
static int errors=0, cases=0;
static void expect(bool ok,const char* what){++cases;if(!ok){++errors; if(errors<10) std::cerr<<what<<" mismatch\n";}}
template<class Real> static void variant_smoke(const std::vector<double>& input){
  const int n=int(input.size()); std::vector<std::uint8_t> flags(n);
  glass_wbpp_rejection::percentile<64,Real>(input.data(),flags.data(),n);
  glass_wbpp_rejection::winsorized<64,Real>(input.data(),flags.data(),n);
  auto sorted=input; std::sort(sorted.begin(),sorted.end()); std::vector<int> ids(n); for(int i=0;i<n;++i)ids[i]=i;
  std::fill(flags.begin(),flags.end(),0);std::vector<double>a(n),b(n);float slope=0;
  glass_wbpp_robust_rejection::linear_fit<Real>(sorted.data(),ids.data(),flags.data(),n,1,a.data(),b.data(),3.f,3.f,true,true,&slope);
  sorted=input;std::sort(sorted.begin(),sorted.end());for(int i=0;i<n;++i)ids[i]=i;std::fill(flags.begin(),flags.end(),0);
  glass_wbpp_robust_rejection::rcr<Real>(sorted.data(),ids.data(),flags.data(),n,1,a.data(),b.data(),.5f,true,true);
}
int main(){
  for(int n=1;n<=64;++n)for(int i=0;i<n;++i)expect(same(glass_wbpp_robust_rejection::gaussian_quantile<double>(i,n),s7_baseline_robust::gaussian_quantile(i,n)),"gaussian_quantile");
  std::mt19937 gen(5724);std::uniform_real_distribution<float> sample(.05f,.9f);
  for(int trial=0;trial<320;++trial){
    int n=trial%64+1; std::vector<double>input(n);for(auto&v:input)v=sample(gen);
    if(trial%5==0)for(auto&v:input)v=.3f;
    if(trial%7==0){input[0]=0.;if(n>1)input[1]=-0.;}
    if(trial%11==0)for(int i=0;i<n;++i)input[i]=double(float(.4+1e-7*(i%4)));
    std::vector<std::uint8_t>f0(n),f1(n);
    bool a=s7_baseline_rejection::percentile<64>(input.data(),f0.data(),n), b=glass_wbpp_rejection::percentile<64,double>(input.data(),f1.data(),n);
    expect(a==b&&f0==f1,"percentile");
    a=s7_baseline_rejection::winsorized<64>(input.data(),f0.data(),n); b=glass_wbpp_rejection::winsorized<64,double>(input.data(),f1.data(),n);
    expect(a==b&&f0==f1,"winsorized");
    for(int mode=0;mode<2;++mode){auto s0=input,s1=input;std::sort(s0.begin(),s0.end());s1=s0;std::vector<int>i0(n),i1(n);for(int i=0;i<n;++i)i0[i]=i1[i]=i;
      std::vector<double>w0(n),z0(n),w1(n),z1(n);std::fill(f0.begin(),f0.end(),0);std::fill(f1.begin(),f1.end(),0);float p0=0,p1=0;
      if(mode==0){a=s7_baseline_robust::linear_fit(s0.data(),i0.data(),f0.data(),n,1,w0.data(),z0.data(),3.f,3.f,true,true,&p0);b=glass_wbpp_robust_rejection::linear_fit<double>(s1.data(),i1.data(),f1.data(),n,1,w1.data(),z1.data(),3.f,3.f,true,true,&p1);}
      else{a=s7_baseline_robust::rcr(s0.data(),i0.data(),f0.data(),n,1,w0.data(),z0.data(),.5f,true,true);b=glass_wbpp_robust_rejection::rcr<double>(s1.data(),i1.data(),f1.data(),n,1,w1.data(),z1.data(),.5f,true,true);}
      expect(a==b&&f0==f1&&std::memcmp(&p0,&p1,sizeof(p0))==0&&i0==i1&&std::memcmp(s0.data(),s1.data(),n*sizeof(double))==0,mode==0?"linear_fit":"rcr");
    }
    if(trial<64){variant_smoke<float>(input);variant_smoke<glass_real::df64>(input);}
  }

  std::vector<float>image(17*19),lut(65535*6+1);for(auto&v:image)v=sample(gen);for(int i=0;i<int(lut.size());++i)lut[i]=float(std::sin(i*.00004));
  std::vector<double>double_lut(4097*10);for(int i=0;i<int(double_lut.size());++i)double_lut[i]=std::sin(i*.00004);
  WbppWarpOptions o{};o.source_width=17;o.source_height=19;o.output_width=17;o.output_height=19;o.reference_width=17;o.clamping_threshold=.3;o.filter_radius=3;o.matrix[0]=1.;o.matrix[4]=1.;o.matrix[8]=1.;o.matrix[2]=.2;o.matrix[5]=.7;o.filter_coefficients[0]=1.1666666666666667;o.filter_coefficients[1]=-2.;o.filter_coefficients[2]=.8888888888888888;o.filter_coefficients[3]=-.3888888888888889;o.filter_coefficients[4]=2.;o.filter_coefficients[5]=-3.3333333333333333;o.filter_coefficients[6]=1.7777777777777777;
  std::vector<std::uint16_t>u16(image.size());for(int i=0;i<int(image.size());++i)u16[i]=std::uint16_t(image[i]*65535);
  for(int trial=0;trial<128;++trial){double x=(trial%16)+.017*(trial%7),y=(trial%18)+.023*(trial%11),a,b,c,d;
    auto v0=s7_baseline_warp::coordinates(x,y,o,a,b),v1=s7_variant_warp::coordinates<double>(x,y,o,c,d);expect(v0==v1&&same(a,c)&&same(b,d),"coordinates");
    for(int mode=0;mode<10;++mode){o.interpolation=mode;double r0,r1;if(mode>=4&&mode<=6){int order=mode-1;r0=s7_baseline_warp::sample_lanczos(image.data(),17,19,x,y,.3,trial%2?double_lut.data():nullptr,trial%3==0,order);r1=s7_variant_warp::sample_lanczos<double>(image.data(),17,19,x,y,.3,trial%2?double_lut.data():nullptr,trial%3==0,order);expect(same(r0,r1),"sample_lanczos");r0=s7_baseline_warp::sample_lanczos_uint16(u16.data(),17,19,x,y,.3,lut.data(),order);r1=s7_variant_warp::sample_lanczos_uint16<double>(u16.data(),17,19,x,y,.3,lut.data(),order);expect(same(r0,r1),"sample_uint16");}
      else{r0=s7_baseline_warp::sample_other(image.data(),x,y,o);r1=s7_variant_warp::sample_other<double>(image.data(),x,y,o);expect(same(r0,r1),"sample_other");}
      s7_variant_warp::sample_other<float>(image.data(),float(x),float(y),o);s7_variant_warp::sample_other<glass_real::df64>(image.data(),glass_real::df64(x),glass_real::df64(y),o);
    }
  }

  for(int trial=0;trial<96;++trial){const int n=trial%64+1,pixels=3;std::vector<double>v(n*pixels),weights(n),scales(n),thresholds(65*64,2.),w0(n*pixels),z0(n*pixels),w1(n*pixels),z1(n*pixels),s0(n*pixels),s1(n*pixels);std::vector<float>raw(n*pixels);std::vector<int>i0(n*pixels),i1(n*pixels),iterations(65);std::vector<std::uint8_t>valid(n*pixels,1),f0(n*pixels),f1(n*pixels);for(int i=0;i<n*pixels;++i)v[i]=raw[i]=sample(gen);for(int i=0;i<n;++i){weights[i]=sample(gen);scales[i]=1.+.005*i;}for(int i=3;i<=64;++i)iterations[i]=std::min(2,i-2);if(trial%7==0)for(auto&x:v)x=.3f;if(trial%5==0){v[0]=0.;if(v.size()>1)v[1]=-0.;}if(trial%3==0)valid[0]=0;
    for(int mode=0;mode<=6;++mode){if(mode==1)continue;WbppRejectionOptions options{};options.method=WbppRejectionMethod(mode);std::uint64_t fail0=0,fail1=0;WbppRejectionWorkspace ws0{s0.data(),i0.data(),w0.data(),z0.data(),nullptr,&fail0},ws1{s1.data(),i1.data(),w1.data(),z1.data(),nullptr,&fail1};for(int p=0;p<pixels;++p){threadIdx.x=p;s7_baseline_integration::generic_rejection(v.data(),valid.data(),f0.data(),n,pixels,options,ws0);s7_variant_integration::generic_rejection<double>(v.data(),valid.data(),f1.data(),n,pixels,options,ws1);}expect(f0==f1&&fail0==fail1,"generic_rejection");}
    for(int p=0;p<pixels;++p){threadIdx.x=p;s7_baseline_parity::esd_mask(v.data(),valid.data(),f0.data(),s0.data(),i0.data(),thresholds.data(),iterations.data(),n,pixels,64,true);s7_variant_parity::esd_mask<double>(v.data(),valid.data(),f1.data(),s1.data(),i1.data(),thresholds.data(),iterations.data(),n,pixels,64,true);}expect(f0==f1&&i0==i1,"esd_mask");
    for(int combination=0;combination<4;++combination)for(bool weighted:{false,true})for(bool doubles:{false,true}){float o0[3]{},o1[3]{},lo0[3]{},lo1[3]{},hi0[3]{},hi1[3]{};std::uint32_t c0[3]{},c1[3]{};WbppFinalCounts q0{},q1{};for(int p=0;p<pixels;++p){threadIdx.x=p;s7_baseline_expanded::combine(v.data(),weights.data(),valid.data(),f0.data(),s0.data(),o0,c0,lo0,hi0,n,pixels,combination,weighted,doubles,&q0);s7_variant_expanded::combine<double>(v.data(),weights.data(),valid.data(),f1.data(),s1.data(),o1,c1,lo1,hi1,n,pixels,combination,weighted,doubles,&q1);}expect(std::memcmp(o0,o1,sizeof(o0))==0&&std::memcmp(c0,c1,sizeof(c0))==0&&std::memcmp(lo0,lo1,sizeof(lo0))==0&&std::memcmp(hi0,hi1,sizeof(hi0))==0&&std::memcmp(&q0,&q1,sizeof(q0))==0,"expanded_combine");}
    double a0[3]{},a1[3]{},m0[3]{},m1[3]{};std::uint32_t c0[3]{},c1[3]{};for(int p=0;p<pixels;++p){threadIdx.x=p;s7_baseline_parity::weighted_average(v.data(),weights.data(),valid.data(),a0,c0,m0,n,pixels);s7_variant_parity::weighted_average<double>(v.data(),weights.data(),valid.data(),a1,c1,m1,n,pixels);}expect(std::memcmp(a0,a1,sizeof(a0))==0&&std::memcmp(m0,m1,sizeof(m0))==0,"weighted_average");
    for(int rejection=0;rejection<3;++rejection){float o0[3]{},o1[3]{};std::uint32_t lo0[3]{},lo1[3]{},hi0[3]{},hi1[3]{},c0[3]{},c1[3]{};unsigned fail0=0,fail1=0;WbppMasterOptions o{false,rejection,4.f,3.f,5.f};for(int p=0;p<pixels;++p){threadIdx.x=p;s7_baseline_masters::combine(raw.data(),o0,lo0,hi0,c0,scales.data(),thresholds.data(),std::max(0,std::min(n-2,2)),n,pixels,o,&fail0);s7_variant_masters::combine<double>(raw.data(),o1,lo1,hi1,c1,scales.data(),thresholds.data(),std::max(0,std::min(n-2,2)),n,pixels,o,&fail1);}expect(std::memcmp(o0,o1,sizeof(o0))==0&&std::memcmp(lo0,lo1,sizeof(lo0))==0&&std::memcmp(hi0,hi1,sizeof(hi0))==0&&std::memcmp(c0,c1,sizeof(c0))==0&&fail0==fail1,"master_combine");}
    for(int combination=0;combination<4;++combination)for(bool float_median:{false,true}){float o0[3]{},o1[3]{};std::uint32_t lo0[3]{},lo1[3]{},hi0[3]{},hi1[3]{},c0[3]{},c1[3]{};for(int p=0;p<pixels;++p){threadIdx.x=p;s7_baseline_masters::combine_streamed(v.data(),f0.data(),s0.data(),o0,lo0,hi0,c0,n,pixels,combination,float_median);s7_variant_masters::combine_streamed<double>(v.data(),f1.data(),s1.data(),o1,lo1,hi1,c1,n,pixels,combination,float_median);}expect(std::memcmp(o0,o1,sizeof(o0))==0&&std::memcmp(lo0,lo1,sizeof(lo0))==0&&std::memcmp(hi0,hi1,sizeof(hi0))==0&&std::memcmp(c0,c1,sizeof(c0))==0,"master_streamed");}
  }
  threadIdx.x=0;std::vector<double>rows(6*17);for(auto&v:rows)v=sample(gen);double stats0[6]{},stats1[6]{};s7_baseline_integration::reference_finish(rows.data(),17,stats0);s7_variant_integration::reference_finish<double>(rows.data(),17,stats1);expect(std::memcmp(stats0,stats1,sizeof(stats0))==0,"reference_kahan_finish");
  std::cout<<"{\"cases\":"<<cases<<",\"mismatches\":"<<errors<<",\"variant_smoke_cases\":128,\"gpu_launched\":false}\n";
  return errors?1:0;
}
