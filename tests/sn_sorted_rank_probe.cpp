// CPU test of the exact header used by the CUDA FP64 rank selector.
#include "wbpp_sorted_distance_rank.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
#include <stdexcept>

struct Distance {
  const std::vector<double>& samples;
  double center;
  double operator()(int i) const { return std::fabs(center - samples[i]); }
};
std::uint64_t bits(double x) { std::uint64_t b; std::memcpy(&b,&x,sizeof b); return b; }
int main() {
  std::mt19937_64 random(20261108);
  std::uint64_t checked=0, populations=0;
  for (int n : {2,3,4,5,6,9,10,14,20,63,64,65,128,193,200,622,4096})
    for (int trial=0;trial<80;++trial) {
      std::vector<double> samples(n);
      for (int i=0;i<n;++i) {
        const double u=std::generate_canonical<double,53>(random);
        switch (trial%8) {
          case 0:samples[i]=float(u);break;
          case 1:samples[i]=float(int(u*8));break;
          case 2:samples[i]=.25;break;
          case 3:samples[i]=i==n/2?1.:0.;break;
          case 4:samples[i]=std::nextafter(.5, i<n/2?0.:1.);break;
          case 5:samples[i]=float((u-.5)*1e-35);break;
          case 6:samples[i]=float((u-.5)*1e35);break;
          default:samples[i]=std::pow(u,8)-.1;break;
        }
      }
      std::sort(samples.begin(),samples.end());++populations;
      const int anchors=n>200?16:n;
      for (int a=0;a<anchors;++a) {
        const int anchor=n>200?int(random()%n):a;
        const Distance distance{samples,samples[anchor]};
        std::vector<double> ordered(n);
        for (int i=0;i<n;++i) ordered[i]=distance(i);
        std::sort(ordered.begin(),ordered.end());
        for (int rank=0;rank<n;++rank) {
          if (n>10 && rank!=n/2)continue;
          const double result=glass_wbpp_rejection::sorted_distance_rank(n,anchor,rank,distance);
          if(bits(result)!=bits(ordered[rank]))throw std::runtime_error("distance rank differs from complete sorted distances");
          ++checked;
        }
      }
    }
  std::cout<<"{\"populations\":"<<populations<<",\"exact_rank_checks\":"<<checked<<",\"mismatches\":0}\n";
}
