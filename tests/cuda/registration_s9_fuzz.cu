// S9 independent oracle: scalar bodies frozen from f013d15b, never copied from new helpers.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <climits>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <limits>
#include <fstream>
#ifdef S9_FUZZ_TRACE
__device__ unsigned int s9_routes[3][6];
#define WBPP_REGISTRATION_S9_RECORD(op,route) do {if(threadIdx.x==0)atomicAdd(&s9_routes[op][route],1U);} while(0)
#endif
namespace native_registration_numeric {__device__ void project(const double*,double,double,double&,double&){asm("trap;");}}
__device__ bool inverse3(const double*,double*){asm("trap;");return false;}
namespace native_vote_order {
template<class T> __device__ __forceinline__ void record_swap(T& a,T& b) {
    T t=a;a=b;b=t;
}
// Faithful nonstable PCL QuickSort at RVA 0x250c40. Equivalent-key permutations
// matter: the source sort must consume the full array left by the reference sort.
// A 64-partition explicit stack covers all positive signed-64-bit array lengths
// because the smaller partition is processed immediately and the larger is pushed.
template<class T,class Less> __device__ __noinline__ void pcl_quicksort(T* a,long long n,Less less) {
    if(n<2) return;
    long long stack_lo[64],stack_hi[64];int depth=0;
    long long lo=0,hi=n-1;
    for(;;) {
        if(hi-lo<11) {
            for(long long i=lo+1;i<=hi;++i) {
                T t=a[i];long long j=i-1;
                while(j>=lo && less(t,a[j])) { a[j+1]=a[j];--j; }
                a[j+1]=t;
            }
            if(depth==0) return;
            --depth;lo=stack_lo[depth];hi=stack_hi[depth];
            continue;
        }
        const long long mid=lo+(hi-lo)/2;
        record_swap(a[lo+1],a[mid]);
        if(less(a[hi],a[lo])) record_swap(a[hi],a[lo]);
        if(less(a[hi],a[lo+1])) record_swap(a[hi],a[lo+1]);
        if(less(a[lo+1],a[lo])) record_swap(a[lo+1],a[lo]);
        const T pivot=a[lo+1];long long i=lo+1,j=hi;
        for(;;) {
            do { ++i; } while(less(a[i],pivot));
            do { --j; } while(less(pivot,a[j]));
            if(j<i) break;
            record_swap(a[i],a[j]);
        }
        a[lo+1]=a[j];a[j]=pivot;
        if(hi-i+1>=j-lo) {
            stack_lo[depth]=i;stack_hi[depth]=hi;++depth;hi=j-1;
        } else {
            stack_lo[depth]=lo;stack_hi[depth]=j-1;++depth;lo=i;
        }
    }
}
}
#include "wbpp_registration_outer_device.cuh"
#include "wbpp_registration_distortion_normalize.cuh"
namespace original_a {
struct LessDouble {__device__ bool operator()(double a,double b)const{return a<b;}};
__device__ double median_sn_threshold(const double*ratio,int n,double minimum,double sigma,double*sorted,double*distances){
 if(n<1)return minimum;for(int i=0;i<n;++i)sorted[i]=ratio[i];native_vote_order::pcl_quicksort(sorted,n,LessDouble{});
 double median=n&1?sorted[n/2]:(sorted[n/2-1]+sorted[n/2])*.5;
 double sn=0;
 if(n>=2){int h=n/2;for(int i=0;i<n;++i){int lo=max(0,i-h),hi=min(i,n-h-1);
   while(lo<hi){int m=lo+(hi-lo)/2;if(sorted[m+h+1]-sorted[i]<=sorted[i]-sorted[m])lo=m+1;else hi=m;}
   distances[i]=fmax(sorted[i]-sorted[lo],sorted[lo+h]-sorted[i]);}
  native_vote_order::pcl_quicksort(distances,n,LessDouble{});
  const double correction[]={0,0,.743,1.851,.954,1.351,.993,1.198,1.005,1.131};double k=n<10?correction[n]:(n&1?double(n)/(double(n)-.9):1.);
  sn=k*distances[((n+1)/2)-1];}
 double threshold=median+sn*(sigma*1.1926);return threshold>minimum?threshold:minimum;
}
__global__ void filter_matches(int*pairs,int*count,const double*ratio,double minimum,double sigma,double*sorted,double*distances,double*threshold){
 if(blockIdx.x||threadIdx.x)return;int n=*count;*threshold=median_sn_threshold(ratio,n,minimum,sigma,sorted,distances);int kept=0;
 for(int i=0;i<n;++i)if(ratio[i]<*threshold){pairs[2*kept]=pairs[2*i];pairs[2*kept+1]=pairs[2*i+1];++kept;}*count=kept;
}
}
namespace original_b {
__global__ void compact_matches(const int*matched,int ns,int*pairs,int*count){if(blockIdx.x||threadIdx.x)return;int n=0;for(int i=0;i<ns;++i)if(matched[i]>=0){pairs[2*n]=matched[i];pairs[2*n+1]=i;++n;}*count=n;}
}
namespace original_c {
struct SplineNodeData {double x,y,z;};
__device__ bool node_less(const SplineNodeData&a,const SplineNodeData&b){return a.x<b.x||(a.x==b.x&&a.y<b.y);}
__device__ void node_swap(SplineNodeData&a,SplineNodeData&b){auto t=a;a=b;b=t;}
__device__ void sort_nodes(SplineNodeData*p,int n){
 if(n<2)return;int stack[64],top=0,l=0,r=n-1;
 for(;;){if(r-l<11){for(int x=l+1;x<=r;++x){auto v=p[x];int j=x-1;while(j>=l&&node_less(v,p[j])){p[j+1]=p[j];--j;}p[j+1]=v;}if(!top)break;r=stack[--top];l=stack[--top];}
  else{int x=l+1,y=r;node_swap(p[x],p[(l+r)>>1]);if(node_less(p[y],p[l]))node_swap(p[l],p[y]);if(node_less(p[y],p[x]))node_swap(p[x],p[y]);if(node_less(p[x],p[l]))node_swap(p[x],p[l]);auto v=p[x];
   for(;;){while(node_less(p[++x],v)){}while(node_less(v,p[--y])){}if(y<x)break;node_swap(p[x],p[y]);}p[l+1]=p[y];p[y]=v;
   if(r-x+1>=y-l){stack[top++]=x;stack[top++]=r;r=y-1;}else{stack[top++]=l;stack[top++]=y-1;l=x;}
  }
 }
}
// One-thread deterministic catalog normalization/sanitization. norm={x0,y0,r0}.
// status 3: fewer than three nodes; 4: insignificant coordinate space;
// status 5: fewer than three distinct normalized nodes.
__global__ void normalize_nodes(const double*x,const double*y,const double*z,int n,
 SplineNodeData*p,double*ox,double*oy,double*oz,double*norm,int*outcount,int*status){
 if(n<3){*status=3;*outcount=0;return;}double sx=0,sy=0;
 for(int i=0;i<n;++i){sx+=x[i];sy+=y[i];}double x0=sx/n,y0=sy/n,r2=0;
 for(int i=0;i<n;++i){double dx=x[i]-x0,dy=y[i]-y0;r2=fmax(r2,dx*dx+dy*dy);}double r=sqrt(r2);
 if(1.+r==1.){*status=4;*outcount=0;return;}r=1./r;norm[0]=x0;norm[1]=y0;norm[2]=r;
 for(int i=0;i<n;++i)p[i]={(x[i]-x0)*r,(y[i]-y0)*r,z[i]};sort_nodes(p,n);int m=0;
 for(int i=0;i<n;++i){if(i+1<n&&fabs(p[i].x-p[i+1].x)<=2.2204460492503131e-16&&fabs(p[i].y-p[i+1].y)<=2.2204460492503131e-16)continue;ox[m]=p[i].x;oy[m]=p[i].y;oz[m++]=p[i].z;}
 *outcount=m;if(m<3)*status=5;
}
}

#define CHECK(call) do {cudaError_t err=(call);if(err!=cudaSuccess){fprintf(stderr,"CUDA %s:%d: %s\n",__FILE__,__LINE__,cudaGetErrorString(err));exit(2);}} while(0)
template<class T> struct Gpu {
 T* p;size_t capacity;
 explicit Gpu(size_t n):capacity(n){CHECK(cudaMalloc((void**)&p,n*sizeof(T)));}
 ~Gpu(){cudaFree(p);}
 void put(const std::vector<T>& v){CHECK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));}
 std::vector<T> get(size_t n){std::vector<T> v(n);CHECK(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
static uint64_t bit(double x){uint64_t u;memcpy(&u,&x,8);return u;}
static double number(uint64_t u){double x;memcpy(&x,&u,8);return x;}
template<class T> size_t different(const std::vector<T>& a,const std::vector<T>& b){
 if(a.size()!=b.size())return std::max(a.size(),b.size());size_t n=0;for(size_t i=0;i<a.size();++i)n+=memcmp(&a[i],&b[i],sizeof(T))!=0;return n;
}
static int size_for(int c,std::mt19937_64& random){
 const int edges[]={0,1,2,3,9,10,11,4095,4096,4097,5061,8191,8192,8193,16383,16384,16385,32769};
 if(c<360||c%29==0)return edges[c%18];
 return c%5==0?int(random()%16385):int(random()%257);
}
static std::vector<double> ratios_for(int n,int mode,std::mt19937_64& random){
 std::vector<double> a(n);for(int i=0;i<n;++i){
  if(mode==1)a[i]=double(3)/7;
  else if(mode==2)a[i]=std::ldexp(double(random()%1024+1),int(random()%2040)-1022);
  else if(mode==3)a[i]=0.;
  else if(mode==12)a[i]=double(i)/std::max(1,n);
  else if(mode==13)a[i]=double(n-i)/std::max(1,n);
  else a[i]=double(random()%13)/double(random()%9+1);
 }
 if(n){int id=int(random()%n);if(mode==4)a[id]=-double(random()%10+1);if(mode==5)a[id]=number(0x7ff8000000000017ULL);if(mode==6)a[id]=std::numeric_limits<double>::infinity();if(mode==7)a[id]=-0.;if(mode==8)a[id]=-std::numeric_limits<double>::infinity();}
 return a;
}
static void nodes_for(int n,int mode,std::mt19937_64& random,std::vector<double>& x,std::vector<double>& y,std::vector<double>& z){
 x.resize(n);y.resize(n);z.resize(n);
 for(int i=0;i<n;++i){
  x[i]=(double(random()%2000001)-1000000)*.03125;y[i]=(double(random()%2000001)-1000000)*.0625;z[i]=number((random()&0x800fffffffffffffULL)|0x3ff0000000000000ULL);
  if(mode==2||mode==12){x[i]=0.;y[i]=double(i-n/2);}
  if(mode==3){x[i]=double(random()%7)-3.;y[i]=double(random()%5)-2.;}
  if(mode==4||mode==15){x[i]=i%2?.5+2.2204460492503131e-16:.5;y[i]=double(i/2);}
  if(mode==5)x[i]=y[i]=17.;
  if(mode==6){x[i]=-fabs(x[i]);y[i]=-fabs(y[i]);}
  if(mode==7){x[i]=i%2?-0.:0.;y[i]=double(i);}
  if(mode==10)x[i]=y[i]=1.e308;
  if(mode==11){x[i]=i%2?-1.e200:1.e200;y[i]=double(i);}
  if(mode==13){x[i]=std::ldexp(double(i%7),-1074);y[i]=-x[i];}
  if(mode==14){x[i]*=1.e20;y[i]*=1.e20;}
  if(mode==16){x[i]=double(i-n/2);y[i]=0.;}
 }
 if(n>1&&mode==1){x[1]=x[0];y[1]=y[0];z[1]=31.;}
 if(n>0&&mode==8)x[n/2]=number(0x7ff800000000001bULL);
 if(n>0&&mode==9)z[n/2]=-std::numeric_limits<double>::infinity();
}
static int fuzz(const char* path){
 const int cases=12000,cap=32785;std::mt19937_64 random(0x935aa71974ULL);
 Gpu<double> ratio(cap),sorted0(cap),sorted1(cap),distance0(cap),distance1(cap),merge_scratch(cap),threshold0(1),threshold1(1);
 Gpu<int> pairs0(2*cap),pairs1(2*cap),count0(1),count1(1),matched(cap);
 Gpu<double> x(cap),y(cap),z(cap),out0(3*cap),out1(3*cap),norm0(3),norm1(3);
 Gpu<wbpp_distortion::SplineNodeData> p0(cap),p1(cap);Gpu<int> status0(1),status1(1);
 uint64_t mismatches[3]={},mismatch_cases[3]={},scratch_mismatches=0,capacity_within_limit=0,previous_capacity=0;
 uint64_t edge_counts[18]={};const int edges[]={0,1,2,3,9,10,11,4095,4096,4097,5061,8191,8192,8193,16383,16384,16385,32769};
 for(int c=0;c<cases;++c){
  int n=size_for(c,random),mode=c%17;for(int j=0;j<18;++j)edge_counts[j]+=n==edges[j];
  auto a=ratios_for(n,mode,random);ratio.put(a);std::vector<int> pairs(2*(n+16));for(size_t i=0;i<pairs.size();++i)pairs[i]=int(random());
  std::vector<double> scratch(n+16,-7777.);pairs0.put(pairs);pairs1.put(pairs);sorted0.put(scratch);sorted1.put(scratch);distance0.put(scratch);distance1.put(scratch);count0.put({n});count1.put({n});threshold0.put({-111.});threshold1.put({-111.});
  double minimum=c%31==0?-0.:4.,sigma=c%37==0?-2.:5.;if(c%113==0)sigma=std::numeric_limits<double>::infinity();if(c%197==0)minimum=number(0x7ff8000000000031ULL);
  original_a::filter_matches<<<1,1>>>(pairs0.p,count0.p,ratio.p,minimum,sigma,sorted0.p,distance0.p,threshold0.p);
  native_distortion_outer::filter_matches<<<1,1024>>>(pairs1.p,count1.p,ratio.p,minimum,sigma,sorted1.p,distance1.p,threshold1.p,merge_scratch.p);CHECK(cudaGetLastError());
#ifdef S9_FUZZ_TRACE
  unsigned int capacity_now=0;CHECK(cudaMemcpyFromSymbol(&capacity_now,s9_routes,sizeof(capacity_now),sizeof(unsigned int)));
  if(n<=native_distortion_outer::kMatchBlockCapacity)capacity_within_limit+=capacity_now-previous_capacity;
  previous_capacity=capacity_now;
#endif
  auto ac0=count0.get(1),ac1=count1.get(1);size_t da=different(ac0,ac1)+different(threshold0.get(1),threshold1.get(1))+different(pairs0.get(pairs.size()),pairs1.get(pairs.size()));
  scratch_mismatches+=different(sorted0.get(n+16),sorted1.get(n+16))+different(distance0.get(n+16),distance1.get(n+16));
  mismatches[0]+=da;mismatch_cases[0]+=da!=0;
  std::vector<int> m(n);for(int i=0;i<n;++i){m[i]=random()%3?int(random()%100000):-int(random()%17+1);if(mode==1)m[i]=-1;if(mode==2)m[i]=INT_MAX;if(mode==3)m[i]=i%2?-1:i;if(mode==4)m[i]=INT_MIN;}
  matched.put(m);pairs0.put(pairs);pairs1.put(pairs);count0.put({-777});count1.put({-777});
  original_b::compact_matches<<<1,1>>>(matched.p,n,pairs0.p,count0.p);native_distortion_outer::compact_matches<<<1,1024>>>(matched.p,n,pairs1.p,count1.p);CHECK(cudaGetLastError());
  size_t db=different(count0.get(1),count1.get(1))+different(pairs0.get(pairs.size()),pairs1.get(pairs.size()));mismatches[1]+=db;mismatch_cases[1]+=db!=0;
  std::vector<double> xx,yy,zz;nodes_for(n,mode,random,xx,yy,zz);x.put(xx);y.put(yy);z.put(zz);
  std::vector<double> outs(3*cap,-7777.);out0.put(outs);out1.put(outs);norm0.put({-111.,-222.,-333.});norm1.put({-111.,-222.,-333.});int initial_status=c%2?0:17;status0.put({initial_status});status1.put({initial_status});count0.put({-777});count1.put({-777});
  std::vector<wbpp_distortion::SplineNodeData> pp(n+16,{-7777.,-7777.,-7777.});p0.put(pp);p1.put(pp);
  original_c::normalize_nodes<<<1,1>>>(x.p,y.p,z.p,n,reinterpret_cast<original_c::SplineNodeData*>(p0.p),out0.p,out0.p+cap,out0.p+2*cap,norm0.p,count0.p,status0.p);
  wbpp_distortion::normalize_nodes<<<1,1024>>>(x.p,y.p,z.p,n,p1.p,out1.p,out1.p+cap,out1.p+2*cap,norm1.p,count1.p,status1.p);CHECK(cudaGetLastError());
  size_t dc=different(count0.get(1),count1.get(1))+different(status0.get(1),status1.get(1))+different(norm0.get(3),norm1.get(3))+different(out0.get(3*cap),out1.get(3*cap))+different(p0.get(n+16),p1.get(n+16));mismatches[2]+=dc;mismatch_cases[2]+=dc!=0;
  if((da||db||dc)&&mismatch_cases[0]+mismatch_cases[1]+mismatch_cases[2]<20)printf("difference case=%d n=%d mode=%d A=%zu B=%zu C=%zu\n",c,n,mode,da,db,dc);
  if(c%1000==0){printf("cases=%d A=%llu B=%llu C=%llu\n",c,(unsigned long long)mismatches[0],(unsigned long long)mismatches[1],(unsigned long long)mismatches[2]);fflush(stdout);}
 }
 unsigned int routes[3][6]={};
#ifdef S9_FUZZ_TRACE
 CHECK(cudaMemcpyFromSymbol(routes,s9_routes,sizeof(routes)));
#endif
 std::ofstream f(path);f<<"{\n\"cases_per_operator\":12000,\n\"seed\":\"0x935aa71974\",\n\"A_capacity\":16384,\n\"C_capacity\":4096,\n\"differences\":{";
 for(int op=0;op<3;++op){if(op)f<<",";f<<"\""<<char('A'+op)<<"\":{\"elements\":"<<mismatches[op]<<",\"cases\":"<<mismatch_cases[op]<<"}";}
 f<<"},\n\"A_capacity_fallbacks_within_limit\":"<<capacity_within_limit<<",\n\"A_scratch_differences\":"<<scratch_mismatches<<",\n\"actual_route_counts\":{";
 const char* names[3][6]={{"parallel_or_empty","capacity_serial","nonfinite_or_sign_serial","block_serial","unused4","unused5"},{"tiled_parallel","block_serial","unused2","unused3","unused4","unused5"},{"parallel_or_early_status","capacity_original_sort","input_nonfinite_serial","derived_nonfinite_serial","block_serial","duplicate_original_sort"}};
 for(int op=0;op<3;++op){if(op)f<<",";f<<"\""<<char('A'+op)<<"\":{";for(int j=0;j<6;++j){if(j)f<<",";f<<"\""<<names[op][j]<<"\":"<<routes[op][j];}f<<"}";}
 f<<"},\n\"boundary_case_counts\":{";for(int j=0;j<18;++j){if(j)f<<",";f<<"\""<<edges[j]<<"\":"<<edge_counts[j];}f<<"},\n\"comparison\":\"bit patterns; includes all specified fields, untouched tails, sorted/distance scratch and sorted node records; success status intentionally retains initial value\"\n}\n";f.close();
 printf("FINAL A=%llu B=%llu C=%llu scratch=%llu\n",(unsigned long long)mismatches[0],(unsigned long long)mismatches[1],(unsigned long long)mismatches[2],(unsigned long long)scratch_mismatches);
 return mismatches[0]+mismatches[1]+mismatches[2]+scratch_mismatches+capacity_within_limit?1:0;
}
__global__ void reset_count(int*count,int n){*count=n;}
template<class F,class P> static double kernel_time(F launch,P prepare){
 cudaEvent_t begin,end;CHECK(cudaEventCreate(&begin));CHECK(cudaEventCreate(&end));
 for(int k=0;k<5;++k){prepare();launch();}CHECK(cudaDeviceSynchronize());
 std::vector<float> samples;
 for(int k=0;k<51;++k){prepare();CHECK(cudaEventRecord(begin));launch();CHECK(cudaEventRecord(end));CHECK(cudaEventSynchronize(end));float ms;CHECK(cudaEventElapsedTime(&ms,begin,end));samples.push_back(ms);}
 CHECK(cudaEventDestroy(begin));CHECK(cudaEventDestroy(end));std::sort(samples.begin(),samples.end());return samples[samples.size()/2]*1000.;
}
static int bench(const char* path){
 const int cap=32785;std::mt19937_64 random(0x197400ULL);Gpu<double> ratio(cap),sorted(cap),distance(cap),merge_scratch(cap),threshold(1),x(cap),y(cap),z(cap),out(3*cap),norm(3);
 Gpu<int> pairs(2*cap),count(1),matched(cap),status(1);Gpu<wbpp_distortion::SplineNodeData> p(cap);
 std::ofstream f(path);f<<"{\"unit\":\"microseconds\",\"statistic\":\"median of 51 CUDA event samples after 5 warmups, input/count preparation outside event interval\",\"samples\":[";bool first=true;
 auto record=[&](char op,int n,double old_us,double new_us){if(!first)f<<",";first=false;f<<"{\"operation\":\""<<op<<"\",\"n\":"<<n<<",\"old_us\":"<<old_us<<",\"new_us\":"<<new_us<<",\"speedup\":"<<old_us/new_us<<"}";printf("%c n=%d old_us=%.3f new_us=%.3f speedup=%.3f\n",op,n,old_us,new_us,old_us/new_us);fflush(stdout);};
 for(int n:{256,512,1024,2048,2256,3715,3997,4096,4097,5061,8192,8193,16384}){
  auto a=ratios_for(n,0,random);ratio.put(a);std::vector<int> v(2*n);for(int i=0;i<2*n;++i)v[i]=i;pairs.put(v);auto prep=[&]{reset_count<<<1,1>>>(count.p,n);};
  double old_us=kernel_time([&]{original_a::filter_matches<<<1,1>>>(pairs.p,count.p,ratio.p,4.,5.,sorted.p,distance.p,threshold.p);},prep);
  double new_us=kernel_time([&]{native_distortion_outer::filter_matches<<<1,1024>>>(pairs.p,count.p,ratio.p,4.,5.,sorted.p,distance.p,threshold.p,merge_scratch.p);},prep);record('A',n,old_us,new_us);
  std::vector<int> m(n);for(int i=0;i<n;++i)m[i]=random()%3?i:-1;matched.put(m);auto empty=[]{};
  old_us=kernel_time([&]{original_b::compact_matches<<<1,1>>>(matched.p,n,pairs.p,count.p);},empty);new_us=kernel_time([&]{native_distortion_outer::compact_matches<<<1,1024>>>(matched.p,n,pairs.p,count.p);},empty);record('B',n,old_us,new_us);
 }
 for(int n:{256,691,1024,1037,1855,2048,2110,3997,4096,4097,8193}){
  std::vector<double> xx,yy,zz;nodes_for(n,0,random,xx,yy,zz);x.put(xx);y.put(yy);z.put(zz);status.put({0});auto empty=[]{};
  double old_us=kernel_time([&]{original_c::normalize_nodes<<<1,1>>>(x.p,y.p,z.p,n,reinterpret_cast<original_c::SplineNodeData*>(p.p),out.p,out.p+cap,out.p+2*cap,norm.p,count.p,status.p);},empty);
  double new_us=kernel_time([&]{wbpp_distortion::normalize_nodes<<<1,1024>>>(x.p,y.p,z.p,n,p.p,out.p,out.p+cap,out.p+2*cap,norm.p,count.p,status.p);},empty);record('C',n,old_us,new_us);
 }
 cudaFuncAttributes a{},b{},c{};CHECK(cudaFuncGetAttributes(&a,native_distortion_outer::filter_matches));CHECK(cudaFuncGetAttributes(&b,native_distortion_outer::compact_matches));CHECK(cudaFuncGetAttributes(&c,wbpp_distortion::normalize_nodes));
 f<<"],\"resources\":{\"A_static_shared_bytes\":"<<a.sharedSizeBytes<<",\"B_static_shared_bytes\":"<<b.sharedSizeBytes<<",\"C_static_shared_bytes\":"<<c.sharedSizeBytes<<",\"A_registers\":"<<a.numRegs<<",\"C_registers\":"<<c.numRegs<<"}}\n";return 0;
}
int main(int argc,char**argv){
 CHECK(cudaSetDevice(0));CHECK(cudaDeviceSetLimit(cudaLimitStackSize,32768));
 if(argc!=3){fprintf(stderr,"usage: s9.exe fuzz|bench report.json\n");return 2;}
 return strcmp(argv[1],"bench")==0?bench(argv[2]):fuzz(argv[2]);
}
