
template<class T>std::vector<T> host(thrust::device_vector<T>& v){
 std::vector<T> out(v.size());cuda_check(cudaMemcpy(out.data(),ptr(v),out.size()*sizeof(T),cudaMemcpyDeviceToHost),"probe download");return out;
}
int main(){try{
 std::mt19937 rng(190513);size_t checks=0;StatisticsWorkspace scratch;
 const unsigned specials[]={0,0x80000000u,1,0x007fffffu,0x00800000u,0x7f7fffffu,0xff7fffffu,
  0x7f800000u,0xff800000u,0x7fc00123u,0xffc00456u,0x7f800001u,0xff800002u,0x3f000000u};
 for(size_t n:{2u,3u,4u,31u,32u,33u,511u,512u,513u,8191u,8192u,8193u,66564u})for(int kind=0;kind<6;++kind){
  std::vector<float> input(n);
  for(size_t i=0;i<n;++i){unsigned bits=kind==0?unsigned(rng()):kind==1?specials[rng()%14]:
   kind==2?(i%3?0u:0x80000000u):kind==3?(i%2?0x7f800000u:0xff800000u):
   kind==4?(i%2?0x7fc00123u:0xffc00456u):unsigned(0x3d000000u+(rng()&0x03ffffffu));
   std::memcpy(&input[i],&bits,4);}
  thrust::device_vector<float> original(input.begin(),input.end()),a(n),b(n);
  thrust::device_vector<double> d(n),e(n),reference(2),candidate(2);
  cuda_check(cudaMemcpy(ptr(a),ptr(original),n*sizeof(float),cudaMemcpyDeviceToDevice),"reference copy");
  cub::DoubleBuffer<float> floats(ptr(a),ptr(b));cub::DoubleBuffer<double> doubles(ptr(d),ptr(e));size_t f=0,g=0;
  cuda_check(cub::DeviceRadixSort::SortKeys(nullptr,f,floats,int64_t(n)),"float scratch query");
  cuda_check(cub::DeviceRadixSort::SortKeys(nullptr,g,doubles,int64_t(n)),"double scratch query");
  thrust::device_vector<unsigned char> temp(std::max(f,g));size_t bytes=temp.size();
  cuda_check(cub::DeviceRadixSort::SortKeys(ptr(temp),bytes,floats,int64_t(n)),"reference float sort");
  set_median<double><<<1,1>>>(floats.Current(),n,ptr(reference));
  deviations<double><<<(n+127)/128,128>>>(ptr(original),ptr(d),n,ptr(reference));bytes=temp.size();
  cuda_check(cub::DeviceRadixSort::SortKeys(ptr(temp),bytes,doubles,int64_t(n)),"reference double sort");
  set_mad<double><<<1,1>>>(doubles.Current(),n,ptr(reference));
  if(!selected_statistics<double>(ptr(original),n,ptr(candidate),scratch,true))throw std::runtime_error("selector fell back");
  auto ref=host(reference),got=host(candidate);
  if(std::memcmp(ref.data(),got.data(),2*sizeof(double))){
   unsigned long long rb[2],gb[2];std::memcpy(rb,ref.data(),16);std::memcpy(gb,got.data(),16);
   printf("{\"status\":\"failed\",\"scope\":\"statistics\",\"n\":%zu,\"kind\":%d,\"reference\":[\"%016llx\",\"%016llx\"],\"candidate\":[\"%016llx\",\"%016llx\"]}\n",n,kind,rb[0],rb[1],gb[0],gb[1]);return 1;}
  ++checks;
 }
 for(int channels:{1,3})for(bool columns:{false,true}){
  const int w=513,h=519,count=columns?w:h,length=columns?h:w;const size_t n=size_t(w)*h*channels;
  std::vector<float> input(n);for(auto& x:input)x=float(rng()%10000)/11000.f;
  std::vector<int> lines;for(int i=0;i<count;++i){
   if(i%3==0){lines.insert(lines.end(),{i,length/3,length-1,i,0,length/3-1});}
   else lines.insert(lines.end(),{i,0,length-1});}
  int total=int(lines.size()/3);thrust::device_vector<float> image(input.begin(),input.end()),ref_model(n),got_model(n);
  thrust::device_vector<int> table(lines.begin(),lines.end());thrust::device_vector<double> ref_values(3*total),got_values(3*total);
  thrust::device_vector<double> full(size_t(total)*std::max(w,h)*channels),bounded(size_t(256)*std::max(w,h)*channels);
  line_statistics_cooperative<double><<<total,128>>>(ptr(image),ptr(ref_model),ptr(table),total,w,h,columns,5,ptr(full),ptr(ref_values),channels);
  for(int first=0;first<total;first+=256){int size=std::min(256,total-first);
   line_statistics_cooperative<double><<<size,128>>>(ptr(image),ptr(got_model),ptr(table)+3*first,size,w,h,columns,5,ptr(bounded),ptr(got_values)+3*first,channels);}
  auto a=host(ref_model),b=host(got_model);auto x=host(ref_values),y=host(got_values);
  if(std::memcmp(a.data(),b.data(),n*sizeof(float))||std::memcmp(x.data(),y.data(),x.size()*sizeof(double)))throw std::runtime_error("line batch mismatch");
  ++checks;
 }
 cuda_check(cudaDeviceSynchronize(),"probe closure");
 printf("{\"status\":\"passed\",\"checks\":%zu,\"statistics_cases\":78,\"line_cases\":4}\n",checks);return 0;
}catch(const std::exception& error){fprintf(stderr,"%s\n",error.what());return 2;}}
