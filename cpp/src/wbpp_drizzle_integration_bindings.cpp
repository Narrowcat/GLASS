#include "wbpp_drizzle_integration.hpp"
#include "wbpp_device_tensor.hpp"
#include "wbpp_warp_grid.hpp"
#include "wbpp_registration.hpp"
#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <algorithm>
#include <stdexcept>

namespace py=pybind11;
namespace {
using F=py::array_t<float,py::array::c_style|py::array::forcecast>;
using D=py::array_t<double,py::array::c_style|py::array::forcecast>;
using B=py::array_t<std::uint8_t,py::array::c_style|py::array::forcecast>;
using I=py::array_t<int,py::array::c_style|py::array::forcecast>;
void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
template<class T>struct Buffer{
 T* p=nullptr;std::size_t bytes;int device=0;std::shared_ptr<WbppDeviceTensor> owned;
 explicit Buffer(std::size_t n,std::shared_ptr<WbppJobTransferContext> context={},std::shared_ptr<WbppDeviceTensor> anchor={}):bytes(n*sizeof(T)){
  if(n>std::numeric_limits<std::size_t>::max()/sizeof(T))throw std::overflow_error("CUDA size overflow");check(cudaGetDevice(&device));
  if(context||anchor){auto spec=glass_wbpp_tensor_spec(WbppDeviceDType::U8,{static_cast<std::int64_t>(bytes?bytes:sizeof(T))});owned=context?context->allocate(spec,nullptr):anchor->allocate_like(spec,nullptr);p=static_cast<T*>(owned->mutable_data(nullptr));}
  else check(cudaMalloc(reinterpret_cast<void**>(&p),bytes?bytes:sizeof(T)));
 }
 ~Buffer(){if(owned){owned.reset();p=nullptr;}else if(p){int previous=device;cudaGetDevice(&previous);if(cudaSetDevice(device)==cudaSuccess)cudaFree(p);if(previous!=device)cudaSetDevice(previous);}}Buffer(const Buffer&)=delete;
 void put(const T* x){if(bytes){check(cudaMemcpy(p,x,bytes,cudaMemcpyHostToDevice));if(owned)owned->record_transfer_bytes(bytes,0,0);}}
 void get(T* x){if(bytes){check(cudaMemcpy(x,p,bytes,cudaMemcpyDeviceToHost));if(owned)owned->record_transfer_bytes(0,bytes,0);}}
};
int dim(py::ssize_t n){if(n<1 || n>std::numeric_limits<int>::max())throw py::value_error("invalid drizzle dimension");return int(n);}
template<class T>void finite(T a){for(py::ssize_t i=0;i<a.size();++i)if(!std::isfinite(a.data()[i]))throw py::value_error("drizzle arrays must be finite");}
py::dict accumulate(F image,D matrix,F sums,F weights,D normalization,B rejection,I cfa,D vertices,D centers,D edges,D ln_a,D ln_b,py::dict options){
 if(image.ndim()!=3 || sums.ndim()!=3 || weights.ndim()!=3 || matrix.ndim()!=2 || matrix.shape(0)!=3 || matrix.shape(1)!=3)throw py::value_error("drizzle image/output must be C,H,W; matrix 3,3");
 WbppDrizzleConfig c{};c.source_width=dim(image.shape(2));c.source_height=dim(image.shape(1));c.channels=dim(sums.shape(0));c.output_width=dim(sums.shape(2));c.output_height=dim(sums.shape(1));
 c.reference_width=py::cast<int>(options["reference_width"]);c.reference_height=py::cast<int>(options["reference_height"]);
 c.scale=py::cast<double>(options["scale"]);c.shrink=py::cast<double>(options["drop_shrink"]);c.kernel=py::cast<int>(options["kernel"]);c.grid_size=py::cast<int>(options["grid_size"]);
 c.origin_x=py::cast<double>(options["origin_x"]);c.origin_y=py::cast<double>(options["origin_y"]);c.use_lut=py::cast<bool>(options["use_lut"]);c.cfa_channel=py::cast<int>(options["cfa_channel"]);
 if(c.reference_width<1 || c.reference_height<1 || !(c.scale>=1 && c.scale<=4) || !(c.shrink>=0 && c.shrink<=1) || c.kernel<0 || c.kernel>8 || c.grid_size<4 || c.grid_size>100 || !std::isfinite(c.origin_x) || !std::isfinite(c.origin_y))throw py::value_error("invalid drizzle parameters");
 if(c.use_lut && vertices.size() && !centers.size())throw py::value_error("fast drizzle requires center/edge TPS coordinates, not only corner vertices");
 if(c.output_width!=int(std::floor(c.reference_width*c.scale+.5)) || c.output_height!=int(std::floor(c.reference_height*c.scale+.5)))throw py::value_error("drizzle output geometry mismatch");
 if(weights.shape(0)!=c.channels || weights.shape(1)!=c.output_height || weights.shape(2)!=c.output_width || normalization.ndim()!=2 || normalization.shape(0)!=c.channels || normalization.shape(1)!=9)throw py::value_error("drizzle weight/normalization geometry mismatch");
 if(cfa.size()){if(cfa.ndim()!=2 || cfa.shape(0)!=cfa.shape(1) || cfa.shape(0)<2 || cfa.shape(0)>16)throw py::value_error("invalid square CFA map");c.cfa_size=int(cfa.shape(0));}
 if(image.shape(0)!=(c.cfa_size?1:c.channels) || c.cfa_channel<-1 || c.cfa_channel>2)throw py::value_error("drizzle channel mismatch");
 for(py::ssize_t i=0;i<cfa.size();++i)if(cfa.data()[i]<0 || cfa.data()[i]>2)throw py::value_error("CFA entries must be RGB indices");
 c.has_rejection=rejection.size()>0;c.has_ln=ln_a.size()>0;c.has_vertices=vertices.size()>0;
 c.has_quads=c.has_vertices && vertices.ndim()==4;
 c.has_fast_mapping=centers.size()>0;
 if(c.has_fast_mapping && (centers.ndim()!=3 || centers.shape(0)!=c.output_height || centers.shape(1)!=c.output_width || centers.shape(2)!=2 || edges.ndim()!=3 || edges.shape(0)!=c.output_height || edges.shape(1)!=c.output_width || edges.shape(2)!=2))throw py::value_error("drizzle center/edge mappings must be outputH,outputW,2");
 if(!c.has_fast_mapping && edges.size())throw py::value_error("drizzle center and edge mappings must both be provided");
 if(c.has_rejection && (rejection.ndim()!=3 || rejection.shape(0)!=c.channels || rejection.shape(1)!=c.reference_height || rejection.shape(2)!=c.reference_width))throw py::value_error("drizzle rejection must use reference geometry");
 if(c.has_vertices && (c.has_quads?(vertices.shape(0)!=c.output_height || vertices.shape(1)!=c.output_width || vertices.shape(2)!=4 || vertices.shape(3)!=2):(vertices.ndim()!=3 || vertices.shape(0)!=c.output_height+1 || vertices.shape(1)!=c.output_width+1 || vertices.shape(2)!=2)))throw py::value_error("drizzle vertices must be outputH+1,outputW+1,2 or per-pixel outputH,outputW,4,2");
 if(c.has_ln){if(ln_a.ndim()!=3 || ln_b.ndim()!=3 || ln_a.shape(0)!=c.channels || ln_b.shape(0)!=c.channels || ln_a.shape(1)!=ln_b.shape(1) || ln_a.shape(2)!=ln_b.shape(2))throw py::value_error("invalid drizzle LN grids");c.ln_width=dim(ln_a.shape(2));c.ln_height=dim(ln_a.shape(1));}
 finite(image);finite(matrix);finite(sums);finite(weights);finite(normalization);finite(vertices);finite(centers);finite(edges);finite(ln_a);finite(ln_b);
 for(int i=0;i<c.channels;++i)if(normalization.data()[i*9]<0 || normalization.data()[i*9+8]<0 || normalization.data()[i*9+8]>1)throw py::value_error("invalid drizzle weight or pedestal");
 F out({sums.shape(0),sums.shape(1),sums.shape(2)}),w({sums.shape(0),sums.shape(1),sums.shape(2)});
 {py::gil_scoped_release release;Buffer<float> a(image.size()),s(sums.size()),v(weights.size());Buffer<double> h(matrix.size()),n(normalization.size()),vert(vertices.size()),ct(centers.size()),ed(edges.size()),la(ln_a.size()),lb(ln_b.size());Buffer<std::uint8_t> rej(rejection.size());Buffer<int> cf(cfa.size());
 a.put(image.data());s.put(sums.data());v.put(weights.data());h.put(matrix.data());n.put(normalization.data());vert.put(vertices.data());ct.put(centers.data());ed.put(edges.data());la.put(ln_a.data());lb.put(ln_b.data());rej.put(rejection.data());cf.put(cfa.data());
 glass_wbpp_drizzle_accumulate(a.p,h.p,vert.p,ct.p,ed.p,rej.p,cf.p,n.p,la.p,lb.p,s.p,v.p,c);check(cudaDeviceSynchronize());s.get(out.mutable_data());v.get(w.mutable_data());}
 py::dict result;result["sums"]=out;result["weights"]=w;return result;
}
py::dict finalize(F sums,F weights,double shrink,bool truncate){
 if(sums.ndim()!=3 || weights.ndim()!=3 || sums.shape(0)!=weights.shape(0) || sums.shape(1)!=weights.shape(1) || sums.shape(2)!=weights.shape(2) || !(shrink>0 && shrink<=1))throw py::value_error("invalid drizzle finalization input");
 finite(sums);finite(weights);F out({sums.shape(0),sums.shape(1),sums.shape(2)}),w({sums.shape(0),sums.shape(1),sums.shape(2)});
 {py::gil_scoped_release release;Buffer<float> a(sums.size()),b(weights.size());a.put(sums.data());b.put(weights.data());glass_wbpp_drizzle_finalize(a.p,b.p,sums.size(),shrink,truncate);check(cudaDeviceSynchronize());a.get(out.mutable_data());b.get(w.mutable_data());}
 py::dict result;result["pixels"]=out;result["weights"]=w;return result;
}
D offset_coordinates(D coordinates,double ox,double oy){
 if(coordinates.ndim()!=2 || coordinates.shape(1)!=2 || !std::isfinite(ox) || !std::isfinite(oy))throw py::value_error("drizzle coordinates must be N,2 with finite offsets");
 finite(coordinates);D out({coordinates.shape(0),py::ssize_t(2)});
 {py::gil_scoped_release release;Buffer<double> b(coordinates.size());b.put(coordinates.data());glass_wbpp_drizzle_offset_coordinates(b.p,coordinates.shape(0),ox,oy);check(cudaDeviceSynchronize());b.get(out.mutable_data());}
 return out;
}

struct DeviceGuard {
 int previous=0;
 explicit DeviceGuard(int device){check(cudaGetDevice(&previous));if(previous!=device)check(cudaSetDevice(device));}
 ~DeviceGuard(){cudaSetDevice(previous);}
};
std::size_t checked_product(std::size_t a,std::size_t b){
 if(a && b>std::numeric_limits<std::size_t>::max()/a)throw std::overflow_error("drizzle workspace size overflow");return a*b;
}
using Tensor=std::shared_ptr<WbppDeviceTensor>;
WbppDistortionSpline drizzle_spline(py::handle value){
 auto d=py::cast<py::dict>(value);WbppDistortionSpline s;s.count=py::cast<int>(d["count"]);
 D norm=py::cast<D>(d["normalization"]),v=py::cast<D>(d["values"]);
 if(s.count<3||s.count>262144||norm.ndim()!=1||norm.size()!=3||v.ndim()!=1||v.size()!=3*s.count+3)throw py::value_error("malformed drizzle distortion spline");
 finite(norm);finite(v);if(norm.data()[2]<=0)throw py::value_error("invalid spline scale");
 std::copy(norm.data(),norm.data()+3,s.normalization);s.values.assign(v.data(),v.data()+v.size());return s;
}

// Owned by exactly one integration job. Input pixels and the two accumulators
// never alias caller memory. Every public mutation holds the mutex, selects the
// creating CUDA device, and waits for the owned completion event before reuse.
class DrizzleWorkspace {
 std::mutex mutex;
 int device=0,channels,height,width,next_row=0,frames=0;
 std::size_t count=0,budget=0,safety=0,output_bytes=0,frame_bytes=0;
 std::size_t uploaded_bytes=0,downloaded_bytes=0,peak_bytes=0;
 std::size_t borrowed_source_bytes=0,borrowed_geometry_bytes=0,validation_bytes=0,grid_bytes=0;
 std::size_t borrowed_mask_bytes=0,borrowed_ln_bytes=0,ln_promoted_bytes=0;
 bool closed=false,frame_active=false,finalized=false,recorded=false;
 // A job's fixed GPU arena already holds this memory: the caller admitted the
 // budget in that arena, so driver free memory outside it is not a limit.
 bool arena=false;
 cudaEvent_t completed=nullptr;
 WbppDrizzleConfig config{};
 std::unique_ptr<Buffer<float>> sums,weights,source;
 std::unique_ptr<Buffer<double>> matrix,norm,ln_a,ln_b,vertices,centers,edges;
 std::unique_ptr<Buffer<std::uint8_t>> reject;
 std::unique_ptr<Buffer<int>> cfa;
 std::unique_ptr<WbppDeviceReadLease> source_lease,grid_lease,vertices_lease,centers_lease,edges_lease;
 std::unique_ptr<WbppDeviceReadLease> reject_lease,ln_a_lease,ln_b_lease;
 std::unique_ptr<Buffer<double>> grid,padded,query;
 std::unique_ptr<Buffer<std::uint32_t>> invalid;
 // Optional exact caches (see WbppDrizzleAcceleration). The overlap table
 // persists across frames with one scale/shrink/kernel; LN rows per launch.
 std::unique_ptr<Buffer<double>> overlap_lut,ln_rows;
 std::size_t lut_bytes=0,lut_builds=0,lut_fallbacks=0,ln_rows_fallbacks=0;
 double lut_scale=0,lut_shrink=-1;int lut_kernel=-1;
 // Distortion-row geometry and LN rows are allocated once per frame at the
 // largest chunk seen and reused: later writes are ordered on the compute
 // stream after the previous chunk's accumulate, so no per-chunk allocation,
 // retirement or host wait is needed.
 std::size_t chunk_bytes=0,ln_rows_bytes=0,chunk_allocations=0;int chunk_rows=0;
 WbppCoordinateGrid grid_options{};
 bool grid_ready=false,grid_padded=false;
 std::shared_ptr<WbppJobTransferContext> transfer;
 Tensor sums_tensor,weights_tensor,allocation_anchor;
 template<class T>std::unique_ptr<Buffer<T>> allocate_buffer(std::size_t n){return std::make_unique<Buffer<T>>(n,transfer,allocation_anchor?allocation_anchor:sums_tensor);}
 float* sum_data(){return sums_tensor?static_cast<float*>(sums_tensor->mutable_data(nullptr)):sums->p;}
 float* weight_data(){return weights_tensor?static_cast<float*>(weights_tensor->mutable_data(nullptr)):weights->p;}
 const float* source_data(){return source_lease?static_cast<const float*>(source_lease->data()):source->p;}
 const std::uint8_t* reject_data(){return reject_lease?static_cast<const std::uint8_t*>(reject_lease->data()):reject->p;}
 const double* ln_a_data(){return ln_a?ln_a->p:static_cast<const double*>(ln_a_lease->data());}
 const double* ln_b_data(){return ln_b?ln_b->p:static_cast<const double*>(ln_b_lease->data());}
 void ensure_accumulators(const Tensor& anchor={}){
  if(sums||sums_tensor)return;
  reserve(output_bytes,0);
  if(transfer||anchor){
   auto shape=channels==1?std::vector<std::int64_t>{height,width}:std::vector<std::int64_t>{channels,height,width};
   auto spec=glass_wbpp_tensor_spec(WbppDeviceDType::F32,shape);
   sums_tensor=transfer?transfer->allocate(spec,nullptr):anchor->allocate_like(spec,nullptr);
   weights_tensor=transfer?transfer->allocate(spec,nullptr):anchor->allocate_like(spec,nullptr);
  }else{sums=std::make_unique<Buffer<float>>(count);weights=std::make_unique<Buffer<float>>(count);}
  check(cudaMemset(sum_data(),0,count*sizeof(float)));check(cudaMemset(weight_data(),0,count*sizeof(float)));
 }
 void release_geometry(){vertices_lease.reset();centers_lease.reset();edges_lease.reset();vertices.reset();centers.reset();edges.reset();query.reset();chunk_bytes=0;chunk_rows=0;}
 std::size_t frame_live() const {return output_bytes+frame_bytes+grid_bytes+chunk_bytes+ln_rows_bytes;}
 void wait(){if(recorded)check(cudaEventSynchronize(completed));recorded=false;}
 void require_open(){if(closed || finalized)throw std::runtime_error("drizzle workspace is closed or finalized");}
 void release_frame(){release_geometry();source_lease.reset();grid_lease.reset();reject_lease.reset();ln_a_lease.reset();ln_b_lease.reset();source.reset();matrix.reset();norm.reset();ln_a.reset();ln_b.reset();reject.reset();cfa.reset();grid.reset();padded.reset();invalid.reset();allocation_anchor.reset();ln_rows.reset();ln_rows_bytes=0;frame_bytes=0;grid_bytes=0;grid_ready=false;grid_padded=false;}
 std::unique_ptr<WbppDeviceReadLease> lease(const Tensor& tensor,WbppDeviceDType dtype){
  if(!tensor||tensor->device_id()!=device||tensor->spec().dtype!=dtype)throw py::value_error("drizzle device tensor has wrong dtype or GPU");
  if((transfer&&!transfer->owns(*tensor))||(sums_tensor&&!sums_tensor->shares_accounting_domain(*tensor)))throw py::value_error("drizzle tensor belongs to another job accounting domain");
  return std::make_unique<WbppDeviceReadLease>(tensor->read(nullptr));
 }
 void check_device_samples(const WbppDeviceReadLease& value,bool fp64){
  Buffer<std::uint32_t> flag(1,transfer,allocation_anchor);check(cudaMemset(flag.p,0,sizeof(std::uint32_t)));
  glass_wbpp_drizzle_validate_device(value.data(),value.spec().elements,fp64,flag.p);
  std::uint32_t failed=0;flag.get(&failed);validation_bytes+=sizeof(failed);
  if(failed)throw std::invalid_argument("drizzle device samples must be finite");
 }
 void launch_rows(WbppDrizzleConfig c,const double* v,const double* ct,const double* ed){
  WbppDrizzleAcceleration acceleration;
  if(c.use_lut&&overlap_lut)acceleration.overlap_lut=overlap_lut->p;
  if(ln_rows){acceleration.ln_rows=ln_rows->p;acceleration.ln_rows_elements=ln_rows->bytes/sizeof(double);}
  glass_wbpp_drizzle_accumulate(source_data(),matrix->p,v,ct,ed,reject_data(),cfa->p,norm->p,ln_a_data(),ln_b_data(),sum_data(),weight_data(),c,acceleration);
  check(cudaEventRecord(completed,nullptr));recorded=true;
 }
 // Both caches are optional: without budget they are skipped and every value
 // is evaluated per pixel as before, with identical results.
 void ensure_overlap_lut(const WbppDrizzleConfig& c,std::size_t live){
  if(!c.use_lut)return;
  if(overlap_lut&&lut_scale==c.scale&&lut_shrink==c.shrink&&lut_kernel==c.kernel)return;
  overlap_lut.reset();lut_bytes=0;
  std::size_t elements=glass_wbpp_drizzle_overlap_lut_elements(),bytes=checked_product(elements,sizeof(double));
  if(!optional_room(bytes,live)){++lut_fallbacks;return;}
  reserve(bytes,live);
  try{overlap_lut=allocate_buffer<double>(elements);}catch(const std::bad_alloc&){++lut_fallbacks;return;}
  glass_wbpp_drizzle_build_overlap_lut(overlap_lut->p,c.scale,c.shrink,c.kernel);
  lut_bytes=bytes;lut_scale=c.scale;lut_shrink=c.shrink;lut_kernel=c.kernel;++lut_builds;
 }
 void prepare_ln_rows(const WbppDrizzleConfig& c){
  std::size_t elements=glass_wbpp_drizzle_ln_rows_elements(c);if(!elements)return;
  std::size_t bytes=checked_product(elements,sizeof(double));
  if(ln_rows && ln_rows_bytes>=bytes)return;
  wait();ln_rows.reset();ln_rows_bytes=0;
  std::size_t live=frame_live()+lut_bytes;
  if(!optional_room(bytes,live)){++ln_rows_fallbacks;return;}
  reserve(bytes,live);
  try{ln_rows=allocate_buffer<double>(elements);}catch(const std::bad_alloc&){++ln_rows_fallbacks;return;}
  ln_rows_bytes=bytes;
 }
 // Fast mode needs centers/edges only; other modes need the query plus vertices.
 void ensure_chunk_geometry(const WbppDrizzleConfig& c,int rows){
  std::size_t pixels=std::size_t(width)*rows,points=pixels*(c.use_lut?1:4),geometry_count=pixels*(c.use_lut?4:8);
  std::size_t bytes=(c.use_lut?geometry_count:points*2+geometry_count)*sizeof(double);
  if(rows<=chunk_rows && bytes<=chunk_bytes)return;
  wait();centers.reset();edges.reset();query.reset();vertices.reset();chunk_bytes=0;chunk_rows=0;
  reserve_required(bytes,frame_live());
  if(c.use_lut){centers=allocate_buffer<double>(points*2);edges=allocate_buffer<double>(points*2);}
  else{query=allocate_buffer<double>(points*2);vertices=allocate_buffer<double>(geometry_count);}
  chunk_bytes=bytes;chunk_rows=rows;++chunk_allocations;
 }
 bool optional_room(std::size_t requested,std::size_t live){
  if(arena)return live<=budget && requested<=budget-live;
  std::size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));
  return live<=budget && requested<=budget-live && free>=safety && requested<=free-safety;
 }
 // An optional table cannot deny space to the next frame or its required
 // geometry. CUDA failures still propagate; only budget pressure falls back.
 void reserve_required(std::size_t requested,std::size_t live){
  if(overlap_lut && (live>budget || lut_bytes>budget-live || requested>budget-live-lut_bytes)){
    overlap_lut.reset();lut_bytes=0;++lut_fallbacks;
  }
  reserve(requested,live+lut_bytes);
 }
 void reserve(std::size_t requested,std::size_t live){
  if(arena){
   if(live>budget || requested>budget-live)
    throw std::runtime_error("drizzle workspace exceeds admitted fixed-arena budget");
   peak_bytes=std::max(peak_bytes,live+requested);
   return;
  }
  std::size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));
  if(live>budget || requested>budget-live || free<safety || requested>free-safety)
   throw std::runtime_error("drizzle workspace exceeds GPU budget after safety and geometry reserves");
  peak_bytes=std::max(peak_bytes,live+requested);
 }
 template<class T,class A>void upload(std::unique_ptr<Buffer<T>>& dst,const A& src){
  dst=allocate_buffer<T>(src.size());dst->put(src.data());uploaded_bytes+=src.size()*sizeof(T);
 }
 void acquire_ln(const Tensor& tensor,std::unique_ptr<WbppDeviceReadLease>& held,std::unique_ptr<Buffer<double>>& promoted){
  auto dtype=tensor->spec().dtype;
  if(dtype!=WbppDeviceDType::F32&&dtype!=WbppDeviceDType::F64)throw py::value_error("device LN coefficients must be Float32 or Float64");
  held=lease(tensor,dtype);check_device_samples(*held,dtype==WbppDeviceDType::F64);borrowed_ln_bytes+=tensor->spec().nbytes;
  if(dtype==WbppDeviceDType::F32){promoted=allocate_buffer<double>(tensor->spec().elements);glass_wbpp_drizzle_promote_f32(static_cast<const float*>(held->data()),promoted->p,tensor->spec().elements);ln_promoted_bytes+=promoted->bytes;}
 }
public:
 DrizzleWorkspace(int c,int h,int w,std::size_t cap,std::size_t reserve_bytes,std::shared_ptr<WbppJobTransferContext> context={}):channels(c),height(h),width(w),transfer(std::move(context)){
  if((c!=1 && c!=3)||h<1||w<1)throw py::value_error("invalid drizzle workspace shape");
  check(cudaGetDevice(&device));std::size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));
  arena=transfer && transfer->gpu_arena_info().budget_bytes>0;
  safety=arena?0:std::max({reserve_bytes,std::size_t(1024)*1024*1024,total/20});
  budget=arena?cap:std::min(cap,free>safety?free-safety:0);
  count=checked_product(checked_product(c,h),w);output_bytes=checked_product(count,2*sizeof(float));
  reserve(output_bytes,0);
  if(transfer){if(transfer->info().device_id!=device)throw std::invalid_argument("drizzle transfer context belongs to another GPU");ensure_accumulators();}
  check(cudaEventCreateWithFlags(&completed,cudaEventDisableTiming));
 }
 ~DrizzleWorkspace(){close();}
 void begin_frame(py::object input,D h,D n,py::object rejection,I cf,py::object scaling,py::object zero_offset,py::dict options){
  std::unique_lock<std::mutex> lock(mutex,std::defer_lock);{py::gil_scoped_release gil;lock.lock();}DeviceGuard device_guard(device);require_open();
  if(frame_active)throw py::value_error("finish the previous drizzle frame before starting another");
  Tensor tensor,rt,at,bt;F image;B r;D a,b;std::vector<std::int64_t> image_shape,rshape,ashape,bshape;
  if(py::isinstance<WbppDeviceTensor>(input)){tensor=input.cast<Tensor>();image_shape=tensor->spec().shape;if(image_shape.size()==2)image_shape.insert(image_shape.begin(),1);}
  else{image=F::ensure(input);if(!image)throw py::value_error("invalid host drizzle image");for(py::ssize_t i=0;i<image.ndim();++i)image_shape.push_back(image.shape(i));}
  if(image_shape.size()!=3 || h.ndim()!=2 || h.shape(0)!=3 || h.shape(1)!=3 || n.ndim()!=2 || n.shape(0)!=channels || n.shape(1)!=9)throw py::value_error("invalid drizzle frame geometry");
  if(tensor&&sums)throw py::value_error("mixed host/device drizzle inputs require a common transfer_context from job creation");
  if(py::isinstance<WbppDeviceTensor>(rejection)){rt=rejection.cast<Tensor>();rshape=rt->spec().shape;if(rshape.size()==2)rshape.insert(rshape.begin(),1);}
  else{r=B::ensure(rejection);if(!r)throw py::value_error("invalid host rejection mask");for(py::ssize_t i=0;i<r.ndim();++i)rshape.push_back(r.shape(i));}
  if(py::isinstance<WbppDeviceTensor>(scaling)){at=scaling.cast<Tensor>();ashape=at->spec().shape;}
  else{a=D::ensure(scaling);if(!a)throw py::value_error("invalid host LN scaling");for(py::ssize_t i=0;i<a.ndim();++i)ashape.push_back(a.shape(i));}
  if(py::isinstance<WbppDeviceTensor>(zero_offset)){bt=zero_offset.cast<Tensor>();bshape=bt->spec().shape;}
  else{b=D::ensure(zero_offset);if(!b)throw py::value_error("invalid host LN offset");for(py::ssize_t i=0;i<b.ndim();++i)bshape.push_back(b.shape(i));}
  WbppDrizzleConfig c{};c.source_width=dim(image_shape[2]);c.source_height=dim(image_shape[1]);c.channels=channels;c.output_width=width;c.output_height=height;
  c.reference_width=py::cast<int>(options["reference_width"]);c.reference_height=py::cast<int>(options["reference_height"]);
  c.scale=py::cast<double>(options["scale"]);c.shrink=py::cast<double>(options["drop_shrink"]);c.kernel=py::cast<int>(options["kernel"]);c.grid_size=py::cast<int>(options["grid_size"]);
  c.origin_x=py::cast<double>(options["origin_x"]);c.origin_y=py::cast<double>(options["origin_y"]);c.use_lut=py::cast<bool>(options["use_lut"]);c.cfa_channel=py::cast<int>(options["cfa_channel"]);
  if(c.reference_width<1 || c.reference_height<1 || !(c.scale>=1&&c.scale<=4) || !(c.shrink>0&&c.shrink<=1) || c.kernel<0 || c.kernel>8 || c.grid_size<4 || c.grid_size>100 || !std::isfinite(c.origin_x) || !std::isfinite(c.origin_y) || width!=int(c.reference_width*c.scale+.5) || height!=int(c.reference_height*c.scale+.5))throw py::value_error("invalid drizzle frame parameters");
  if(cf.size()){if(cf.ndim()!=2||cf.shape(0)!=cf.shape(1)||cf.shape(0)<2||cf.shape(0)>16)throw py::value_error("invalid CFA map");c.cfa_size=int(cf.shape(0));}
  if(image_shape[0]!=(c.cfa_size?1:channels)||c.cfa_channel<-1||c.cfa_channel>2)throw py::value_error("drizzle channel mismatch");
  for(py::ssize_t i=0;i<cf.size();++i)if(cf.data()[i]<0||cf.data()[i]>2)throw py::value_error("invalid CFA entry");
  c.has_rejection=bool(rt)||r.size()>0;c.has_ln=bool(at)||a.size()>0;
  if(c.has_ln!=(bool(bt)||b.size()>0))throw py::value_error("LN scaling and offset must both be present");
  if(c.has_rejection&&rshape!=std::vector<std::int64_t>{channels,c.reference_height,c.reference_width})throw py::value_error("invalid drizzle rejection geometry");
  if(c.has_ln){if(ashape.size()!=3||ashape!=bshape||ashape[0]!=channels)throw py::value_error("invalid drizzle LN grids");c.ln_height=dim(ashape[1]);c.ln_width=dim(ashape[2]);}
  if(!tensor)finite(image);finite(h);finite(n);if(!at)finite(a);if(!bt)finite(b);
  for(int i=0;i<channels;++i)if(n.data()[i*9]<0||n.data()[i*9+8]<0||n.data()[i*9+8]>1)throw py::value_error("invalid drizzle weight or pedestal");
  auto ln_bytes=[](const Tensor& t,const D& host)->std::size_t{return t?(t->spec().dtype==WbppDeviceDType::F32?t->spec().elements*sizeof(double):0):host.nbytes();};
  std::size_t bytes=(tensor?0:image.nbytes())+h.nbytes()+n.nbytes()+(rt?0:r.nbytes())+cf.nbytes()+ln_bytes(at,a)+ln_bytes(bt,b);
  {py::gil_scoped_release gil;wait();release_frame();ensure_accumulators(tensor);reserve_required(bytes,output_bytes);
   if(tensor){allocation_anchor=tensor;source_lease=lease(tensor,WbppDeviceDType::F32);check_device_samples(*source_lease,false);borrowed_source_bytes+=tensor->spec().nbytes;}else upload(source,image);
   if((rt||at||bt)&&!sums_tensor)throw std::invalid_argument("device mask/LN requires a device source or common transfer_context");
   upload(matrix,h);upload(norm,n);upload(cfa,cf);
   if(rt){reject_lease=lease(rt,WbppDeviceDType::U8);borrowed_mask_bytes+=rt->spec().nbytes;}else upload(reject,r);
   if(at)acquire_ln(at,ln_a_lease,ln_a);else upload(ln_a,a);
   if(bt)acquire_ln(bt,ln_b_lease,ln_b);else upload(ln_b,b);
   ensure_overlap_lut(c,output_bytes+bytes);}
  frame_bytes=bytes;config=c;next_row=0;frame_active=true;
 }
 void accumulate_rows(D v,D ct,D ed,int origin,int rows){
  std::unique_lock<std::mutex> lock(mutex,std::defer_lock);{py::gil_scoped_release gil;lock.lock();}DeviceGuard device_guard(device);require_open();
  if(!frame_active||origin!=next_row||rows<1||origin>height-rows)throw py::value_error("drizzle row ranges must cover each frame exactly once in order");
  auto c=config;c.output_origin_y=origin;c.output_rows=rows;c.has_vertices=v.size()>0;c.has_quads=c.has_vertices&&v.ndim()==4;c.has_fast_mapping=ct.size()>0;
  if(c.has_vertices&&(c.has_quads?(v.shape(0)!=rows||v.shape(1)!=width||v.shape(2)!=4||v.shape(3)!=2):(v.ndim()!=3||v.shape(0)!=rows+1||v.shape(1)!=width+1||v.shape(2)!=2)))throw py::value_error("invalid drizzle row vertices");
  if(c.has_fast_mapping&&(ct.ndim()!=3||ct.shape(0)!=rows||ct.shape(1)!=width||ct.shape(2)!=2||ed.ndim()!=3||ed.shape(0)!=rows||ed.shape(1)!=width||ed.shape(2)!=2))throw py::value_error("invalid drizzle row center/edge geometry");
  if((!c.has_fast_mapping&&ed.size())||(c.use_lut&&c.has_vertices&&!c.has_fast_mapping))throw py::value_error("incomplete fast drizzle row geometry");
  finite(v);finite(ct);finite(ed);
  {py::gil_scoped_release gil;wait();release_geometry();
   std::size_t geometry=v.nbytes()+ct.nbytes()+ed.nbytes();
   reserve_required(geometry,frame_live());
   upload(vertices,v);upload(centers,ct);upload(edges,ed);chunk_bytes=geometry;
   prepare_ln_rows(c);
   launch_rows(c,vertices->p,centers->p,edges->p);}
  next_row+=rows;
 }
 void accumulate_rows_device(Tensor v,Tensor ct,Tensor ed,int origin,int rows){
  std::unique_lock<std::mutex> lock(mutex,std::defer_lock);{py::gil_scoped_release gil;lock.lock();}DeviceGuard device_guard(device);require_open();
  if(!frame_active||origin!=next_row||rows<1||origin>height-rows)throw py::value_error("drizzle row ranges must cover each frame exactly once in order");
  if(!sums_tensor)throw py::value_error("device geometry requires a device source or common transfer_context");
  auto c=config;c.output_origin_y=origin;c.output_rows=rows;c.has_vertices=bool(v);c.has_quads=v&&v->spec().shape.size()==4;c.has_fast_mapping=bool(ct);
  if(v){auto expected=c.has_quads?std::vector<std::int64_t>{rows,width,4,2}:std::vector<std::int64_t>{rows+1,width+1,2};if(v->spec().shape!=expected)throw py::value_error("invalid device drizzle row vertices");}
  std::vector<std::int64_t> expected{rows,width,2};
  if((ct&&(!ed||ct->spec().shape!=expected||ed->spec().shape!=expected))||(!ct&&ed)||(c.use_lut&&v&&!ct))throw py::value_error("invalid device drizzle center/edge geometry");
  {py::gil_scoped_release gil;wait();release_geometry();
   if(v){vertices_lease=lease(v,WbppDeviceDType::F64);check_device_samples(*vertices_lease,true);borrowed_geometry_bytes+=v->spec().nbytes;}
   if(ct){centers_lease=lease(ct,WbppDeviceDType::F64);edges_lease=lease(ed,WbppDeviceDType::F64);check_device_samples(*centers_lease,true);check_device_samples(*edges_lease,true);borrowed_geometry_bytes+=ct->spec().nbytes+ed->spec().nbytes;}
   prepare_ln_rows(c);
   launch_rows(c,v?static_cast<const double*>(vertices_lease->data()):nullptr,
               ct?static_cast<const double*>(centers_lease->data()):nullptr,
               ed?static_cast<const double*>(edges_lease->data()):nullptr);}
  next_row+=rows;
 }
 void prepare_grid_storage(bool borrowed=false){
  grid_options={1+(config.reference_width+7)/8,1+(config.reference_height+7)/8,0,0,0,0,0,0,8};
  auto padded_count=checked_product(checked_product(grid_options.columns+4,grid_options.rows+4),2);
  auto node_count=checked_product(checked_product(grid_options.columns,grid_options.rows),2);
  grid_bytes=checked_product(padded_count+(borrowed?0:node_count),sizeof(double))+sizeof(std::uint32_t);
  reserve_required(grid_bytes,frame_live()-grid_bytes);
  padded=allocate_buffer<double>(padded_count);invalid=allocate_buffer<std::uint32_t>(1);grid_padded=false;
 }
 void set_distortion_model(py::dict m){
  std::unique_lock<std::mutex> lock(mutex,std::defer_lock);{py::gil_scoped_release gil;lock.lock();}DeviceGuard device_guard(device);require_open();
  if(!frame_active||next_row||grid_ready)throw py::value_error("set drizzle distortion before consuming its frame rows");
  if(py::cast<std::string>(m["format"])!="glass_tps_ddm_v1")throw py::value_error("unknown drizzle distortion model format");
  WbppDistortionModel model;D h=py::cast<D>(m["matrix"]);
  if(h.ndim()!=2||h.shape(0)!=3||h.shape(1)!=3)throw py::value_error("invalid distortion model matrix");finite(h);
  std::copy(h.data(),h.data()+9,model.H);model.x=drizzle_spline(m["x"]);model.y=drizzle_spline(m["y"]);
  {py::gil_scoped_release gil;wait();prepare_grid_storage();
   grid=allocate_buffer<double>(std::size_t(grid_options.columns)*grid_options.rows*2);
   glass_wbpp_distortion_grid(model,config.reference_width,config.reference_height,false,grid->p);
   check(cudaEventRecord(completed,nullptr));recorded=true;}
  grid_ready=true;
 }
 void set_distortion_grid(Tensor nodes){
  std::unique_lock<std::mutex> lock(mutex,std::defer_lock);{py::gil_scoped_release gil;lock.lock();}DeviceGuard device_guard(device);require_open();
  if(!frame_active||next_row||grid_ready)throw py::value_error("set drizzle distortion before consuming its frame rows");
  if(!sums_tensor)throw py::value_error("device grid requires a device source or common transfer_context");
  std::vector<std::int64_t> expected{1+(config.reference_height+7)/8,1+(config.reference_width+7)/8,2};
  if(!nodes||nodes->spec().shape!=expected)throw py::value_error("device distortion grid must be 1+ceil(reference/8) nodes");
  {py::gil_scoped_release gil;wait();prepare_grid_storage(true);grid_lease=lease(nodes,WbppDeviceDType::F64);}
  grid_ready=true;
 }
 void accumulate_distortion_rows(int origin,int rows){
  std::unique_lock<std::mutex> lock(mutex,std::defer_lock);{py::gil_scoped_release gil;lock.lock();}DeviceGuard device_guard(device);require_open();
  if(!frame_active||!grid_ready||origin!=next_row||rows<1||origin>height-rows)throw py::value_error("invalid device distortion row sequence");
  auto c=config;c.output_origin_y=origin;c.output_rows=rows;c.has_vertices=!c.use_lut;c.has_quads=!c.use_lut;c.has_fast_mapping=c.use_lut;
  std::size_t pixels=std::size_t(width)*rows,points=pixels*(c.use_lut?1:4);
  {py::gil_scoped_release gil;
   // No host wait: this chunk's flag reset and geometry are queued after the
   // previous accumulate, and the flag read below still precedes accumulate.
   ensure_chunk_geometry(c,rows);
   check(cudaMemset(invalid->p,0,sizeof(std::uint32_t)));
   const double* nodes=grid_lease?static_cast<const double*>(grid_lease->data()):grid->p;
   if(c.use_lut){
    // The padded grid depends only on this frame's nodes: pad once, after the
    // first chunk's flag reset so invalid nodes still fail that chunk.
    if(!grid_padded){glass_wbpp_coordinate_grid_pad(nodes,padded->p,invalid->p,grid_options);grid_padded=true;}
    glass_wbpp_drizzle_fast_geometry(padded->p,centers->p,edges->p,width,origin,rows,c.scale,c.origin_x,c.origin_y,invalid->p,grid_options);
   }else{
    glass_wbpp_drizzle_reference_coordinates(query->p,width,origin,rows,c.scale,c.origin_x,c.origin_y,0);
    glass_wbpp_coordinate_grid_points_launch(nodes,padded->p,query->p,vertices->p,points,invalid->p,grid_options);check(cudaGetLastError());
    glass_wbpp_drizzle_offset_coordinates(vertices->p,points,c.origin_x,c.origin_y);
   }
   std::uint32_t failed=0;invalid->get(&failed);validation_bytes+=sizeof(failed);
   if(failed)throw std::invalid_argument("drizzle grid contains nonfinite values or query is outside interpolation support");
   prepare_ln_rows(c);
   launch_rows(c,c.use_lut?nullptr:vertices->p,c.use_lut?centers->p:nullptr,c.use_lut?edges->p:nullptr);}
  next_row+=rows;
 }
 void end_frame(){
  std::unique_lock<std::mutex> lock(mutex,std::defer_lock);{py::gil_scoped_release gil;lock.lock();}DeviceGuard device_guard(device);require_open();
  if(!frame_active||next_row!=height)throw py::value_error("drizzle frame has missing output rows");
  {py::gil_scoped_release gil;wait();release_frame();}frame_active=false;++frames;
 }
 py::dict finish(double shrink,bool truncate,bool return_device=false){
  std::unique_lock<std::mutex> lock(mutex,std::defer_lock);{py::gil_scoped_release gil;lock.lock();}DeviceGuard device_guard(device);require_open();
  if(frame_active||frames<3||!(shrink>0&&shrink<=1))throw py::value_error("drizzle workspace requires at least three completed frames");
  if(return_device&&!sums_tensor)throw py::value_error("device drizzle outputs require a common transfer_context or device source anchor");
  F out,w;if(!return_device){out=F({channels,height,width});w=F({channels,height,width});}
  {py::gil_scoped_release gil;wait();glass_wbpp_drizzle_finalize(sum_data(),weight_data(),count,shrink,truncate);check(cudaEventRecord(completed,nullptr));recorded=true;
   if(sums_tensor){sums_tensor->publish(nullptr);weights_tensor->publish(nullptr);if(!return_device){
     if(transfer){transfer->download(*sums_tensor,out.mutable_data());transfer->download(*weights_tensor,w.mutable_data());}
     else{auto a=sums_tensor->read(nullptr),b=weights_tensor->read(nullptr);check(cudaMemcpy(out.mutable_data(),a.data(),count*sizeof(float),cudaMemcpyDeviceToHost));sums_tensor->record_transfer_bytes(0,count*sizeof(float),0);check(cudaMemcpy(w.mutable_data(),b.data(),count*sizeof(float),cudaMemcpyDeviceToHost));weights_tensor->record_transfer_bytes(0,count*sizeof(float),0);}
   }}
   else{wait();sums->get(out.mutable_data());weights->get(w.mutable_data());}}
  finalized=true;py::dict result;if(return_device){result["pixels"]=sums_tensor;result["weights"]=weights_tensor;}
  else{downloaded_bytes+=output_bytes;result["pixels"]=out;result["weights"]=w;}return result;
 }
 py::dict info(){
  std::unique_lock<std::mutex> lock(mutex,std::defer_lock);{py::gil_scoped_release gil;lock.lock();}py::dict d;d["device"]=device;d["closed"]=closed;d["finalized"]=finalized;d["frames"]=frames;d["output_bytes"]=output_bytes;d["budget_bytes"]=budget;d["safety_reserve_bytes"]=safety;d["peak_device_bytes"]=peak_bytes;d["uploaded_bytes"]=uploaded_bytes;d["downloaded_bytes"]=downloaded_bytes;d["accumulator_upload_bytes"]=0;d["policy"]="job_local_gpu_accumulator_and_one_source_frame";
  d["borrowed_mask_bytes"]=borrowed_mask_bytes;d["borrowed_ln_bytes"]=borrowed_ln_bytes;d["ln_promoted_bytes"]=ln_promoted_bytes;d["borrowed_source_bytes"]=borrowed_source_bytes;d["borrowed_geometry_bytes"]=borrowed_geometry_bytes;d["validation_scalar_d2h_bytes"]=validation_bytes;d["coordinate_block_d2h_bytes"]=0;d["shared_transfer_context"]=bool(transfer);d["allocation_domain"]=transfer?"job_transfer_context":sums_tensor?"source_anchor":"legacy_host_path";
  d["overlap_lut_bytes"]=lut_bytes;d["overlap_lut_builds"]=lut_builds;d["overlap_lut_fallbacks"]=lut_fallbacks;d["ln_row_cache_fallbacks"]=ln_rows_fallbacks;
  d["distortion_geometry_allocations"]=chunk_allocations;return d;
 }
 void close() noexcept {
  std::lock_guard<std::mutex> lock(mutex);if(closed)return;
  try{DeviceGuard device_guard(device);if(recorded)cudaEventSynchronize(completed);release_frame();overlap_lut.reset();lut_bytes=0;sums.reset();weights.reset();sums_tensor.reset();weights_tensor.reset();if(completed)cudaEventDestroy(completed);}catch(...){}
  completed=nullptr;recorded=false;closed=true;
 }
};
}
void register_wbpp_drizzle_integration(py::module_& m){
 m.def("drizzle_accumulate",&accumulate,py::arg("image"),py::arg("matrix"),py::arg("sums"),py::arg("weights"),py::arg("normalization"),py::arg("rejection"),py::arg("cfa"),py::arg("vertices"),py::arg("centers"),py::arg("edges"),py::arg("ln_a"),py::arg("ln_b"),py::arg("options"));
 m.def("drizzle_finalize",&finalize,py::arg("sums"),py::arg("weights"),py::arg("drop_shrink"),py::arg("truncate")=false);
 m.def("drizzle_offset_coordinates",&offset_coordinates,py::arg("coordinates"),py::arg("offset_x"),py::arg("offset_y"));
 py::class_<DrizzleWorkspace,std::shared_ptr<DrizzleWorkspace>>(m,"DrizzleWorkspace")
  .def("begin_frame",&DrizzleWorkspace::begin_frame).def("accumulate_rows",&DrizzleWorkspace::accumulate_rows)
  .def("accumulate_rows_device",&DrizzleWorkspace::accumulate_rows_device)
  .def("set_distortion_model",&DrizzleWorkspace::set_distortion_model)
  .def("set_distortion_grid",&DrizzleWorkspace::set_distortion_grid)
  .def("accumulate_distortion_rows",&DrizzleWorkspace::accumulate_distortion_rows)
  .def("end_frame",&DrizzleWorkspace::end_frame).def("finalize",&DrizzleWorkspace::finish,py::arg("drop_shrink"),py::arg("truncate"),py::arg("return_device")=false)
  .def("info",&DrizzleWorkspace::info).def("close",&DrizzleWorkspace::close,py::call_guard<py::gil_scoped_release>());
 m.def("create_drizzle_workspace",[](int channels,int height,int width,py::object budget,std::size_t safety,std::shared_ptr<WbppJobTransferContext> transfer){
   auto cap=budget.is_none()?std::numeric_limits<std::size_t>::max():budget.cast<std::size_t>();
   py::gil_scoped_release gil;return std::make_shared<DrizzleWorkspace>(channels,height,width,cap,safety,std::move(transfer));
  },py::arg("channels"),py::arg("height"),py::arg("width"),py::arg("budget_bytes")=py::none(),py::arg("safety_reserve_bytes")=std::size_t(1024)*1024*1024,py::arg("transfer_context")=nullptr);
}
