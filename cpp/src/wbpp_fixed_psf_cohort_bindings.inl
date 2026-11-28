// Included in the same private namespace as the original PSF bindings.
py::dict fit_fixed_psf_cohort_device(py::sequence images,py::sequence catalogs,
    int model,bool adaptive,double growth,double tolerance,double centroid_limit,double background_variation,
    int capacity,bool reject_duplicates,double center_offset,bool centroid_filter,std::size_t payload,
    std::size_t limit,int maximum_workers){
  const py::ssize_t frames=py::ssize_t(images.size());
  if(frames<1||frames>64||py::ssize_t(catalogs.size())!=frames||model< -1||model>7||
      !std::isfinite(growth)||growth<.1||growth>10||!std::isfinite(tolerance)||tolerance<1e-12||tolerance>1e-3||
      !std::isfinite(centroid_limit)||centroid_limit<0||!std::isfinite(background_variation)||
      background_variation<double(.005f)||background_variation>1||(center_offset!=0&&center_offset!=.5)||
      capacity<16||capacity>1048576||!limit||maximum_workers<1)
    throw py::value_error("invalid fixed PSF cohort controls or dimensions");
  std::vector<std::shared_ptr<WbppDeviceTensor>> tensors;std::vector<DoubleArray> inputs;
  std::vector<int> counts,widths,heights;std::vector<std::size_t> offsets;
  std::size_t total=0;int largest=0;
  for(py::ssize_t f=0;f<frames;++f){
    auto t=images[f].cast<std::shared_ptr<WbppDeviceTensor>>();
    if(!t||!t->published())throw py::value_error("PSF cohort requires published DeviceTensors");
    const auto& s=t->spec();
    if(s.dtype!=WbppDeviceDType::F32||s.shape.size()!=2||s.elements>INT_MAX||s.shape[0]>INT_MAX||s.shape[1]>INT_MAX)
      throw py::value_error("PSF cohort requires 2-D float32 images with int32 pixel count");
    if(f&&!t->shares_accounting_domain(*tensors[0]))throw py::value_error("PSF cohort images must share one job accounting domain");
    auto input=DoubleArray::ensure(catalogs[f]);
    if(!input||input.ndim()!=2||input.shape(1)!=6||input.shape(0)>INT_MAX)
      throw py::value_error("PSF cohort catalogs require shape (N,6)");
    for(py::ssize_t i=0;i<input.shape(0);++i){const auto* r=input.data(i,0);
      for(int j=0;j<6;++j)if(!std::isfinite(r[j])||std::abs(r[j])>INT_MAX/8)
        throw py::value_error("PSF cohort catalog coordinates must be finite and bounded");
      if(r[4]<=r[2]||r[5]<=r[3])throw py::value_error("PSF cohort rectangles must have positive area");}
    const int n=int(input.shape(0));if(std::size_t(n)>std::size_t(INT_MAX)-total)throw py::value_error("PSF cohort row count exceeds int32");
    offsets.push_back(total);total+=n;counts.push_back(n);largest=std::max(largest,n);widths.push_back(int(s.shape[1]));heights.push_back(int(s.shape[0]));
    tensors.push_back(std::move(t));inputs.push_back(std::move(input));
  }
  int device=-1;check(cudaGetDevice(&device),"fixed PSF cohort device");
  for(const auto& t:tensors)if(t->device_id()!=device)throw py::value_error("PSF cohort images must belong to the active GPU");
  DoubleArray input({py::ssize_t(total),py::ssize_t(6)}),output({py::ssize_t(total),py::ssize_t(GLASS_PSF_COLUMNS)});
  for(py::ssize_t f=0;f<frames;++f)if(counts[f])std::memcpy(input.mutable_data()+offsets[f]*6,inputs[f].data(),std::size_t(counts[f])*6*sizeof(double));
  WbppMeasurementWorkspace workspace(*tensors[0],limit);int workers=0,hardware=0;std::size_t work_bytes=0;
  try{
    if(total){
      py::gil_scoped_release release;WbppMeasurementWorkspaceScope scope(&workspace);
      auto* anchor=tensors[0].get();
      Allocation<double> in(input.size(),anchor,&workspace),out(output.size(),anchor,&workspace);
      Allocation<WbppFixedPsfFrame> fg(frames,anchor,&workspace);Allocation<WbppSaPsfTask> tg(total,anchor,&workspace);
      Allocation<int> queue(1,anchor,&workspace);std::unique_ptr<Allocation<int>> flags;
      if(reject_duplicates)flags=std::make_unique<Allocation<int>>(largest,anchor,&workspace);
      std::vector<WbppDeviceReadLease> leases;leases.reserve(frames);std::vector<WbppFixedPsfFrame> descriptors;
      std::vector<WbppSaPsfTask> tasks;tasks.reserve(total);
      for(py::ssize_t f=0;f<frames;++f){
        leases.emplace_back(tensors[f]->read(nullptr));const auto o=offsets[f];
        descriptors.push_back({static_cast<const float*>(leases.back().data()),in.p+o*6,out.p+o*GLASS_PSF_COLUMNS,widths[f],heights[f]});
        for(int i=0;i<counts[f];++i)tasks.push_back({int(f),i});
      }
      auto edge=[&](const auto& task){const double* r=input.data()+(offsets[task.frame]+task.source)*6;return std::max(r[4]-r[2],r[5]-r[3]);};
      std::stable_sort(tasks.begin(),tasks.end(),[&](const auto& a,const auto& b){return edge(a)>edge(b);});
      check(cudaMemcpy(in.p,input.data(),input.size()*sizeof(double),cudaMemcpyHostToDevice),"fixed PSF cohort input");workspace.record_transfer_bytes(input.size()*sizeof(double),0,0);
      check(cudaMemcpy(fg.p,descriptors.data(),descriptors.size()*sizeof(WbppFixedPsfFrame),cudaMemcpyHostToDevice),"fixed PSF cohort frames");workspace.record_transfer_bytes(descriptors.size()*sizeof(WbppFixedPsfFrame),0,0);
      check(cudaMemcpy(tg.p,tasks.data(),tasks.size()*sizeof(WbppSaPsfTask),cudaMemcpyHostToDevice),"fixed PSF cohort tasks");workspace.record_transfer_bytes(tasks.size()*sizeof(WbppSaPsfTask),0,0);
      check(cudaMemset(queue.p,0,sizeof(int)),"fixed PSF cohort queue");
      const auto per_source=std::size_t(capacity)*16;
      const auto scratch=std::min(payload?payload:std::size_t(512)*1024*1024,workspace.limit_bytes()-workspace.live_bytes());
      if(scratch<per_source)throw std::runtime_error("measurement_workspace_budget_exceeded: fixed PSF cohort cannot fit one complete source");
      hardware=glass_wbpp_fixed_psf_cohort_worker_limit(tolerance,centroid_filter);
      if(hardware<1)throw std::runtime_error("fixed PSF cohort has no worker capacity");
      workers=int(std::min({total,scratch/per_source,std::size_t(hardware),std::size_t(maximum_workers)}));work_bytes=std::size_t(workers)*per_source;
      Allocation<double> work(std::size_t(workers)*capacity*2,anchor,&workspace);
      glass_wbpp_fixed_psf_cohort_launch(fg.p,tg.p,int(total),queue.p,workers,work.p,capacity,model,adaptive,growth,
        tolerance,centroid_limit,background_variation,center_offset,centroid_filter);
      if(reject_duplicates)for(py::ssize_t f=0;f<frames;++f)if(counts[f])
        glass_wbpp_psf_duplicates_launch(out.p+offsets[f]*GLASS_PSF_COLUMNS,counts[f],flags->p);
      check(cudaGetLastError(),"fixed PSF cohort kernels");
      check(cudaMemcpy(output.mutable_data(),out.p,output.size()*sizeof(double),cudaMemcpyDeviceToHost),"fixed PSF cohort download");workspace.record_transfer_bytes(0,output.size()*sizeof(double),0);
    }
    workspace.release_unused();
  }catch(const std::runtime_error& e){
    workspace.release_unused();auto audit=sa_cohort_workspace_audit(workspace);const std::string message=e.what();
    const char* code=message.find("measurement_workspace_budget_exceeded")!=std::string::npos?"fixed_psf_cohort_workspace_budget_exceeded":"fixed_psf_cohort_execution_failed";
    audit["failure_code"]=code;auto type=py::reinterpret_borrow<py::object>(sa_cohort_workspace_exception_type);auto error=type(py::str(std::string(code)+": "+message));
    error.attr("audit")=audit;error.attr("code")=code;PyErr_SetObject(type.ptr(),error.ptr());throw py::error_already_set();
  }
  py::list records;
  for(py::ssize_t f=0;f<frames;++f){DoubleArray r({py::ssize_t(counts[f]),py::ssize_t(GLASS_PSF_COLUMNS)});
    if(counts[f])std::memcpy(r.mutable_data(),output.data()+offsets[f]*GLASS_PSF_COLUMNS,std::size_t(counts[f])*GLASS_PSF_COLUMNS*sizeof(double));
    for(int i=0;i<counts[f];++i)r.mutable_at(i,26)=double(i);records.append(r);}
  py::dict result,scheduling;result["catalogs"]=records;result["device_workspace"]=sa_cohort_workspace_audit(workspace);
  scheduling["frames"]=frames;scheduling["sources"]=total;scheduling["workers"]=workers;scheduling["occupancy_worker_limit"]=hardware;
  scheduling["work_bytes"]=work_bytes;scheduling["per_source_sample_capacity"]=capacity;scheduling["shared_workspace_accounting"]=true;
  const int sample_window=glass_wbpp_fixed_psf_sample_window(tolerance,centroid_filter);
  scheduling["profile"]=std::string("fixed")+std::to_string(sample_window);
  scheduling["sample_window"]=sample_window;scheduling["block_threads"]=sample_window;
  scheduling["sampling_route"]=(tolerance<=1e-8&&!centroid_filter)?"prepared_model":"legacy";
  scheduling["task_order"]="stable_largest_box_first";result["device_scheduling"]=scheduling;return result;
}
