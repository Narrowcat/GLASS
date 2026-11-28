// Included inside the existing private binding namespace. All metadata and
// pixels stay in one admitted job domain and on the original default stream.
PyObject* sa_cohort_workspace_exception_type=nullptr;
py::dict sa_cohort_workspace_audit(const WbppMeasurementWorkspace& w){
  py::dict d;d["limit_bytes"]=w.limit_bytes();d["peak_bytes"]=w.peak_bytes();
  d["allocations"]=w.allocations();d["live_bytes_after_call"]=w.live_bytes();
  d["h2d_bytes"]=w.h2d_bytes();d["d2h_bytes"]=w.d2h_bytes();d["d2d_bytes"]=w.d2d_bytes();
  d["unclassified_default_copy_bytes"]=w.unclassified_default_bytes();
  d["accounting"]="shared_job_owned_SA_PSF_cohort_and_filter_buffers";return d;
}
py::dict refine_sa_psf_cohort_device(py::sequence images,py::sequence catalogs,py::sequence statuses,
    double tolerance,int capacity,bool automatic_size,bool invert,int noise_radius,int hot_radius,int crossover,
    std::size_t payload_budget,std::size_t workspace_limit,int maximum_workers,bool gpu_timing){
  const py::ssize_t frame_count=py::ssize_t(images.size());
  if(frame_count<1||frame_count>64||catalogs.size()!=frame_count||statuses.size()!=frame_count)
    throw py::value_error("SA PSF cohort requires 1..64 aligned images/catalogs/statuses");
  if(!std::isfinite(tolerance)||tolerance<0||tolerance>1e9||capacity<16||capacity>1048576||
      noise_radius<0||noise_radius>64||hot_radius<0||hot_radius>3||crossover<3||crossover>257||!workspace_limit||maximum_workers<1)
    throw py::value_error("invalid SA PSF cohort controls or workspace limit");
  std::vector<std::shared_ptr<WbppDeviceTensor>> tensors;
  std::vector<DoubleArray> inputs;std::vector<IntArray> input_status;
  std::vector<int> counts,widths,heights;std::vector<std::size_t> offsets;
  std::size_t total=0;
  for(py::ssize_t f=0;f<frame_count;++f){
    auto image=images[f].cast<std::shared_ptr<WbppDeviceTensor>>();
    if(!image||!image->published())throw py::value_error("SA PSF cohort requires published DeviceTensors");
    const auto& spec=image->spec();
    if(spec.dtype!=WbppDeviceDType::F32||spec.shape.size()!=2||spec.elements>INT_MAX||
        spec.shape[0]>INT_MAX||spec.shape[1]>INT_MAX)
      throw py::value_error("SA PSF cohort image must be 2-D float32 with int32 pixel count");
    if(f&&!image->shares_accounting_domain(*tensors[0]))
      throw py::value_error("SA PSF cohort images must share one job accounting domain");
    auto input=DoubleArray::ensure(catalogs[f]);auto status=IntArray::ensure(statuses[f]);
    if(!input||!status||input.ndim()!=2||input.shape(1)!=24||input.shape(0)>INT_MAX||
        status.ndim()!=1||status.size()!=input.shape(0))
      throw py::value_error("SA PSF cohort requires full (N,24) catalogs and aligned statuses");
    const int n=int(input.shape(0));
    for(int i=0;i<n;++i){int code=status.at(i);
      if(code<0||code>14)throw py::value_error("unknown SA PSF input detector status");
      if(code==0||code==13||code==14){const double* row=input.data(i,0);
        for(int k=0;k<6;++k)if(!std::isfinite(row[k])||std::abs(row[k])>INT_MAX/8)
          throw py::value_error("SA PSF candidate coordinates must be finite and bounded");
        if(row[4]<=row[2]||row[5]<=row[3])throw py::value_error("SA PSF candidate rectangles must have positive area");}
    }
    if(std::size_t(n)>std::size_t(INT_MAX)-total)throw py::value_error("SA PSF cohort row count exceeds int32");
    offsets.push_back(total);total+=n;counts.push_back(n);widths.push_back(int(spec.shape[1]));heights.push_back(int(spec.shape[0]));
    tensors.push_back(std::move(image));inputs.push_back(std::move(input));input_status.push_back(std::move(status));
  }
  int active_device=-1;check(cudaGetDevice(&active_device),"SA PSF cohort active device");
  for(const auto& t:tensors)if(t->device_id()!=active_device)throw py::value_error("SA PSF cohort images must belong to the active GPU");
  DoubleArray in({py::ssize_t(total),py::ssize_t(24)}),cat({py::ssize_t(total),py::ssize_t(24)}),
    psf({py::ssize_t(total),py::ssize_t(GLASS_PSF_COLUMNS)});
  IntArray in_status(total),regions({py::ssize_t(total),py::ssize_t(4)}),out_status(total),indices(total),summary({frame_count,py::ssize_t(3)});
  ByteArray valid(total);
  for(py::ssize_t f=0;f<frame_count;++f){
    if(counts[f]){std::memcpy(in.mutable_data()+offsets[f]*24,inputs[f].data(),std::size_t(counts[f])*24*sizeof(double));
      std::memcpy(in_status.mutable_data()+offsets[f],input_status[f].data(),std::size_t(counts[f])*sizeof(int));}
  }
  std::memset(summary.mutable_data(),0,std::size_t(frame_count)*3*sizeof(int));
  WbppMeasurementWorkspace workspace(*tensors[0],workspace_limit);
  int workers=0,occupancy_limit=0;std::size_t work_bytes=0;float fit_ms=0,final_ms=0;
  try{
    if(total){
      py::gil_scoped_release release;WbppMeasurementWorkspaceScope scope(&workspace);
      std::vector<WbppDeviceReadLease> leases;leases.reserve(frame_count);
      std::vector<std::unique_ptr<Allocation<float>>> private_images(frame_count);
      std::vector<WbppSaPsfFrame> frames;frames.reserve(frame_count);
      auto* anchor=tensors[0].get();
      Allocation<double> ing(in.size(),anchor,&workspace),cg(cat.size(),anchor,&workspace),pg(psf.size(),anchor,&workspace);
      Allocation<int> isig(total,anchor,&workspace),rg(regions.size(),anchor,&workspace),sg(total,anchor,&workspace),
        ig(total,anchor,&workspace),sizes(total,anchor,&workspace),deltas(total,anchor,&workspace),sum(frame_count*3,anchor,&workspace),queue(1,anchor,&workspace);
      Allocation<unsigned char> vg(total,anchor,&workspace);
      Allocation<WbppSaPsfFrame> fg(frame_count,anchor,&workspace);Allocation<WbppSaPsfTask> tg(total,anchor,&workspace);
      check(cudaMemcpy(ing.p,in.data(),in.size()*sizeof(double),cudaMemcpyHostToDevice),"SA PSF cohort catalogs upload");
      workspace.record_transfer_bytes(in.size()*sizeof(double),0,0);
      check(cudaMemcpy(isig.p,in_status.data(),total*sizeof(int),cudaMemcpyHostToDevice),"SA PSF cohort statuses upload");
      workspace.record_transfer_bytes(total*sizeof(int),0,0);
      std::vector<WbppSaPsfTask> tasks;tasks.reserve(total);
      for(py::ssize_t f=0;f<frame_count;++f){
        leases.emplace_back(tensors[f]->read(nullptr));const float* pixels=static_cast<const float*>(leases.back().data());
        if(counts[f]&&(invert||noise_radius>0)){
          private_images[f]=std::make_unique<Allocation<float>>(tensors[f]->spec().elements,anchor,&workspace);
          auto* copy=private_images[f]->p;const auto bytes=tensors[f]->spec().nbytes;
          check(cudaMemcpy(copy,pixels,bytes,cudaMemcpyDeviceToDevice),"SA PSF cohort private image");workspace.record_transfer_bytes(0,0,bytes);
          if(invert)glass_wbpp_sa_psf_invert(copy,tensors[f]->spec().elements);
          if(noise_radius>0){glass_wbpp_star_median_filter(copy,copy,widths[f],heights[f],hot_radius);
            glass_wbpp_star_gaussian_filter(copy,copy,widths[f],heights[f],2*noise_radius+1,crossover);}
          pixels=copy;
        }
        const auto o=offsets[f];frames.push_back({pixels,ing.p+o*24,isig.p+o,cg.p+o*24,pg.p+o*GLASS_PSF_COLUMNS,
          rg.p+o*4,vg.p+o,sg.p+o,widths[f],heights[f]});
        for(int i=0;i<counts[f];++i)tasks.push_back({int(f),i});
      }
      auto cost=[&](const WbppSaPsfTask& task){const auto i=offsets[task.frame]+task.source;int code=in_status.data()[i];
        if(code!=0&&code!=13&&code!=14)return 0.0;
        const double* row=in.data()+i*24;return std::max(row[4]-row[2],row[5]-row[3]);};
      std::stable_sort(tasks.begin(),tasks.end(),[&](const auto& a,const auto& b){return cost(a)>cost(b);});
      check(cudaMemcpy(fg.p,frames.data(),frames.size()*sizeof(WbppSaPsfFrame),cudaMemcpyHostToDevice),"SA PSF cohort frames upload");
      workspace.record_transfer_bytes(frames.size()*sizeof(WbppSaPsfFrame),0,0);
      check(cudaMemcpy(tg.p,tasks.data(),tasks.size()*sizeof(WbppSaPsfTask),cudaMemcpyHostToDevice),"SA PSF cohort tasks upload");
      workspace.record_transfer_bytes(tasks.size()*sizeof(WbppSaPsfTask),0,0);
      check(cudaMemset(queue.p,0,sizeof(int)),"SA PSF cohort queue");check(cudaMemset(sum.p,0,std::size_t(frame_count)*3*sizeof(int)),"SA PSF cohort summary init");
      const auto per_source=std::size_t(capacity)*16;
      const auto available=workspace.limit_bytes()-workspace.live_bytes();
      auto scratch=std::min(payload_budget?payload_budget:std::size_t(512)*1024*1024,available);
      if(scratch<per_source)throw std::runtime_error("measurement_workspace_budget_exceeded: SA PSF cohort cannot fit one complete source");
      occupancy_limit=glass_wbpp_sa_psf_cohort_worker_limit();
      if(occupancy_limit<1)throw std::runtime_error("SA PSF cohort has no active worker capacity");
      workers=int(std::min({total,scratch/per_source,std::size_t(occupancy_limit),std::size_t(maximum_workers)}));work_bytes=std::size_t(workers)*per_source;
      Allocation<double> work(std::size_t(workers)*capacity*2,anchor,&workspace);
      SAStageTimer timer(gpu_timing);timer.begin();
      glass_wbpp_sa_psf_cohort_launch(fg.p,tg.p,int(total),queue.p,workers,work.p,capacity,tolerance);
      timer.end_fit();
      for(py::ssize_t f=0;f<frame_count;++f)if(counts[f]){const auto o=offsets[f];
        glass_wbpp_sa_psf_finalize_parallel(cg.p+o*24,pg.p+o*GLASS_PSF_COLUMNS,vg.p+o,sg.p+o,counts[f],automatic_size,
          sizes.p+o,deltas.p+o,ig.p+o,sum.p+f*3);}
      timer.end_final();check(cudaGetLastError(),"SA PSF cohort kernels");
      check(cudaMemcpy(summary.mutable_data(),sum.p,std::size_t(frame_count)*3*sizeof(int),cudaMemcpyDeviceToHost),"SA PSF cohort summary download");
      workspace.record_transfer_bytes(0,std::size_t(frame_count)*3*sizeof(int),0);timer.elapsed(fit_ms,final_ms);
      check(cudaMemcpy(cat.mutable_data(),cg.p,cat.size()*sizeof(double),cudaMemcpyDeviceToHost),"SA PSF cohort catalog download");workspace.record_transfer_bytes(0,cat.size()*sizeof(double),0);
      check(cudaMemcpy(psf.mutable_data(),pg.p,psf.size()*sizeof(double),cudaMemcpyDeviceToHost),"SA PSF cohort PSF download");workspace.record_transfer_bytes(0,psf.size()*sizeof(double),0);
      check(cudaMemcpy(regions.mutable_data(),rg.p,regions.size()*sizeof(int),cudaMemcpyDeviceToHost),"SA PSF cohort region download");workspace.record_transfer_bytes(0,regions.size()*sizeof(int),0);
      check(cudaMemcpy(valid.mutable_data(),vg.p,total,cudaMemcpyDeviceToHost),"SA PSF cohort valid download");workspace.record_transfer_bytes(0,total,0);
      check(cudaMemcpy(out_status.mutable_data(),sg.p,total*sizeof(int),cudaMemcpyDeviceToHost),"SA PSF cohort status download");workspace.record_transfer_bytes(0,total*sizeof(int),0);
      for(py::ssize_t f=0;f<frame_count;++f){const auto kept=summary.data()[f*3];if(kept){
        check(cudaMemcpy(indices.mutable_data()+offsets[f],ig.p+offsets[f],std::size_t(kept)*sizeof(int),cudaMemcpyDeviceToHost),"SA PSF cohort order download");
        workspace.record_transfer_bytes(0,std::size_t(kept)*sizeof(int),0);}}
    }
    workspace.release_unused();
  }catch(const std::runtime_error& error){
    workspace.release_unused();auto audit=sa_cohort_workspace_audit(workspace);const std::string message=error.what();
    const char* code=message.find("measurement_workspace_budget_exceeded")!=std::string::npos?
      "sa_psf_cohort_workspace_budget_exceeded":"sa_psf_cohort_execution_failed";
    audit["failure_code"]=code;auto type=py::reinterpret_borrow<py::object>(sa_cohort_workspace_exception_type);
    auto exception=type(py::str(std::string(code)+": "+message));exception.attr("audit")=audit;exception.attr("code")=code;
    PyErr_SetObject(type.ptr(),exception.ptr());throw py::error_already_set();
  }
  py::list results;
  for(py::ssize_t f=0;f<frame_count;++f){const auto n=py::ssize_t(counts[f]);const auto o=offsets[f];const int kept=summary.data()[f*3];
    DoubleArray fc({n,py::ssize_t(24)}),fp({n,py::ssize_t(GLASS_PSF_COLUMNS)}),stars({py::ssize_t(kept),py::ssize_t(24)});
    IntArray fr({n,py::ssize_t(4)}),fs(n),order(kept);ByteArray fv(n);
    if(n){std::memcpy(fc.mutable_data(),cat.data()+o*24,std::size_t(n)*24*sizeof(double));std::memcpy(fp.mutable_data(),psf.data()+o*GLASS_PSF_COLUMNS,std::size_t(n)*GLASS_PSF_COLUMNS*sizeof(double));
      std::memcpy(fr.mutable_data(),regions.data()+o*4,std::size_t(n)*4*sizeof(int));std::memcpy(fs.mutable_data(),out_status.data()+o,std::size_t(n)*sizeof(int));std::memcpy(fv.mutable_data(),valid.data()+o,std::size_t(n));}
    for(int i=0;i<kept;++i){const int id=indices.data()[o+i];order.mutable_at(i)=id;std::memcpy(stars.mutable_data(i,0),fc.data(id,0),24*sizeof(double));}
    py::dict r;r["catalog"]=fc;r["psf"]=fp;r["stars"]=stars;r["sampling_regions"]=fr;r["status"]=fs;r["valid"]=fv;r["sorted_indices"]=order;
    r["min_star_size"]=summary.data()[f*3+1];r["successful_fits"]=summary.data()[f*3+2];results.append(r);
  }
  py::dict result,schedule;result["results"]=results;result["device_workspace"]=sa_cohort_workspace_audit(workspace);
  schedule["frames"]=frame_count;schedule["sources"]=total;schedule["workers"]=workers;schedule["occupancy_worker_limit"]=occupancy_limit;
  schedule["per_source_sample_capacity"]=capacity;schedule["work_bytes"]=work_bytes;schedule["task_order"]="stable_largest_box_first";
  schedule["compute_stream"]="default";schedule["shared_workspace_accounting"]=true;result["device_scheduling"]=schedule;
  if(gpu_timing){py::dict timing;timing["fit_ms"]=fit_ms;timing["finalize_ms"]=final_ms;timing["scope"]="shared default-stream fit/finalize; allocation/filter/upload/download excluded";result["gpu_stage_timing"]=timing;}
  return result;
}
