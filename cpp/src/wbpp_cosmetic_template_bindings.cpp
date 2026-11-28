#include "wbpp_cosmetic_template.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <cmath>
#include <limits>

namespace py=pybind11;
namespace {
using Image=py::array_t<float,py::array::c_style|py::array::forcecast>;
void validate(Image image) {
  if(image.ndim()!=2 || image.shape(0)<13 || image.shape(1)<13 ||
     image.shape(0)>std::numeric_limits<int>::max() || image.shape(1)>std::numeric_limits<int>::max())
    throw py::value_error("CosmeticCorrection requires a 2-D image at least 13 by 13");
  for(py::ssize_t i=0;i<image.size();++i)
    if(!std::isfinite(image.data()[i]))
      throw py::value_error("CosmeticCorrection requires finite image samples");
}
glass_wbpp::CosmeticTemplateOptions parse_options(py::dict config,bool master_dark_is_color) {
  glass_wbpp::CosmeticTemplateOptions o;
  auto flag=[&](const char* name){return config[name].cast<bool>();};
  auto real=[&](const char* name,float high){float v=config[name].cast<float>();
    if(!std::isfinite(v) || v<0 || v>high)throw py::value_error(std::string("invalid ")+name);return v;};
  o.cfa=flag("cfa");o.amount=real("amount",1);o.master=flag("useMasterDark");
  o.hot_dark=flag("hotDarkCheck");o.cold_dark=flag("coldDarkCheck");
  o.hot_level=real("hotDarkLevel",1);o.cold_level=real("coldDarkLevel",1);
  o.master_nonzero_only=o.cfa && master_dark_is_color;
  o.automatic=flag("useAutoDetect");o.hot_auto=flag("hotAutoCheck");o.cold_auto=flag("coldAutoCheck");
  o.hot_sigma=real("hotAutoValue",50);o.cold_sigma=real("coldAutoValue",50);o.list=flag("useDefectList");
  for(auto item:config["defects"].cast<py::list>()) {
    auto d=py::cast<py::dict>(item);glass_wbpp::CosmeticTemplateDefect v;
    v.enabled=d["defectEnabled"].cast<bool>();v.is_row=d["defectIsRow"].cast<bool>();
    v.is_range=d["defectIsRange"].cast<bool>();v.address=d["defectAddress"].cast<int>();
    v.begin=d["defectBegin"].cast<int>();v.end=d["defectEnd"].cast<int>();
    for(int x:{v.address,v.begin,v.end})if(x<0 || x>65535)throw py::value_error("defect coordinate outside uint16");
    o.defects.push_back(v);
  }
  return o;
}
py::dict audit(const glass_wbpp::CosmeticTemplateResult& r) {
  py::dict result;result["dark_hot_count"]=r.dark_hot;result["dark_cold_count"]=r.dark_cold;
  result["auto_hot_count"]=r.auto_hot;result["auto_cold_count"]=r.auto_cold;result["defect_list_count"]=r.listed;
  result["input_clipped_low_count"]=r.input_clipped_low;result["input_clipped_high_count"]=r.input_clipped_high;
  result["auto_median"]=r.center;result["auto_avgdev"]=r.deviation;return result;
}
py::dict run(Image image,py::dict config,py::object master,bool master_dark_is_color) {
  validate(image);auto o=parse_options(config,master_dark_is_color);
  Image dark(0);
  if(o.master && (o.hot_dark || o.cold_dark)) {
    if(master.is_none())throw py::value_error("master_dark is required");
    dark=master.cast<Image>();validate(dark);
    if(dark.shape(0)!=image.shape(0) || dark.shape(1)!=image.shape(1))throw py::value_error("master_dark shape mismatch");
  }
  Image output({image.shape(0),image.shape(1)});glass_wbpp::CosmeticTemplateResult r;
  {py::gil_scoped_release release;r=glass_wbpp::cosmetic_template_cuda(image.data(),dark.size()?dark.data():nullptr,
    output.mutable_data(),int(image.shape(1)),int(image.shape(0)),o);}
  if(r.undefined_row_geometry)
    throw py::value_error("native_cosmetic_undefined_geometry: native row-defect stencil reads beyond the image allocation");
  auto result=audit(r);result["pixels"]=output;return result;
}
py::dict memory_dict(const glass_wbpp::CosmeticTemplateDeviceMemory& m) {
  py::dict result;
  result["workspace_bytes"]=m.workspace_bytes;
  result["template_upper_bound_bytes"]=m.template_upper_bound_bytes;
  result["persistent_upper_bound_bytes"]=m.persistent_upper_bound_bytes;
  result["construction_workspace_bytes"]=m.construction_workspace_bytes;
  result["peak_construction_upper_bound_bytes"]=m.peak_construction_upper_bound_bytes;
  result["peak_process_upper_bound_bytes"]=m.peak_process_upper_bound_bytes;
  result["audit_d2h_bytes_per_frame"]=m.audit_d2h_bytes_per_frame;
  result["output_bytes"]=m.output_bytes;
  result["radix_scratch_bytes"]=m.radix_scratch_bytes;
  result["selection_scratch_bytes"]=m.selection_scratch_bytes;
  result["input_and_master_bytes_included"]=false;
  result["workspace_includes_algorithm_scratch"]=true;
  result["compute_stream"]="null";
  return result;
}
py::dict context_info(glass_wbpp::CosmeticTemplateDeviceContext& context) {
  glass_wbpp::CosmeticTemplateDeviceInfo state;
  {py::gil_scoped_release release;state=context.info();}
  py::dict result=memory_dict(state.requirements);
  result["persistent_device_bytes"]=state.persistent_device_bytes;
  result["template_device_bytes"]=state.template_device_bytes;
  result["workspace_bytes"]=state.closed?0:state.requirements.workspace_bytes;
  result["device_id"]=state.device_id;result["shape"]=state.shape;
  result["channels"]=state.channels;result["master_channels"]=state.master_channels;
  result["frames_processed"]=state.frames_processed;result["closed"]=state.closed;
  result["construction_metadata_h2d_bytes"]=state.construction_metadata_h2d_bytes;
  result["audit_d2h_bytes"]=state.audit_d2h_bytes;result["d2d_bytes"]=state.d2d_bytes;
  result["whole_image_h2d_bytes"]=0;result["whole_image_d2h_bytes"]=0;
  result["allocations_use_anchor_accounting_domain"]=true;
  result["rejects_cross_job_tensors"]=true;
  result["explicit_transfers_recorded_in_job_counters"]=true;
  result["retains_anchor_or_master_frame"]=false;
  result["outputs_owned_by_context"]=false;
  return result;
}
}
void glass_wbpp_register_cosmetic_template(py::module_& module) {
  module.attr("cuda_cosmetic_template")=true;
  module.def("cosmetic_template",&run,py::arg("image"),py::arg("config"),py::arg("master_dark")=py::none(),
             py::arg("master_dark_is_color")=false);
  module.attr("cuda_cosmetic_template_device")=true;
  using Context=glass_wbpp::CosmeticTemplateDeviceContext;
  auto create=[](const std::shared_ptr<WbppDeviceTensor>& anchor,py::dict config,
                 const std::shared_ptr<WbppDeviceTensor>& master) {
    if(!anchor)throw py::value_error("CC device context requires an allocation anchor");
    auto options=parse_options(config,false);
    py::gil_scoped_release release;
    return std::make_shared<Context>(*anchor,options,master.get());
  };
  py::class_<Context,std::shared_ptr<Context>>(module,"CosmeticTemplateDeviceContext")
      .def(py::init(create),py::arg("anchor"),py::arg("config"),py::arg("master_dark")=py::none())
      .def("process",[](Context& context,const std::shared_ptr<WbppDeviceTensor>& input) {
        if(!input)throw py::value_error("CC device input is required");
        glass_wbpp::CosmeticTemplateDeviceResult value;
        {py::gil_scoped_release release;value=context.process(*input);}
        py::dict result;result["pixels"]=value.pixels;py::list channels;
        for(const auto& c:value.channels)channels.append(audit(c));
        result["channel_audits"]=channels;return result;
      },py::arg("input"))
      .def("info",&context_info)
      .def("close",&Context::close,py::call_guard<py::gil_scoped_release>());
  module.def("create_cosmetic_template_device_context",create,
      py::arg("anchor"),py::arg("config"),py::arg("master_dark")=py::none());
  module.def("cosmetic_template_device_requirements",[](
      const std::shared_ptr<WbppDeviceTensor>& anchor,py::dict config,
      const std::shared_ptr<WbppDeviceTensor>& master) {
    if(!anchor)throw py::value_error("CC device memory query requires an allocation anchor");
    auto options=parse_options(config,false);glass_wbpp::CosmeticTemplateDeviceMemory memory;
    {py::gil_scoped_release release;memory=glass_wbpp::cosmetic_template_device_requirements(*anchor,options,master.get());}
    return memory_dict(memory);
  },py::arg("anchor"),py::arg("config"),py::arg("master_dark")=py::none());
}
