#include "wbpp_ln_estimator.hpp"
#include "wbpp_device_tensor.hpp"
#include "wbpp_cuda_device_guard.hpp"
#include "wbpp_measurement_workspace.hpp"
#include "wbpp_measurement.hpp"

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <memory>

namespace py = pybind11;
namespace {

using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Ints = py::array_t<int>;
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Bytes = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;

void checked(cudaError_t code, const char* stage) {
  if (code != cudaSuccess)
    throw std::runtime_error(std::string(stage) + ": " + cudaGetErrorString(code));
}

template <class T> struct Device {
  T* pointer = nullptr;
  std::size_t count;
  std::shared_ptr<WbppDeviceTensor> tensor;
  WbppMeasurementWorkspace* workspace=nullptr;
  explicit Device(std::size_t n,const WbppDeviceTensor* owner=nullptr,WbppMeasurementWorkspace* scratch=nullptr)
      : count(n),workspace(scratch?scratch:WbppLNWorkspaceScope::current()) {
    if (n > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::overflow_error("LN estimator allocation overflow");
    if(workspace) pointer=static_cast<T*>(workspace->allocate(std::max<std::size_t>(n,1)*sizeof(T)));
    else if(owner) {
      tensor=owner->allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::U8,
          {static_cast<std::int64_t>(std::max<std::size_t>(n,1)*sizeof(T))}),nullptr);
      pointer=static_cast<T*>(tensor->mutable_data(nullptr));
    } else checked(cudaMalloc(reinterpret_cast<void**>(&pointer), std::max<std::size_t>(n, 1) * sizeof(T)), "LN estimator allocate");
  }
  ~Device() {
    if(workspace){try{workspace->deallocate(pointer);}catch(...){}}
    else if(tensor){try{tensor->publish(nullptr);}catch(...){}}else cudaFree(pointer);
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void upload(const T* source) {
    if(!count)return;
    if(workspace || tensor) checked(cudaMemcpyAsync(pointer,source,count*sizeof(T),cudaMemcpyHostToDevice,nullptr),"LN metadata upload");
    else checked(cudaMemcpy(pointer, source, count * sizeof(T), cudaMemcpyHostToDevice), "LN estimator upload");
    if(workspace)workspace->record_transfer_bytes(count*sizeof(T),0,0);
    else if(tensor)tensor->record_transfer_bytes(count*sizeof(T),0,0);
  }
  void download(T* target, std::size_t n) {
    if(!n)return;
    if(workspace || tensor) {
      checked(cudaMemcpyAsync(target,pointer,n*sizeof(T),cudaMemcpyDeviceToHost,nullptr),"LN metadata download");
      if(workspace)workspace->record_transfer_bytes(0,n*sizeof(T),0);
      else tensor->record_transfer_bytes(0,n*sizeof(T),0);
      checked(cudaStreamSynchronize(nullptr),"LN metadata completion");
    } else checked(cudaMemcpy(target, pointer, n * sizeof(T), cudaMemcpyDeviceToHost), "LN estimator download");
  }
};

using Tensor=std::shared_ptr<WbppDeviceTensor>;
std::pair<int,int> device_geometry(const WbppDeviceTensor& image,int scale=0) {
  const auto& s=image.spec();
  if(s.dtype!=WbppDeviceDType::F32 || s.shape.size()!=2 ||
      s.shape[0]<std::max(3,2*scale) || s.shape[1]<std::max(3,2*scale) ||
      s.elements>std::numeric_limits<int>::max())
    throw py::value_error("Invalid LN device Float32 image geometry for the effective scale");
  return {static_cast<int>(s.shape[1]),static_cast<int>(s.shape[0])};
}
void matching_device(const WbppDeviceTensor& owner,const WbppDeviceTensor& other,WbppDeviceDType dtype) {
  if(other.device_id()!=owner.device_id()) throw py::value_error("LN tensor belongs to another GPU");
  if(!other.shares_accounting_domain(owner)) throw py::value_error("LN tensor belongs to another job");
  if(other.spec().dtype!=dtype || other.spec().shape!=owner.spec().shape)
    throw py::value_error("LN device tensor geometry or dtype does not match");
}
Tensor image_output(const WbppDeviceTensor& owner,WbppDeviceDType dtype) {
  return owner.allocate_like(glass_wbpp_tensor_spec(dtype,owner.spec().shape),nullptr);
}

void finite_array(const Doubles& data, const char* label) {
  for (py::ssize_t k = 0; k < data.size(); ++k)
    if (!std::isfinite(data.data()[k])) throw py::value_error(std::string(label) + " must contain only finite values");
}

int row_count(const Doubles& data, int columns) {
  if (data.ndim() != 2 || data.shape(1) != columns)
    throw py::value_error("PSF matching catalogs must have shape (N,5): cx,cy,bx,by,signal");
  if (data.shape(0) > std::numeric_limits<int>::max())
    throw py::value_error("PSF catalog too large");
  return static_cast<int>(data.shape(0));
}

py::dict description(const GlassLNRobustResult& result) {
  py::dict d;
  d["mean"] = result.location;
  d["sigma"] = result.scale;
  d["retained_begin"] = result.begin;
  d["retained_end"] = result.end;
  d["iterations"] = result.iterations;
  d["status"] = result.status;
  d["backend"] = "cuda";
  return d;
}

py::dict robust(Doubles values, double rejection_limit, int large_sample_size) {
  if (values.ndim() != 1 || values.size() < 1 || values.size() > std::numeric_limits<int>::max())
    throw py::value_error("Robust Chauvenet values must be a nonempty vector fitting int32");
  finite_array(values, "Robust Chauvenet values");
  if (!std::isfinite(rejection_limit) || rejection_limit < 0 || rejection_limit > 1 || large_sample_size < 0)
    throw py::value_error("Invalid Robust Chauvenet controls");
  const int n = static_cast<int>(values.size());
  Doubles sorted(n);
  Ints indices(n);
  for (int k = 0; k < n; ++k) indices.mutable_data()[k] = k;
  GlassLNRobustResult result;
  {
    py::gil_scoped_release release;
    Device<double> samples(n), scratch(static_cast<std::size_t>(n) * 3);
    Device<int> order(n);
    samples.upload(values.data()); order.upload(indices.data());
    result = glass_wbpp_ln_robust(samples.pointer, order.pointer, n,
        static_cast<float>(rejection_limit), large_sample_size, scratch.pointer);
    samples.download(sorted.mutable_data(), n); order.download(indices.mutable_data(), n);
  }
  auto d = description(result);
  d["sorted_values"] = sorted;
  d["sorted_indices"] = indices;
  return d;
}

py::dict relative_scale(Doubles reference, Doubles target, double tolerance, double rejection_limit) {
  const int nr = row_count(reference, 5), nt = row_count(target, 5);
  if (!std::isfinite(tolerance) || tolerance < 0 || !std::isfinite(rejection_limit) ||
      rejection_limit < 0 || rejection_limit > 1)
    throw py::value_error("Invalid PSF scale matching controls");
  GlassLNRobustResult result;
  int fit_count = 0, bary_count = 0, matched = 0, target_valid = 0;
  bool barycenters = false;
  Doubles sorted(nr);
  Ints refs(nr), targets(nr);
  {
    py::gil_scoped_release release;
    Device<double> ref(reference.size()), tgt(target.size());
    Device<double> fit(nr), bary(nr), scratch(static_cast<std::size_t>(nr) * 3);
    Device<int> fit_ids(nr), bary_ids(nr), fit_matches(nr), bary_matches(nr);
    ref.upload(reference.data()); tgt.upload(target.data());
    target_valid = glass_wbpp_ln_valid_psf_count(tgt.pointer, nt);
    if (nr && target_valid) {
      glass_wbpp_ln_match(ref.pointer, nr, tgt.pointer, nt, static_cast<float>(tolerance),
                          false, fit_matches.pointer, fit.pointer);
      fit_count = glass_wbpp_ln_compact_ratios(fit.pointer, fit_ids.pointer, nr);
      if (fit_count <= 0.8 * target_valid) {
        glass_wbpp_ln_match(ref.pointer, nr, tgt.pointer, nt, static_cast<float>(tolerance),
                            true, bary_matches.pointer, bary.pointer);
        bary_count = glass_wbpp_ln_compact_ratios(bary.pointer, bary_ids.pointer, nr);
        barycenters = bary_count > fit_count;
      }
      matched = barycenters ? bary_count : fit_count;
      auto& ratios = barycenters ? bary : fit;
      auto& ids = barycenters ? bary_ids : fit_ids;
      auto& matches = barycenters ? bary_matches : fit_matches;
      if (matched) {
        // The scalar public RCR and all unsupported/pressure cases retain
        // their original implementation. This child owns the same admitted
        // default-stream workspace as its DeviceTensor anchor. Cooperative
        // selection needs 9 bytes per sample and one output state in addition
        // to the already allocated three-n Double scratch.
        auto* workspace = WbppLNWorkspaceScope::current();
        const std::size_t extra = std::size_t(matched) * 9 + sizeof(GlassLNRobustResult);
        const bool admitted = workspace && matched >= 64 && matched <= 8192 &&
            (!workspace->limit_bytes() ||
             (workspace->retained_bytes() <= workspace->limit_bytes() &&
              extra <= workspace->limit_bytes() - workspace->retained_bytes()));
        if (admitted) {
          bool used = false;
          result = glass_wbpp_measurement_robust_cooperative(ratios.pointer, ids.pointer,
              matched, static_cast<float>(rejection_limit), 0, scratch.pointer, used);
        } else {
          result = glass_wbpp_ln_robust(ratios.pointer, ids.pointer, matched,
              static_cast<float>(rejection_limit), 0, scratch.pointer);
        }
        ratios.download(sorted.mutable_data(), matched);
        ids.download(refs.mutable_data(), matched);
        matches.download(targets.mutable_data(), nr);
      } else result.status = 1;
    } else result.status = 1;
  }
  // IDs are schema metadata, not numerical estimation; this gathers the
  // already-computed CUDA match identities into sorted sample order.
  Ints selected_targets(matched), selected_refs(matched);
  Doubles selected_ratios(matched);
  for (int k = 0; k < matched; ++k) {
    selected_refs.mutable_data()[k] = refs.data()[k];
    selected_targets.mutable_data()[k] = targets.data()[refs.data()[k]];
    selected_ratios.mutable_data()[k] = sorted.data()[k];
  }
  auto d = description(result);
  d["scale"] = result.location;
  d["count"] = result.end - result.begin;
  d["total"] = target_valid;
  d["matched_count"] = matched;
  d["fitted_match_count"] = fit_count;
  d["barycenter_match_count"] = bary_count;
  d["matching_coordinates"] = barycenters ? "barycenter" : "fitted_center";
  d["reference_indices"] = selected_refs;
  d["target_indices"] = selected_targets;
  d["ratios"] = selected_ratios;
  return d;
}

py::dict build_model(Floats reference, Floats target, int scale,
                     double relative_scale, double model_scaling, bool no_scale) {
  if (reference.ndim() != 2 || target.ndim() != 2 ||
      reference.shape(0) != target.shape(0) || reference.shape(1) != target.shape(1) ||
      reference.shape(0) < 2 * scale || reference.shape(1) < 2 * scale ||
      reference.size() > std::numeric_limits<int>::max() || scale < 32 || scale > 8192)
    throw py::value_error("LN background images must match and be at least twice the effective scale");
  if (!std::isfinite(relative_scale) || relative_scale <= 0 || !std::isfinite(model_scaling) ||
      model_scaling < 1 || model_scaling > 64)
    throw py::value_error("Invalid LN model scaling controls");
  const int width = static_cast<int>(reference.shape(1));
  const int height = static_cast<int>(reference.shape(0));
  const float grid_ratio = static_cast<float>(model_scaling) / static_cast<float>(scale);
  const int gw = static_cast<int>(std::nearbyint(width * static_cast<double>(grid_ratio)));
  const int gh = static_cast<int>(std::nearbyint(height * static_cast<double>(grid_ratio)));
  if (gw < 1 || gh < 1 || static_cast<std::int64_t>(gw) * height > std::numeric_limits<int>::max())
    throw py::value_error("LN coefficient geometry is invalid or exceeds int32 indexing");
  Floats scaling({gh, gw}), zero_offset({gh, gw});
  {
    py::gil_scoped_release release;
    Device<float> ref(reference.size()), tgt(target.size()), a(gw * gh), b(gw * gh);
    Device<double> horizontal(static_cast<std::size_t>(gw) * height), weights(gw);
    ref.upload(reference.data()); tgt.upload(target.data());
    glass_wbpp_ln_build_model(ref.pointer, tgt.pointer, width, height, gw, gh, scale,
        static_cast<float>(relative_scale), no_scale, a.pointer, b.pointer,
        horizontal.pointer, weights.pointer);
    a.download(scaling.mutable_data(), gw * gh); b.download(zero_offset.mutable_data(), gw * gh);
  }
  py::dict result;
  result["scaling"] = scaling;
  result["zero_offset"] = zero_offset;
  return result;
}

py::dict clip_fill(Floats image, double low, double high, int sampling_delta, bool return_background) {
  if (image.ndim() != 2 || image.shape(0) < 3 || image.shape(1) < 3 ||
      image.size() > std::numeric_limits<int>::max())
    throw py::value_error("LN clipping image must be a nonempty int32-indexed 2-D array");
  if (sampling_delta < 1 || sampling_delta > 1024 || !std::isfinite(low) || !std::isfinite(high) ||
      low < 0 || high > 1 || low >= high)
    throw py::value_error("LN clipping controls are invalid");
  for (py::ssize_t k = 0; k < image.size(); ++k)
    if (!std::isfinite(image.data()[k])) throw py::value_error("LN image contains nonfinite samples");
  const int width = static_cast<int>(image.shape(1)), height = static_cast<int>(image.shape(0));
  Floats filled({height, width});
  py::array_t<std::uint8_t> mask({height, width});
  Doubles background(return_background ? py::array::ShapeContainer{height, width} : py::array::ShapeContainer{0});
  GlassLNFillResult statistics;
  {
    py::gil_scoped_release release;
    Device<float> source(image.size());
    Device<std::uint8_t> rejected(image.size());
    Device<double> bg(return_background ? image.size() : 0);
    source.upload(image.data());
    statistics = glass_wbpp_ln_clip_fill(source.pointer, rejected.pointer, width, height,
        sampling_delta, low, static_cast<float>(high), return_background ? bg.pointer : nullptr);
    source.download(filled.mutable_data(), image.size()); rejected.download(mask.mutable_data(), image.size());
    if (return_background) bg.download(background.mutable_data(), image.size());
  }
  py::dict result;
  result["image"] = filled; result["rejection_map"] = mask;
  result["background"] = background;
  result["clipped"] = statistics.clipped; result["valid_nodes"] = statistics.valid_nodes;
  return result;
}

GlassLNBackgroundOptions background_options(const py::dict& data) {
  GlassLNBackgroundOptions o;
  auto integer = [&](const char* name, int& value) { if (data.contains(name)) value = py::cast<int>(data[name]); };
  auto real32 = [&](const char* name, float& value) { if (data.contains(name)) value = py::cast<float>(data[name]); };
  auto flag = [&](const char* name, bool& value) { if (data.contains(name)) value = py::cast<bool>(data[name]); };
  integer("scale", o.scale); integer("background_sampling_delta", o.sampling_delta);
  integer("hot_pixel_filter_radius", o.hot_pixel_radius); integer("noise_reduction_filter_radius", o.noise_reduction_radius);
  integer("separable_threshold", o.separable_threshold);
  if (data.contains("low_clipping")) o.low = py::cast<double>(data["low_clipping"]);
  real32("high_clipping", o.high); real32("reference_threshold", o.reference_threshold); real32("target_threshold", o.target_threshold);
  flag("rejection", o.rejection); flag("reference_rejection", o.reference_rejection);
  if (data.contains("method")) o.multiscale = py::cast<std::string>(data["method"]) == "multiscale";
  if (data.contains("no_scale") && py::cast<bool>(data["no_scale"])) o.multiscale = false;
  integer("psf_structure_layers", o.structure_layers);
  real32("saturation_threshold", o.saturation); flag("saturation_relative", o.saturation_relative);
  if (o.scale < 32 || o.scale > 8192 || o.sampling_delta < 1 || o.sampling_delta > 1024 ||
      o.hot_pixel_radius < 0 || o.hot_pixel_radius > 3 || o.noise_reduction_radius < 0 || o.noise_reduction_radius > 64 ||
      o.separable_threshold < 1 || !std::isfinite(o.low) || !std::isfinite(o.high) ||
      o.low < 0 || o.high > 1 || o.low >= o.high || !std::isfinite(o.reference_threshold) ||
      !std::isfinite(o.target_threshold) || o.reference_threshold <= 0 || o.target_threshold <= 0 ||
      o.structure_layers < 1 || o.structure_layers > 8 || !std::isfinite(o.saturation) ||
      o.saturation < 0 || o.saturation > 1)
    throw py::value_error("Invalid LN background controls");
  return o;
}

void validate_image(const Floats& image, int scale = 0) {
  if (image.ndim() != 2 || image.shape(0) < std::max(3, 2 * scale) ||
      image.shape(1) < std::max(3, 2 * scale) || image.size() > std::numeric_limits<int>::max())
    throw py::value_error("Invalid LN image geometry for the effective scale");
  for (py::ssize_t k = 0; k < image.size(); ++k)
    if (!std::isfinite(image.data()[k])) throw py::value_error("LN image has nonfinite samples");
}

py::dict background_description(const GlassLNBackgroundResult& stats) {
  py::dict d;
  d["noise"] = stats.noise; d["clipped"] = stats.clipped;
  d["rejected"] = stats.rejected; d["sampling_nodes"] = stats.sampling_nodes;
  return d;
}

py::dict reference_background(Floats image, py::object auxiliary, const py::dict& controls) {
  const auto options = background_options(controls);
  validate_image(image, options.scale);
  Floats aux;
  const bool has_aux = !auxiliary.is_none();
  if (has_aux) {
    aux = py::cast<Floats>(auxiliary); validate_image(aux, options.scale);
    if (aux.shape(0) != image.shape(0) || aux.shape(1) != image.shape(1))
      throw py::value_error("Reference auxiliary target geometry must match");
  }
  if (options.rejection && options.reference_rejection && !has_aux)
    throw py::value_error("Reference rejection requires the first distinct enabled target");
  const int w = static_cast<int>(image.shape(1)), h = static_cast<int>(image.shape(0));
  Floats background({h, w}); Bytes protection({h, w}), rejection({h, w});
  Floats ratio(options.multiscale ? py::array::ShapeContainer{h,w} : py::array::ShapeContainer{0});
  Bytes structure(options.multiscale ? py::array::ShapeContainer{h,w} : py::array::ShapeContainer{0});
  GlassLNBackgroundResult stats;
  {
    py::gil_scoped_release release;
    Device<float> input(image.size()), aux_input(has_aux ? aux.size() : 0), output(image.size());
    Device<std::uint8_t> protected_pixels(image.size()), rejected(image.size());
    Device<float> ratio_state(ratio.size()); Device<std::uint8_t> structure_mask(structure.size());
    input.upload(image.data()); if (has_aux) aux_input.upload(aux.data());
    stats = glass_wbpp_ln_reference_background(input.pointer, has_aux ? aux_input.pointer : nullptr,
        output.pointer, protected_pixels.pointer, rejected.pointer, w, h, options,
        options.multiscale ? ratio_state.pointer : nullptr, options.multiscale ? structure_mask.pointer : nullptr);
    output.download(background.mutable_data(), image.size());
    protected_pixels.download(protection.mutable_data(), image.size());
    rejected.download(rejection.mutable_data(), image.size());
    ratio_state.download(ratio.mutable_data(), ratio.size());
    structure_mask.download(structure.mutable_data(), structure.size());
  }
  auto d = background_description(stats);
  d["background"] = background; d["protection_map"] = protection; d["rejection_map"] = rejection;
  if (options.multiscale) { d["ratio_input"] = ratio; d["structure_map"] = structure; }
  return d;
}

py::dict target_background(Floats image, Bytes protection, const py::dict& controls) {
  const auto options = background_options(controls);
  validate_image(image, options.scale);
  if (protection.ndim() != 2 || protection.shape(0) != image.shape(0) || protection.shape(1) != image.shape(1))
    throw py::value_error("Reference protection map geometry must match target");
  const int w = static_cast<int>(image.shape(1)), h = static_cast<int>(image.shape(0));
  Floats background({h, w}); Bytes rejection({h, w});
  Bytes structure(options.multiscale ? py::array::ShapeContainer{h,w} : py::array::ShapeContainer{0});
  GlassLNBackgroundResult stats;
  {
    py::gil_scoped_release release;
    Device<float> input(image.size()), output(image.size());
    Device<std::uint8_t> protected_pixels(image.size()), rejected(image.size());
    Device<std::uint8_t> structure_mask(structure.size());
    input.upload(image.data()); protected_pixels.upload(protection.data());
    stats = glass_wbpp_ln_target_background(input.pointer, protected_pixels.pointer,
        output.pointer, rejected.pointer, w, h, options, options.multiscale ? structure_mask.pointer : nullptr);
    output.download(background.mutable_data(), image.size());
    rejected.download(rejection.mutable_data(), image.size());
    structure_mask.download(structure.mutable_data(), structure.size());
  }
  auto d = background_description(stats);
  d["background"] = background; d["rejection_map"] = rejection;
  if (options.multiscale) d["structure_map"] = structure;
  return d;
}

py::dict multiscale_scale(Floats reference, Floats target, Floats reference_background,
    Floats target_background, Bytes reference_mask, Bytes target_mask, float rejection_limit) {
  validate_image(reference); validate_image(target); validate_image(reference_background);
  validate_image(target_background);
  if (reference.shape(0) != target.shape(0) || reference.shape(1) != target.shape(1) ||
      reference.shape(0) != reference_background.shape(0) || reference.shape(1) != reference_background.shape(1) ||
      reference.shape(0) != target_background.shape(0) || reference.shape(1) != target_background.shape(1) ||
      reference_mask.ndim() != 2 || target_mask.ndim() != 2 ||
      reference_mask.shape(0) != reference.shape(0) || reference_mask.shape(1) != reference.shape(1) ||
      target_mask.shape(0) != reference.shape(0) || target_mask.shape(1) != reference.shape(1) ||
      !std::isfinite(rejection_limit) || rejection_limit < 0 || rejection_limit > 1)
    throw py::value_error("Invalid multiscale LN geometry or rejection limit");
  GlassLNRobustResult result; int measured = 0;
  {
    py::gil_scoped_release release;
    const auto n = reference.size();
    Device<float> r(n), t(n), br(n), bt(n); Device<std::uint8_t> mr(n), mt(n);
    r.upload(reference.data()); t.upload(target.data()); br.upload(reference_background.data());
    bt.upload(target_background.data()); mr.upload(reference_mask.data()); mt.upload(target_mask.data());
    result = glass_wbpp_ln_multiscale_scale(r.pointer, t.pointer, br.pointer, bt.pointer,
        mr.pointer, mt.pointer, static_cast<int>(reference.shape(1)), static_cast<int>(reference.shape(0)),
        rejection_limit, measured);
  }
  auto d = description(result);
  d["scale"] = result.location; d["count"] = result.end-result.begin; d["measured_count"] = measured;
  return d;
}

Floats raw_background(Floats image, int scale, int separable_threshold) {
  validate_image(image, scale);
  Floats background({image.shape(0), image.shape(1)});
  {
    py::gil_scoped_release release;
    Device<float> input(image.size()), output(image.size());
    input.upload(image.data());
    glass_wbpp_ln_background_raw(input.pointer, output.pointer, static_cast<int>(image.shape(1)),
        static_cast<int>(image.shape(0)), scale, separable_threshold);
    output.download(background.mutable_data(), image.size());
  }
  return background;
}

float image_maximum(Floats image) {
  validate_image(image);
  py::gil_scoped_release release;
  Device<float> input(image.size()); input.upload(image.data());
  return glass_wbpp_ln_maximum(input.pointer, static_cast<int>(image.size()));
}

Floats noise_detail(Floats image) {
  validate_image(image);
  if (image.shape(0) < 5 || image.shape(1) < 5)
    throw py::value_error("LN wavelet detail requires at least a 5 by 5 image");
  Floats detail({image.shape(0), image.shape(1)});
  {
    py::gil_scoped_release release;
    Device<float> input(image.size()), output(image.size());
    input.upload(image.data());
    glass_wbpp_ln_wavelet(input.pointer, output.pointer,
        static_cast<int>(image.shape(1)), static_cast<int>(image.shape(0)));
    output.download(detail.mutable_data(), image.size());
  }
  return detail;
}

double range_median(Floats image) {
  validate_image(image);
  py::gil_scoped_release release;
  Device<float> input(image.size()); input.upload(image.data());
  return glass_wbpp_ln_range_median(input.pointer, static_cast<int>(image.size()));
}

Floats apply_process(Floats image, Floats scaling, Floats zero_offset, double bias, bool truncate) {
  validate_image(image);
  if (scaling.ndim() != 2 || zero_offset.ndim() != 2 || scaling.shape(0) < 1 || scaling.shape(1) < 1 ||
      scaling.shape(0) != zero_offset.shape(0) || scaling.shape(1) != zero_offset.shape(1) ||
      scaling.size() > std::numeric_limits<int>::max() || !std::isfinite(bias))
    throw py::value_error("Invalid LN diagnostic coefficient geometry or bias");
  Floats result({image.shape(0), image.shape(1)});
  {
    py::gil_scoped_release release;
    Device<float> input(image.size()), output(image.size()), a(scaling.size()), b(zero_offset.size());
    input.upload(image.data()); a.upload(scaling.data()); b.upload(zero_offset.data());
    glass_wbpp_ln_apply_process(input.pointer, output.pointer, a.pointer, b.pointer,
        static_cast<int>(image.shape(1)), static_cast<int>(image.shape(0)),
        static_cast<int>(scaling.shape(1)), static_cast<int>(scaling.shape(0)), bias, truncate);
    output.download(result.mutable_data(), image.size());
  }
  return result;
}

std::size_t ln_workspace_requirement(int w,int h,const GlassLNBackgroundOptions& options,
    const std::string& operation,int gw=0) {
  const auto n=glass_wbpp_tensor_spec(WbppDeviceDType::F32,{h,w}).elements;
  if(operation=="model") return (static_cast<std::size_t>(gw)*h+gw)*sizeof(double)+4;
  if(operation=="process") return 4;
  const auto delta=options.sampling_delta;
  const auto columns=(w-1-(w%delta)/2)/delta+1;
  const auto rows=(h-1-(h%delta)/2)/delta+1;
  const auto side=2*(delta/2)+1;
  const auto samples=glass_wbpp_tensor_spec(WbppDeviceDType::F32,{rows,columns,side,side}).nbytes;
  // Conservative bound covers LN private wavelets, repair/filter scratch,
  // robust scale sorting and Thrust's temporary allocator demand. Persistent
  // reference/model outputs are counted separately and remain public tensors.
  if(samples>std::numeric_limits<std::size_t>::max()-32*1024*1024 ||
      n>(std::numeric_limits<std::size_t>::max()-samples-32*1024*1024)/128)
    throw std::overflow_error("LN workspace reserve size overflow");
  return n*128+samples+32*1024*1024;
}
void admitted(std::size_t required,const py::object& budget) {
  if(!budget.is_none() && required>budget.cast<std::size_t>())
    throw py::value_error("LN device workspace exceeds its admitted budget");
}
std::size_t scratch_limit(std::size_t suggestion,const py::object& budget) {
  const auto limit=budget.is_none()?suggestion:budget.cast<std::size_t>();
  // The image-size estimate is a conservative allocator/Thrust allowance,
  // not an eagerly allocated minimum. Enforce a smaller admitted cap on
  // every real allocation through WbppMeasurementWorkspace below. Zero
  // would disable that allocator's limit and is never a valid explicit cap.
  if(limit<sizeof(std::uint32_t))
    throw py::value_error("LN device workspace exceeds its admitted budget");
  return limit;
}
py::dict reference_background_device(const WbppDeviceTensor& image,py::object auxiliary,
    const py::dict& controls,py::object budget) {
  const auto options=background_options(controls);
  const auto [w,h]=device_geometry(image,options.scale);
  Tensor aux;
  if(!auxiliary.is_none()) {
    aux=auxiliary.cast<Tensor>();matching_device(image,*aux,WbppDeviceDType::F32);
  }
  if(options.rejection && options.reference_rejection && !aux)
    throw py::value_error("Reference rejection requires the first distinct enabled target");
  const auto workspace=ln_workspace_requirement(w,h,options,"reference");
  const auto limit=scratch_limit(workspace,budget);
  std::size_t peak=0;
  Tensor background,protection,rejection,ratio,structure;
  GlassLNBackgroundResult stats;
  {
    py::gil_scoped_release release;WbppCudaDeviceGuard guard(image.device_id());
    WbppMeasurementWorkspace scratch(image,limit);WbppLNWorkspaceScope scope(&scratch);
    auto input=image.read(nullptr);WbppDeviceReadLease auxiliary_lease;
    if(aux) auxiliary_lease=aux->read(nullptr);
    glass_wbpp_ln_validate_device_image(static_cast<const float*>(input.data()),image.spec().elements);
    if(aux) glass_wbpp_ln_validate_device_image(static_cast<const float*>(auxiliary_lease.data()),aux->spec().elements);
    background=image_output(image,WbppDeviceDType::F32);protection=image_output(image,WbppDeviceDType::U8);
    rejection=image_output(image,WbppDeviceDType::U8);
    if(options.multiscale) {ratio=image_output(image,WbppDeviceDType::F32);structure=image_output(image,WbppDeviceDType::U8);}
    stats=glass_wbpp_ln_reference_background(static_cast<const float*>(input.data()),
        aux?static_cast<const float*>(auxiliary_lease.data()):nullptr,
        static_cast<float*>(background->mutable_data(nullptr)),static_cast<std::uint8_t*>(protection->mutable_data(nullptr)),
        static_cast<std::uint8_t*>(rejection->mutable_data(nullptr)),w,h,options,
        ratio?static_cast<float*>(ratio->mutable_data(nullptr)):nullptr,
        structure?static_cast<std::uint8_t*>(structure->mutable_data(nullptr)):nullptr);
    for(const auto& tensor:{background,protection,rejection,ratio,structure}) if(tensor) tensor->publish(nullptr);
    peak=scratch.peak_bytes();
  }
  auto result=background_description(stats);result["background"]=background;
  result["protection_map"]=protection;result["rejection_map"]=rejection;
  if(ratio){result["ratio_input"]=ratio;result["structure_map"]=structure;}
  result["workspace_bytes"]=workspace;result["workspace_peak_bytes"]=peak;return result;
}
py::dict target_background_device(const WbppDeviceTensor& image,const WbppDeviceTensor& protection,
    const py::dict& controls,py::object budget) {
  const auto options=background_options(controls);const auto [w,h]=device_geometry(image,options.scale);
  matching_device(image,protection,WbppDeviceDType::U8);
  const auto workspace=ln_workspace_requirement(w,h,options,"target");
  const auto limit=scratch_limit(workspace,budget);std::size_t peak=0;
  Tensor background,rejection,structure;GlassLNBackgroundResult stats;
  {
    py::gil_scoped_release release;WbppCudaDeviceGuard guard(image.device_id());
    WbppMeasurementWorkspace scratch(image,limit);WbppLNWorkspaceScope scope(&scratch);
    auto input=image.read(nullptr);auto mask=protection.read(nullptr);
    glass_wbpp_ln_validate_device_image(static_cast<const float*>(input.data()),image.spec().elements);
    background=image_output(image,WbppDeviceDType::F32);rejection=image_output(image,WbppDeviceDType::U8);
    if(options.multiscale)structure=image_output(image,WbppDeviceDType::U8);
    stats=glass_wbpp_ln_target_background(static_cast<const float*>(input.data()),
        static_cast<const std::uint8_t*>(mask.data()),static_cast<float*>(background->mutable_data(nullptr)),
        static_cast<std::uint8_t*>(rejection->mutable_data(nullptr)),w,h,options,
        structure?static_cast<std::uint8_t*>(structure->mutable_data(nullptr)):nullptr);
    for(const auto& tensor:{background,rejection,structure})if(tensor)tensor->publish(nullptr);
    peak=scratch.peak_bytes();
  }
  auto result=background_description(stats);result["background"]=background;result["rejection_map"]=rejection;
  if(structure)result["structure_map"]=structure;result["workspace_bytes"]=workspace;
  result["workspace_peak_bytes"]=peak;return result;
}
std::pair<int,int> coefficient_geometry(int w,int h,int scale,double factor) {
  if(scale<32 || scale>8192 || w<2*scale || h<2*scale || !std::isfinite(factor) || factor<1 || factor>64)
    throw py::value_error("Invalid LN coefficient geometry or model scaling controls");
  const float ratio=static_cast<float>(factor)/static_cast<float>(scale);
  const int gw=static_cast<int>(std::nearbyint(w*static_cast<double>(ratio)));
  const int gh=static_cast<int>(std::nearbyint(h*static_cast<double>(ratio)));
  if(gw<1 || gh<1 || std::int64_t(gw)*h>std::numeric_limits<int>::max())
    throw py::value_error("LN coefficient geometry is invalid or exceeds int32 indexing");
  return {gw,gh};
}
py::dict build_model_device(const WbppDeviceTensor& reference,const WbppDeviceTensor& target,
    int scale,double relative,double factor,bool no_scale,py::object budget) {
  const auto [w,h]=device_geometry(reference,scale);matching_device(reference,target,WbppDeviceDType::F32);
  if(!std::isfinite(relative) || relative<=0)throw py::value_error("Invalid LN relative scale");
  const auto [gw,gh]=coefficient_geometry(w,h,scale,factor);
  const auto workspace=ln_workspace_requirement(w,h,GlassLNBackgroundOptions{},"model",gw);admitted(workspace,budget);
  const auto limit=budget.is_none()?workspace:budget.cast<std::size_t>();std::size_t peak=0;
  Tensor a,b;
  {
    py::gil_scoped_release release;WbppCudaDeviceGuard guard(reference.device_id());
    WbppMeasurementWorkspace scratch(reference,limit);WbppLNWorkspaceScope scope(&scratch);
    auto r=reference.read(nullptr);auto t=target.read(nullptr);
    a=reference.allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::F32,{1,gh,gw}),nullptr);
    b=reference.allocate_like(glass_wbpp_tensor_spec(WbppDeviceDType::F32,{1,gh,gw}),nullptr);
    Device<double> horizontal(static_cast<std::size_t>(gw)*h,&reference,&scratch),weights(gw,&reference,&scratch);
    glass_wbpp_ln_build_model(static_cast<const float*>(r.data()),static_cast<const float*>(t.data()),
        w,h,gw,gh,scale,static_cast<float>(relative),no_scale,static_cast<float*>(a->mutable_data(nullptr)),
        static_cast<float*>(b->mutable_data(nullptr)),horizontal.pointer,weights.pointer);
    a->publish(nullptr);b->publish(nullptr);
    peak=scratch.peak_bytes();
  }
  py::dict result;result["scaling"]=a;result["zero_offset"]=b;result["workspace_bytes"]=workspace;
  result["workspace_peak_bytes"]=peak;return result;
}
py::dict multiscale_scale_device(const WbppDeviceTensor& reference,const WbppDeviceTensor& target,
    const WbppDeviceTensor& rb,const WbppDeviceTensor& tb,const WbppDeviceTensor& rm,const WbppDeviceTensor& tm,
    float limit,py::object budget) {
  const auto [w,h]=device_geometry(reference);
  for(const auto* image:{&target,&rb,&tb})matching_device(reference,*image,WbppDeviceDType::F32);
  for(const auto* mask:{&rm,&tm})matching_device(reference,*mask,WbppDeviceDType::U8);
  if(!std::isfinite(limit) || limit<0 || limit>1)throw py::value_error("Invalid multiscale LN rejection limit");
  const auto workspace=ln_workspace_requirement(w,h,GlassLNBackgroundOptions{},"multiscale");
  const auto admitted_limit=scratch_limit(workspace,budget);std::size_t peak=0;
  GlassLNRobustResult stats;int measured=0;
  {
    py::gil_scoped_release release;WbppCudaDeviceGuard guard(reference.device_id());
    WbppMeasurementWorkspace scratch(reference,admitted_limit);WbppLNWorkspaceScope scope(&scratch);
    auto r=reference.read(nullptr);auto t=target.read(nullptr);auto br=rb.read(nullptr);auto bt=tb.read(nullptr);
    auto mr=rm.read(nullptr);auto mt=tm.read(nullptr);
    stats=glass_wbpp_ln_multiscale_scale(static_cast<const float*>(r.data()),static_cast<const float*>(t.data()),
        static_cast<const float*>(br.data()),static_cast<const float*>(bt.data()),
        static_cast<const std::uint8_t*>(mr.data()),static_cast<const std::uint8_t*>(mt.data()),w,h,limit,measured);
    peak=scratch.peak_bytes();
  }
  auto result=description(stats);result["scale"]=stats.location;result["count"]=stats.end-stats.begin;
  result["measured_count"]=measured;result["workspace_bytes"]=workspace;result["workspace_peak_bytes"]=peak;return result;
}
Tensor apply_process_device(const WbppDeviceTensor& image,const WbppDeviceTensor& a,const WbppDeviceTensor& b,
    double bias,bool truncate,py::object budget) {
  const auto [w,h]=device_geometry(image);
  if(a.device_id()!=image.device_id() || b.device_id()!=image.device_id())throw py::value_error("LN model belongs to another GPU");
  if(!a.shares_accounting_domain(image) || !b.shares_accounting_domain(image))throw py::value_error("LN model belongs to another job");
  const auto& s=a.spec();
  if(s.dtype!=WbppDeviceDType::F32 || s.shape.size()!=3 || s.shape[0]!=1 || s.shape!=b.spec().shape ||
      b.spec().dtype!=WbppDeviceDType::F32 || s.elements>std::numeric_limits<int>::max() || !std::isfinite(bias))
    throw py::value_error("Invalid LN device coefficient geometry or bias");
  admitted(4,budget);const auto limit=budget.is_none()?std::size_t(4):budget.cast<std::size_t>();Tensor output;
  {
    py::gil_scoped_release release;WbppCudaDeviceGuard guard(image.device_id());
    WbppMeasurementWorkspace scratch(image,limit);WbppLNWorkspaceScope scope(&scratch);
    auto input=image.read(nullptr);auto scaling=a.read(nullptr);auto offset=b.read(nullptr);
    glass_wbpp_ln_validate_device_image(static_cast<const float*>(input.data()),image.spec().elements);
    output=image_output(image,WbppDeviceDType::F32);
    glass_wbpp_ln_apply_process(static_cast<const float*>(input.data()),static_cast<float*>(output->mutable_data(nullptr)),
        static_cast<const float*>(scaling.data()),static_cast<const float*>(offset.data()),w,h,
        static_cast<int>(s.shape[2]),static_cast<int>(s.shape[1]),bias,truncate);
    output->publish(nullptr);
  }
  return output;
}
py::dict device_requirements(int w,int h,const py::dict& controls,const std::string& operation,double factor) {
  const auto options=background_options(controls);
  const auto image=glass_wbpp_tensor_spec(WbppDeviceDType::F32,{h,w});
  if(image.elements>std::numeric_limits<int>::max() || std::min(w,h)<std::max(3,2*options.scale))
    throw py::value_error("Invalid LN device geometry for requirements");
  py::dict outputs;
  auto add=[&](const char* name,WbppDeviceDType type,const std::vector<std::int64_t>& shape) {
    auto spec=glass_wbpp_tensor_spec(type,shape);py::dict value;
    value["shape"]=py::cast(spec.shape);value["dtype"]=glass_wbpp_tensor_dtype_name(type);value["nbytes"]=spec.nbytes;outputs[name]=value;
  };
  int gw=0;
  if(operation=="reference") {
    add("background",WbppDeviceDType::F32,image.shape);add("protection_map",WbppDeviceDType::U8,image.shape);
    add("rejection_map",WbppDeviceDType::U8,image.shape);
    if(options.multiscale){add("ratio_input",WbppDeviceDType::F32,image.shape);add("structure_map",WbppDeviceDType::U8,image.shape);}
  } else if(operation=="target") {
    add("background",WbppDeviceDType::F32,image.shape);add("rejection_map",WbppDeviceDType::U8,image.shape);
    if(options.multiscale)add("structure_map",WbppDeviceDType::U8,image.shape);
  } else if(operation=="model") {
    const auto dimensions=coefficient_geometry(w,h,options.scale,factor);gw=dimensions.first;
    add("scaling",WbppDeviceDType::F32,{1,dimensions.second,gw});add("zero_offset",WbppDeviceDType::F32,{1,dimensions.second,gw});
  } else if(operation=="process") add("pixels",WbppDeviceDType::F32,image.shape);
  else if(operation!="multiscale")throw py::value_error("unknown LN device operation");
  std::size_t bytes=0;for(auto row:outputs)bytes+=py::cast<py::dict>(row.second)["nbytes"].cast<std::size_t>();
  py::dict result;result["outputs"]=outputs;result["output_bytes"]=bytes;
  result["workspace_bytes"]=ln_workspace_requirement(w,h,options,operation,gw);
  result["workspace_policy"]="conservative_private_scratch_and_thrust_reserve";result["compute_stream"]="default";return result;
}
}  // namespace

void glass_wbpp_register_ln_estimator(py::module_& module) {
  module.attr("cuda_ln_device_state")=true;
  module.def("ln_device_requirements",&device_requirements,py::arg("width"),py::arg("height"),
      py::arg("controls"),py::arg("operation"),py::arg("model_scaling_factor")=8.0);
  module.def("ln_reference_background_device",&reference_background_device,
      py::arg("image"),py::arg("auxiliary_target"),py::arg("controls"),py::arg("workspace_bytes")=py::none());
  module.def("ln_target_background_device",&target_background_device,
      py::arg("image"),py::arg("protection_map"),py::arg("controls"),py::arg("workspace_bytes")=py::none());
  module.def("ln_build_model_device",&build_model_device,
      py::arg("reference_background"),py::arg("target_background"),py::arg("scale"),py::arg("relative_scale"),
      py::arg("model_scaling_factor"),py::arg("no_scale"),py::arg("workspace_bytes")=py::none());
  module.def("ln_multiscale_scale_device",&multiscale_scale_device,
      py::arg("reference_ratio"),py::arg("target_ratio"),py::arg("reference_background"),py::arg("target_background"),
      py::arg("reference_mask"),py::arg("target_mask"),py::arg("rejection_limit"),py::arg("workspace_bytes")=py::none());
  module.def("ln_apply_process_device",&apply_process_device,
      py::arg("image"),py::arg("scaling"),py::arg("zero_offset"),py::arg("bias"),py::arg("truncate"),
      py::arg("workspace_bytes")=py::none());
  module.def("ln_relative_scale_device_anchor",[](const WbppDeviceTensor& anchor,
      Doubles reference,Doubles target,double tolerance,double rejection,py::object budget) {
    // Catalog rows are bounded host metadata; image samples stay resident.
    const int nr=row_count(reference,5);row_count(target,5);
    const std::size_t required=(static_cast<std::size_t>(reference.size())+target.size())*8
        +static_cast<std::size_t>(nr)*256+1024*1024;
    admitted(required,budget);
    const auto limit=budget.is_none()?required:budget.cast<std::size_t>();
    WbppCudaDeviceGuard guard(anchor.device_id());
    WbppMeasurementWorkspace workspace(anchor,limit);WbppLNWorkspaceScope scope(&workspace);
    auto result=relative_scale(reference,target,tolerance,rejection);
    result["workspace_peak_bytes"]=workspace.peak_bytes();return result;
  },py::arg("anchor"),py::arg("reference"),py::arg("target"),py::arg("tolerance"),
    py::arg("rejection_limit"),py::arg("workspace_bytes")=py::none());
  py::register_exception<GlassLNDataError>(module, "LNDataError", PyExc_RuntimeError);
  module.attr("cuda_ln_estimator") = true;
  module.def("ln_robust_chauvenet", &robust,
      py::arg("values"), py::arg("rejection_limit") = 0.5,
      py::arg("large_sample_size") = 1);
  module.def("ln_relative_scale", &relative_scale,
      py::arg("reference"), py::arg("target"), py::arg("search_tolerance") = 4.0,
      py::arg("rejection_limit") = 0.3);
  module.def("ln_build_model", &build_model,
      py::arg("reference_background"), py::arg("target_background"),
      py::arg("scale"), py::arg("relative_scale") = 1.0,
      py::arg("model_scaling_factor") = 8.0, py::arg("no_scale") = false);
  module.def("ln_clip_fill", &clip_fill,
      py::arg("image"), py::arg("low") = 0.000045, py::arg("high") = 0.85,
      py::arg("sampling_delta") = 32, py::arg("return_background") = false);
  module.def("ln_reference_background", &reference_background,
      py::arg("image"), py::arg("auxiliary_target"), py::arg("controls"));
  module.def("ln_target_background", &target_background,
      py::arg("image"), py::arg("reference_protection"), py::arg("controls"));
  module.def("ln_raw_background", &raw_background,
      py::arg("image"), py::arg("scale"), py::arg("separable_threshold") = 17);
  module.def("ln_image_maximum", &image_maximum, py::arg("image"));
  module.def("ln_wavelet_detail", &noise_detail, py::arg("image"));
  module.def("ln_range_median", &range_median, py::arg("image"));
  module.def("ln_multiscale_scale", &multiscale_scale, py::arg("reference"), py::arg("target"),
      py::arg("reference_background"), py::arg("target_background"),
      py::arg("reference_mask"), py::arg("target_mask"), py::arg("rejection_limit") = 0.3f);
  module.def("ln_apply_process", &apply_process, py::arg("image"), py::arg("scaling"),
      py::arg("zero_offset"), py::arg("bias") = 0.0, py::arg("truncate") = true);
}
