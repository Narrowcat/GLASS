#include "wbpp_fast_integration.hpp"

#include <cuda_runtime.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;
using Doubles = py::array_t<double, py::array::c_style | py::array::forcecast>;
void check(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
template<class T> class Buffer {
 public:
  explicit Buffer(std::size_t n) : n_(n) {
    if (!n || n > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::invalid_argument("invalid FastIntegration CUDA buffer length");
    check(cudaMalloc(reinterpret_cast<void**>(&data_), n * sizeof(T)));
  }
  ~Buffer() { if (data_) cudaFree(data_); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  T* get() const { return data_; }
  void upload(const T* values) { check(cudaMemcpy(data_, values, n_ * sizeof(T), cudaMemcpyHostToDevice)); }
  void download(T* values) { check(cudaMemcpy(values, data_, n_ * sizeof(T), cudaMemcpyDeviceToHost)); }
  void zero() { check(cudaMemset(data_, 0, n_ * sizeof(T))); }
 private:
  T* data_ = nullptr;
  std::size_t n_;
};
Doubles statistics(Floats image) {
  if (image.ndim() != 2 || !image.size())
    throw py::value_error("FastIntegration statistics require a nonempty monochrome image");
  Doubles result(2);
  {
    py::gil_scoped_release release;
    glass_wbpp_fast_statistics(image.data(), image.size(), result.mutable_data());
  }
  return result;
}
py::dict reject_samples(Doubles samples, int method, float low, float high) {
  if (samples.ndim() != 2 || samples.shape(0) < 1 || samples.shape(0) > 100 ||
      samples.shape(1) < 1 || (method != 0 && method != 2) || !std::isfinite(low) ||
      !std::isfinite(high) || low < 0 || high < 0)
    throw py::value_error("invalid FastIntegration rejection array or settings");
  for (py::ssize_t i = 0; i < samples.size(); ++i)
    if (!std::isfinite(samples.data()[i])) throw py::value_error("nonfinite rejection samples");
  const auto shape = std::vector<py::ssize_t>{samples.shape(0),samples.shape(1)};
  Doubles sorted(shape);
  py::array_t<int> indices(shape);
  py::array_t<std::uint8_t> masks(shape);
  {
    py::gil_scoped_release release;
    glass_wbpp_fast_reject_samples(samples.data(), int(samples.shape(0)), samples.shape(1),
      method, low, high, masks.mutable_data(), sorted.mutable_data(), indices.mutable_data());
  }
  py::dict result;
  result["sorted"] = sorted; result["indices"] = indices; result["masks"] = masks;
  return result;
}

py::array_t<int> reference_stars(Doubles stars, int width, int height, int maximum,
                                  float separation, float ratio) {
  if (stars.ndim() != 2 || stars.shape(1) != 3 || stars.shape(0) > 100000 ||
      width < 1 || height < 1 || maximum < 1 || maximum > 100000 ||
      !std::isfinite(separation) || separation < 0 || !std::isfinite(ratio) || ratio < 0 || ratio > 1)
    throw py::value_error("invalid FastIntegration reference-star catalog or selection settings");
  for (py::ssize_t i = 0; i < stars.size(); ++i)
    if (!std::isfinite(stars.data()[i])) throw py::value_error("nonfinite reference-star catalog");
  for (py::ssize_t i = 1; i < stars.shape(0); ++i)
    if (stars.data()[3*i+2] > stars.data()[3*i-1])
      throw py::value_error("FastIntegration reference catalog must be sorted by decreasing flux");
  std::vector<int> selected(stars.shape(0)); int count;
  {
    py::gil_scoped_release release;
    count = glass_wbpp_fast_reference_stars(stars.data(), int(stars.shape(0)),width,height,
      maximum,separation,ratio,selected.data());
  }
  py::array_t<int> result(count);
  std::copy(selected.begin(), selected.begin()+count,result.mutable_data());
  return result;
}

Doubles project_catalog(Doubles catalog, Doubles matrix) {
  if (catalog.ndim() != 2 || catalog.shape(1) != 24 || catalog.shape(0) > 100000 ||
      matrix.ndim() != 2 || matrix.shape(0) != 3 || matrix.shape(1) != 3)
    throw py::value_error("FastIntegration projection requires a 24-column detector catalog and 3x3 matrix");
  for (py::ssize_t i = 0; i < catalog.size(); ++i)
    if (!std::isfinite(catalog.data()[i])) throw py::value_error("nonfinite detector catalog");
  for (py::ssize_t i = 0; i < 9; ++i)
    if (!std::isfinite(matrix.data()[i])) throw py::value_error("nonfinite homography");
  Doubles result({catalog.shape(0),catalog.shape(1)});
  {
    py::gil_scoped_release release;
    glass_wbpp_fast_project_catalog(catalog.data(),int(catalog.shape(0)),24,matrix.data(),result.mutable_data());
  }
  for (py::ssize_t i = 0; i < result.size(); ++i)
    if (!std::isfinite(result.data()[i])) throw py::value_error("nonfinite projected detector catalog");
  return result;
}
Floats alignment_statistics(Doubles residuals) {
  if (residuals.ndim() != 1 || residuals.size() < 1 || residuals.size() > 100000)
    throw py::value_error("FastIntegration residuals require a nonempty vector");
  for (py::ssize_t i = 0; i < residuals.size(); ++i)
    if (!std::isfinite(residuals.data()[i]) || residuals.data()[i] < 0)
      throw py::value_error("invalid alignment residual");
  Floats result(2);
  {
    py::gil_scoped_release release;
    glass_wbpp_fast_alignment_statistics(residuals.data(),int(residuals.size()),result.mutable_data());
  }
  return result;
}
py::array_t<int> weight_rectangles(Doubles catalog,Doubles matrix) {
  if(catalog.ndim()!=2||catalog.shape(1)!=24||catalog.shape(0)>60||
     matrix.ndim()!=2||matrix.shape(0)!=3||matrix.shape(1)!=3)
    throw py::value_error("FI weight rectangles require up to 60 detector stars and a 3x3 homography");
  for(py::ssize_t i=0;i<catalog.size();++i)if(!std::isfinite(catalog.data()[i]))throw py::value_error("nonfinite catalog");
  for(py::ssize_t i=0;i<9;++i)if(!std::isfinite(matrix.data()[i]))throw py::value_error("nonfinite homography");
  py::array_t<int> output({catalog.shape(0),py::ssize_t(4)});
  {py::gil_scoped_release release;glass_wbpp_fast_weight_rectangles(catalog.data(),int(catalog.shape(0)),matrix.data(),output.mutable_data());}
  return output;
}
Doubles weight_search(Floats crops) {
  if(crops.ndim()!=3||crops.shape(0)>10000||crops.shape(1)!=40||crops.shape(2)!=40)
    throw py::value_error("WBPP FI weight search requires Float32[N,40,40] crops");
  for(py::ssize_t i=0;i<crops.size();++i)if(!std::isfinite(crops.data()[i]))throw py::value_error("nonfinite FI weight crop");
  Doubles output({crops.shape(0),py::ssize_t(7)});
  {py::gil_scoped_release release;glass_wbpp_fast_weight_search(crops.data(),int(crops.shape(0)),40,40,output.mutable_data());}
  return output;
}
Doubles weight_noise(Floats crops) {
  if(crops.ndim()!=3||crops.shape(0)>10000||crops.shape(1)!=40||crops.shape(2)!=40)
    throw py::value_error("WBPP FI weight noise requires Float32[N,40,40] crops");
  for(py::ssize_t i=0;i<crops.size();++i)if(!std::isfinite(crops.data()[i]))throw py::value_error("nonfinite FI weight crop");
  Doubles output({crops.shape(0),py::ssize_t(2)});
  {py::gil_scoped_release release;glass_wbpp_fast_weight_noise(crops.data(),int(crops.shape(0)),output.mutable_data());}
  return output;
}
Doubles weight_select(Doubles candidates) {
  if(candidates.ndim()!=3||candidates.shape(0)>10000||candidates.shape(1)!=9||candidates.shape(2)!=29)
    throw py::value_error("FI PSF selection requires [N,9,29] candidate records");
  for(py::ssize_t i=0;i<candidates.size();++i)if(!std::isfinite(candidates.data()[i]))throw py::value_error("nonfinite FI PSF candidates");
  Doubles output({candidates.shape(0),py::ssize_t(29)});
  {py::gil_scoped_release release;glass_wbpp_fast_weight_select(candidates.data(),int(candidates.shape(0)),output.mutable_data());}
  return output;
}
double weight_reduce(Doubles psfs,double noise,int algorithm) {
  if(psfs.ndim()!=2||psfs.shape(0)>10000||psfs.shape(1)!=29||!std::isfinite(noise)||noise<0||algorithm<0||algorithm>1)
    throw py::value_error("FI PSF reduction requires [N,29], nonnegative noise and algorithm 0 or 1");
  for(py::ssize_t i=0;i<psfs.size();++i)if(!std::isfinite(psfs.data()[i]))throw py::value_error("nonfinite FI PSF records");
  for(py::ssize_t i=0;i<psfs.shape(0);++i)if(psfs.data()[i*29]==0&&
      (psfs.data()[i*29+12]<0||(algorithm==1&&(psfs.data()[i*29+22]<=0||psfs.data()[i*29+23]<=0))))
    throw py::value_error("FI fitted PSF requires nonnegative signal and positive FWHM axes");
  py::gil_scoped_release release;
  return glass_wbpp_fast_weight_reduce(psfs.data(),int(psfs.shape(0)),noise,algorithm);
}
Doubles drizzle_metadata(Doubles statistics,Doubles reference,Doubles weights,bool normalize_weights) {
  if(statistics.ndim()!=2||statistics.shape(1)!=2||statistics.shape(0)<1||statistics.shape(0)>100||
     reference.ndim()!=1||reference.size()!=2||weights.ndim()!=1||weights.size()!=statistics.shape(0))
    throw py::value_error("FI drizzle metadata requires 1..100 median/MAD rows, reference pair and matching weights");
  for(py::ssize_t i=0;i<statistics.size();++i)
    if(!std::isfinite(statistics.data()[i])||(i%2&&statistics.data()[i]<=0))
      throw py::value_error("invalid FI drizzle statistics");
  if(!std::isfinite(reference.data()[0])||!std::isfinite(reference.data()[1])||reference.data()[1]<=0)
    throw py::value_error("invalid FI drizzle reference statistics");
  for(py::ssize_t i=0;i<weights.size();++i)
    if(!std::isfinite(weights.data()[i])||weights.data()[i]<=0)
      throw py::value_error("FI drizzle weights must be positive and finite");
  Doubles result({statistics.shape(0),py::ssize_t(4)});
  {py::gil_scoped_release release;glass_wbpp_fast_drizzle_metadata(statistics.data(),reference.data(),
    weights.data(),int(weights.size()),normalize_weights,result.mutable_data());}
  for(py::ssize_t i=0;i<result.size();++i)if(!std::isfinite(result.data()[i]))
    throw py::value_error("nonfinite FI drizzle metadata result");
  return result;
}

class Accumulator {
 public:
  Accumulator(int height, int width) : height_(height), width_(width),
      pixels_(size(height, width)), sum_(pixels_), weight_(pixels_), coverage_(pixels_),
      low_(pixels_), high_(pixels_) {
    sum_.zero(); weight_.zero(); coverage_.zero(); low_.zero(); high_.zero();
  }
  py::object add_tile(Floats images, Doubles metadata, Doubles reference, Doubles weights,
                      int origin_y, int rejection, float sigma_low, float sigma_high,
                      bool return_masks) {
    if (finished_ || poisoned_) throw py::value_error("FastIntegration accumulator is finalized or failed");
    if (images.ndim() != 3 || images.shape(0) < 1 || images.shape(0) > 100 ||
        images.shape(1) < 1 || images.shape(2) != width_ || origin_y < 0 ||
        images.shape(1) > height_ - origin_y)
      throw py::value_error("FastIntegration tile requires 1..100 frames and a valid full-width row interval");
    const int frames = int(images.shape(0));
    if (origin_y != next_row_ || (next_row_ && frames != active_frames_))
      throw py::value_error("FastIntegration tiles must traverse each complete batch in row order");
    if (metadata.ndim() != 2 || metadata.shape(0) != frames || metadata.shape(1) != 2 ||
        reference.ndim() != 1 || reference.size() != 2 || weights.ndim() != 1 || weights.size() != frames)
      throw py::value_error("FastIntegration requires matching median/MAD rows and weights");
    if ((rejection != 0 && rejection != 2) || !std::isfinite(sigma_low) || !std::isfinite(sigma_high) ||
        sigma_low < 0 || sigma_high < 0)
      throw py::value_error("invalid FastIntegration rejection settings");
    for (int i = 0; i < 2; ++i)
      if (!std::isfinite(reference.data()[i]) || (i == 1 && reference.data()[i] <= 0))
        throw py::value_error("invalid reference median/MAD");
    for (int f = 0; f < frames; ++f)
      if (!std::isfinite(metadata.data()[2*f]) || !std::isfinite(metadata.data()[2*f+1]) ||
          metadata.data()[2*f+1] <= 0 || !std::isfinite(weights.data()[f]) || weights.data()[f] <= 0)
        throw py::value_error("FastIntegration statistics and positive weights must be finite");
    py::array_t<std::uint8_t> masks;
    if (return_masks) masks = py::array_t<std::uint8_t>({images.shape(0), images.shape(1), images.shape(2)});
    const auto offset = std::size_t(origin_y) * width_;
    try {
    {
      py::gil_scoped_release release;
      Buffer<float> source(images.size());
      Buffer<double> stats(metadata.size()), ref(2), wg(frames);
      Buffer<std::uint8_t> rejection_masks(images.size());
      source.upload(images.data()); stats.upload(metadata.data()); ref.upload(reference.data()); wg.upload(weights.data());
      glass_wbpp_fast_batch(source.get(), stats.get(), ref.get(), wg.get(), frames,
        std::size_t(images.shape(1)) * width_, rejection, sigma_low, sigma_high,
        sum_.get() + offset, weight_.get() + offset, coverage_.get() + offset,
        low_.get() + offset, high_.get() + offset, rejection_masks.get());
      check(cudaDeviceSynchronize());
      if (return_masks) rejection_masks.download(masks.mutable_data());
    }
    } catch (...) { poisoned_ = true; throw; }
    active_frames_ = frames;
    next_row_ += int(images.shape(1));
    if (next_row_ == height_) { next_row_ = 0; completed_frames_ += frames; }
    if (return_masks) return masks;
    return py::none();
  }
  py::dict finish(int integrated_frames) {
    if (finished_ || poisoned_ || next_row_ || integrated_frames < 1 ||
        integrated_frames != completed_frames_)
      throw py::value_error("FastIntegration requires one finalization with positive frame count");
    Doubles image({height_, width_}), weights({height_, width_});
    Floats low({height_, width_}), high({height_, width_});
    py::array_t<std::uint32_t> coverage({height_, width_});
    finished_ = true;
    {
      py::gil_scoped_release release;
      glass_wbpp_fast_finalize(sum_.get(), weight_.get(), low_.get(), high_.get(), pixels_, integrated_frames);
      sum_.download(image.mutable_data()); weight_.download(weights.mutable_data());
      low_.download(low.mutable_data()); high_.download(high.mutable_data());
      coverage_.download(coverage.mutable_data());
    }
    py::dict result;
    result["pixels"] = image; result["weight_sums"] = weights; result["coverage"] = coverage;
    result["rejection_low"] = low; result["rejection_high"] = high;
    return result;
  }
 private:
  static std::size_t size(int height, int width) {
    if (height < 1 || width < 1 || std::uint64_t(height) * width > std::numeric_limits<int>::max())
      throw py::value_error("FastIntegration dimensions must contain 1..2^31-1 pixels");
    return std::size_t(height) * width;
  }
  int height_, width_;
  std::size_t pixels_;
  bool finished_ = false;
  bool poisoned_ = false;
  int next_row_ = 0, active_frames_ = 0, completed_frames_ = 0;
  Buffer<double> sum_, weight_;
  Buffer<std::uint32_t> coverage_;
  Buffer<float> low_, high_;
};
}

void register_wbpp_fast_integration(py::module_& module) {
  module.attr("cuda_fast_integration") = true;
  module.def("fast_integration_statistics", &statistics, py::arg("image"));
  module.def("fast_integration_project_catalog", &project_catalog, py::arg("catalog"),py::arg("matrix"));
  module.def("fast_integration_alignment_statistics", &alignment_statistics, py::arg("residuals"));
  module.def("fast_integration_weight_rectangles", &weight_rectangles, py::arg("catalog"),py::arg("matrix"));
  module.def("fast_integration_weight_search", &weight_search, py::arg("crops"));
  module.def("fast_integration_weight_noise", &weight_noise, py::arg("crops"));
  module.def("fast_integration_weight_select", &weight_select, py::arg("candidates"));
  module.def("fast_integration_weight_reduce", &weight_reduce, py::arg("psfs"),py::arg("noise"),py::arg("algorithm"));
  module.def("fast_integration_drizzle_metadata", &drizzle_metadata, py::arg("statistics"),
    py::arg("reference_statistics"),py::arg("weights"),py::arg("normalize_weights")=false);
  module.def("fast_integration_reference_stars", &reference_stars, py::arg("stars"),
             py::arg("width"), py::arg("height"), py::arg("maximum")=60,
             py::arg("separation")=120.f, py::arg("rejection_flux_ratio")=.5f);
  module.def("fast_integration_reject_samples", &reject_samples, py::arg("samples"),
             py::arg("method")=2, py::arg("sigma_low")=3.f, py::arg("sigma_high")=3.f);
  py::class_<Accumulator>(module, "FastIntegrationAccumulator")
    .def(py::init<int, int>(), py::arg("height"), py::arg("width"))
    .def("add_tile", &Accumulator::add_tile, py::arg("images"), py::arg("statistics"),
         py::arg("reference_statistics"), py::arg("weights"), py::arg("origin_y"),
         py::arg("rejection") = 2, py::arg("sigma_low") = 3.f, py::arg("sigma_high") = 3.f,
         py::arg("return_masks") = false)
    .def("finish", &Accumulator::finish, py::arg("integrated_frames"));
}
