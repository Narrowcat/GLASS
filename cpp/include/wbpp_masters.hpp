#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
class WbppCalibrationWorkspace;

struct WbppMasterOptions {
  bool flat;
  int rejection;  // 0 none, 1 Winsorized, 2 ImageIntegration ESD
  float sigma_low, sigma_high, winsorization_cutoff;
};

// All image/statistic pointers refer to CUDA allocations. Frame-major input
// contains normalized Float32 samples and may be calibrated in place.
void glass_wbpp_build_master(
    float* frames, float* bias, float* flat_dark, float* output,
    std::uint32_t* low, std::uint32_t* high, std::uint32_t* coverage,
    double* locations, double* scales, std::uint64_t* location_counts,
    const double* esd_thresholds, int esd_iterations,
    int count, std::size_t pixels, const WbppMasterOptions& options);

// Streaming master path. Full-image location estimation precedes tiled
// normalization/rejection; every pointer below is a device allocation.
void glass_wbpp_master_validate(const float* image, std::size_t pixels);
void glass_wbpp_master_location(float* image, float* bias, float* dark,
    std::size_t pixels, bool calibrate, double* locations,
    std::uint64_t* counts, int frame);
void glass_wbpp_master_scales(double* scales, const double* locations, int count, bool flat);
void glass_wbpp_master_prepare(const float* frames, const float* bias, const float* dark,
    double* samples, const double* scales, int count, std::size_t pixels, bool calibrate,
    bool round_samples);
void glass_wbpp_master_combine(const double* samples, const std::uint8_t* flags,
    double* scratch, float* output, std::uint32_t* low, std::uint32_t* high,
    std::uint32_t* coverage, int count, std::size_t pixels, int combination, bool float_median);
void glass_wbpp_master_high_mask(const std::uint8_t* flags, std::uint8_t* mask, std::size_t pixels);
void glass_wbpp_master_expand_high(std::uint8_t* flags, const std::uint8_t* expansion, std::size_t pixels);
void glass_wbpp_master_validate_device(const float* image, std::size_t pixels,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace);
void glass_wbpp_master_location_device(const float* image,const float* bias,const float* dark,
    std::size_t pixels,bool calibrate,double* locations,std::uint64_t* counts,int frame,
    const std::shared_ptr<WbppCalibrationWorkspace>& workspace);
