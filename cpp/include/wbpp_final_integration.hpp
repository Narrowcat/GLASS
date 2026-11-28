#pragma once

#include <cstddef>
#include <cstdint>

// Device-pointer ABI shared by ordinary ImageIntegration, master generation,
// and FastIntegration. The caller owns normalization, row pedestal shifting,
// tile memory and range rejection. Matrices are frame-major [frames,pixels].
enum class WbppRejectionMethod : int {
  None = 0, ESD = 1, Percentile = 2, Winsorized = 3,
  Sigma = 4, LinearFit = 5, RCR = 6
};
struct WbppRejectionOptions {
  WbppRejectionMethod method = WbppRejectionMethod::None;
  bool clip_low = true, clip_high = true;
  float percentile_low = .2f, percentile_high = .1f;
  float sigma_low = 4.f, sigma_high = 3.f, winsorization_cutoff = 5.f;
  float linear_fit_low = 5.f, linear_fit_high = 4.f, rcr_limit = .1f;
  // Device arrays covering eligible populations 0..frames, including holes.
  const double* esd_critical_values = nullptr;
  const int* esd_iterations = nullptr;
  int esd_table_stride = 0;
};
struct WbppRejectionWorkspace {
  // Each scratch matrix has frames*pixels elements, allocated by the caller.
  double* sorted = nullptr;
  int* indices = nullptr;
  double* scratch0 = nullptr;
  double* scratch1 = nullptr;
  // Optional one-value-per-pixel output, zero outside LinearFit mode.
  float* slope = nullptr;
  // Optional device scalar incremented on a nonconvergent/data-invalid fit.
  std::uint64_t* failures = nullptr;
};
void glass_wbpp_reject_launch(double* samples, const std::uint8_t* valid,
                             std::uint8_t* flags, int frames, std::size_t pixels,
                             const WbppRejectionOptions& options,
                             const WbppRejectionWorkspace& workspace);

struct WbppFinalCounts {
  std::uint64_t invalid_input, invalid_normalized, invalid_output;
  std::uint64_t clipped_low, clipped_high, range_low;
  std::uint64_t statistical_low, statistical_high, normalized_zero;
  std::uint64_t negative_normalized, fallback;
  std::uint64_t rejection_failures;
};

void glass_wbpp_final_prepare(const float* raw, double* clipped,
                            std::uint8_t* valid, std::size_t size, WbppFinalCounts* counts);
void glass_wbpp_final_promote(const float* raw, double* values, std::size_t size, WbppFinalCounts* counts);
void glass_wbpp_final_normalized(const double* clipped, double* normalized,
                               std::size_t size, WbppFinalCounts* counts);
void glass_wbpp_final_accept(const double* normalized, const std::uint8_t* valid,
                            const std::uint8_t* rejected, std::uint8_t* accepted,
                            float* low, float* high, int frames, std::size_t pixels,
                            WbppFinalCounts* counts);
void glass_wbpp_final_output(const double* average, const std::uint32_t* coverage,
                            const double* normalized, const std::uint8_t* valid,
                            const std::uint8_t* rejected, double* scratch, int frames,
                            float* output, std::size_t pixels, WbppFinalCounts* counts);
void glass_wbpp_final_reject(const double* samples, const std::uint8_t* valid,
                            std::uint8_t* rejected, int frames, std::size_t pixels,
                            int mode, float low, float high, float sigma_low, float sigma_high,
                            WbppFinalCounts* counts);
void glass_wbpp_final_range(const float* image, std::size_t pixels,
                           float& minimum, float& maximum);
void glass_wbpp_final_rescale(float* image, std::size_t pixels, float minimum, float maximum);
// Host image pointer; all selection, moments and normalization estimation run
// on CUDA. Statistics layout: median, MAD low/high, BWMV sigma low/high, count.
void glass_wbpp_final_reference_statistics(const float* image, int width, int height, double* statistics);
void glass_wbpp_final_reference_statistics(const float* image, int width, int height, double* statistics,
                                          bool require_usable_scale);
// Immutable device input, host statistics output. Same arithmetic as the host
// entry point; the caller establishes copy-stream dependencies before calling.
void glass_wbpp_final_reference_statistics_device(const float* image, int width, int height,
                                                 double* statistics, bool require_usable_scale);
void glass_wbpp_final_reference_normalize(const double* clipped, double* output,
                                         const double* statistics, int frames, std::size_t pixels);
void glass_wbpp_final_copy_coefficients(const void* source, double* destination,
    std::size_t count, bool float32_source, std::uint64_t* invalid);
