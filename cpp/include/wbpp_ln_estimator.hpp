#pragma once

#include <cstdint>
#include <stdexcept>
#include <cstddef>

// A scientific input failure, distinct from CUDA execution/allocation errors
// and invalid API controls. Callers may exclude a frame or fall back to the
// best reference only for this category.
class GlassLNDataError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};
// Borrowed immutable device input. Only a scalar failure flag is returned to
// the host, and completion waits on stream 0 rather than the whole device.
void glass_wbpp_ln_validate_device_image(const float* image, std::size_t count);
class WbppMeasurementWorkspace;
// Reuses the common admitted operator allocator, including LN called as a
// measurement child. Scope and numerical functions stay on one compute thread.
class WbppLNWorkspaceScope {
  WbppMeasurementWorkspace* previous_ = nullptr;
public:
  explicit WbppLNWorkspaceScope(WbppMeasurementWorkspace*);
  ~WbppLNWorkspaceScope();
  static WbppMeasurementWorkspace* current();
  WbppLNWorkspaceScope(const WbppLNWorkspaceScope&) = delete;
  WbppLNWorkspaceScope& operator=(const WbppLNWorkspaceScope&) = delete;
};

struct GlassLNRobustResult {
  double location = 0;
  double scale = 0;
  int begin = 0;
  int end = 0;
  int iterations = 0;
  int status = 0;
};

// All sample and work pointers are device allocations. Input is sorted in
// place. Original indices travel with samples and are returned in sorted order.
GlassLNRobustResult glass_wbpp_ln_robust(
    double* values, int* indices, int count, double rejection_limit,
    int large_sample_size, double* scratch);

// Catalog columns: fitted x/y, detector barycenter x/y, positive PSF signal.
// Invalid rows have a nonpositive or nonfinite signal. Output is indexed by
// reference row, and includes the target row or -1 for an unmatched source.
void glass_wbpp_ln_match(
    const double* reference, int reference_count,
    const double* target, int target_count, double tolerance,
    bool barycenters, int* matches, double* ratios);

// Compact finite positive ratios on CUDA, preserving reference row identities.
int glass_wbpp_ln_compact_ratios(double* ratios, int* identities, int count);

int glass_wbpp_ln_valid_psf_count(const double* catalog, int count);

void glass_wbpp_ln_build_model(
    const float* reference_background, const float* target_background,
    int width, int height, int grid_width, int grid_height, int scale,
    float relative_scale, bool no_scale, float* scaling, float* zero_offset,
    double* horizontal, double* horizontal_weight);

struct GlassLNFillResult {
  int clipped = 0;
  int valid_nodes = 0;
};

GlassLNFillResult glass_wbpp_ln_clip_fill(
    float* image, std::uint8_t* rejected, int width, int height,
    int sampling_delta, double low, float high,
    double* interpolated_background = nullptr, bool apply_clipping = true);

struct GlassLNBackgroundOptions {
  int scale = 1024, sampling_delta = 32;
  int hot_pixel_radius = 2, noise_reduction_radius = 0;
  int separable_threshold = 17;
  double low = 0.000045;
  float high = 0.85f, reference_threshold = 3, target_threshold = 3.2f;
  bool rejection = true, reference_rejection = false;
  bool multiscale = false, saturation_relative = true;
  int structure_layers = 5;
  float saturation = 0.75f;
};

struct GlassLNBackgroundResult {
  double noise = 0;
  int clipped = 0, rejected = 0, sampling_nodes = 0;
};

GlassLNBackgroundResult glass_wbpp_ln_reference_background(
    const float* original, const float* auxiliary, float* background,
    std::uint8_t* protected_pixels, std::uint8_t* rejection_map,
    int width, int height, const GlassLNBackgroundOptions& options,
    float* ratio_input = nullptr, std::uint8_t* structure_map = nullptr);

GlassLNBackgroundResult glass_wbpp_ln_target_background(
    const float* original, const std::uint8_t* protected_pixels,
    float* background, std::uint8_t* rejection_map, int width, int height,
    const GlassLNBackgroundOptions& options, std::uint8_t* structure_map = nullptr);

void glass_wbpp_ln_background_raw(const float* input, float* output,
    int width, int height, int scale, int separable_threshold);

float glass_wbpp_ln_maximum(const float* image, int count);

// Detail layer used by LN's private noise estimator, for stage diagnostics.
void glass_wbpp_ln_wavelet(const float* image, float* output, int width, int height);

// Strict (0,1) range; even populations use a Double mean of middle samples.
double glass_wbpp_ln_range_median(const float* image, int count);

// LocalNormalization process arithmetic (distinct from ImageIntegration's
// normalization row arithmetic). Image and coefficients are device Float32.
void glass_wbpp_ln_apply_process(const float* image, float* output,
    const float* scaling, const float* zero_offset, int width, int height,
    int grid_width, int grid_height, double bias, bool truncate);

void glass_wbpp_ln_multiscale_mask(const float* structure_input, const float* background,
    const float* restored_ratio_input, std::uint8_t* mask, int width, int height,
    int layers, float saturation, bool relative);

GlassLNRobustResult glass_wbpp_ln_multiscale_scale(const float* reference_ratio,
    const float* target_ratio, const float* reference_background, const float* target_background,
    const std::uint8_t* reference_mask, const std::uint8_t* target_mask,
    int width, int height, float rejection_limit, int& measured);
