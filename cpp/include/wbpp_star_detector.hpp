#pragma once

#include <cstdint>
#include <cstddef>
#include <vector>
class WbppMeasurementWorkspace;

// Independent detector. All image-dependent arithmetic and selection run on CUDA.
struct GlassStarDetectorOptions {
  int structure_layers = 5, noise_layers = 0, hot_pixel_filter_radius = 1;
  int noise_reduction_filter_radius = 0, min_structure_size = 0;
  int local_detection_filter_radius = 2;
  float sensitivity = .5f, peak_response = .5f, min_snr = 0;
  float bright_threshold = 3, max_distortion = .6f;
  float local_maxima_detection_limit = .75f, upper_limit = 1;
  bool allow_clustered_sources = false, no_local_maxima_detection = false, invert = false;
  bool upper_limit_relative = false;
  int max_candidate_pixels = 65536, max_candidates = 100000;
  int separable_filter_size = 17;
};

constexpr int GLASS_STAR_COLUMNS = 24;
struct GlassStarDetectorResult {
  std::vector<double> catalog;
  std::vector<std::uint8_t> valid;
  std::vector<std::int32_t> status, sorted_indices;
  std::vector<float> structure_map, local_maxima_map, highpass_map;
  std::vector<float> detection_image, filtered_structure_image, smoothed_background;
  double threshold = 0, noise = 0, structure_median = 0;
  double effective_upper_limit = 1;
  int structures = 0, min_star_size = 0;
  int candidate_batch_size = 0, candidate_batch_count = 0;
  std::uint64_t candidate_workspace_bytes = 0;
};

GlassStarDetectorResult glass_wbpp_detect_stars(
    const float* image, const std::uint8_t* mask, int width, int height,
    const GlassStarDetectorOptions& options, bool return_maps);
// Immutable device pixels; mask remains host unless mask_on_device is true.
// workspace_bytes=0 retains the host scheduling policy. A positive value is a
// hard bound on candidate scratch, not a source-selection/science threshold.
GlassStarDetectorResult glass_wbpp_detect_stars_device(
    const float* image, const std::uint8_t* mask, int width, int height,
    const GlassStarDetectorOptions& options, bool return_maps,
    std::size_t workspace_bytes = 0, bool mask_on_device = false,
    WbppMeasurementWorkspace* workspace = nullptr);

// Shared GPU primitives. Every pointer is a CUDA device pointer. B3 noise writes
// one float64 value: the uncalibrated detail-layer k-sigma deviation, before the
// caller's wavelet scale factor. The layer index is zero-based.
void glass_wbpp_star_b3_noise(const float* image, int width, int height,
                            double* output, int layer = 1);
void glass_wbpp_star_noise_ksigma(const float* detail, int width, int height,
                                double* output);
void glass_wbpp_star_median_filter(const float* image, float* output,
                                 int width, int height, int radius);
void glass_wbpp_star_gaussian_filter(const float* image, float* output,
                                   int width, int height, int size, int crossover = 17);
