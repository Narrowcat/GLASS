#pragma once

#include <cstddef>
#include <cstdint>

int glass_wbpp_fast_reference_stars(const double* stars_xyz, int count,
                                    int width, int height, int maximum,
                                    float separation, float rejection_flux_ratio,
                                    int* indices);
void glass_wbpp_fast_project_catalog(const double* catalog, int count, int columns,
                                     const double* matrix, double* output);
void glass_wbpp_fast_alignment_statistics(const double* residuals, int count,
                                          float* median_peak);
void glass_wbpp_fast_weight_rectangles(const double* catalog, int count,
                                       const double* matrix, int* rectangles);
void glass_wbpp_fast_weight_search(const float* crops, int count, int width, int height,
                                   double* result);
void glass_wbpp_fast_weight_noise(const float* crops, int count, double* result);
void glass_wbpp_fast_weight_select(const double* candidates, int count, double* result);
double glass_wbpp_fast_weight_reduce(const double* psfs, int count, double noise,
                                     int algorithm);
void glass_wbpp_fast_drizzle_metadata(const double* statistics, const double* reference,
                                      const double* weights, int count,
                                      bool normalize_weights, double* output);

// Independent FastIntegration numerical primitives. Source statistics are
// computed after registration; the reference statistics use its original image.
void glass_wbpp_fast_statistics(const float* image, std::size_t pixels,
                                double* median_mad);
void glass_wbpp_fast_reject_samples(const double* samples, int frames, std::size_t pixels,
                                    int method, float sigma_low, float sigma_high,
                                    std::uint8_t* masks, double* sorted, int* indices);
void glass_wbpp_fast_batch(const float* images, const double* statistics,
                           const double* reference_statistics, const double* weights,
                           int frames, std::size_t pixels, int rejection_method,
                           float sigma_low, float sigma_high,
                           double* sums, double* weight_sums,
                           std::uint32_t* coverage, float* low_counts, float* high_counts,
                           std::uint8_t* sample_masks);
void glass_wbpp_fast_finalize(double* sums, const double* weight_sums,
                              float* low_counts, float* high_counts,
                              std::size_t pixels, int integrated_frames);
