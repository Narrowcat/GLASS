#pragma once
#include <cstdint>

struct WbppFastRegistrationOptions {
  int descriptors_per_star = 20;
  float descriptor_tolerance = .05f;
  float tolerance = 2.f;
  int iterations = 2000;
  float weights[4] = {1, 1, 1, 1};
};
struct WbppFastRegistrationSummary {
  int status = 0, candidates = 0, padded_candidates = 0, inliers = 0;
  int iterations = 0, best_iteration = 0, selected_worker = 0;
  float quality = 0;
  double rms = 0, error_deviation = 0, peak_x = 0, peak_y = 0;
  double inlier_fraction = 0, overlap = 0, regularity = 0;
};
// All pointers are device pointers; catalog buffers preserve caller flux order.
void glass_wbpp_fast_match_catalogs(const double* reference, int nr,
    const double* source, int ns, const WbppFastRegistrationOptions& options,
    const std::uint64_t* worker_seeds, int workers, double* H, double* inverse_H,
    int* candidate_pairs, int* accepted_indices, double* residuals,
    WbppFastRegistrationSummary* summary);
void glass_wbpp_fast_fit_pairs(const double* reference, const double* source, int n,
    const WbppFastRegistrationOptions& options,
    const std::uint64_t* worker_seeds, int workers, double* H, double* inverse_H,
    int* accepted_indices, double* residuals, WbppFastRegistrationSummary* summary);
