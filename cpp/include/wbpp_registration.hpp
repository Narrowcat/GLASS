#pragma once

#include <cstdint>
#include <vector>

struct WbppRegistrationOptions {
  int descriptors_per_star = 20;
  float descriptor_tolerance = 0.05f;
  float scale_tolerance = 0.1f;
  bool use_scale = false;
  bool rigid_transformations = false;
  bool use_triangles = false;
  double tolerance = 1.9;
  int max_iterations = 2000;
  std::uint64_t seed = 0x5A20260921ull;
};

struct WbppRegistrationSummary {
  int success = 0, pairs = 0, inliers = 0, hypotheses = 0;
  int best_hypothesis = 0, refinement_iterations = 0;
  int failure = 0;
  double rms = 0, log_nfa = 0, uncertainty = 0, leverage = 0;
};

// All pointer arguments are device pointers. No PixInsight runtime is used.
void glass_wbpp_polygon_descriptors(const double* xy, int n, int per_star,
                                  float* descriptors, int* ids, int* scales);
void glass_wbpp_triangle_descriptors(const double* xy, int n, int per_star,
                                   bool use_scale, bool unique, double* descriptors,
                                   int* ids, int* scales, int* count);
void glass_wbpp_unique_descriptors(const int* ids, int n, int* order, int* count);
void glass_wbpp_resolve_registration_votes(const int* votes, int nr, int ns,
                                          int* pair_records, int* pair_count);
void glass_wbpp_match_catalogs(const double* reference, int nr,
                              const double* source, int ns,
                              const WbppRegistrationOptions& options,
                              double* H, int* pair_indices, int* votes,
                              std::uint8_t* inliers, double* residuals,
                              WbppRegistrationSummary* summary);
void glass_wbpp_fit_pairs(const double* reference, const double* source, int n,
                         const WbppRegistrationOptions& options,
                         double* H, std::uint8_t* inliers, double* residuals,
                         WbppRegistrationSummary* summary);
void glass_wbpp_direct_homography(const double* reference, const double* source,
                                  int n, double* H, double* inverse_H, double* residuals,
                                   int* success);

struct WbppDistortionSpline {
  int count = 0;
  double normalization[3] = {0, 0, 1};
  std::vector<double> values; // normalized x, normalized y, n+3 coefficients
};
struct WbppDistortionIteration {
  int matches = 0, retained = 0;
  double score = 0, threshold = 0;
};
struct WbppDistortionModel {
  int status = 0, count = 0, tolerance = 0;
  bool converged = false;
  double H[9] = {}, inverse_H[9] = {};
  WbppDistortionSpline x, y, inverse_x, inverse_y;
  std::vector<WbppDistortionIteration> iterations;
};
// Inputs/pair_indices are device pointers; model is a host transport object.
WbppDistortionModel glass_wbpp_distortion(const double* reference, int nr,
    const double* source, int ns, const double* source_bounds, const double* H,
    int* pair_indices);
// Independent frames share only immutable reference coordinates and a job
// accounting domain. Each frame retains its original solver/failure state.
std::vector<WbppDistortionModel> glass_wbpp_distortion_cohort(
    const double* reference, int nr, const std::vector<const double*>& sources,
    const std::vector<int>& source_counts, const std::vector<const double*>& bounds,
    const std::vector<const double*>& matrices, const std::vector<int*>& pairs,
    bool* cohort_used);
void glass_wbpp_distortion_grid(const WbppDistortionModel& model, int width,
    int height, bool reverse, double* grid);
// Borrow device coefficient arrays; caller owns their allocation/events and
// the output. Enqueues the original evaluator on the default compute stream.
void glass_wbpp_distortion_grid_from_device(const WbppDistortionModel& model,
    const double* x_values, const double* y_values, int width, int height,
    bool reverse, double* grid);
