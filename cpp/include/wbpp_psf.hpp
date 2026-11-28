#pragma once
#include <cstddef>

// Independent device PSF photometry. No PCL types or runtime are required.
constexpr int GLASS_PSF_COLUMNS = 29;
void glass_wbpp_psf_launch(const float* image, int width, int height,
    const double* stars, int count, double* output, double* work,
    int max_samples, int model, bool adaptive, double growth,
    double tolerance, double centroid_tolerance, double background_variation,
    double center_offset, bool centroid_filter, bool circular = false);
void glass_wbpp_psf_duplicates_launch(double* output, int count, int* scratch);
void glass_wbpp_psf_cooperative_launch(const float* image, int width, int height,
    const double* stars, int count, double* output, double* work,
    int max_samples, int model, bool adaptive, double growth, double tolerance,
    double centroid_tolerance, double background_variation, double center_offset,
    bool centroid_filter);
void glass_wbpp_psf_crops_launch(const float* images, int width, int height,
    const double* stars, int count, double* output, double* work,
    int max_samples, int model, double growth, double tolerance,
    double background_variation);
void glass_wbpp_psf_sincos_launch(const double* angles, double* output, std::size_t count);
void glass_wbpp_psf_atan2_launch(const double* pairs, double* output, std::size_t count);
void glass_wbpp_psf_variable_math_launch(const double* input, double* output,
    std::size_t count, int operation);

void glass_wbpp_sa_psf_invert(float* pixels, std::size_t count);
void glass_wbpp_sa_psf_launch(const float* image, int width, int height,
    const double* catalog, const int* input_status, int start, int count,
    double* output, double* psf, int* sampling_regions, unsigned char* valid,
    int* status, double* work, int max_samples, double centroid_tolerance,
    bool circular);
void glass_wbpp_sa_psf_finalize(const double* catalog, const double* psf,
    unsigned char* valid, int* status, int count, bool automatic_size,
    int* sizes, int* deltas, int* sorted_indices, int* summary);
void glass_wbpp_sa_psf_finalize_parallel(const double* catalog,const double* psf,
    unsigned char* valid,int* status,int count,bool automatic_size,
    int* sizes,int* deltas,int* sorted_indices,int* summary);

// Experimental opt-in; circular five-parameter solver only.
void glass_wbpp_sa_psf_circular_cooperative_launch(const float* image,int width,int height,
    const double* catalog,const int* input_status,int start,int count,double* output,double* psf,
    int* regions,unsigned char* valid,int* status,double* work,int max_samples,double centroid_tolerance);
void glass_wbpp_sa_circular_solver_probe(const double* samples,int width,int height,const double* initial,
    double* parameters,int* counters,bool cooperative);

// Independent sources from admitted image cohorts share a bounded worker
// pool. A worker retains its complete sample capacity across source tasks;
// only task admission/order changes, never fitting or frame finalization.
struct WbppSaPsfFrame {
  const float* image;
  const double* input;
  const int* input_status;
  double* catalog;
  double* psf;
  int* regions;
  unsigned char* valid;
  int* status;
  int width,height;
};
struct WbppSaPsfTask { int frame,source; };
void glass_wbpp_sa_psf_cohort_launch(const WbppSaPsfFrame* frames,
    const WbppSaPsfTask* tasks,int task_count,int* next_task,int workers,
    double* work,int max_samples,double centroid_tolerance);
int glass_wbpp_sa_psf_cohort_worker_limit();

struct WbppFixedPsfFrame {
  const float* image;
  const double* stars;
  double* output;
  int width,height;
};
void glass_wbpp_fixed_psf_cohort_launch(const WbppFixedPsfFrame* frames,
    const WbppSaPsfTask* tasks,int task_count,int* next_task,int workers,
    double* work,int max_samples,int model,bool adaptive,double growth,double tolerance,
    double centroid_limit,double background_variation,double center_offset,bool centroid_filter);
int glass_wbpp_fixed_psf_cohort_worker_limit(double tolerance,bool centroid_filter);
int glass_wbpp_fixed_psf_sample_window(double tolerance,bool centroid_filter);
