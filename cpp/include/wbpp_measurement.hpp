#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
class WbppMeasurementWorkspace;
struct GlassLNRobustResult;
// Measurement-only scheduling alternative; general LN/II callers are unchanged.
GlassLNRobustResult glass_wbpp_measurement_robust_cooperative(double* values,int* indices,
    int count,double rejection_limit,int large_sample_size,double* scratch,bool& used);
struct GlassMeasurementRcrDiagnostics {
  double location=0,scale=0;
  int begin=0,end=0,iterations=0,status=0;
  bool cooperative_used=false;
  std::uint8_t* retained_mask=nullptr; // Optional host diagnostic output, N bytes.
};

// Host input/output boundary; all statistics and image algorithms run on CUDA.
constexpr int GLASS_MEASUREMENT_STATS = 23;
constexpr int GLASS_VECTOR_STATS = 11;
void glass_wbpp_measurement_normalize_xisf(const float* image, std::size_t count,
    float* output);
// Device-pointer input/output, default compute stream; immutable source.
void glass_wbpp_measurement_normalize_xisf_device(const float* image,
    std::size_t count, float* output);
void glass_wbpp_measurement_statistics(const float* image, int width, int height,
    int scale, int noise_algorithm, bool background, double trimming, int convolution,
    bool ic_arithmetic, bool integration_mrs, double* output);
// Borrowed device pixels, host scalar output. No image upload or owning clone.
void glass_wbpp_measurement_statistics_device(const float* image, int width, int height,
    int scale, int noise_algorithm, bool background, double trimming, int convolution,
    bool ic_arithmetic, bool integration_mrs, double* output,
    WbppMeasurementWorkspace* workspace = nullptr);
// SS pixel extrema, range median and trimmed mean absolute deviation only.
// Uses the same arithmetic as fields 19..22 of the complete statistics packet.
void glass_wbpp_measurement_subframe_statistics_device(const float* image,
    int width, int height, double trimming, double* output,
    WbppMeasurementWorkspace* workspace = nullptr);
bool glass_wbpp_measurement_mrs_accept(std::size_t count, std::size_t pixels,
    bool integration_mrs);
void glass_wbpp_measurement_vector_statistics(const double* values,
    std::size_t count, double* output);
void glass_wbpp_measurement_morphology(const double* axes, std::size_t count,
    double fwhm_factor, double* output, WbppMeasurementWorkspace* workspace = nullptr);
// PSF rows: valid, positive source signal, sx, sy, FWTMx, FWTMy.
// Output: flux, power, mean flux, mean power, count, PSFSW, PSFSNR, RCR begin/end.
void glass_wbpp_measurement_signal(const double* psfs, std::size_t count,
    float growth, double fwtm_factor, double noise, double mstar, double nstar,
    double* output, WbppMeasurementWorkspace* workspace = nullptr);
// Output: robust mean, mean absolute deviation, retained count, sigma.
void glass_wbpp_measurement_rcr_summary(const double* values, std::size_t count,
    double* output, WbppMeasurementWorkspace* workspace = nullptr,
    bool cooperative = false, GlassMeasurementRcrDiagnostics* diagnostics = nullptr);
// Scalar metadata conversion and SNR also execute on device. Output median,SNR.
void glass_wbpp_measurement_location_snr(double median, double pedestal,
    double scale_low, double scale_high, double noise, bool inherited,
    double* output, WbppMeasurementWorkspace* workspace = nullptr);
// PSFSW, PSFSNR, SNREstimate, PSFScaleSNR, with explicit current-II scale arithmetic.
void glass_wbpp_measurement_integration_weights(double flux,double mean_flux,
    double noise,double mstar,double nstar,double low,double high,double relative_scale,
    double* output, WbppMeasurementWorkspace* workspace = nullptr);

// Experimental opt-in SS triplet route, default/host/general RCR unchanged.
struct WbppMeasurementRcrLutView;
void glass_wbpp_measurement_rcr_summary_triplet(const double* values,std::size_t count,
    double* output,const WbppMeasurementRcrLutView&,WbppMeasurementWorkspace*,
    GlassMeasurementRcrDiagnostics* diagnostics=nullptr,int* sorted_source_ids=nullptr);
void glass_wbpp_measurement_rcr_summary_batch(const std::vector<const double*>&,
    const std::vector<int>&,double*,const WbppMeasurementRcrLutView&,
    WbppMeasurementWorkspace*,GlassMeasurementRcrDiagnostics*,int*);
