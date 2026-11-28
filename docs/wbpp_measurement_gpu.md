# Independent calibrated-frame measurements

`glass.engine.wbpp_measurement_gpu.measure_calibrated_frame_gpu(image, frame_id,
parameters=...)` calculates IC signal/noise and SS morphology from a normalized
Float32 image on CUDA. It does not start PixInsight or read native measurements.
The default result is JSON compatible and contains separate `ic`, `signal`, `ss`,
`statistics`, `catalogs` summaries and `audit` objects. Full development catalogs
are optional NumPy arrays (`include_catalogs=True`).

`config_from_wbpp(request_parameters, pedestal_dn=actual_output_pedestal)` validates
the shared WBPP vocabulary and selects IC/SS process defaults. WBPP's
`structureLayers`, `sensitivity` and related controls configure StarAlignment,
not SubframeSelector; its `pedestal` is the formula-weight offset. The actual
calibration output pedestal is a separate argument. Measurements run on the
post-pedestal, clipped image; SS subtracts that pedestal only from its median.

The implementation separates IC clustered-source detection with local maxima
disabled from SS's default detector, limit and PSF-fitting semantics. SS's star
count is the detected count, not the count of successful fits. Each SS FWHM,
eccentricity and residual distribution receives independent robust Chauvenet
rejection; the resulting location is the robust mean, not the sample median.
The legacy descriptor key `mad` represents the trimmed **mean** absolute
deviation, not the median absolute deviation.

SS calls the PSF fitter with tolerance `1e-8`, zero centroid offset and no
PSFEstimator centroid/duplicate rejection. IC uses PSFEstimator's tolerance
`1e-6` and half-pixel centroid offset. Treating these profiles as interchangeable
caused measurable morphology differences. The fitted-axis conversion also
matches the current SS binary's reciprocal and fused subtraction for
eccentricity; `morphology_vectors_gpu` exposes this CUDA calculation.

The component argument `inherited_ic_metadata=False` measures a standalone
frame with SS's own separable noise and PSF signal profile. It returns `ic=null`
and records `ss_signal_source="standalone_ss_recomputation"`; unsupported IC
overrides are rejected. The standalone SNR scale differs from inherited IC
metadata. A no-calibration workflow must subsequently call the separate
registered-image II measurement interface; it must not substitute these SS
weights for II's measurements.

GPU statistics include corrected sample variance, B3-spline wavelet k-sigma and
MRS noise, low/high noise scaling, multiscale two-way median background models,
zero-border Shepard repair, positive background residual M*, finite-sample Sn
and N*=2.03636 Sn. IC mean PSF fluxes are winsorized after RCR; flux and squared
flux sums use a stable device accumulation. IC signal/noise metrics are reused
for SS's signal properties in the same way calibration metadata are reused by
the native pipeline. They are distinct from SS morphology fits.

Audit basis: installed PCL `PSFSignalEstimator.cpp`, `PSFEstimator.cpp`,
`ATrousWaveletTransform.cpp`, `MultiscaleMedianTransform.cpp`, interpolation
headers, and `Math.h`. SS orchestration was recovered from official PCL commit
`def4aea37a7b8214ae0a68645ff6d72192c8cfc6`,
`src/modules/processes/contrib/cleger/SubframeSelector/SubframeSelectorInstance.cpp`.
That older module source alone is not proof of current binary equivalence;
current PI 1.9.5 build 1706 process oracles are required for validation.

The audit currently says `under_validation`. A real 1024×1024 crop reproduces
native M*=0.0006379671394824982, N*=0.0008314929052219645 and 625403 residual
samples exactly. The separate zero-border repair was compared against an oracle
compiled from the installed PCL interpolation headers: all 262144 pixels match
bit for bit, including 44542 repaired zeros. Complete packed background residuals
were also checked against native output: 128937 positive-field samples, 112026
zero-border samples and 625403 real-image samples all match bit for bit (866366
values in total). This does not certify every image or parameter combination.
Complete descriptor checks for the
supported baseline are described below.

Current native noise arithmetic is explicitly separated. Image/standalone SS
uses separable B3 with fused multiply-add. IC uses its normalized, six-decimal
25-tap kernel and the generic grouped accumulation order. Its compiled module
also multiplies by precomputed noise-correction reciprocals, whereas the Image
API divides. The remaining one-ULP difference was traced to `vmulsd` instructions
in the installed ImageCalibration binary; `ic_arithmetic` records that choice.

On 24 independent 2048x2048 calibrated frames, all five descriptor statistics
`noise`, `median`, `mad`, `Mstar` and `SNR` now match the native values exactly:
120 Float64 comparisons, maximum difference zero. This comparison uses the
independently calibrated pixel arrays, not native arrays as production inputs.
Image statistics retain the original row/lane positions of clipped samples,
while wavelet noise uses contiguous 65536-sample blocks. The SS pedestal
conversion uses one rounding, matching its compiled FMA instruction.

After the PSF implementation correction, SS fitting tolerance correction, fused
axis calculation and builtin-Double RCR reduction, all 24 frames reproduce all
ten native descriptors exactly: `FWHM`, `eccentricity`, `noise`, `numberOfStars`,
`PSFSignalWeight`, `PSFSNR`, `SNR`, `median`, `mad` and `Mstar`. All 240 comparisons
have zero absolute error. Evidence is
`C:/wbpp195_benchmark_20261008/independent_pipeline_crop_v1/measurements_comparison_v11.json`.

Standalone SS was checked separately on the real 1024x1024 frame: all 21
available numeric metrics, including all PSF flux totals and morphology
deviations, match exactly. A self-contained synthetic image reproduces the same
21 native fields in the test suite. The original component suite had 41 passing tests;
production code does not import these oracle values or native inputs.

`MeasurementError` (`code="measurement_failed"`) identifies a frame with no
usable IC/SS PSF fits or no retained mean-flux measurements. A batch runner may
record and reject this individual frame. Invalid configuration and unavailable
CUDA backends keep their own exception types; they must not be hidden as
ordinary frame rejections.

CPU/GPU reduction ordering and native binary arithmetic continue to be checked.
An image too
small for the requested median-transform scale can legitimately yield zero M*
and an infinite native PSF signal weight. The public API returns `null` with
`valid_signal_weight=false` and `signal_weight_error` instead of invalid JSON.
These frames must not silently receive fabricated weights.

`background_statistics_gpu` and `robust_sn_gpu` expose the numerical stages for
independent oracle comparisons. Production inputs never include native caches,
precomputed normalization files, or native star catalogs.

## Registered-image weights and metadata preservation

`measure_ic_frame_gpu(image, frame_id, parameters=...)` evaluates only IC's
signal and noise profile. Call it at the actual IC output stage. Later LPS or
CosmeticCorrection pixels are supplied to
`measure_calibrated_frame_gpu(..., inherited_metadata=ic_document)` for SS.
The latter measures current morphology and location while preserving the IC
signal/noise metadata. Documents must identify the same source and the
independent producer; native measurement documents are rejected.

`measure_integration_frame_gpu(image, frame_id, weighting=..., relative_scale=...,
inherited_metadata=..., parameters=...)` returns `context="ImageIntegration_registered"`,
all four available weight metrics and one unnormalized `weight.value`. Supported
measured modes are `PSFSignalWeight`, `PSFSNR`, `PSFScaleSNR`, and `SNREstimate`.
The `SNR` alias in this explicit context means II's SNREstimate, not standalone
SS's differently scaled SNR. Complete independent IC metadata are reused;
missing or explicitly ignored metadata are recomputed from the registered
pixels. Signal, noise, and noise-scale provenance are reported separately.

II uses separable B3 convolution with compiled reciprocal noise corrections.
Its PSF signal detector has noiseLayers=0, clustered sources enabled and an
absolute saturation threshold of 1. The current default PSF is Moffat4 with five
structure layers. Pure validation is exposed as
`integration_measurement_parameters`; the MRS minimum data fraction is currently
fixed to the native baseline 0.01. II accepts an MRS estimate when its retained
count reaches `floor(Float32(0.01) * Float32(pixelCount))`. Its current binary's
Float32 product and integer comparison are reproduced on CUDA through an
explicit II-only mode; IC/SS keep their separate fraction comparison.

PSFScaleSNR takes the independent LN model's **Double** relative scale and
computes `(1/scale)^2 * (1/noise)^2` on CUDA. Current native II excludes frames
without required LN data even with NoNormalization; a three-frame native
negative test confirms this behavior. No guessed PSF scale is substituted.
The final integration component normalizes the returned raw weights.

`evaluate_integration_image_gpu` evaluates final-image signal/noise diagnostics
without requiring a usable PSF/SNR weight. The integration component separately
computes final location/scale and reference/median noise-reduction ratios.
`metrics.noiseAlgorithm` reports the actual algorithm, including K-Sigma fallback
when MRS does not converge; `metrics.noiseFraction` reports its retained fraction.

## CUDA arithmetic validation for the expanded interfaces

PSF row compaction, stable sorting, aperture means, RCR/winsorization, flux
reductions, weight formulas, SS deviations, SNR and pedestal conversion now run
on CUDA. The remaining background scalar reductions, finite-sample corrections,
clipping thresholds and convergence errors also execute on device. Host code
transports arrays, validates requests, controls iteration and assembles JSON.
Audit fields identify these stages explicitly; `cpu_fallback=false` alone is
not used as evidence that all arithmetic ran on CUDA.

Build15c reproduces all 50 full-precision native values from three registered
1024x1024 frames and separate KSigma/NStar cases. All 12 public native normalized
weights (three frames times four modes, exported as Float32 by imageData) are
also bit-identical. Evidence:
`C:/wbpp195_benchmark_20261008/expansion_v2/measurements/ii_no_metadata_v1/gpu_comparison.json`.
DLL arithmetic and exact instruction addresses are recorded in the sibling
`binary_audit/imageintegration_weight_arithmetic_audit.json`. The expanded
component tests include IC metadata preservation after pixel processing.

Build16c also passes all 58 component tests, including the native integer MRS
threshold boundaries and final noise diagnostics for an image without usable
PSFs. The repeated II oracle comparison remains exact for all 50 full-precision
metrics and 12 normalized weights:
`C:/wbpp195_benchmark_20261008/expansion_v2/measurements/ii_no_metadata_v1/gpu_comparison_build16c.json`.

The expanded implementation also remeasured all 24 original 2048x2048 calibrated
frames: all 240 descriptors remain bit-identical to the native baseline, with
zero differing values. Evidence:
`C:/wbpp195_benchmark_20261008/expansion_v2/measurements/a3_regression.json`.

## Default XISF file-read boundary

`normalize_xisf_input_gpu(image)` reproduces the default Float32 XISF reader for
images declaring `bounds="0:1"`. It first replaces NaN, either infinity and
negative zero with positive zero, then clips finite samples to [0,1]. Positive
subnormal samples are preserved. The source array is not modified. In particular,
positive infinity becomes zero, unlike a plain clipping operation.

This boundary is explicit: SS and registered-image II callers pass
`input_is_xisf=True` when an NPY buffer stands in for a native XISF file read.
The same helper prepares SA reference/target pixels and DI original-source
pixels at their file-read boundary. Independently generated IC metadata remain
unchanged when SS reads a later LPS/CC image. Pure IC measurement and final-image
diagnostics receive process-internal pixels and do not implicitly apply a file
reader. Nondefault XISF bounds or disabled normalization/fix hints are outside
this helper's declared profile.

Native XISF full-image and incremental sample reads both apply this operation.
The installed `src/pcl/XISFReader.cpp` implements it at lines 2417 and 2519;
`ImageOptions.h` defaults `readNormalized` to true, and `XISF.h` defaults
`fixNonFinite` to true. SS measures these read pixels and only subtracts pedestal
from its reported median. II also measures signal/noise before its separate
pedestal subtraction. Integration tiles must normalize at raw read, subtract
pedestal afterward, and preserve resulting negative samples.

Build18 passes 62 component tests, including exceptional sample bit patterns,
subnormal preservation, SS original-IC inheritance and registered-II read
normalization. The native file reader and three-identical-input II each match
all 1,048,576 expected sample bits, including the nine exceptional/boundary
samples. SS dirty-file versus explicitly repaired-file measurements match all
28 numeric columns. SA retains all nine repaired boundary sample bits; its
slightly nonidentity fitted matrix also produces 53 expected outer-row border
zeros, so its entire output is not claimed identical to the unwarped source.
Evidence:
`C:/wbpp195_benchmark_20261008/expansion_v2/measurements/xisf_boundary_v1/comparison.json`.
The first SS fixture had an invalid two-column input table and did not execute;
the corrected four-column cases are preserved under sibling `xisf_boundary_v2`.


The global inherited-IC SS workflow uses demand-specific pixel statistics.
`subframe_statistics_device_gpu` reports extrema, SS range median and trimmed
mean absolute deviation from the same CUDA arithmetic as complete packet
fields19..22. `measure_calibrated_frame_gpu(...,
include_statistics_diagnostics=False)` requires a device image and validated
same-frame IC metadata; its `statistics` contains those four named fields plus
scope/workspace audit, and its scientific `ic`, `signal`, `ss` and catalogs
are unchanged. The default True still returns the complete statistics packet.
Standalone/no-calibration processing retains its full signal/noise computation.
No omitted diagnostic is replaced by a guessed value. All scientific parameters,
fits, star counts, RCR and weights remain unchanged. Admission suggestions retain
native cap enforcement and errors propagate without scientific fallback.

In fresh original35-raw full20v11 all20 IC/SS scientific fields and six final
arrays matchv10 exactly, CLI155.099s versus165.157s. This validates that workflow,
not every possible WBPP setting or native module. Native equivalence is still
uncertified; overall10x target remains unmet. Details and profiling boundaries
are in `wbpp_operator_migration.md`.
