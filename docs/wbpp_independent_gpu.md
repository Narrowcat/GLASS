# Independent GPU WBPP implementation target

The required outcome is a pipeline that processes raw calibration/light frames
without a PixInsight installation or PixInsight-generated intermediate models.
The a2 native-assisted release is an intermediate delivery and development
reference. Its full-image agreement does not establish independent implementation
of the stages delegated to PixInsight.

GPU execution and native numerical fidelity are separate acceptance checks.
Existing resident kernels cannot be promoted simply because they perform a
similarly named operation. The baseline is PixInsight 1.9.5 build 1706 / WBPP 3.1.2.

## Actual implementation boundary

| Work | Independent implementation status |
| --- | --- |
| Grouping, calibration matching, WBPP controls | Shared parameter catalog and explicit grouping/matching logic exist; full GUI branch coverage remains incomplete. |
| Calibrating individual flats and lights | New CUDA stage performs master subtraction, flat scale statistics, divisor handling, automatic/literal pedestal and clipping. Supplied masters are required. See calibration evidence. |
| Master bias/dark/flat construction | Complete faithful GPU master-building workflow is still required; individual-flat calibration alone does not implement it. |
| Pixel correction, overscan, dark optimization, CFA | Not implemented by the new independent calibration primitive. These branches must not silently use a different resident algorithm. |
| IC signal/noise and SS measurements | Independent full-image PSF/background estimators required. Current imported metrics and sparse resident scout do not satisfy this stage. |
| Alignment and image resampling | PCL-style CPU resampling reference exists; faithful CUDA resampling and independent matching/homography estimation remain required. |
| LN model estimation and reference generation | Independent PSF-scale/background/model estimation remains required, including the preliminary LN/reference integration sequence. |
| LN application, GESD, weighted integration | Verified CUDA primitives exist. Independently generated models and weights must replace supplied native intermediates in production. |

The independent CUDA calibration stage now matches a full 9600 x 6422 native
ImageCalibration output at all **61,651,200 Float32 bit patterns**, including
automatic pedestal and clipping counts. It uses supplied masters and disables
CC and signal/noise measurement in both compared stages. Evidence:
`C:/wbpp195_benchmark_20261008/evidence/independent_calibration_gpu_full_comparison_v2.json`.
This extends the independently implemented stages; it does not complete the
raw-frame-to-master pipeline.

Host file I/O, metadata parsing, parameter validation and scheduling remain host
work. Device provenance must describe where image statistics and numerical
operations actually run. CUDA requests cannot silently fall back to NumPy,
PixInsight, or native-derived image metrics. Precomputed parameter-only constants
are distinguished from pixel-dependent statistics.

## Replacement and acceptance order

1. Calibrate individual flats/lights on CUDA; verify subtraction order, robust flat
   scaling, input/master pedestals, automatic pedestal, floating-point behavior
   and clipping. Then complete master construction and pixel correction.
2. Build the shared independent detection, PSF fitting, photometry and background
   estimators; validate the IC and SS branches separately. Follow
   [measurement and registration contracts](wbpp_independent_registration_plan.md).
3. Implement matching/robust homography estimation and CUDA resampling. Supplying
   a native transform is a development-stage probe, not independent registration.
4. Generate LN references and models from the independently processed images.
   Follow [LN estimation contracts](wbpp_independent_ln_plan.md); grid mean/std is
   not a substitute for the PSF/background pipeline.
5. Run the complete original raw-input request where PixInsight is unavailable.
   Validate intermediate images/metrics/models and all pixels of final master
   and rejection maps, without fitting away differences or excluding borders.

Maintain the native parameter meanings at the external CLI/Python boundary.
Unknown and unsupported controls fail explicitly until implemented and tested.
Native source inspection, binary analysis and oracle runs remain development
tools; they are not runtime dependencies of the independent profile. Original
and independently generated data must have distinct provenance and cache keys.
Report exact equality and measured deviations separately for each supported
branch. End-to-end equivalence and speedup require the complete same-workload
experiment, including master construction and model estimation.
