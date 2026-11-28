# Independent FastIntegration

Baseline: PixInsight 1.9.5 build 1706, FastIntegration 1.3.4, WBPP 3.1.2.
This module implements the monochrome WBPP FastIntegration profile on CUDA.
It is separate from ImageIntegration. Its finite native comparisons do not
establish universal equivalence or a speedup on arbitrary images.

## WBPP process mapping

WBPP `fastIntegrationData` supplies `enabled`, `saveRegisteredImages`, and
`weightingScheme` (0 equal, 1 PSF SNR, 2 resolution). `manuallyChanged` is UI
selection state. WBPP normally enables FI automatically at 150 frames, unless
the group was manually changed. The raw runner owns this group-level decision.

WBPP overrides standalone FI defaults: precise alignment off, ROI off,
`maxStarSearchIterations=2`, `medianErrorTolerance=4`, and detector noise
reduction radius 2. Registered-image output follows the group control; rejection
maps are required by either the output switch or automatic crop. Drizzle data
follows the group drizzle switch. Default interpolation is Lanczos-3; default
rejection is winsorized sigma clipping at 3/3. FI does not run LocalNormalization.

`wbpp_batch_plan()` reproduces the host-memory arithmetic in BPP-Processing.js.
Batch boundaries affect rejection, so CUDA row tiles preserve these boundaries.

## Implemented public components

- `integrate_fast_gpu(images, reference_image=..., source_ids=..., loader=...)`:
  schedules original-image detection, tracking, registration, weights, and batch
  integration. It retains one registered batch and returns stable per-frame
  records. `registered_callback(id, pixels, solution, audit)` can persist images
  and receives both matrix directions, statistics, raw weights, GPU-generated
  `drizzle_metadata`, and optional masks. IDs remain stable when frames fail.
  Optional `registration_seeds={source_id: [uint64_seed]}` replays a global fit.
- `reference_catalog_gpu(reference_image)`: GPU detector followed by native-order
  FI isolation and 3-by-3 spatial selection. WBPP's separation is 120 pixels.
- `track_local_stars_gpu(image, reference_catalog, previous_matrix=None)`:
  local growing searches, brightest surviving candidate per patch, original
  reference framework projected through the previous target homography.
- `fit_local_alignment_gpu(tracking_result)`: normalized target-to-reference DLT
  and its inverse, with CUDA residual statistics. Local failure requests the
  distinct full-alignment branch; it does not silently substitute StarAlignment.
- `measure_frame_weight_gpu(...)`: independent adaptive PSF search, batched
  Gaussian/variable-Moffat/fixed-Moffat fitting, candidate selection and
  SNR/resolution aggregation.
- `recover_reference_framework_gpu(...)`: rebuilds the framework after the
  dedicated FI global matcher, followed by another local target search and fit.
- `drizzle_metadata_gpu(...)`: computes registered location, reference location,
  relative MAD scale and reported weights. Alignment origin is (.5,.5), and
  the alignment matrix stays reference-to-source without a pixel-center shift.
- `source_statistics_gpu(image)`: double median and MAD; zero MAD becomes one.
- `integrate_registered_batches_gpu(...)`: native FI normalization, independent
  winsorized clipping, double accumulation, coverage, and Float32 rejection maps.
  Its weight argument represents already measured weights. It does not estimate
  FI PSF weights and must not be presented as a complete FastIntegration run.

All image arithmetic in these components runs on CUDA. Production does not load
PixInsight, a PCL DLL, or native-generated models. Private DLL calls and native
registered images occur only in development oracle experiments.

Array inputs and custom loaders supply normalized image samples. Direct file
inputs support monochrome Float32 FITS and uncompressed Float32 XISF with the
default reader boundary; integer raw inputs go through the raw runner or a
normalized loader. The general raw contract's input limits remain authoritative.

## Reproducible ordering

The independent scheduler processes input order, using the most recent
successful predecessor. It preserves a full local reference framework when a
star is temporarily missing, and replaces that framework after global recovery.
Each record identifies its predecessor, framework source, reference coordinates,
actual fit coordinates and any global random seeds.

Native FI's default `parallelReadings=0` uses automatic concurrent readers.
Even with `processorsUsed=1`, whichever file finishes loading can be aligned
first. This changes the available predecessor and can change image samples.
`native_schedule_comparison.json` records an observed native order 3,1,2,4...
against an earlier 1,2,3,4... run. Controlled ordered comparisons set native
`parallelReadings=1`; this is explicitly different from WBPP's default automatic
read scheduling. The implementation does not simulate disk timing races.

## Native numerical details

Target median/MAD are computed **after registration**. The reference median/MAD
are computed on its original pixels. Positive registered samples are normalized
as `fma(sample - median, referenceMAD / targetMAD, referenceMedian)`; zero and
negative samples are invalid. Invalid mask bit is 8, high rejection 1, low 2.

FI winsorization uses Double values and medians, its own Sn multiplication order,
PCL pair sorting, 16-lane compensated moments, Huber iterations and explicit FMA
bounds. It differs from ordinary ImageIntegration's Float32 sample behavior.
Populations below five bypass sorting and rejection. Surviving contributions
are accumulated in the resulting pair order with Double FMA. The final image is
rescaled only if its extrema exceed [0,1].

Accumulator instances enforce complete batches of consecutive row tiles and
matching final frame counts. A numerical execution error invalidates an
instance, so partially updated GPU state cannot be reused.

## Evidence and current boundaries

Evidence root: `C:/wbpp195_benchmark_20261008/expansion_v2/fast`.

| Stage | Oracle evidence | Result |
|---|---|---|
| Reference selection | `reference_selection_oracle.json`, 30 catalogs | CUDA reference indices all exact |
| Winsorization | `winsor_oracle.json`, `cuda_winsor_comparison.json` | 48 vectors, counts 5–100, exact masks and sorted indices |
| Original-image local pipeline | `independent_chain_comparison.json` | Two independent 20-frame source-image pipelines: all 40 H, registered images, target catalogs, errors, two masters and four maps exact; no supplied native numerical intermediates |
| Complete public API | `pipeline_api_v4_weight0_comparison.json` | 20 original inputs, registered images, Double master and both Float32 maps exact |
| Complete global recovery | `pipeline_fallback_comparison.json` | Four original inputs, two global recoveries, all H/images/masks/Drizzle numbers/master/maps exact |
| Complete PSF SNR pipeline | `pipeline_weighted_comparison.json` | Twelve original inputs, independent weights, all H/images/masks/48 Drizzle numbers/master/maps exact; native parallelReadings=1 |
| Complete resolution-weighted pipeline | `pipeline_api_v4_weight2_ordered_comparison.json` | Twenty original inputs, independent weights, all registered images/master/maps exact; native parallelReadings=1 |
| Failed-frame batch filling | `pipeline_one_failed_comparison.json` | Twelve inputs, one blank scientifically fails; eleven registered images/masks, both batch boundaries and master/maps exact; native parallelReadings=1 |
| Lanczos-3 registration | `warp_comparison.json` | Three complete 1024-square registered images exact with supplied native H |
| Equal-weight batch integration | `cuda_batch_registeredstats_comparison.json` | 20 registered 1024-square images; Double master and both Float32 maps all exact |
| Equal-weight jittered-star integration | `cuda_batch_v4_comparison.json` | A second 20-frame fixture; master and maps all exact |
| SNR-weighted batch integration | `cuda_weighted_batch_comparison.json` | Supplied native exact raw weights and registered planes; master and maps all exact |
| Weight PSF search | `weight_search_oracle.json`, build17 tests | 480 CUDA centers and rectangles exact |
| Weight noise and aggregation | `noise_vector_oracle.json`, `frame_weight_oracle.json`, build17 tests | Nine CUDA raw noise/count results, 480 PSF selections, first three SNR/resolution reductions exact |

These finite fixtures validate specified components and configurations; they do
not establish universal equivalence. The standalone FI sigma rejection variant,
precise alignment, ROI, and arbitrary standalone process controls are outside
the exposed WBPP profile. Unsupported component rejection choices are rejected.
`delivery.json` records the five complete scientific cases, source/extension
hashes, controlled native configurations and the 22-test regression result.

The native weight binary uses all selected reference stars (up to 60), with
40-square crops centered by projecting reference rectangle centers. It tries
Gaussian and variable Moffat, choosing the smallest MAD; fixed Moffat variants
are tried when the variable Moffat fails. Resolution accumulates the fourth power
of `PSFSignal/(FWHMx*FWHMy)`; SNR accumulates `PSFSignal/noise^2`. Signal is the
measured aperture signal, distinct from total rectangular PSF flux. Every
successful PSF contributes to the denominator of the average.

Native SNR weighting reuses the **second in-bounds crop's** B3 noise estimate for
every PSF. Its estimator uses four k-sigma iterations, k=3, Float32 epsilon=.01,
and the Double calibration factor 1.1227124952136271. Private full-frame weight
calls confirmed this behavior exactly on three frames. The first-batch-only
normalization seen in native CSV and XDRZ output is a reporting detail: actual
integration uses the raw, unnormalized weights for every batch. Comparing a
complete weighted master established that distinction. First-batch reported
weights divide by that batch's maximum with Double division; later batches use
raw weights. Rejection batches are filled with successful frames, skipping
scientifically failed frames without shortening the batch prematurely.

FI's full-alignment recovery has its own RANSAC engine with normalized weights
for inlier count, overlap, regularity, and error. The existing StarAlignment
RANSAC solver is not an equivalent implementation of this recovery branch;
`wbpp_fast_registration_gpu` implements the dedicated FI engine independently.
