# Independent CUDA final integration

`glass.engine.wbpp_final_integration.integrate_gpu` accepts independent registered
monochrome Float32 arrays or NPY paths, a matching list of `WBPPNormalizationData`
coefficient models, and raw measured PSF signal weights. It never loads native
XISF measurement properties or XNML files, and never launches PixInsight.

```python
from glass.engine.wbpp_final_integration import integrate_gpu

result = integrate_gpu(
    registered_npy_paths, independent_ln_models, measured_psf_signal_weights,
    source_ids=source_ids,
    output_dir="C:/run/independent_final",  # a new directory
    wbpp_parameters={"ESD_Outliers_4": .3, "ESD_Significance_4": .05, "minWeight": 0},
    tile_rows=32,
)
```

The returned `FinalIntegrationResult` contains `pixels`, UInt32 `coverage`,
Float32 `rejection_low` and `rejection_high`, `audit`, and output file paths.
With `output_dir` these are NPY memory maps and an accompanying `result.json`.
Without it, results are in-memory arrays. A `None` model explicitly means identity
normalization; it does not request model estimation. This is useful when all
planes have already been normalized by an independent preliminary stage.

The input profile remains normalized monochrome Float32. Ordinary integration
implements Average, Median, Minimum and Maximum, local or global normalization,
the six WBPP rejection choices including Auto, and native global range handling.
The original a3 Average/LN path remains a separate default execution path.
Unknown controls fail.
At least three positive-weight frames must remain after `minWeight` filtering.
`wbpp_parameters["rejection"]` explicitly selects `"gesd"` (the default),
`"none"`, `"percentile"`, `"winsorized"`, `"sigma"`, `"linear_fit"`, `"rcr"`,
or `"auto"`. Sigma is an additional native automation algorithm. Native light-frame Auto
uses PercentileClip through 6 supplied successful group inputs,
WinsorizedSigmaClip through 14, and GESD thereafter, before ImageIntegration
applies `minWeight`. Thus a three-frame preliminary LN reference uses Percentile,
even when the eventual large light stack uses GESD. `percentileLow_4`,
`percentileHigh_4`, `sigmaLow_4`, and `sigmaHigh_4` preserve WBPP control meanings;
Winsorization cutoff is the native fixed default 5. Shared device rejection
supports up to 4096 frames with caller-owned bounded tile workspaces.
Linear Fit requires at least five supplied files before weight filtering;
pixels with fewer eligible samples retain the native early-exit behavior.
`none` disables statistical rejection while retaining range-low and zero
policies. Unsupported algorithms fail explicitly.
This API does not certify the provenance or fidelity of a caller's supplied
models or measured weights; those upstream stages retain their own evidence.

## Expanded ordinary integration interface

`normalization="additive_with_scaling"` selects WBPP's no-LN light path:
whole-frame CUDA median/two-sided BWMV statistics, AdditiveWithScaling output,
and Scale rejection normalization. `normalization="none"` explicitly disables
both normalizations for lower-level composition and development oracles.
`pedestals_dn16` contains one nonnegative original pedestal scalar in DN16 per
input. The lower-level `pedestals` alternative accepts normalized sample units;
the two arguments are mutually exclusive. `subtract_pedestals=True` subtracts these on CUDA
after reading/clipping and before range rejection. It is forbidden with LN.
Use original DN16 values for native equivalence: CUDA evaluates normalized
pedestals by multiplying the reciprocal of 65535, and corrects locations with
`fma(-DN16, 1/65535, original_median)`. Supplying an already rounded normalized
pedestal cannot reproduce that fused operation at all Double boundaries.

`weight_mode` accepts `PSFSignalWeight`, `PSFSNR`, `PSFScaleSNR`, `SNREstimate`,
`CSVWeightsFile`, or `DontCare`. The third positional argument always contains
the corresponding independently measured raw weights, despite its compatible
legacy name `psf_signal_weights`. The engine does not substitute SS weights for
registered-image II measurements. Non-Average combinations ignore weighting
and minWeight unless Drizzle products are requested. DontCare retains accepted
zero normalized samples in its mean; weighted means skip these values.
Weight normalization and minWeight selection run on CUDA. Current native II
uses `raw_weight * (1 / maximum_raw_weight)`; dividing each raw weight by the
maximum separately can differ by one Double ULP. Drizzle weights divide these
already-normalized weights by the first selected normalized weight.

Additional `wbpp_parameters` are `combination` (`average`, `median`, `minimum`,
`maximum`), `linearFitLow_4`, `linearFitHigh_4`, `rcrLimit_4`, `clipLow`, `clipHigh`,
`generateRejectionMaps`, `evaluateSNR`, and native-style `largeScaleClipLow/High`,
`largeScaleClipLow/HighProtectedLayers`, `largeScaleClipLow/HighGrowth`.
ESD controls accept the closed interval [0,1]; fraction zero still tests one
candidate, and significance zero must not be interpreted as disabling rejection.
`validate_integration_parameters` performs pure validation without loading CUDA.

Large-scale rejection writes per-frame flags in a first tiled pass, expands each
full spatial side mask on CUDA, and combines again. This second pass retains
Float64 normalized samples and Float64 median addition, matching the distinct
native map-integration algorithm. Protected layers and growth are implemented
by the [shared multiscale rejection module](wbpp_large_scale_rejection.md).
The checkbox is ignored when statistical rejection is disabled, as in native II;
that case retains the ordinary Float32 normalization and combination path.

`return_rejection_masks=True` returns `rejection_masks` as UInt8 `[active_N,H,W]`
with statistical low/high bits 1/2 and range-low bit 4. It also returns
`normalization_statistics` as Float64 `[active_N,6]`: median, MAD low/high,
BWMV sigma low/high, valid count. `audit.active_frame_ids` defines row order;
`audit.normalized_weights` uses maximum normalization and `audit.drizzle_weights`
divides those already-normalized weights by the first weight. These products
feed the separate Drizzle component. A disabled map output returns `None` and
does not create its NPY artifact. Linear Fit can return a slope map.
`result.drizzle_metadata` contains `source_ids` in the same active row order and
Float64 vectors `locations`, `reference_locations`, `scales`, `pedestals`, and
`weights`. CUDA computes pedestal-corrected locations, mean two-sided BWMV scale
ratios and reference-relative weights. Pedestals are zero when subtraction is
disabled. These values can be passed directly to the separate Drizzle API;
callers must not recalculate ratios from raw weights or add pedestals back into
the locations. `audit.drizzle_metadata` is the JSON-compatible copy.

`evaluateSNR=True` evaluates the final rescaled master with the independent II
signal/noise profile and publishes full-precision native-named diagnostic
fields in `audit.diagnostics`. Pixel estimators and scalar reporting arithmetic
run on CUDA. Final location/BWMV statistics include zero and saturated output
samples; input normalization statistics use the separate strict 1-DN domain.
Current native legacy noise-reduction/SNR-increment fields are
unpopulated zeros; the API marks them as such, not as computed improvements.
FastIntegration and DrizzleIntegration are separate processes and are not
implemented by aliases to this ordinary integration entry point.

## Composite LN reference integration

`reference_mode=True` selects a separate output normalization:
`AdditiveWithScaling` for output and `LocalRejectionNormalization` for rejection.
The supplied LN field is therefore never used to compute output samples in this
mode. `minWeight=0` is required and pedestal subtraction is disabled, following
the final overrides in installed `BPP-Processing.js` and the audited workflow.

Before tiled rejection/integration, each full frame is uploaded separately to
CUDA to estimate its median, two-sided MAD and square roots of two-sided biweight
midvariance. The statistical domain strictly excludes both Float32 clipping
thresholds 1/65535 and 1−1/65535. If either side's MAD is negligible both use the
ordinary MAD. BWMV uses k=9, 16 interleaved accumulation lanes per image row,
balanced lane reduction and compensated row-order reduction. Scale is the
average of the two reference/target sigma ratios. Output samples preserve raw
zero, otherwise evaluate `(raw−target_median)*scale+reference_median` in Float64
and store Float32. The first selected image defines that reference normalization.
The GPU statistics pass uses additional full-frame sorting scratch (roughly
24 bytes per pixel at peak); it is separate from the 2 GiB integration tile
budget. A constant or otherwise insignificant BWMV scale fails explicitly.

The equations and split normalization are checked against installed PCL 1.9.5
headers and the historical [ImageIntegration file normalization contract](https://gitlab.com/pixinsight/PCL/-/blob/def4aea37a7b8214ae0a68645ff6d72192c8cfc6/src/modules/processes/ImageIntegration/IntegrationFile.h).
Historical code is explanatory evidence; current native oracle tests determine
the accepted numerical behavior. The development oracle is generated under
`native_probes/independent_additive_scale_v3`, not imported at runtime.
The current CUDA implementation matches every Float32 bit in its 3-frame and
20-frame no-rejection references and 20-frame GESD reference: 44,226 samples
across all seven native-produced master/rejection arrays. These probes use
equal weights to isolate normalization and rejection; they do not validate the
upstream PSF weight estimator. Detailed comparisons and pixel hashes are in
`C:/wbpp195_benchmark_20261008/native_probes/independent_additive_scale_v3/gpu_comparison.json`.

Composite-reference callers can catch `IntegrationDataError`, a subclass of
`FinalIntegrationError` with code `integration_data_failed`, to apply the native
best-frame fallback. It identifies insufficient positive/selected frames,
empty or unusable actual GPU reference statistics, and the native backend's
explicit data failures (nonfinite samples/normalization/output, insignificant
BWMV, or rejection nonconvergence). Unknown or unsupported controls, invalid
image/model shapes, malformed backend metadata, missing CUDA capabilities and
device/runtime failures remain fatal errors; they must not become reference
fallbacks. The six GPU-estimated statistics are validated as scalar metadata,
without scanning pixels or recomputing their estimators on the host.

## Device execution and numerical contract

The composite native binding retains a complete full-width row tile on CUDA and
reuses the verified LN, GESD and weighted-average device functions directly.
It does not call the host-array convenience wrappers that scan source pixels.

1. CUDA rejects nonfinite source pixels and clips Float32 input to [0,1].
2. CUDA evaluates LN with the existing ImageIntegration FMA order and rounds to
   Float32. An exact zero input stays zero, independently of its LN coefficients.
3. CUDA excludes zero raw inputs from rejection, shifts negative normalized
   values by the minimum of the whole row population, and evaluates GESD with
   Float32 critical values. Shifts affect rejection only.
4. CUDA excludes statistically accepted exact-zero normalized values from the
   weighted mean. Float64 sums follow input order. Positive tiny denominators
   remain valid. Statistically accepted all-zero output samples yield zero and
   zero coverage. If all samples were range/statistically rejected, the output
   instead uses the median of all output-normalized original samples (including
   raw zero sentinels), while coverage stays zero. Even median addition rounds
   at Float32 precision before halving, as in current native ImageIntegration.
5. CUDA counts low/high rejection maps using the active frame count; raw zeros
   contribute to the low map. Counts and output extrema are computed on CUDA.
6. CUDA applies the global range policy after every tile has supplied its extrema:
   Float32 subtraction followed by Float64 scale for a negative minimum,
   native Float32 scalar division for positive overflow, or constant clamping.
   The installed II binary implements positive division as Float32 reciprocal
   multiplication: complete groups of 16 use the x86 RCPPS estimate with one
   FMA Newton correction, and the final tail uses `RN32(1/maximum)`. Output-only
   tile boundaries are aligned to preserve that global tail. The negative-minimum
   branch remains a separate Float32 subtraction followed by Double scale
   multiplication, as defined by PCL's image rescale primitive.

Percentile and Winsorized device logic is shared with the independently audited
master rejection implementation; see [rejection evidence](wbpp_rejection.md).
The host performs validation of scalar/model metadata, file I/O, tile copies,
selection bookkeeping, and count-only ESD threshold generation. Weight
normalization, filtering predicates and pedestal conversion run on CUDA. No
source-image statistics, rejection decisions, normalization estimation or
output pixel transforms are evaluated on the CPU. The internal working budget
is 2 GiB plus model/threshold metadata and output arrays. Tiles always span the
full width so the rejection result is independent of `tile_rows`.

Each integration call now owns one CUDA workspace. Fixed LN coefficients,
weights and ESD tables upload once; tile buffers are reused across both
large-scale passes and the final partial tile. Scratch is allocated only for
algorithms that use it. Per-tile counters and masks are reset, and any tile
error invalidates and releases the workspace. The original stateless entry
point remains available. The audit exposes allocation, coefficient-upload and
tile-call counts; no workspace survives its integration call.

Tests cover independent synthetic models/weights, exact numerical reference
comparison, varying LN surfaces and tile invariance, clipping/zero policies,
tiny local denominators, nonfinite rejection and forbidden CPU statistics.
The final, expanded, robust rejection and large-scale rejection suites pass
**123 tests with no skips** on shared build18 (`bf2bd92f5eb68222...`). Its ordinary
integration acceptance report compares **58 native cases / 289,111 Float32
values** with no differing bits, plus **34 final diagnostic fields** exactly.
Four additional original-DN16 pedestal boundary cases compare **8,192 Float32
values**, including native range masks, with no differences. Current II's
incremental reader uses Double FMA before Float32 storage; the audited DLL
instruction is `vfnmadd231sd` at RVA `0x7f5ec`. A rounded pedestal subtraction
incorrectly turns the deliberately constructed tiny-positive samples into zero.
Finally, **120 Float64 values** from 24 actual native II-produced XDRZ files
match independent CUDA statistics and metadata assembly bit for bit.
The report and reproducible comparison scripts are in
`C:/wbpp195_benchmark_20261008/expansion_v2/integration/delivery.json`.
The full raw-input WBPP result still requires independent upstream-stage
validation; this component does not turn a native-assisted result into an
independent result by relabelling it.
