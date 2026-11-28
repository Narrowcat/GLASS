# Independent CUDA calibration masters

`glass.engine.wbpp_masters` constructs monochrome master bias, dark and flat
images from normalized Float32 frame stacks. It does not launch PixInsight,
load native intermediates, or substitute a CPU implementation when CUDA is
unavailable. Grouping, metadata matching and file decoding are caller concerns.

```python
from glass.engine.wbpp_masters import build_master, build_masters, MasterConfig

result = build_masters(
    bias_frames=bias_stack,       # np.float32, [frames, height, width]
    dark_frames=light_dark_stack,
    flat_frames=flat_stack,
)
master_bias = result["bias"].pixels
master_dark = result["dark"].pixels
master_flat = result["flat"].pixels

# The dark supplied here must match the flats, as determined by the planner.
flat_result = build_master(
    flat_stack, frame_type="flat", master_dark=matched_flat_dark,
    config=MasterConfig(rejection="auto"),
)
```

The arrays must contain finite samples in `[0,1]`; this is checked on CUDA.
Integer samples are not implicitly normalized. `build_masters` uses its own
generated bias for each flat unless `flat_dark` is supplied. That supplied flat
dark replaces the bias in this unoptimized branch. The light-dark stack is
never silently used to calibrate flats.

## Supported execution and parameter boundary

The extended primitive supports 1–4096 frames per group, unit weights, and
`average`, `median`, `minimum`, and `maximum` combination. Statistical rejection
requires at least three frames, as does the WBPP workflow. The existing single
frame/no-rejection primitive remains available outside that workflow.
Linear-fit rejection specifically requires at least five input frames; native
ImageIntegration rejects smaller groups before processing.

The installed WBPP 3.1.2 GUI lists Percentile, Winsorized Sigma, Linear Fit,
Generalized ESD, RCR and Auto. Their independent API names are `percentile`,
`winsorized`, `linear_fit`, `gesd`, `rcr`, and `auto`. `none` remains supported;
`sigma` exposes the native process's additional Sigma branch, which is not in
the current WBPP GUI menu. Auto selects Percentile at N≤6, Winsorized at
N=7–14, and at N≥15 selects Winsorized for bias/dark or ESD for flat.

| Controls | Defaults | Range |
|---|---|---|
| `percentile_low`, `percentile_high` | .2, .1 | [0,1] |
| `sigma_low`, `sigma_high` | 4, 3 | [0,10] |
| `linear_fit_low`, `linear_fit_high` | 5, 3.5 | [0,10] |
| `esd_outliers_fraction`, `esd_alpha` | .3, .05 | [0,1] |
| `rcr_limit` | .1 | [0,1] |
| `winsorization_cutoff` | 5 | [1,100], WBPP fixes 5 |
| `large_scale_rejection` | false | flat high side only |
| `large_scale_layers`, `large_scale_growth` | 2, 2 | integers [1,6], [1,20] |

`validate_master_config(config, frame_type, count)` checks parameters without
loading CUDA and returns the resolved rejection method. Rejection algorithms
and large-scale support use the shared independent CUDA integration kernels.
Expansion validation is recorded separately from the accepted a3 evidence below.

Overscan, pedestal metadata, dark optimization and cosmetic correction belong
to the separate calibration stage. Pass its individually calibrated, cropped
flat images with `precalibrated=True`; this forbids additional bias/dark inputs
and prevents duplicate subtraction. The caller must ensure uniform post-crop
geometry. Raw CFA flat samples remain a monochrome mosaic for integration;
WBPP's `camera-white-balance` setting is an input-decoder hint, not an additional
ImageIntegration normalization operation.

### Sequential input and bounded workspace

`build_master` accepts a Float32 stack, a sequence of individual Float32 arrays,
or a sequence of normalized Float32 `.npy` paths. Paths are memory mapped; the
implementation never creates a host stack. Noncontiguous input arrays may be
copied to contiguous storage. Each frame's global location is computed on CUDA
before a second tiled pass performs normalization, rejection and combination.
The shared scratch target is 128 MiB, independent of input population; this
does not include full-image master/location-estimation buffers and outputs.
The 4096-frame limit is an explicit implementation bound, not a WBPP limit.

For flat large-scale rejection, `work_dir` selects the scratch directory.
Frame masks are written to a temporary disk-backed array, expanded one full
plane at a time on CUDA, then read during a second combination pass. Host code
copies masks without making rejection decisions. The temporary array is closed
and removed on success or exception. Filesystem capacity and the time needed
for large populations remain caller resource considerations.

Large-scale rejection introduces a native arithmetic boundary: the initial
rejection pass uses Float32 normalized samples, while the later map-driven
output pass keeps normalized samples in Float64 through combination (including
median and empty-population fallback). The ordinary one-pass path retains its
Float32 sample buffer. This distinction follows the official historical
[MapIntegrationEngine implementation](https://gitlab.com/pixinsight/PCL/-/blob/03b86b51a6628d1459fc3e9b49faa065c491eca0/src/modules/processes/ImageIntegration/MapIntegrationEngine.cpp)
and the current native oracle. Applying the ordinary Float32 boundary to the
map pass produces 3,549 one-ULP differences in the 66,563-pixel flat fixture;
retaining double products removes every difference while preserving identical
rejection maps. With `rejection="none"`, the native process ignores the stored
large-scale checkbox; this implementation likewise uses the ordinary path.

```python
result = build_master(
    calibrated_flat_npy_paths, frame_type="flat", precalibrated=True,
    config=MasterConfig(combination="median", rejection="linear_fit"),
    work_dir="C:/wbpp-work",
)
```

## Scientific order and arithmetic

The installed WBPP 3.1.2 source `BPP-FrameGroup.js` (`rejectionFromSmart`) and
`BPP-Processing.js` (`doIntegrate`) define the baseline controls. The actual
native benchmark log `wbpp/logs/20261008132740.log` records 20 frames in each
group and the matching parameter values.

1. Bias and dark combine their raw normalized samples without subtracting a
   bias from the dark. Their output/rejection normalization is disabled.
2. Each flat is independently calibrated with the supplied matching masters
   through the already validated CUDA ImageCalibration primitive. This branch
   uses dark factor one and zero input/output pedestal. Each calibrated frame
   is truncated to `[0,1]` before its location is estimated.
3. Each flat's location is a median excluding samples at/below `1/65535` or
   at/above `1-1/65535`. CUDA compaction, sorting, and a double even-population
   median produce the location. No CPU image estimate is injected.
4. Output `Multiplicative` and rejection `EqualizeFluxes` each use the ratio
   `location[0]/location[i]`. Each normalized sample is rounded to Float32
   before rejection and average combination. The two normalization purposes
   are retained in the result audit; no second multiplication is applied.
5. Winsorized rejection starts with the Rousseeuw–Croux Sn scale, iterates
   1.5-sigma Winsorization with 1.134 correction, applies cutoff only on the
   first rejection pass, and repeats clipping. ESD uses the independently
   significant candidate rule verified for ImageIntegration 1706. Both tails
   are enabled. ESD distribution constants depend only on frame count and
   configuration and may be computed on the CPU; image statistics, candidate
   decisions and rejected counts are computed on CUDA.
   ImageIntegration's even-population initial median adds the two Float32
   central samples in Float32 before promotion. This differs from the generic
   PCL helper's double-array median. A real dark pixel at the 3-sigma boundary
   changes rejection if that addition is performed in double; an explicit
   arithmetic regression preserves the native decision.
6. Average accumulates retained Float32 samples in double with unit weights.
   Median adds its two central Float32 samples before multiplying by .5;
   minimum and maximum select from the retained normalized samples. The
   result is rounded to Float32 and truncated to `[0,1]`. Range rejection and
   pedestal subtraction during integration are disabled. If all samples are
   rejected, the normalized population median is used. There is no final
   unit-median normalization of the master flat.

`MasterResult` returns pixels, integer low/high rejection counts, coverage,
flat locations and normalization ratios, and an execution audit. Dividing a
rejection count by the input count and rounding to Float32 produces the native
rejection-map representation. Input arrays are not modified.

## Validation evidence

The expansion production module
`c6770c20e7c5d6e7952856c8e19998aed7436a98fd07f7d7ce669222d4384a85`
passed **178 master tests with zero skips**. Independent production API results
match **95 successful native cases bitwise**, with **1,722,443** values read
from native Float32 output/rejection arrays and maximum ULP zero. Another
140,806 zero rejection counts are checked for no-rejection branches where
native does not emit a map. The remaining native case intentionally rejects
Linear Fit with three frames; the independent preflight preserves that error.

The acceptance report is
`C:/wbpp195_benchmark_20261008/expansion_v2/masters/comparison.json`.
It contains per-case comparisons and exact PYD, configuration and normalized
input hashes. All four combination modes, all seven API rejection modes,
populations 3/6/20/65/129, multiple flat large-scale layers/growth settings,
and the map-driven combination variants are included. Tests additionally cover
4096-frame combination, a tile boundary and final short tile, per-frame NPY
input without host stacking, pre-calibrated flats, default/streamed median
threshold regressions, and disk-scratch cleanup on failure.

Earlier expansion failures are retained in `pre_fix_findings.json`. A single
RCR pixel exposed a Gaussian-quantile arithmetic difference in the shared
robust rejection implementation. Large-scale cases exposed the double-buffer
boundary documented above. Both were corrected in the implementation; no
comparison tolerance was widened. Native processes were used only to create
development oracles, never invoked by master construction.

The accepted a3 baseline had 55 passing master tests, with the optional CUDA module
and local oracle data present. The suite includes validation before allocation,
no-fallback behavior, flat-dark isolation, populations through 64, zero and
constant samples, per-flat calibration ordering, and native bitwise checks.

Development-only native oracle directory:
`C:/wbpp195_benchmark_20261008/native_probes/independent_masters_v1`.
Its config and input hashes reproduce 20 × 32 × 32 bias/dark/flat stacks, with
zeros, saturated values, outliers and constant populations. CUDA outputs for
the complete bias → flat calibration → flat master chain are bitwise equal
to native outputs. Both rejection maps are bitwise equal for bias, dark and
flat; an additional no-rejection flat case confirms the Float32 normalization
boundary (using double normalized samples instead differs by one ULP at 69
pixels). Existing independent native WSC/ESD probes with 3, 8, 15 and 50 frames
also match every output and rejection-map pixel.

The full real-input validation is recorded in
`C:/wbpp195_benchmark_20261008/independent_masters_full_v2/comparison.json`.
All 20 bias, 20 dark and 20 flat raw FITS files have source hashes and conversion
records. Every frame has 9600 × 6422 pixels. The generated bias, dark and flat
each match all **61,651,200** native pixels bitwise, as do all six rejection
maps: **554,860,800** compared pixel values, zero differences and maximum ULP
zero. The flat uses the independently generated bias. Native files are opened
only after CUDA construction for comparison, never as calibration inputs.

The initial full run exposed a single real dark sigma-boundary difference;
correcting the Float32 initial-median addition removed it. A separate native
256-pixel grid varying that pixel's median and outlier by adjacent Float32
values also matches exactly. Its evidence is
`native_probes/independent_masters_median_v1`. The superseded full v1 report is
preserved, including that failure; v2 is the corrected acceptance report.

The final v2 `master_bias.npy`, `master_dark.npy`, and `master_flat.npy` are
independently generated artifacts suitable for subsequent stage diagnostics.
Nonisolated host-call times were 2.248, 2.259 and 2.314 seconds, respectively,
including CUDA upload/download and excluding the previous FITS decoding and
normalization. These timings are not an isolated performance comparison or a
whole-pipeline benchmark.

These are stage-level numerical checks for the stated settings, not complete
WBPP compatibility or independent end-to-end light-stack certification.

## Native module integration

The new module files are `cpp/cuda/wbpp_masters_kernels.cu`,
`cpp/src/wbpp_masters_bindings.cpp`, and `cpp/include/wbpp_masters.hpp`.
The root extension registers `glass_wbpp_register_masters(pybind11::module_&)`,
which exports `masters_build` / `cuda_masters` for the accepted bounded path
and `masters_build_streamed` / `cuda_masters_extended` for the tiled path. CUDA
uses the existing `glass_wbpp_calibrate` device-input primitive for flat
calibration; all subsequent buffers and statistics remain on the device until
the final result/audit is returned.
