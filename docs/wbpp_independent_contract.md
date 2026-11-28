# Independent raw WBPP input contract

`glass.wbpp_independent_contract` provides `validate_request()`, `prepare_inputs()`
and `request_schema()` for WBPP 3.1.2 on PixInsight 1.9.5 build 1706. Preparation
reads FITS headers and resolves parameters/dependencies. It does not load CUDA,
invoke PixInsight, or create outputs. The profile remains **experimental /
not_certified**. Parameter acceptance does not certify numerical equivalence;
the runner separately checks component availability and numerical results.

```python
from glass.wbpp_independent_contract import prepare_inputs

prepared = prepare_inputs({
    "api_version": "1",
    "input_root": "C:/astro/raw",
    "output_dir": "C:/astro/result",
    "wbpp_parameters": {
        "autocrop": False, "platesolve": False,
        "fitsCoordinateConvention": 1, "pixelInterpolation": 4,
    },
    "group_overrides": [], "decisions": {}, "process_templates": {},
    "options": {"tile_rows": 32, "timeout_seconds": 86400},
})
```

Four controls require explicit values to avoid unsupported native defaults or
external preferences. FITS convention 1 is top-down. Interpolation preserves
native enums 0–10, including Lanczos3=4 and Auto=10; Auto uses its implemented
native selection rather than unconditional Lanczos3. Existing a3 requests remain
valid. New optional top-level objects default to empty. Input/output paths must
be absolute and disjoint; output must be absent or empty. Requests are not mutated.

## Prepared result

| Field | Meaning |
| --- | --- |
| `request` | Normalized native controls and explicit decisions |
| `manifest.frames` | FrameRecord metadata, stable source IDs and absolute paths |
| `groups` | PRE descriptors, native mode 1 |
| `light_groups` | Zero or one Light PRE descriptor; zero permits master-only jobs |
| `post_groups` | Zero or one derived Light POST descriptor, mode 2 |
| `calibration_jobs` | Flat and Light PRE descriptors |
| `resolved_group_overrides` | Concrete selector/parameter bindings |
| `execution_plan` | Stage booleans, IC inheritance decisions and references |
| `external_inputs` | Explicit reference and active CC master-dark `{role,path}` dependencies |
| `runtime_dependencies.pixinsight` | Always false |

PRE groups contain `id`, `image_type` (Bias=1, Dark=2, Flat=3, Light=4),
`group_type`, `filter`, scalar `binning`, `size={width,height}`,
`shape=[height,width]`, exposure, frame IDs, and source paths. `parameters` holds
native defaults plus resolved overrides. `calibration` binds master group IDs
or null. `calibration_required` is true when a master is selected or overscan
is enabled. Otherwise native IC is skipped, including its pedestal and built-in
cosmetic correction. `overscan` is the normalized process configuration;
`output_shape` is cropped for Flat/Light and raw for Bias/Dark, whose masters are
cropped during later IC preparation.

POST IDs are `<PRE id>:POST`, with `source_pre_group_ids=[<PRE id>]`.
Selectors default to PRE mode 1; POST overrides require `selector.mode=2`.
Calibration parameters cannot be written on POST groups. The expanded shared
catalog uses `target="independent"`; the native adapter's default PRE contract
is preserved. POST controls use native `fastIntegrationData.*` and
`drizzleData.*` names; ordinary ImageIntegration, FastIntegration and Drizzle are
available within the monochrome input scope.

`imageRegistration`, `localNormalization`, `integrate` and weighting switches
retain separate stage decisions. Master-only/stage-only jobs do not require
three Light frames; ordinary integration, Drizzle and the LPS reference do.
FastIntegration accepts one or more frames. Native measurement
dependencies include weights, automatic references, LN and frame selection.
Separate template CC and LPS are `cosmetic_correction` and
`linear_pattern_subtraction` stages. No-IC weighted final integration uses
independent registered-image measurement. All native weighting methods 0–4 are
accepted. No synthetic IC metadata is substituted for a skipped process.

`stages.integration` denotes any requested final integration. The separate
`image_integration` and `fast_integration` flags identify its implementation.
`registration` and `local_normalization` denote ordinary SA/LN only. FI skips
both ordinary stages whenever its group flag is enabled, including when
`integrate=false` prevents FI itself from running. Its local alignment executes
inside FI and does not require global `imageRegistration=true`.

Measurement follows `BPP-Pipeline.js:563–577`: global `localNormalization=true`
still requires measurements for FI groups, although their LN process is skipped.
Formula generation/frame selection remain independent, while bad-frame rejection
requires an ordinary integration group. `measurement_triggers` records these
dependencies. `native_engine.fastMode=false` is the WBPP entry-point setting;
it is not the POST group's FI flag.

Both external automation backends set `autoIntegrationMode=false`, preserving
existing requests. GUI automatic switching to FI at 150 frames is a separate,
currently unexposed orchestration option. Set the POST FI flag explicitly;
the profile does not claim to mirror every WBPP GUI default.

## Explicit decisions and templates

Interactive decisions use these optional shapes:

```json
{
  "decisions": {
    "frame_selection": {"accepted_source_ids": ["F000061", "F000062"]},
    "registration_reference": {"source_id": "F000061"},
    "ln_reference": {"source_ids": ["F000061", "F000062"]}
  }
}
```

Enable the corresponding interactive/manual/reuse controls. An empty accepted
list rejects all frames. Registration may instead use `path`, LN `paths`, with
absolute NPY/FITS files. Native `referenceImage` normalizes to the same binding;
conflicts fail. Reuse accepts `by_group:{groupId:{source_id|path,valid:true}}`
(plural keys for LN). `valid:false` does not create a stale file dependency.
PRE keys from older callers normalize to the corresponding POST ID; duplicate
PRE/POST bindings are rejected. `prepared.requested_decisions` retains the
original identifiers for audit, while executable decisions use POST scope.
`integration_weights.weights_by_source_id` is CSV-equivalent transport for
formula mode 4, not a new native mode.

Selection filters retain dotted `frameSelection.*` fields. The independent safe
expression parser validates formulas without arbitrary JavaScript execution.
Formula coefficients and stored `subframeWeightingPreset` labels are separate;
importing a label does not perform a GUI preset-change event. Global `pedestal`
is a weighting formula term, separate from calibration `lightOutputPedestal` DN.

`process_templates` maps IDs to
`{"process":"CosmeticCorrection","parameters":{native controls}}`.
Bind IDs through group `ccData.CCTemplate`; this disables built-in IC CC, as the
GUI does. Explicitly requesting both, unknown IDs and unused definitions fail.
IDs never mean arbitrary code or PI process icons. Template native Float32
thresholds, amount, CFA sampling, auto detection, master checks and defect-list
objects are validated by the component. An active template masterDarkPath is
hashed/read separately from the IC matched master. Dimensions must be at least
13. Nonsquare row defects follow the verified native transposed stencil;
only actual out-of-allocation native accesses are rejected with stable code
`native_cosmetic_undefined_geometry` instead of reproducing undefined memory reads.

## Calibration and master controls

Grouping follows audited no-keyword PRE rules: homogeneous camera/gain/offset,
known symmetric binning, separate Dark/Light exposure tolerances and deterministic
lexicographic input order. Light metadata must remain a single group under both
PRE and POST tolerances. Unsupported merging/splitting is never approximated.

Matching follows installed `BPP-CalibrationMatcher.js`:

1. Bias/Dark are integrated raw.
2. Flat with Bias accepts automatic Dark only at exposure difference <0.5 s.
3. Flat without Bias and Light use nearest Dark; ties preserve import order.
4. Explicit compatible Dark assignments bypass automatic exposure matching.
5. Bias is used without Dark, or with dark optimization; factor-one subtraction
   does not subtract raw Bias a second time.
6. Flat matching includes geometry, binning and filter; native force/override
   controls, pedestal and built-in cosmetic sigma remain group properties.

`MasterConfig(**group["master_config"])` accepts the prepared configuration.
Combinations are average/median/minimum/maximum; rejection is none, percentile,
sigma, Winsorized, LinearFit, ESD, RCR or Auto. Master populations are 3–4096;
LinearFit requires five. Auto selects Percentile through six, Winsorized at
7–14, then ESD for Flat; Bias/Dark retain Winsorized. Default sigma is 4/3.
Percentile/ESD/RCR ranges are [0,1], sigma/LinearFit [0,10]. ESD zero endpoints
use native critical values rather than disabling rejection. Flat large-scale
high rejection uses layers 1–6 and growth 1–20. Separately calibrated/cropped
Flats enter the builder as `precalibrated=True` to avoid subtracting twice.

Overscan preserves four ordered source/target regions and half-open crop bounds.
Dark optimization transports `darkOptimizationLow` and optimizeMasterDark.
LPS modes are columns=0, rows=1 and columns-then-rows=2, with limit 0–15; it
requires cropped dimensions >257 and an independent unregistered reference.
These parameters are transported to their independent components; numerical
validation remains attached to the implementation and tested configuration.

Final ImageIntegration accepts the same four combinations and native rejection
choices, including all associated percentile/sigma/LinearFit/ESD/RCR controls.
It supports optional rejection maps and separate high/low large-scale masks.
LN-off output uses native AdditiveWithScaling and pedestal subtraction, not an
identity LN model. Contract validation reuses the runner's parameter translator
and the final component's pure validator. Native WBPP fixes clipLow/clipHigh;
these lower-level process fields are not invented as new WBPP global controls.

## Distortion correction and Drizzle

`distortionCorrection=true` selects the independent PSF/catalog matching,
iterative distortion estimation, DDM/TPS grid and CUDA warp path. It preserves
the caller's maxStars/maxSplinePoints values while reproducing WBPP's actual
distortion assignments: effective maxStars=0 and maxSplinePoints=4000.
`execution_plan.parameter_effects` reports the requested and effective values.
When registration is disabled, distortion is stored but inactive and both
registration limits have no effective value.

Enable Drizzle with a POST override:

```json
{
  "selector": {"image_type": 4, "mode": 2},
  "parameters": {
    "drizzleData.enabled": true,
    "drizzleData.fast": true,
    "drizzleData.scale": 2,
    "drizzleData.dropShrink": 0.9,
    "drizzleData.function": 0,
    "drizzleData.gridSize": 16
  }
}
```

The effective stage is `enabled && integrate`. Ordinary Drizzle also requires
registration data: an ordinary group with `imageRegistration=false` is rejected
before processing because native execution would later fail without XDRZ data.
FI can generate its own equivalent data with global registration disabled, so
that combination is accepted. With `integrate=false`, the stored Drizzle flag
is retained and the plan reports `effective=false`, an `inactive_drizzle`
warning and an explicit skip reason. Active Drizzle
configuration is validated using the same pure translator as execution. Scale
is 1–4, kernels 0–8, and dropShrink is (0,1] and must remain positive as Float32.
The native GUI can store zero shrink, but executing it has undefined
normalization; only active requests with that value are rejected. GUI gridSize
4–100 remains stored, while native effective kernel grid size is always 16.
Both fast and slow kernels can combine with independent distortion models.

Drizzle consumes original calibrated source pixels, independent registration
geometry, active-frame ImageIntegration normalization metadata/rejection masks
and optional LN models, or FI's independently generated metadata/masks. It does
not require native XDRZ/XNML sidecars. The runner
returns `drizzle_pixels` and `drizzle_weights`, with `primary_output` selecting
the Drizzle image. Build19 whole-pipeline verification covers distortion with
LN and Drizzle; the separate build17 component evidence covers the 213-case
Drizzle corpus. The overall profile remains
experimental and not a claim of equivalence for arbitrary inputs.

## FastIntegration and multiscale LN

FI POST fields are `fastIntegrationData.enabled`, `manuallyChanged`,
`saveRegisteredImages`, and `weightingScheme` (0 equal, 1 PSF SNR, 2 resolution).
Its independent local tracking/global recovery, framework updates, FI-specific
PSF weights, normalization and batched Winsorized rejection are distinct from
ordinary SA/LN/II. The ordinary combination/rejection controls remain stored but
do not replace FI's process settings. Batch sizing follows native available-host-
memory arithmetic and is recorded by the runner. FI accepts 1–4096 initial raw
frames in this profile; adding Drizzle still requires at least three.

The FI evidence `expansion_v2/fast/delivery.json` covers five scientific cases
including equal weights, PSF SNR, resolution, global recovery and one failed
frame. The independent pipeline processes targets in input order with the
latest successful predecessor. Native automatic parallel file reads may change
that predecessor and numerical results; ordered native comparisons do not prove
equivalence with every asynchronous native schedule. The profile remains
experimental rather than promising universal bitwise equality or acceleration.

`localNormalizationMethod=1` selects the independent MultiscaleAnalysis method;
0 remains PSF flux. Shared-build19 acceptance is recorded in
`expansion_v2/ln/multiscale_analysis/shared19_acceptance.json`: all seven recorded
cases match, including native scientific failures. The large diffuse case took
**1090.887 seconds** (about 18 minutes) under the recorded test conditions.
This is an actual limitation, not a speed benchmark or a GPU speedup claim.
FI groups skip either LN method while retaining global measurement dependencies.

## Remaining bounded gates

Raw input remains mono uint16, one primary FITS HDU (`BITPIX=16`, `BZERO=32768`,
`BSCALE=1`). CFA tags, input pedestal, already-master inputs, XISF, RGB, extra
HDUs and custom grouping keywords are rejected. These are explicit input-scope
limits, not evidence that all scientific stages are complete.

The generated schema is authoritative. PSF Scale SNR + integration + LN
disabled is itself a native diagnostic error (`BPP-Diagnostic.js:487–492`), even
with the weighting checkbox disabled. No substitute scale is invented.
Diagnostic LN images, both LN methods, FI, triangle/rigid registration and all
11 interpolation choices have executable
components. Autocrop, plate solving, scripts and RGB recombination are rejected.

LN checks cropped geometry before science: requested min(shape)/grid in
[32,8192], min(shape)>=max(256,2*effective_scale), and <=2^31−1 pixels. Scale
conversion is shared with the estimator. Native UI ranges are grid 3–32, PSF
growth 0.5–4, stars 256–24576, SNR 0–1000, low clip 0–0.45 and high clip 0.5–1.
Registration maxStars preserves 0–262144; small legal caps may cause a reported
scientific matching failure. Stored maxSplinePoints accepts native GUI 1000–25000
but does not alter WBPP's hard-coded distortion-process assignment of 4000;
`execution_plan.parameter_effects` reports requested/effective values explicitly.
Contract tests check these boundaries, dependency
bindings, stage plans and pure validators without CUDA or PixInsight.

## Progress and audit transport

Request/API version remains `"1"`. New independent workers publish
`progress_schema_version=2`: `job.json.stages` keeps ordered, lightweight events
and `stage_event_counts` counts their statuses. Full event details are compact
JSON sidecars written once under the job's `progress_details` directory, with
relative `detail_path`, exact `detail_bytes` and SHA-256 in their event. No
previous job's data or audit is used as scientific input.

Status polling does not expand references. Use
`glass.api.read_job_event_detail(output_dir, event_or_1_based_id)` when a specific
audit is needed; it verifies the sidecar and also accepts legacy inline-detail
jobs. Terminal results and numerical artifacts retain their existing format.
See [the local API](wbpp_independent_api.md) for an example and the migration from
`event["detail"]`. Metadata and sidecars are atomically published; failed
serialization/storage cannot be reported as a successful update.
