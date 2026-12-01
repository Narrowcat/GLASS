# Independent CUDA WBPP local API (experimental)

The a4 source profile extends the preserved `0.2.0a3` baseline with independently
implemented CUDA stages and the same API version `"1"`. Its runtime
does not start PixInsight, import a WBPP measurement cache, read native drizzle
matrices, or load native XNML models. It remains **experimental** and reports
`wbpp_equivalence: "not_certified"`. A successful job means the requested supported
operations executed; it does not certify every WBPP GUI branch or every pixel.
The preserved `0.2.0a2` native-assisted bundle is a separate profile and does not
include this implementation. See `wbpp_independent_release.md` for the actual
packaged artifact, hashes and isolated-install evidence; source capabilities do
not imply that an older installed bundle contains them.

## Calling from another project

Discover the accepted request before generating one:

```powershell
python -m glass.agent_cli wbpp-independent-schema
python -m glass.agent_cli wbpp-independent-preflight --request C:/astro/request.json
python -m glass.agent_cli wbpp-independent-run --request C:/astro/request.json
python -m glass.agent_cli status --out C:/astro/results/job-001
python -m glass.agent_cli job-event --out C:/astro/results/job-001 --event-id 1
python -m glass.agent_cli wbpp-independent-products --out C:/astro/results/job-001 --export-fits
python -m glass.agent_cli wbpp-independent-products --out C:/astro/results/job-001 --export-final-fits
```

The CLI prints one JSON result on stdout. `--request -` reads JSON from stdin.
The same request is accepted by Python without initializing CUDA in the caller.

```python
from glass.api import run_wbpp_independent_job, wbpp_independent_job_schema

schema = wbpp_independent_job_schema()
result = run_wbpp_independent_job(request)
assert result["status"] == "succeeded", result.get("error")
```

Example for one raw monochrome field:

```json
{
  "api_version": "1",
  "input_root": "C:/astro/raw",
  "output_dir": "C:/astro/results/job-001",
  "wbpp_parameters": {
    "fitsCoordinateConvention": 1,
    "pixelInterpolation": 4,
    "autocrop": false,
    "platesolve": false,
    "minWeight": 0
  },
  "options": {"tile_rows": 32}
}
```

The explicit `minWeight: 0` is a request choice, not WBPP's default of `0.05`.
`pixelInterpolation: 4` selects Lanczos-3; native enums 0–10, including Auto=10,
are supported. Auto uses its native kernel-selection rule. Paths must be
absolute and disjoint. Output must be absent or empty and is
reserved exclusively for the job. Use a physical SSD for inputs and outputs.

`options.device_cache_bytes` caps the current master-group or ImageIntegration
input VRAM cache (including reference integrations). `options.host_cache_bytes`
caps ImageIntegration's RAM fallback cache. Omit them or use `null` for automatic
budgeting; `0` disables that cache layer. These are
transport controls, not WBPP numerical parameters. CUDA workspace and safety
headroom are reserved before admitting a device cache. RAM fallback caches a
fixed subset within physical-memory headroom; remaining files use bounded
stripe reads. Cache lifetimes end with their integration call. Final integration
therefore caches its selected registered images, not original raw inputs;
Drizzle can subsequently load the distinct pre-registration source it needs.

`wbpp_parameters` retains native WBPP names. `group_overrides` uses the same
PRE selector/native calibration names as the native-assisted profile, including
`ccData.highSigma` and `lightOutputPedestalLimit`. Independent POST controls use
`selector.mode=2`; omission means PRE mode 1. Unknown fields and
unsupported values are rejected rather than ignored or approximated.

For explicit FI, add this entry to `group_overrides`:

```json
{
  "selector": {"image_type": 4, "mode": 2},
  "parameters": {
    "fastIntegrationData.enabled": true,
    "fastIntegrationData.manuallyChanged": true,
    "fastIntegrationData.saveRegisteredImages": false,
    "fastIntegrationData.weightingScheme": 0
  }
}
```

Add `drizzleData.enabled: true` to the POST parameters for Drizzle, with optional
`fast`, `scale`, `dropShrink`, `function` and `gridSize` under the same dotted
prefix. FI's own alignment can produce Drizzle data even with global
`imageRegistration=false`. Ordinary Drizzle requires ordinary registration;
the combination of active ordinary Drizzle and registration disabled is rejected
before processing. With `integrate=false`, Drizzle is explicitly skipped.

`decisions` transports interactive frame selections and manual/reused reference
bindings; `process_templates` supplies explicit CosmeticCorrection configurations.
These optional objects default to empty, preserving the example above. Consult
[the input contract](wbpp_independent_contract.md) for their exact shapes.

## Preflight, cancellation and products

`wbpp-independent-preflight` and `preflight_wbpp_independent_job(request)` resolve
the same input manifest, PRE and POST groups, Master bindings, process templates,
reference bindings, and effective stages used by the raw or staged run. The output
directory is untouched. A valid request returns `status: planned`. An invalid
request returns its first rejection code and message. Star detection, scientific
fits, device admission and image processing occur during the run.

The run call blocks until its worker exits. A controller can launch the CLI
as a separate local process and poll `status`. To cancel, read the current
`job_id` and call `wbpp-independent-cancel --out <output> --job-id <job_id>`
or `cancel_wbpp_independent_job(output, job_id)`. The matching UUID guards
the running job. A repeated request has the same effect. The worker honors
it at the next checked stage or progress boundary, releases its resources
and reports `cancelled`. An operation already in progress can finish its
current kernel or write first. Poll for the terminal status, particularly
when a request races the last completed boundary. Global FrameStore jobs
report the final cache and pinned allocation counters in `cancellation_cleanup`
when the worker initialized its store.

`wbpp-independent-products` lists committed images generated in the job's
output directory by product key, path, format and dimensions. The response
includes the primary key, the registration reference when available, and
published stage, checkpoint and measurement receipts. An imported image
retains its producer ownership. Use the producer's output to list those images.

`--export-fits` exports the primary product. `--export-fits <key>` selects a
Float32 or Float64 plane or RGB cube in the catalogue. `--export-final-fits`
exports completed Light Masters, Drizzle images, separated channels, RGB
combinations, and calibration Masters. The reply lists their keys in
`final_products`, the FITS locations in `products`, and any per-product failures
in `export_errors`. Existing `rgb_fits` and `drizzle_rgb_fits` files are reused
within their group or combination. Generated FITS files preserve sample bits,
include checksums, and appear under `fits_products`. Concurrent calls reuse the
same export. The PixInsight panel handles WCS separately through its host solver.

## Explicit frame metadata and batches

Use `processing.frames` to submit an ordered list of image paths with stable
`source_id` values. An optional per-row `metadata` can set `image_type` to
`bias`, `dark`, `flat` or `light`, set the `filter`, set a positive symmetric
`binning` value, and set `exposure_s`. The raw FITS bytes and headers stay
available as provenance. Geometry, raw format, sample encoding and CFA phase
are verified independently of those classifications.

Discover the batch request with `wbpp-independent-schema --kind batch`.
`processing.mode: "batch"` takes an ordered `groups` array of
`{"id": "...", "request": { ... }}`. Each child uses the ordinary request
contract with its output set by the batch to `groups/<id>`. Explicit
`shared_master_inputs` supply already-built Master artifacts to raw and
calibration children. Individual child role bindings take precedence. An
optional `reference_image` binds the same manual registration reference to
raw and calibrated POST children.

The batch preflights every child and runs the groups in the supplied order.
The parent snapshot shows each child status, output directory and job ID
when available. A run with both successful and failed groups reports
`partial`. Completed groups keep their results when another group fails or
the parent is cancelled. Run `wbpp-independent-products --out <batch>` for
the group list and add `--group <id>` for a child's catalogue or FITS export.
Automatic keyword grouping, shared raw Master construction and automatic
selection of one reference across the batch belong to `multi_group`.

`processing.mode: "multi_group"` plans PRE and POST groups from one collection
of frames. It builds matching calibration Masters once and can bind detected
FITS or XISF Masters. It supports PRE and POST keywords, automatic or manual
shared reference choices, automatic FastIntegration, AutoCrop, and RGB
combination. The PixInsight panel uses this mode and exports finished products
with one catalogue call.

## Stopping and continuing

An explicit `processing.stop_after` keeps the requested upstream stages and
their selection thresholds. For example, `stop_after: "registration"`
allows the request to keep `integrate: true` so the selection stage uses
the same settings as a complete run.

| Boundary | Request | Result and continuation |
| --- | --- | --- |
| Calibration | `mode: "calibrate_only"`, explicit field/channel identity | `stage_manifest.json` feeds one or more compatible producers to `post_calibrated`. |
| Frame selection | `stop_after: "frame_selection"` in raw or calibrated POST | `measurement_receipt.json` contains measurements, ordered IDs, accepted IDs and exclusions. Submit interactive selections as `decisions.frame_selection.accepted_source_ids`. |
| Registration | `stop_after: "registration"` in raw or calibrated POST with ordinary registration enabled | `registered_manifest.json` feeds `post_registered`. Geometry and selected frames come from the producer. |
| LocalNormalization | `stop_after: "local_normalization"` in raw, calibrated or registered POST with LN enabled | `ln_manifest.json` feeds `post_normalized`. The consumer uses the saved coefficient arrays with the aligned Float32 frames. |

Ordinary global jobs with only registration or only LN as their final stage
also emit the corresponding manifest. The existing `decisions` fields hold
manual LN and registration references, and the existing `process_templates`
object holds explicit CosmeticCorrection parameters. Reading a PixInsight
process icon is a caller responsibility. For measurements before an interactive
selection, keep `frameSelectionInteractive` off in the preview request.
The selection receipt reports the decision and measurements. It does not
serve as a reusable pixel checkpoint or an imported measurement cache.

To continue, pass the producer manifest `path` and `sha256` in
`processing.producer_manifests`. A registration or LN continuation uses one
completed producer and keeps its frame order. The consumer output is disjoint
from producer artifacts. An LN boundary reached after resuming registration
retains a verified link to the original registered planes. Keep the producer
directories until downstream runs finish. Set `options.hash_inputs: true`
at production and consumption boundaries if image payload digests are required.
The saved LN coefficient checksums are always verified. A registered producer
must retain the measurement used by automatic LN reference selection, or the
caller can supply an explicit LN reference. FI and Drizzle require their own
inputs and are unavailable on these two continuation modes.

A manual reference can identify a retained frame by source ID, original input
path or checkpoint path. The paths identify the same frame. A calibrated
continuation binds that identity to its current processing pixels, including
the green guide for CFA. The original file can already be archived. A path
that identifies multiple retained frames requires an explicit source ID.
An external CFA registration reference must be a monochrome guide plane.

## Execution and evidence

The worker constructs Bias/Dark/Flat masters, then calibrates Light frames with
the configured overscan, dark optimization, built-in IC cosmetic correction and
pedestal behavior. Optional LPS runs after calibration, followed by a separate
CosmeticCorrection template when selected. IC metadata inheritance is retained
across those stages; SS measurements and frame selection follow. No-master input
uses independent no-IC SS and final registered-image weight measurements.

Ordinary processing performs reference selection, catalog registration/warp,
optional LN reference/model construction and ImageIntegration. An FI group skips
ordinary SA/LN, then uses its separate alignment/weighting/normalization/batch
integration path when `integrate=true`. Its ordinary SA/LN remain skipped with
`integrate=false`; global LN can still require measurements, as in WBPP.

Composite LN reference integration has **AdditiveWithScaling** output
normalization and local rejection normalization. With LN enabled, final ordinary
integration uses local normalization; with LN disabled it uses AdditiveWithScaling
and native pedestal subtraction. Candidate and final LN processes have separate reference
states; reference-self frames are estimated normally, not replaced by identity.

`job.json` is an atomic, lightweight progress snapshot. New jobs declare
`progress_schema_version: 2`. Its `stages` array retains the complete event order,
with `event_id` (1-based), `stage`, `status` and `time`; `stage_event_counts`
counts events by status, including repeated running/succeeded/failed events.
Large event details are written **once** as compact JSON under
`progress_details/00000001.json`, then referenced by `detail_path` relative to
the output directory, `detail_bytes` and `detail_sha256`. Each sidecar contains
the former event `detail` value directly. Failed events also retain a bounded
inline error summary. An event is published only after its sidecar is complete.

The CLI `status` command and Python `inspect_job` return the lightweight history
and never load all audit sidecars. For a selected event, explicitly request:

```python
from glass.api import inspect_job, read_job_event_detail

job = inspect_job("C:/astro/results/job-001")
event = next(e for e in job["stages"] if "detail_path" in e)
detail = read_job_event_detail(job["output_dir"], event)
# A 1-based event_id is also accepted. The reader verifies size/hash and
# supports older jobs whose events still contain inline "detail".
```

API version `"1"`, request fields, terminal statuses and the scientific `result`
remain unchanged. Clients that previously accessed `event["detail"]` should use
the explicit helper or read the referenced JSON file. The state writer caches
only lightweight event text and does not retain old audit payloads. Status
updates still replace one complete metadata snapshot atomically; they no longer
rewrite the accumulated scientific audit data on every frame. Individual large
details still have a one-time serialization/write cost, and Windows file-lock
retries can take longer than a normal millisecond-scale metadata update.

A small local CPU/filesystem check (20 state writes per history size, 10 new
events containing 256 integer audit values) measured:

| Existing events | Median state write | Median new event + sidecar | Final snapshot size |
| --- | --- | --- | --- |
| 200 | 0.546 ms | 1.081 ms | 65,852 bytes |
| 400 | 0.670 ms | 1.153 ms | 128,452 bytes |

These are synthetic status measurements, not whole-job speedups. The largest
observed new-event latency was 46.976 ms in the 200-event run (1.501 ms in the
400-event run); filesystem scheduling and first-use costs remain visible.
Tests also count audit visits: 200/400 new events process exactly 200/400 new
payloads, with no traversal of old heavy details during later status updates.

The common `glass.api.result_schema()` accepts the profile's output path map:
ordinary/FI integration uses `pixels` and its available coverage/rejection products;
Drizzle additionally provides `drizzle_pixels` and `drizzle_weights`. Read
`primary_output` to select the final image (`drizzle_pixels` when Drizzle ran,
otherwise `pixels`). Rejection maps can be disabled. FI optionally returns
`registered_images`; ordinary integration products remain separate from Drizzle.
Master-only and stage-only requests can succeed with an empty `outputs` map:
use `masters`, `frames`, `ln_models` and `last_requested_stage` as applicable.
`engine.log` captures worker output. Numerical products use NPY; self-generated
LN coefficients use NPZ plus JSON metadata. Artifact paths, dimensions, dtypes
and SHA-256 hashes are recorded where produced. Input byte hashes, sizes and
modification timestamps are saved in `prepared_request.json`; changed inputs
fail processing. The backend event also identifies the loaded CUDA binary by
SHA-256. Load NumPy files with
`allow_pickle=False`.

The PixInsight panel requests `options.checkpoint_policy: "final"`. The CLI
keeps its existing default. Final mode retains completed Masters and terminal
calibration or registration results. `localNormalizationGenerateImages` retains
successful normalized images, and `fastIntegrationData.saveRegisteredImages`
retains the FastIntegration registered outputs. Those per-frame images remain
available through the relevant `--group` catalogue.

Timeouts terminate the worker and retain the last progress snapshot. A missing
CUDA component, a failed fit, an undefined metric, or unsupported scientific
branch is not substituted with an old resident-engine approximation or a CPU
pixel algorithm.

Invalid native-style measurement descriptors and geometrically unmatchable
targets are recorded as per-frame failures. A scientific failure when building
the composite LN reference falls back to the best reference frame, as WBPP does.
Unsupported settings and CUDA faults remain job failures. StarAlignment also
matches and resamples its reference as a target; it is not replaced by a copy.

## Bayer CFA jobs

For Bayer input in an independent job, add a `processing.cfa` object.

```json
{"processing": {"cfa": {"pattern": "auto", "output": "both"}}}
```

`auto` reads the Bayer pattern from FITS keywords or XISF metadata. The
effective phase accounts for Bayer offsets, FITS row order, and the overscan
crop origin. The methods are `bilinear`, `vng`, and `superpixel`. In
`multi_group`, FastIntegration, CFA Drizzle, and camera white balance are
available. White balance uses valid `WB_R`, `WB_G`, and `WB_B` metadata.

The global scheduler calibrates the sensor mosaic and recovers the color
planes. Green drives quality selection and registration. Ordinary integration
uses the same final source order for red, green, and blue, including Drizzle.
Red and blue keep their own valid weights even when these fall below the green
selection threshold. If a channel's weights cannot be measured, it uses
green's relative weights for the retained frames and records the fallback.

`output` accepts `rgb`, `channels` or `both`. The combined NPY and FITS products
have three planes in RGB order. `color_channels` contains the individual
products and their audit data. Stage-only requests expose separately retained
planes for each frame. The calibrated handoff saves the Float32 sensor mosaic
and the effective Bayer phase. The registered and LN handoffs save the three
planes in the same reference geometry. The consumer explicitly enables CFA
and uses the producer phase.

## Current scope

- The legacy raw profile uses one Light PRE/POST group per child and top-down
  unsigned 16-bit single-primary-HDU FITS. Bayer color is opt-in.
- `multi_group` accepts mono, Bayer, and tagged RGB primary FITS with UInt16,
  Float32, or Float64 samples. RGB FITS use `COLORSPC=RGB` or `CTYPE3=RGB`.
  XISF accepts UInt8, UInt16, UInt32, Float32, or Float64 mono and RGB images,
  including uncompressed, zlib, LZ4, LZ4HC, and Zstandard data with optional byte
  shuffling. RGB lights can bind compatible mono or planar RGB Masters. RGB
  calibration inputs are supplied as integrated Masters.
- Ordinary ImageIntegration and Drizzle, PSF-flux and multiscale LN, and all 11
  interpolation modes with triangle/rigid/distortion registration. Explicit
  FastIntegration runs through the legacy raw scheduler for the legacy profile.
  `multi_group` also supports AutoCrop and requests host plate solving through
  the PixInsight panel. Arbitrary WBPP pipeline hooks are outside the contract.
- Masters have 3–4096 frames. Auto includes native small-sample Percentile.
  Four combinations and all exposed WBPP rejection choices are supported.
  LinearFit requires at least five. Exposure matching,
  no-double-bias logic and group overrides are resolved before processing.
- No-calibration input, overscan, dark optimization, LPS, explicit CC templates,
  all five native weight methods, frame filters/formulas, manual references and
  stage-only/master-only jobs are supported. Ordinary II/Drizzle require at least
  three Light frames. FI accepts one.
- Automatic FI in `multi_group` starts at 150 Light frames per POST group.
  Explicit manual choices take precedence. `maxStars` retains 0–262144.
  Distortion uses effective 0 and spline limit 4000
  while retaining requested values in the audit. Drizzle's stored gridSize has
  native effective value 16. The schema is authoritative for supported controls.
- The preserved a3 development acceptance corpus uses 20 bias, 20 dark, 20 flat and 24
  light frames, each 2048 square. Against PI 1.9.5 build 1706 / WBPP 3.1.2,
  `comparison_gpu_v3.json` records exact agreement for masters and their rejection
  maps, all calibrated/registered frames and homographies, all 240 checked
  measurement descriptors, 8 reference-candidate LN models, the composite LN
  reference, 24 final LN models, and the integration and rejection maps. No
  intensity fitting, alignment, border exclusion or tolerance is used by this
  whole-pipeline comparison. Its explicit settings include `minWeight: 0`;
  it does not validate every new a4 whole-job combination.
- FI evidence covers five recorded cases and 67 successfully integrated frames,
  including weighting and global recovery. Independent FI uses deterministic
  input-order predecessors; native parallel readers may reorder them and change
  numerical results. Ordered native evidence is not a guarantee for arbitrary
  native asynchronous schedules. See `expansion_v2/fast/delivery.json`.
- Multiscale LN's shared19 seven-case report is exact within its recorded scope.
  The diffuse case took **1090.887 seconds** (about 18 minutes); GPU execution
  does not imply faster processing. See
  `expansion_v2/ln/multiscale_analysis/shared19_acceptance.json`.
- Those corpora establish their tested scopes; they do not establish all input
  geometries, all GUI branches or performance acceleration. The bundled release
  evidence also identifies the exact installed binary and its fresh raw job.
  Component documents describe their additional full-size and synthetic tests.
