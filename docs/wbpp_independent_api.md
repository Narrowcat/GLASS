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
python -m glass.agent_cli wbpp-independent-run --request C:/astro/request.json
python -m glass.agent_cli status --out C:/astro/results/job-001
```

The CLI prints one JSON result on stdout. `--request -` reads JSON from stdin.
The same request is accepted by Python without initializing CUDA in the caller:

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
  "options": {
    "tile_rows": 32,
    "timeout_seconds": 7200
  }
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

Timeouts terminate the worker and retain the last progress snapshot. A missing
CUDA component, a failed fit, an undefined metric, or unsupported scientific
branch is not substituted with an old resident-engine approximation or a CPU
pixel algorithm.

Invalid native-style measurement descriptors and geometrically unmatchable
targets are recorded as per-frame failures. A scientific failure when building
the composite LN reference falls back to the best reference frame, as WBPP does.
Unsupported settings and CUDA faults remain job failures. StarAlignment also
matches and resamples its reference as a target; it is not replaced by a copy.

## Current scope

- One monochrome Light PRE/POST field; raw unsigned 16-bit primary-HDU FITS.
- Ordinary ImageIntegration, FastIntegration and Drizzle; PSF-flux and multiscale
  LN; all 11 interpolation modes and triangle/rigid/distortion registration.
  Plate solving and automatic cropping remain unsupported and explicitly disabled.
- Masters have 3–4096 frames; Auto includes native small-sample Percentile.
  Four combinations and all exposed WBPP rejection choices are supported;
  LinearFit requires at least five. Exposure matching,
  no-double-bias logic and group overrides are resolved before processing.
- No-calibration input, overscan, dark optimization, LPS, explicit CC templates,
  all five native weight methods, frame filters/formulas, manual references and
  stage-only/master-only jobs are supported. Ordinary II/Drizzle require at least
  three Light frames; FI accepts one. Raw CFA/RGB, custom grouping keywords,
  already-master input and XISF remain outside the raw profile.
- Both automation backends disable GUI auto-FI selection; use explicit POST FI
  controls. The 150-frame GUI auto-switch is not an exposed orchestration option.
  `maxStars` retains 0–262144; distortion uses effective 0 and spline limit 4000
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
