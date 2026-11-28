# GLASS local agent API v1

GLASS 0.2.0a2 supplies a versioned JSON command line and a Python API for local
automation. Run the engine with the Python installation containing GLASS and its
optional native CUDA wheel. A caller in another environment can use subprocess.

The release additionally supplies `wbpp-run`, a native-assisted WBPP
profile requiring installed PixInsight and the separate WBPP CUDA extension.
The [0.2.0a2 offline delivery](wbpp_agent_release.md) passed isolated installed
validation, including a complete native-assisted job with custom pedestal.
The earlier 0.2.0a1 bundle remains a separate artifact. Select the endpoint
explicitly; its dependency and output contracts differ from the original API.

| Purpose | JSON CLI | Python API | Contract |
| --- | --- | --- | --- |
| Raw FITS through native WBPP preparation and CUDA final integration | `wbpp-run` | `run_wbpp_job()` | [Native-assisted WBPP](wbpp_native_assisted.md) |
| Supplied numerical inputs or prepared native XISF/XNML | `wbpp-stage` | `run_wbpp_stage()` | [Executable stages](wbpp_executable_stages.md) |
| Resolve the audited stage graph without executing it | `wbpp-workflow` | `plan_wbpp_workflow()` | Planning only, `execution:false` |
| Existing independent resident/CPU pipeline | `run` | `run_job()` | `mono-fits-v1`, described below |

The original `run` input profile is `mono-fits-v1`: one light group with 2–512
two-dimensional monochrome FITS frames and matching bias, dark and flat frames.
Headers must identify frame type, exposure and grouping metadata. Small sensor
temperature variations are allowed when all lights share the same matched
calibration masters and otherwise compatible acquisition settings. CFA/RGB, XISF,
multiple light groups and source-DQ sidecars are rejected by this interface.
Split separate filter/exposure groups into separate requests. The broader
experimental `glass` CLI remains available separately.

## Native-assisted WBPP quick start

Use PixInsight **1.9.5 build 1706 / WBPP 3.1.2**, GLASS 0.2.0a2 and
the `_glass_wbpp_native` CUDA extension. Native calibration, measurement,
registration and LN estimation remain native operations. CUDA executes final
XNML application, local rejection normalization, GESD and weighted averaging;
host I/O, validation and some output policies remain on CPU. Results report
`standalone:false` and `wbpp_equivalence:"not_certified"`.

```powershell
python -m glass.agent_cli wbpp-run-schema
python -m glass.agent_cli wbpp-stage-schema
python -m glass.agent_cli wbpp-run --request wbpp-request.json
python -m glass.agent_cli status --out C:/astro/results/wbpp-job-001
```

`wbpp-request.json`:

```json
{
  "api_version": "1",
  "input_root": "C:/astro/input/M38-H",
  "output_dir": "C:/astro/results/wbpp-job-001",
  "wbpp_parameters": {
    "rejection_4": 8,
    "ESD_Outliers_4": 0.3,
    "ESD_Significance_4": 0.05,
    "minWeight": 0.05
  },
  "options": {"tile_rows": 32, "timeout_seconds": 7200}
}
```

The command fixes its profile/backend; `backend` and `profile` are not accepted
request fields. Explicit native ESD is `rejection_4=8`, requiring at least
three prepared active frames. Default Auto (`999`) is admitted only when the
actual native group has at least fifteen and resolves to ESD. The profile
rejects conflicting or unsupported controls, mismatched native versions,
CFA/RGB, FastIntegration and drizzle. Output must be new and disjoint from
input. Missing native dependencies or CUDA produces an error, not a fallback.

`wbpp-run-schema` now returns strict Draft 2020-12 JSON Schema. Its top-level
`group_overrides` property carries native PRE-group calibration settings;
`group_parameters_catalog` describes their exact names and constraints.
Use `lightOutputPedestalMode`, `lightOutputPedestal`,
`lightOutputPedestalLimit`, `ccData.enabled`, `ccData.highSigma`,
`optimizeMasterDark`, `forceNoDark`/`forceNoFlat` and `overrideDark`/`overrideFlat`
there, separately from global `wbpp_parameters`. Each entry has `selector`,
`parameters` and optional `expected_matches` (default one). Selectors match
exact native group values and require `image_type` (flat=3, light=4); referenced
dark groups use type 2. Missing/ambiguous matches, overlapping writes and
incompatible references fail. The global `pedestal` parameter describes a
weight-formula term, not calibration pedestal. See the
[group examples and executed-control evidence](wbpp_native_assisted.md#per-group-calibration-settings).

Python uses `glass.api.run_wbpp_job(request)` and `glass.api.wbpp_job_schema()`.
On success, each group is in `job["result"]["outputs"]`; its master path is
`group["stage_result"]["replay"]["outputs"]["master"]["path"]`.
`glass.api.inspect_job(output_dir)` reads the root job snapshot and adds current
CUDA row progress when available from `integration_000/products/progress.json`.
There is a timeout and Ctrl+C
cleanup, but no separate cancel command or automatic resume. See the
[full request, output and lifecycle contract](wbpp_native_assisted.md).
The shared timeout accepts `(0,604800]` seconds and includes availability/input
preflight, native preparation and all CUDA groups.

To repeat only final integration, pass an exported `prepared_group_000.json`
to `wbpp-stage` with `stage:"prepared_integration"`. This endpoint does not
launch PixInsight; it verifies native XISF/XNML identities and full-precision
PSF weights. See the [prepared request example](wbpp_executable_stages.md#integrate-prepared-native-data).

For single-model `ln_apply`, optional `parameters.arithmetic` selects `pcl_xy`
(default) or native-observed `imageintegration`; `parameters.output_dtype`
selects `float64` (default) or `float32`. The strict mode matches native
Float32 tie/FMA behavior; prepared integration uses it automatically.

The nine-frame crop master and both rejection maps each match all 4,194,304
native pixels bit for bit. The corrected full replay of 193 original native
prepared frames now matches all 61,651,200 Float32 pixels in each master/low/high
image, including edges, without fitting: `full_prepared_replay_v3_comparison.json`.
The old 82/32/50 differences are resolved by the native Student-t stopping rule.
Strict LN and compiled-PCL threshold comparisons provide separate numerical
evidence. A fresh 260-source-file API job also succeeded with 193 active frames;
comparison to native final integration on those fresh intermediates also matches
every bit of all three full-resolution images. See [scoped validation evidence](wbpp_native_assisted.md#evidence-and-present-limits)
and preserve returned limitations in external AI/project reports.

## Install and inspect the original resident profile

Install the core wheel in Python 3.11 or newer. The supplied native wheel is
specifically for **Windows x64 / CPython 3.12**. Use Python 3.12 for that wheel.

```powershell
python -m pip install "glass_stack-0.2.0a1-py3-none-any.whl[report]"
python -m pip install glass_cuda_native-0.2.0a1-cp312-cp312-win_amd64.whl
python -m glass.agent_cli capabilities
python -m glass.agent_cli schema
python -m glass.agent_cli schema --kind result
```

The `glass-agent` console command is equivalent to `python -m glass.agent_cli`.
The CUDA wheel needs a compatible NVIDIA driver; callers do not build CUDA or
install a toolkit. The core wheel alone supports the CPU baseline. Always check
`capabilities.backends.cuda` on the destination machine.

## Original resident request

Write a UTF-8 `request.json` (a UTF-8 BOM is accepted):

```json
{
  "api_version": "1",
  "input_root": "C:/astro/input/M38-H",
  "output_dir": "C:/astro/results/M38-H-job-001",
  "backend": "cuda",
  "options": {
    "local_normalization": true,
    "rejection": "winsorized_sigma",
    "vram_budget_gb": 70,
    "timeout_seconds": 1800
  }
}
```

`output_dir` must be new and disjoint from `input_root`. The engine reads source
images without modifying them. Relative paths resolve against the caller's
working directory, including when the request comes from a file elsewhere.
Prefer absolute paths in agent requests. CUDA is the default and never silently
changes to CPU; use `"backend": "cpu"` explicitly for the CPU baseline.

Options are bounded by the request schema; unknown keys are rejected. The API
uses uniform integration weights, Lanczos3 interpolation, a 0.05 normalized flat
floor, and the accepted full-frame native staging path. CUDA uses resident
triangle similarity registration; CPU uses the existing star-registration
baseline. The two routes are not asserted to be identical for arbitrary data.
For winsorized stacks above 64 lights, the profile explicitly applies the
accepted `rejection_max_fraction=0.015` coverage-preserving guard. Smaller
stacks retain the engine's 0.5 guard. The generated processing plan records it.
Experimental `GLASS_*` environment overrides are removed in the child process.
CUDA device-selection environment variables such as `CUDA_VISIBLE_DEVICES`
remain caller-controlled.

The resident route needs enough free GPU memory for its admitted stack. A budget
is a limit, not a promise that a dataset fits. Native memory admission can reject
large jobs. Process one GPU job at a time unless capacity has been measured.

## Original resident JSON CLI

```powershell
python -m glass.agent_cli run --request request.json
python -m glass.agent_cli status --out C:/astro/results/M38-H-job-001
```

Use `--request -` to read JSON from stdin. Normal command responses, including
argument errors, are exactly one JSON object on stdout. `--help` prints ordinary
usage text. Engine diagnostics go to `output_dir/engine.log`. The job snapshot
is atomically written to `output_dir/job.json`; scientific artifacts are in
`output_dir/run/`.

The command blocks until completion. To monitor it, start it with `Popen` and
poll `status` from another process. Set `timeout_seconds` in the request so the
supervisor can kill and reap the native child on expiry. Do not kill the
supervisor directly: abrupt OS termination can leave its last snapshot at
`running` and the child alive. Automatic crash recovery/resume and cancellation
from another process are outside v1; retry into a new output directory.

| Exit code | Meaning |
| --- | --- |
| 0 | Query succeeded, or processing `succeeded` |
| 2 | Request/arguments/status lookup rejected before processing |
| 3 | Processing failed; inspect `error` and `log_path` |
| 4 | Processing timed out; native child stopped |
| 130 | Caller interrupted; native child stopped |

`status` returns a terminal job's corresponding exit code. A running snapshot
returns 0; it is not processing success. Always inspect the JSON `status`.

A successful job contains:

```json
{
  "api_version": "1",
  "status": "succeeded",
  "job_id": "...",
  "log_path": "C:/astro/results/M38-H-job-001/engine.log",
  "result": {
    "outputs": [{
      "filter": "H",
      "actual_backend": "cuda_resident_stack",
      "files": {"master": "...fits", "coverage_map": "...fits", "dq_map": "...fits"}
    }],
    "checks": {"pipeline_contract": {"passed": true, "path": "...json"}},
    "warnings": [],
    "wbpp_equivalence": "not_certified"
  },
  "error": null
}
```

Success requires a completed integration stage, real output files, all required
maps, a passed pipeline contract, and passed StackEngine/resident-result
contracts when present. Mere scan/report completion cannot return success.
`files` also includes weight and low/high rejection maps; CPU may include a
variance map. Read paths from the response instead of deriving filenames.

`frame_counts` gives input counts. Positive/zero integration-weight counts are
reported when the engine records them, otherwise null. `frame_count` alone must
not be interpreted as the number of accepted frames. Preserve warnings in the
calling project's report.

Stable error codes include `invalid_request`, `unsupported_api_version`,
`input_not_found`, `overlapping_paths`, `output_exists`, `cuda_unavailable`,
`unsupported_input`, `invalid_input`, `no_light_frames`, `missing_calibration`,
`plan_not_executable`, `admission_blocked`, `pipeline_failed`, `engine_crashed`,
`incomplete_output`, `contract_failed`, `backend_mismatch`, `timeout`, and `execution_error`.

## Original resident Python API

For a project using another Python environment, copy `call_glass.py` from the
bundle and pass `--glass-python <bundle>/runtime/Scripts/python.exe`, `--input`,
and a new `--out` directory. It uses stdin JSON and a subprocess argument list,
so paths with spaces require no shell command construction.

```python
from glass.api import GlassAPIError, capabilities, inspect_job, run_job

try:
    job = run_job({
        "api_version": "1",
        "input_root": "C:/astro/input/M38-H",
        "output_dir": "C:/astro/results/M38-H-job-002",
        "backend": "cuda",
        "options": {"timeout_seconds": 1800},
    })
except GlassAPIError as error:
    print(error.code, str(error))  # rejected before processing
else:
    if job["status"] == "succeeded":
        master = job["result"]["outputs"][0]["files"]["master"]
    else:
        print(job["error"], job["log_path"])
```

Processing runs in a child using `sys.executable`; importing `glass.api` does
not initialize CUDA. The Python function returns processing failures as job
objects and raises `GlassAPIError` for preflight rejection. Run it in your own
thread/process when asynchronous behavior is needed. `inspect_job()` can be
used concurrently from another process.

## WBPP parameter and step audit interface

The new interface uses the installed **WBPP 3.1.2 / PixInsight 1.9.5** native
parameter names. It is available in the 0.2.0a2 release and source checkout;
the earlier 0.2.0a1 bundle is separate. The [shared catalog](wbpp_shared_parameters.md)
contains 197 audited automation fields, not every GUI/group-level control.
Representing or validating a WBPP parameter does not mean GLASS implements it.

```powershell
python -m glass.agent_cli wbpp-schema --target wbpp
python -m glass.agent_cli wbpp-schema --target glass
python -m glass.agent_cli wbpp-parameters --target wbpp --request native-parameters.json
python -m glass.agent_cli wbpp-audit --run C:/wbpp195_benchmark_20261008/glass_grouping_v2/run --log C:/wbpp195_benchmark_20261008/wbpp/logs/20261008132740.log --log C:/wbpp195_benchmark_20261008/wbpp/logs/20261008134030.log
```

`wbpp-parameters` accepts a native parameter object and returns validated data
and WBPP Runtime argument tokens; **it does not launch PixInsight**. For GLASS,
it returns exact supported overrides only. `wbpp-audit` reads existing artifacts
without modifying them and exits **3** for different/unverified steps, **2** for
invalid input. The current audit does not certify any numerical algorithm match.
It scopes comparisons to one mono group per log stage and preserves unmapped or
multi-group evidence instead of declaring it equivalent.

A processing request can include native names directly:

```json
{
  "api_version": "1",
  "input_root": "C:/astro/input/M38-H",
  "output_dir": "C:/astro/results/new-job",
  "backend": "cuda",
  "wbpp_parameters": {
    "localNormalization": false,
    "darkExposureTolerance": 10.0,
    "lightExposureTolerance": 2.0
  },
  "options": {"grouping_profile": "wbpp-3.1.2"}
}
```

The tolerance fields are in seconds and require explicit `wbpp-3.1.2` grouping.
Default `mono-fits-v1` grouping preserves the old exact-temperature behavior.
The new grouping profile fixes the supported single-sensor mono PRE case; it
does not select WBPP-equivalent calibration, LN or integration algorithms.
Conflicting old/new parameter aliases return `conflicting_parameters`.
`localNormalization=true` through the WBPP interface returns
`unsupported_parameter`: GLASS's legacy `options.local_normalization=true`
still denotes its independent mean/std implementation, not PI LN.

Python uses `glass.api.wbpp_parameter_schema`, `glass.api.audit_wbpp_steps`,
and the same `run_job` request. Every new job reports `execution_manifest_path`,
with actual calibration source IDs/counts, observed algorithms, evidence hashes,
and differences from the requested plan. Missing identities are reported as
unattributed, not assumed unused. Scalar registration model names may be refined
to backend implementation IDs in the observed record.

## Validation boundaries

This is an alpha integration release. CUDA processing and structured failures
are tested, but `succeeded` does not certify scientific equivalence to WBPP for
every dataset. See `agent_release_validation.md` for exact evidence. WBPP
comparison must align reference geometry, match brightness scale, and account
for common coverage before interpreting residuals. Cached-master benchmark
timings do not represent from-scratch processing.
