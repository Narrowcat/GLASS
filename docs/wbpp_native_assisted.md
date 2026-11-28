# Local WBPP preparation with CUDA final integration

`glass-agent wbpp-run` and `glass.api.run_wbpp_job()` implement profile
`wbpp-3.1.2-native-assisted-cuda`. They accept a raw monochrome FITS directory,
run installed PixInsight/WBPP through LN model generation, then run final LN
application, GESD rejection and weighted averaging through GLASS CUDA. The
versioned job response includes per-group outputs and provenance.

This route requires **PixInsight 1.9.5 build 1706 / WBPP 3.1.2**, a usable local
installation and its scripts, plus GLASS's `_glass_wbpp_native` CUDA extension
and a compatible NVIDIA device. Results explicitly carry `standalone:false`
and `wbpp_equivalence:"not_certified"`.

The implementation is available in the [0.2.0a2 offline delivery](wbpp_agent_release.md)
and this source checkout. The earlier 0.2.0a1 bundle is a separate artifact.
The prebuilt WBPP CUDA module targets Blackwell compute capability 12.0;
earlier GPU architectures require a compatible rebuild and validation.
Use the Python environment containing the updated core package and WBPP CUDA extension. Keep input and
output on a physical SSD for comparisons; tested artifacts use physical C:.

## Execution boundary

| Work | Executor |
| --- | --- |
| Grouping, masters, flat/light calibration, pedestal and pixel correction | Installed WBPP / PixInsight |
| Measurement, bad-frame screening, reference selection and registration | Installed WBPP / PixInsight |
| LN reference selection, pre-normalization/reference integration and full LN model estimation | Installed WBPP / PixInsight |
| Final XNML application, local rejection normalization, GESD and weighted averaging | GLASS CUDA |
| File I/O, validation/hashing, some zero/range policies, map counting and final global output range conversion | Host CPU |

The adapter constructs the normal native pipeline with integration intent
enabled, then defers final light integration. It preserves native bad-frame
screening and LN reference integration; setting `integrate=false` early would
change that workflow. Exported manifests record native operations and deferred
final operations.

The old `glass-agent run` / `glass.api.run_job()` keeps its resident pipeline
and `mono-fits-v1` profile. Selecting WBPP parameter names there does not select
this native-assisted route.

## Request and discovery

```powershell
python -m glass.agent_cli wbpp-run-schema
python -m glass.agent_cli wbpp-stage-schema
python -m glass.agent_cli wbpp-schema --target wbpp
```

Python exposes `glass.api.wbpp_job_schema()`. This is strict Draft 2020-12 JSON
Schema with unknown request/options/parameter fields rejected. Bounded
`wbpp_parameters` and `group_overrides` schemas are under `properties`;
`group_parameters_catalog` describes native group names, ranges and restrictions.
The broader shared WBPP catalog is not the executable contract. `schema` and
`schema --kind result` describe the original `run` profile; the native-assisted
output structure below differs.

Write `wbpp-request.json`:

```json
{
  "api_version": "1",
  "input_root": "C:/astro/input/M38-H",
  "output_dir": "C:/astro/results/M38-H-wbpp-001",
  "wbpp_parameters": {
    "rejection_4": 8,
    "ESD_Outliers_4": 0.3,
    "ESD_Significance_4": 0.05,
    "minWeight": 0.05
  },
  "options": {
    "tile_rows": 32,
    "timeout_seconds": 7200,
    "pixinsight_executable": "C:/Program Files/PixInsight/bin/PixInsight.exe",
    "wbpp_source_root": "C:/Program Files/PixInsight/src/scripts/BatchPreprocessing"
  }
}
```

```powershell
python -m glass.agent_cli wbpp-run --request wbpp-request.json
python -m glass.agent_cli status --out C:/astro/results/M38-H-wbpp-001
```

`--request -` reads stdin. Request files are UTF-8, with or without a BOM. Allowed
top-level fields are exactly `api_version`, `input_root`, `output_dir`,
`wbpp_parameters`, `group_overrides` and `options`. Do not add `profile` or `backend`: the command
selects this fixed profile and CUDA final backend. Output must be new and
disjoint from input. Paths resolve from the caller's working directory.

Inputs must scan completely as classified two-dimensional monochrome FITS
bias/dark/flat/light frames. Unreadable/unclassified files, XISF raw inputs,
CFA and multichannel inputs are rejected. Multiple active native monochrome
POST light groups are validated and integrated separately. This does not
represent every GUI control or camera mode.

The native bridge transports image paths in a JSON file list, avoiding one
command-line argument per image. It still checks the final Windows command
length and rejects oversized paths/parameter strings. This preserves the
large input-list route instead of imposing a small frame limit to work around
the operating system's command-line limit.

Options default to 32 tile rows, a 7200-second processing deadline and the two
Windows paths above. `tile_rows` accepts 1..256 and can be reduced for memory
limits. `timeout_seconds` accepts `(0,604800]`; its shared deadline includes the
CUDA availability probe and input validation, then native preparation and all
CUDA groups.

## Controls and fail-closed behavior

The request uses audited WBPP field names and forwards supported upstream
calibration, measurement, registration and LN settings to the installed native
implementation. Unknown fields and contradictory fixed controls produce
structured failures rather than silent approximation.

The profile fixes final Average combination, PSFSignal weighting, output Local
Normalization, Local Rejection Normalization, low-range rejection at zero,
low/high statistical rejection and rejection maps. It requires registration,
LN and subframe weighting. It disables final autocrop, plate-solving, RGB
recombination, large-scale light rejection, interactive steps and custom
pipeline scripts. FastIntegration and drizzle groups are rejected. It does
not update drizzle rejection metadata or reproduce the native final-master
MRS/SNR report and complete PixInsight keyword/history output.

`rejection_4` accepts native **ESD=8** or **Auto=999**. These are measured process
enums, not GUI menu positions. Explicit ESD requires at least three prepared
active inputs; Auto requires at least fifteen and verified native resolution
to ESD. Defaults are Auto, fraction .3, significance .05 and `minWeight=.05`.
Registration/LN failures can change the prepared count, so runtime validation
can reject a job that passed initial validation.

The same ESD/minWeight settings reach both phases because earlier screening
and LN reference construction depend on them. Native LN reference integration
retains WBPP's intermediate overrides, including `minWeight=0` for that
reference. Runtime checks verify exact native versions/enums, operation
success/order, deferred final integration, effective settings and active frame
identities. The CUDA stage requires matching uncompressed mono Float32 XISF
and valid XNML; weights are recomputed from exact XISF PSF properties. See
[prepared integration](wbpp_executable_stages.md#integrate-prepared-native-data).

## Per-group calibration settings

Calibration pedestal, automatic high-pixel correction and explicit dark/flat
assignment are native **PRE FrameGroup** properties. Pass them through the
top-level `group_overrides` array, separately from automation globals in
`wbpp_parameters`. The global field named `pedestal` belongs to the subframe
weight formula; it is not ImageCalibration's output pedestal.

Add this field to a `wbpp-run` request for one H light group and one H flat
group with 600-second light darks and 2.0625-second flat darks:

```json
{
  "group_overrides": [
    {
      "selector": {"image_type": 4, "filter": "H"},
      "expected_matches": 1,
      "parameters": {
        "lightOutputPedestalMode": 1,
        "lightOutputPedestalLimit": 0.002,
        "ccData.enabled": true,
        "ccData.highSigma": 6,
        "optimizeMasterDark": false,
        "overrideDark": {"image_type": 2, "exposure_s": 600},
        "overrideFlat": {"image_type": 3, "filter": "H"}
      }
    },
    {
      "selector": {"image_type": 3, "filter": "H"},
      "expected_matches": 1,
      "parameters": {
        "overrideDark": {"image_type": 2, "exposure_s": 2.0625},
        "optimizeMasterDark": false
      }
    }
  ]
}
```

Image types use native values: dark 2, flat 3, light 4. Override targets admit
flat/light PRE groups only. Selectors require `image_type` and can also specify
`group_id`, `filter`, `binning`, `exposure_s`, `width`, `height`, absolute
`source_path` or `has_master`. Matching uses exact native group values, including
exposure, rather than fuzzy tolerance; source paths normalize slash direction
and case. `expected_matches` defaults to one. Unexpected match counts fail;
select more precisely or explicitly state the intended count. Already-master
groups cannot be targets.

| Native parameter | Scope and accepted values |
| --- | --- |
| `lightOutputPedestalMode` | Lights: 0=Literal, 1=Auto. |
| `lightOutputPedestal` | Lights: integer 0..999 in 16-bit DN; used by Literal mode. |
| `lightOutputPedestalLimit` | Lights: Auto clipped-fraction limit 0..0.01; default .0001. |
| `ccData.enabled`, `ccData.highSigma` | Lights: Boolean automatic high-pixel correction and integer sigma 1..100. |
| `ccData.CCTemplate` | Lights: only the empty string; importing a named process icon is unsupported. |
| `optimizeMasterDark`, `forceNoDark` | Flats/lights: Boolean dark optimization and explicit dark disable. |
| `forceNoFlat` | Lights: Boolean flat disable. |
| `overrideDark`, `overrideFlat` | Native group selectors or null to clear an override; dark references use type 2, flat references type 3. |

Reference selectors must resolve to exactly one compatible PRE group with
matching binning/size; flat assignment also checks CFA status. Flat-dark is a
dark-group assignment to a flat PRE group, not a new image type. References
resolve to actual native FrameGroup objects. Overlapping writes and conflicting
disable/reference/optimization settings are rejected. `forceNoDark=true` also
disables optimization, following the native GUI dependency.

The manifest preserves requested, bound and applied values; the root job
records `group_override_verification`. Values are reapplied before pipeline
construction and checked against native snapshots after group rebuilds.
Independent crop probes also inspected actual ImageCalibration process fields:

- `native_probes/wbpp_group_overrides_v2`: literal **100 DN**, automatic
  correction disabled, and separate light/flat dark policies were applied.
- `native_probes/wbpp_group_overrides_v3`: Auto limit **.002**, automatic
  correction enabled at **sigma 6**, explicit **600 s** light dark, H flat and
  **2.0625 s** flat-dark assignment were verified. Native Float32 stores .002
  as `.0020000000949949026`. Its unoptimized flat-dark path omits the separate
  bias master, following WBPP's calibration policy. See
  `native_process_parameter_verification.json` in that directory.

Both directories are under `C:/wbpp195_benchmark_20261008`. These are executed
native settings, not only accepted JSON. Schema membership by itself is not
numerical equivalence evidence.

## Python and outputs

```python
from glass.api import GlassAPIError, inspect_job, run_wbpp_job, wbpp_job_schema

request = {
    "api_version": "1",
    "input_root": "C:/astro/input/M38-H",
    "output_dir": "C:/astro/results/M38-H-wbpp-002",
    "wbpp_parameters": {"rejection_4": 8, "minWeight": 0.05},
    "options": {"timeout_seconds": 7200},
}
try:
    job = run_wbpp_job(request)
except (GlassAPIError, ValueError) as exc:
    print(getattr(exc, "code", "invalid_request"), str(exc))
else:
    if job["status"] == "succeeded":
        for group in job["result"]["outputs"]:
            replay = group["stage_result"]["replay"]
            print(group["group_id"], replay["outputs"]["master"]["path"])
            print(replay["limitations"])
    else:
        print(job["error"], job["output_dir"])
```

Preflight rejection raises; processing failures return job objects. For
monitoring, run the blocking call in a caller-owned thread/process. A project
using another Python environment can call the CLI with an argument list and
JSON stdin without shell interpolation.

| Path relative to `output_dir` | Meaning |
| --- | --- |
| `job.json`, `request.json` | Atomic job state and normalized request/contract. |
| `input_manifest.json` | Original scan inventory. |
| `native/native_prepare.json` | Native versions, operations and actual groups. |
| `native/input_inventory.json`, `native/config.json`, `native/launch.json` | Input identities, effective controls, source/binary hashes and launch outcome. |
| `native/wbpp/logs/`, `native/bootstrap.log`, `native/stdout.txt`, `native/stderr.txt` | Native diagnostics. |
| `prepared_group_000.json` | Ordered source/XISF/XNML/PSF-weight manifest. |
| `integration_000/engine.log`, `integration_000/result.json` | Numerical-stage diagnostics and result. |
| `integration_000/products/progress.json`, `integration_000/products/replay_result.json` | Tile progress and replay provenance. |
| `integration_000/products/master.fits` | Final master. |
| `integration_000/products/{coverage,rejection_low,rejection_high}.fits` | Accepted counts and rejection fractions. |

Group suffixes increment for later groups. Read paths from returned objects
rather than deriving filenames. Preserve `effective_controls`, hashes,
limitations and equivalence fields in downstream reports.

## Monitoring and failure

Poll `glass-agent status --out ...` or `glass.api.inspect_job(output_dir)` from
another process. The root snapshot reports `phase:"native_prepare"`,
`"validate_prepared"`, `"cuda_integration"` or `"complete"`, plus
current/completed groups and completed output entries. During CUDA processing,
`inspect_job` adds best-effort `progress` with phase, completed/total rows,
input/active frame counts and elapsed time from the current group's progress
file. The underlying file is `integration_000/products/progress.json`.

Commands return one JSON object on stdout, with separate logs. Exit codes are
0 for success/query/running snapshots, 2 for rejected requests, 3 for processing
failure, 4 for timeout and 130 for an interrupted current caller. A later
`status` query of a cancelled snapshot currently exits 3. Inspect JSON `status`
instead of treating a zero exit as proof of completed processing.

Timeout terminates/reaps the active native process or numerical child and
records `timed_out`. Ctrl+C records `cancelled` on the parent job and unwinds
the active child. There is no separate cross-process cancel command, automatic
resume or recovery from abrupt supervisor termination. Keep the supervisor
alive for its cleanup handlers; retry into a fresh output directory.

Useful errors include `native_dependency_missing`, `cuda_unavailable`,
`unsupported_parameter`, `unsupported_prepared_frame_count`,
`prepared_contract_mismatch`, `native_preparation_failed`,
`incomplete_native_output`, `cuda_integration_failed` and `timeout`, plus common
path/request errors. Missing WBPP CUDA never selects CPU or the legacy engine.

## Evidence and present limits

The API completed a nine-light, 2048-by-2048 end-to-end crop job in **23.219 s**,
including native preparation and CUDA final integration. Evidence is under
`C:/wbpp195_benchmark_20261008/hybrid_api_crop_v1/`; `job.json` reports
`succeeded`, and the replay records nine active inputs. A subsequent native
comparison confirms the crop master and both rejection maps are each identical
for all **4,194,304 Float32 pixels**; see
`native_probes/hybrid_api_crop_final_v1/gpu_comparison.json`. This is one full
crop comparison, not a from-scratch full-resolution speedup benchmark.

Strict LN arithmetic now matches 61,651,200-sample native tests on constant
and real registered inputs, plus 327,680 strong negative-LN and 82,046 general
coefficient/bias/global samples. The earlier eleven-pixel negative-LN rejection
discrepancy has been resolved by arithmetic ordering.

The corrected full replay of **193 original native-prepared frames** now
matches all **61,651,200 Float32 pixels in each of the master, low rejection
map and high rejection map**, with zero bit differences, no fitted transform
and no excluded edge region. Report:
`evidence/full_prepared_replay_v3_comparison.json`. The earlier v1 differences
(82 master, 32 low-map, 50 high-map pixels) were resolved by matching native
Student-t inverse-CDF stopping tolerance. The final threshold generator also
matches compiled PCL at every bit for 55,008 tested thresholds through 193
frames and 12,282 unique thresholds through 4096 frames at three alpha values.

A separate fresh-raw `wbpp-run` completed all **260 source files** (200 lights
and 20 each bias/dark/flat), yielding **193 active frames** at 9600-by-6422.
`hybrid_api_full_v1/job.json` reports **2325.422 s** total;
`native/launch.json` records **1805.078 s** native preparation, and the CUDA
prepared replay records **517.850 s**. Concurrent tests were active, so these
are observed execution times, not an isolated speedup claim. Independent native
final integration on these newly prepared inputs also matches all three output
images at every Float32 bit: **61,651,200 pixels per image, zero differences**.
Evidence: `evidence/hybrid_api_full_v1_comparison.json`. This is a separate
complete raw-input run, in addition to the original prepared-input replay above.

Read current replay limitations and the
[stage evidence](wbpp_executable_stages.md#monitoring-failure-and-validation-scope)
when reporting the scope of these results.

Calibration, measurement, registration and LN estimation in this profile run
in the installed native implementation. Independent CPU references and CUDA
kernels support parity work; their presence does not make this an independent
all-GPU WBPP implementation.
