# WBPP executable numerical stages

Baseline: PixInsight 1.9.5 build 1706 / WBPP 3.1.2. These endpoints run specified
numerical stages with supplied inputs and record their actual backends. For raw
frames through native preparation and CUDA final integration, use
[`wbpp-run`](wbpp_native_assisted.md). The original resident `glass-agent run`
pipeline remains a separate profile.

## Discover and call

```powershell
python -m glass.agent_cli wbpp-stage-schema
python -m glass.agent_cli wbpp-stage --request stage.json
python -m glass.agent_cli wbpp-workflow --request workflow.json
```

Python entry points are `glass.api.run_wbpp_stage(request)` and
`glass.api.plan_wbpp_workflow(request)`. `wbpp-stage-schema` describes the stage
names, accepted inputs, backends and parameters. `wbpp-workflow` only resolves
the stage graph: it returns `execution:false`; caller-declared capabilities
are not execution evidence.

Numerical requests run in a disposable child using the current Python
interpreter. The command returns one JSON object; diagnostics go to
`output_dir/engine.log`. The output directory must be new. Paths resolve from
the caller's working directory. `--request -` accepts stdin JSON; request files
are UTF-8, with or without a BOM.

| Stage | Inputs | Backends | Operation |
| --- | --- | --- | --- |
| `calibrate_flat` | `image.npy`; optional master bias/dark | CPU, CUDA | Calibrate an individual flat before master integration; explicit input/master/output pedestals. |
| `calibrate_light` | `image.npy`; optional master bias/dark/flat | CPU, CUDA | Master subtraction, robust flat scaling, literal/automatic pedestal, then truncation. |
| `ln_apply` | `image.npy`, `xnml` | CPU, CUDA | Apply supplied continuous B-spline, bias and global normalization data; do not estimate a model. |
| `gesd_rejection` | `stack.npy`; optional Boolean `valid_mask.npy` | CPU, CUDA | GESD rejection mask; range clipping is separate. |
| `integration` | `stack.npy`; optional `weights.npy`, Boolean `valid_mask.npy` | CPU, CUDA | Average/GESD with low-range rejection at zero and identity output/rejection normalization. |
| `prepared_integration` | Prepared weights/input `manifest.json` | CUDA | Stream native registered XISF, XNML and exact PSF weights through final integration. |

NPY inputs must be real numerical arrays without Python objects. Images use
`[height,width]`, stacks use `[frames,height,width]` or `[frames,pixels]`, and
weights use `[frames]`. The simple stack stages admit 2..512 frames. Prepared
integration admits 3..4096 input frames and requires at least three remaining
positive-weight inputs. Every request declares `sample_units:"normalized"`;
there is no guessed ADU conversion. Coordinates use top-down zero-based integer
pixel centers.

## Independent calibration (development after a2)

The calibration stages do not launch PixInsight. CUDA performs image subtraction,
flat order-statistic selection and scale reduction, divisor handling, automatic
pedestal selection and final clipping on the device. CPU is available explicitly
as the reference backend; a failed CUDA request never silently selects it.
The delivered a2 archive is unchanged and does not include these new stages.

```json
{
  "api_version": "1",
  "stage": "calibrate_light",
  "backend": "cuda",
  "sample_units": "normalized",
  "inputs": {
    "image": "C:/astro/light.npy",
    "master_dark": "C:/astro/master_dark.npy",
    "master_flat": "C:/astro/master_flat.npy"
  },
  "parameters": {
    "flat_scale_clipping_factor": 0.05,
    "output_pedestal_mode": "auto",
    "auto_pedestal_limit": 0.0001
  },
  "output_dir": "C:/astro/results/calibration-001"
}
```

Read `result.outputs.calibrated.path`. The returned audit includes the actual
pedestal, flat scale, divisor guard and clipping counts. All images must have
the same two-dimensional geometry. An unoptimized dark is used at factor 1;
an exposure-ratio substitute is not applied. Omit master bias when the supplied
raw master dark already includes it, unless explicitly calibrating that dark
with `calibrate_dark:true` and both masters present.

Pixel arrays use normalized units. Scalar `*_pedestal_dn` parameters use DN16
(65535 DN per unit); no FITS keyword is inferred from an NPY file. Resolve target
and master input pedestals separately. `calibrate_flat` accepts input, bias,
dark and literal output pedestal controls. `calibrate_light` additionally accepts
flat pedestal, flat scale clipping, and `output_pedestal_mode:"literal"|"auto"`.
The file API bounds automatic limits to `(0,0.01]` and rejects a simultaneously
requested nonzero literal output pedestal. Flat scale clipping must be in
`[0,0.25]`, matching the native process range. The scalar Python APIs are documented
in [calibration primitives](wbpp_calibration_parity.md).

These are individual stages: supplied master creation, cosmetic correction,
dark optimization, overscan, CFA, measurement, registration and LN estimation
are not performed here. The output records those limits explicitly. Implementing
these calibration kernels does not complete the independent end-to-end pipeline.

The full-size CUDA stage was compared with a separate native ImageCalibration
run using the same supplied masters: **61,651,200 / 61,651,200 Float32 bit patterns
equal**, zero maximum/RMS/ULP error, automatic pedestal 1 DN and identical clipping
counts. No borders or fitted transforms were applied. Report:
`C:/wbpp195_benchmark_20261008/evidence/independent_calibration_gpu_full_comparison_v2.json`.
The input conversion and native oracle configuration preserve source/parameter
provenance. This experiment disables cosmetic correction and signal/noise
measurement and does not test master creation.

## Apply an existing LN model

```json
{
  "api_version": "1",
  "stage": "ln_apply",
  "backend": "cuda",
  "sample_units": "normalized",
  "inputs": {
    "image": "C:/astro/registered_tile.npy",
    "xnml": "C:/astro/frame.xnml"
  },
  "parameters": {
    "origin": [4000, 3000],
    "channel": 0,
    "arithmetic": "imageintegration",
    "output_dtype": "float32"
  },
  "output_dir": "C:/astro/results/ln-tile-001",
  "timeout_seconds": 1800
}
```

`origin` is `(x,y)` within the model's full reference geometry; use `[0,0]` for
the full image. The result identifies the model source and effective scale and
reports `estimator_executed:false`. Read the normalized array from
`result["outputs"]["normalized"]["path"]`.

`arithmetic` accepts `pcl_xy` (default) or `imageintegration`; `output_dtype`
accepts `float64` (default) or `float32`. This example selects native
ImageIntegration's observed arithmetic order and Float32 sample storage.
`pcl_xy` preserves the generic PCL point-interpolation reference. Algebraically
equivalent formulas can round differently at Float32 ties: the strict path
reproduces observed coefficient construction, accumulation/FMA order and
global-coefficient composition. Both modes are available on CPU and CUDA;
results record the mode/dtype. Prepared integration selects ImageIntegration
arithmetic itself. See [LN arithmetic evidence](wbpp_local_normalization_parity.md).

The simple `integration` endpoint takes native names `ESD_Outliers_4`,
`ESD_Significance_4` and `minWeight`; `gesd_rejection` takes the first two only.
Both ESD parameters must be strictly between zero and one. Unknown parameters
are rejected. Simple integration uses identity normalization and returns NaN
for a pixel without accepted samples. It does not represent every final
ImageIntegration policy. More detailed normalization injection is available in
the [numerical Python API](wbpp_integration_parity.md).

## Integrate prepared native data

This stage consumes `prepared_group_000.json` produced by `wbpp-run`, or an
equivalent validated manifest. It does not start PixInsight. Keep every
referenced registered XISF and XNML available during execution.

```json
{
  "api_version": "1",
  "stage": "prepared_integration",
  "backend": "cuda",
  "sample_units": "normalized",
  "inputs": {"manifest": "C:/astro/results/native-job/prepared_group_000.json"},
  "parameters": {
    "ESD_Outliers_4": 0.3,
    "ESD_Significance_4": 0.05,
    "minWeight": 0.05
  },
  "options": {"tile_rows": 32},
  "output_dir": "C:/astro/results/reintegrated-001",
  "timeout_seconds": 7200
}
```

The external endpoint accepts `tile_rows` in 1..256. The executor may reduce it
further to meet its working-set budget; it does not materialize a full-size
image stack in GPU memory. Default ESD settings are fraction .3 and alpha .05.
**Prepared-stage `minWeight` defaults to zero**, preserving the supplied native
input table; `wbpp-run` explicitly passes its profile default .05. Changing
replay settings does not rebuild the LN reference or redo native screening.

The manifest requires `schema_version:1`, `kind:"wbpp_integration_weights"`,
`channels:1`, `weight_mode:"PSFSignalWeight"` and
`normalization:"maximum_per_channel"`. Its `rows` and `input_images` must have
the same unique source IDs, image paths and order. Each row records an XISF
header SHA-256 and a one-element `normalized_weight` array; each input records
`local_normalization_path`. Weights must come from exact Float64 XISF PSF
properties, not rounded FITS keywords or display values. The executor
recomputes weights and verifies valid same-reference XNML correspondence.

Only monochrome Gray, little-endian, uncompressed Float32 XISF attachments of
the same geometry are supported. Missing/mismatched identities, duplicate
paths, changed headers, invalid weights/models, CFA and nonfinite samples fail
explicitly. Full image hashes, XNML hashes, metadata snapshots and actual CUDA
backend information are recorded.

Prepared integration applies XNML on CUDA and stores normalized samples as
Float32. Local rejection normalization has a separate row shift when eligible
LN values are negative; output-normalized samples remain unshifted. GESD and
Float64 weighted averaging run on CUDA. I/O, validation, native zero/range
policies, map counting and final global range conversion also involve CPU work.
The returned `replay.stages` records this division.

On success, `result["replay"]["outputs"]` contains `master`, `coverage`,
`rejection_low` and `rejection_high`, each with path, shape, dtype and SHA-256.
The FITS files live under `output_dir/products/`. Coverage is an accepted
sample count; rejection maps contain fractions. Preserve `limitations` and
`wbpp_equivalence:"not_certified"` in downstream reports.

## Monitoring, failure and validation scope

Results are written to `result.json`; child output is also stored in
`stage_result.json`. A prepared stage updates `products/progress.json` and
writes `products/replay_result.json` on completion. Standalone stages do not
create the `job.json` consumed by `glass-agent status`; use the parent
`wbpp-run` job for that interface. The blocking stage call accepts a positive
`timeout_seconds` in `(0,604800]` (default 1800) and kills/reaps its child on timeout. See the
parent job's [lifecycle documentation](wbpp_native_assisted.md#monitoring-and-failure).

CUDA requires the separately built `_glass_wbpp_native` extension, enabled by
`GLASS_BUILD_WBPP_CUDA=ON`, and a compatible NVIDIA device/driver. Missing CUDA
fails instead of selecting CPU. The original resident CUDA wheel alone does
not establish that this separate extension is installed.

Evidence is under `C:/wbpp195_benchmark_20261008`:

- Strict LN arithmetic matches all **61,651,200 Float32 samples** in the
  constant-input/real-XNML comparison. The real registered-image native LN
  comparison also matches all **61,651,200 samples**, including native zero
  and final range policies. Reports: `native_probes/ln_constant_v1/numpy_imageintegration_comparison.json`
  and `native_probes/ln_apply_v1/gpu_native_arithmetic_comparison.json`.
- Strong negative-LN cases (**327,680 samples**) and variable scaling, bias,
  global terms and non-dyadic geometry (**82,046 samples**) have zero Float32
  bit differences with recovered native LN values. Report:
  `native_probes/ln_application_general_v1/numpy_imageintegration_comparison.json`.
  These corrections eliminate the earlier eleven-pixel rejection discrepancy.
- The nine-frame crop master and both rejection maps each match all
  **4,194,304 pixels** bit for bit. Report:
  `native_probes/hybrid_api_crop_final_v1/gpu_comparison.json`.
- The corrected **full 193-frame prepared replay** matches every Float32 bit
  in the master and both rejection maps: **61,651,200 pixels in each image,
  zero differences**, with no fitted transform or excluded edges. Report:
  `evidence/full_prepared_replay_v3_comparison.json`. It consumes the original
  native registered images, XNML and weights. The earlier 82 master / 32 low /
  50 high differences in the v1 report are resolved by reproducing the native
  Student-t inverse-CDF stopping tolerance.
- Final Python threshold generation matches the compiled installed PCL oracle
  at the Float32 bit level for **55,008 thresholds** over populations 3..193,
  plus **12,282 unique thresholds** over populations 3..4096 and alpha
  .05/.001/.2. Reports: `evidence/ln_fast_oracle/threshold_comparison.json` and
  `evidence/ln_fast_oracle/unique_threshold_comparison.json`.

A separate fresh-raw API execution completed 260 inputs (200 lights plus
20 each bias/dark/flat), producing 193 active full-resolution inputs for CUDA.
Its elapsed time was **2325.422 s**, with native preparation **1805.078 s** and
prepared CUDA replay **517.850 s** (`hybrid_api_full_v1/`). Concurrent tests were
running; these timings are execution observations, not an isolated speedup
benchmark. The fresh run's independent native final-integration comparison also
has **zero bit differences in all three 61,651,200-pixel images**; see
`evidence/hybrid_api_full_v1_comparison.json`. This and the original-input
prepared replay comparison are separate evidence sets.

These are distinct input sets and scopes. LN application agreement does not
certify LN estimation, rejection for every population or the full WBPP workflow.
Consult [LN parity](wbpp_local_normalization_parity.md),
[integration parity](wbpp_integration_parity.md) and the current replay report.
