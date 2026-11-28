# PixInsight 1.9.5 / WBPP GPU black-box test

Tested 2026-10-08. Installed baseline: **PixInsight 1.9.5 build 1706,
WBPP 3.1.2**. The completed calibration, registration, local normalization
and integration tests produced **no observed PixInsight GPU compute activity**.
The evidence supports CPU execution for this tested workflow, not a claim
that every PixInsight feature or every WBPP configuration lacks GPU support.

The [official 1.9.5 announcement](https://pixinsight.net/dev/index.php?articles/pixinsight-1-9-5-lockhart-released.21/)
describes CUDA/CoreML inference for MachineLearning/MLDenoise. Its separate
LocalNormalization and ImageIntegration improvements concern parallel,
vectorized algorithms. GPU denoising support must not be presented as GPU
WBPP calibration/registration/integration support.

## Follow-up: step audit changes the interpretation of the GLASS timing

The subsequent [step and algorithm audit](wbpp_algorithm_audit.md) found that
the original GLASS run used only **6 bias, 11 dark and 4 flat frames** out of the
20 scanned in each class. Exact-temperature grouping followed by first-group
matching caused the difference. Its 73.672 s result is therefore an
**unequal-calibration-input run**, in addition to the algorithm/cache differences
already described below. Scanning 260 files did not mean all calibration files
were used. The prior correlation result remains an observation, not parity.

An explicit `options.grouping_profile="wbpp-3.1.2"` now fixes the supported
raw-mono PRE grouping case. A fresh source-checkout CUDA run on the same C: data
used **20/20/20** calibration frames, accounted for all calibration input IDs,
and integrated 193/200 lights. It completed in **94.437 s**. This is a grouping
correction regression run, not a matching-algorithm speed benchmark or a newly
installed release. At that point the editable environment reported package
metadata 0.1.0. The later [0.2.0a2 delivery](wbpp_agent_release.md) separately
packages this correction and the native-assisted CUDA profile; the original
installed 0.2.0a1 bundle is preserved.

Output checks again passed: 38 matched stars, 0.378070 px fit RMS,
97.6019% valid coverage, Pearson 0.993189, residual RMS 0.000513904.
LN, weighting, rejection, flat processing, correction and pedestal differences
remain in that independent resident run. The corrected run is `C:/wbpp195_benchmark_20261008/glass_grouping_v2/`;
its request and `grouping_v2_aligned_comparison.json` are in `evidence/`.

The machine-readable `glass_step_audit.json` and
`glass_grouping_v2_step_audit.json` preserve exported WBPP parameters with log
line numbers and evidence hashes. Both correctly report `passed=false` for
step equivalence. `wbpp_source_catalog.json` records the inspected installed
script fingerprints. Original benchmark artifacts were not overwritten.

## Machine and storage

- Intel i9-14900KF, 32 logical processors, 64 GiB RAM.
- NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM, driver 596.21.
- 200 M38 H-alpha lights and 20 each bias/dark/flat, 9600 x 6422 pixels.
- All 260 input FITS files (32,060,620,800 bytes) copied to physical C: SSD.
  Robocopy reported no failures; relative filenames and sizes were checked.
- Inputs, both outputs and evidence: `C:/wbpp195_benchmark_20261008/`.
- `C:/gpwbpp_runs` resolves through a junction to E:. The interrupted pilot
  on that volume is excluded. OS file caches were not controlled; single-run
  differences do not isolate storage performance.

## Runs and timing

| Run | Processing time | Outcome |
| --- | ---: | --- |
| Installed GLASS 0.2.0a1 JSON CLI, fresh masters/full pipeline | 73.672 s API; 73.802 s external | Success, 193 positive / 7 zero weights |
| WBPP first C: run, from raw frames | 07:55 execution monitor | No light master: minimum weight 0.05 rejected 193 lights; remaining 7 gave only 1 registration |
| WBPP corrected retry, cached calibration and measurements | 09:11 execution monitor | Success, 193 registered and integrated; 7 registration failures |

The successful retry used minimum weight **0**, with calibrated
`LIGHT_H_0001_c.xisf` as the manual registration reference. It reused all
200 calibration and measurement results. These are **not comparable fresh
full-pipeline timings**, so no speedup ratio is claimed. The final console
WBPP timer also includes the wait for the Done button; it is not the timer
used above.

WBPP retry stages: registration **03:35**, LN reference generation from
20 frames **00:43**, local normalization **02:51**, final integration
including output **01:54**. Initial raw processing had already spent about
**01:07** generating calibration masters/calibrating flats, **04:29**
calibrating lights and **02:00** measuring lights. Adding stages from two
attempts is not a fresh end-to-end measurement.

WBPP used standard StarAlignment, LocalNormalization, and ImageIntegration;
FastIntegration, Drizzle integration, astrometry and autocrop were off.
Subframe weighting UI selected PSF Sigma Weight; the final integration log
reports PSF Signal Weight with local output/rejection normalization and
automatic Generalized Extreme Studentized Deviate rejection. GLASS used
its resident CUDA similarity/Lanczos3 path, local normalization and
winsorized-sigma rejection; active integration weights were unit weights.
Algorithms and intermediate-file work differ.

### LocalNormalization is present, but not equivalent

The actual GLASS `run/local_norm_results.json` records enabled
`resident_grid_mean_std`, **256 x 256 pixel tiles**, one reference frame
(`F000225`, index 164), and 1.381945 s stage wall time. The API request's
`tile_size: 512` must not be interpreted as this LN grid size.
GLASS estimates each tile's multiplicative scale as reference standard
deviation / source standard deviation, then its additive offset from the
paired means (`src/glass/engine/resident_cuda.py`,
`_grid_local_norm_coefficients`). It applies the normalization to resident
frames before integration. This is an independent mean/std normalization
model, not a reproduction of PixInsight LocalNormalization.

WBPP generated its LN reference by integrating 20 registered frames.
The generated public process parameters in `20261008134030.log` at
13:44:56 UTC record PSFSignal scale estimation, background sampling delta
32, rejection enabled, hot-pixel filter radius 2, and normalization-data
generation. These controls and semantics are not reproduced by GLASS's
grid mean/std model. The configured LN scale (1605) is also a different
quantity from GLASS's tile size; equal numeric settings would not establish
equivalence.

Thus the tested pipelines share broad calibration/registration/
normalization/integration stages, but do **not** perform identical work.
Besides LN, active frame weighting differs (unit vs PSF Signal Weight) and
pixel rejection differs (winsorized sigma vs generalized ESD). Output
correlation and contract checks do not prove equal background recovery,
faint-signal preservation, noise, or rejection behavior. The timings must
not be described as the same WBPP algorithm merely moved onto a GPU.

## GPU evidence

Windows per-process GPU Engine counters, cumulative CPU seconds, matching
loaded PixInsight modules, and NVIDIA board telemetry were sampled.

| Interval | Samples | Peak PixInsight engine activity | CPU average logical cores in sampled interval |
| --- | ---: | ---: | ---: |
| First C: attempt | 32 | 0% | 22.02 |
| Corrected retry | 50 | 0% | 18.53 |
| Retry registration | 13 | 0% | 20.99 |
| Retry local normalization | 10 | 0% | 26.42 |
| Retry final integration | 19 | 0% | 14.21 |

Only `onnxruntime.dll` matched the PI compute-library filter; no CUDA,
cuDNN, OpenCL or DirectML library was observed. Board utilization stayed
at 1-2%, consistent with desktop activity. A process appearing in the
NVIDIA WDDM process list is not proof of CUDA execution.

As a positive control, GLASS's actual Python worker PID 16176 registered
14.036% peak activity on the driver-labelled 3D engine and 10.489% on a
copy engine. Board VRAM reached 53,013 MiB. The venv launcher PID 15812
was not the worker; monitoring only that PID would miss the activity.

Sampling cannot exclude short missed kernels. CPU contention increased
sample intervals: first-run median/max gaps 9.89/65.29 s, retry 6.69/54.22 s.
The final integration interval had 19 samples with a maximum gap of 12.24 s.
Combined with the absence of loaded CUDA libraries and high CPU use, this
supports the scoped conclusion above; it is not a GPU API trace.

## Output comparison

Both pipelines excluded precisely lights **0100, 0153-0158**. The corrected
WBPP output was compared with the fresh installed GLASS result using the
existing `benchmarks/validate_aligned_reference.py` acceptance procedure:
star-derived similarity transform, full-resolution centroid refinement,
one cubic resampling, positive fitted linear intensity scale/offset,
and comparison only where GLASS coverage is at least 190.

| Measurement | Result |
| --- | ---: |
| Matched stars / star fit RMS | 37 / 0.354845 px |
| Valid common image fraction | 97.5873% |
| Pearson correlation | 0.993299 |
| Residual RMS | 0.000509249 |
| Absolute residual P99 | 0.000252076 |
| Existing acceptance checks | All passed |

This is one dataset passing bounded geometric/photometric checks, after
alignment and intensity fitting. It does not establish pixel identity,
equivalent rejection/noise behavior, or complete WBPP-interface compatibility.
The callable GLASS API remains the bounded `mono-fits-v1` alpha profile.

## Evidence and reproduction

Under `C:/wbpp195_benchmark_20261008/evidence/`:

- `glass_request.json`, `glass_response.json`, `glass_external_timing.json`.
- `test_metadata.json`, `telemetry.jsonl`, `monitor.ps1`.
- `summarize_telemetry.py`, `glass_telemetry_summary.json`,
  `wbpp_attempt1_telemetry_summary.json`, `wbpp_retry_telemetry_summary.json`,
  `wbpp_stage_telemetry.json`.
- `frame_selection_comparison.json`, `aligned_comparison.json`.

WBPP raw and retry logs plus generated process containers are under
`wbpp/logs/20261008132740*` and `wbpp/logs/20261008134030*`. No proprietary
WBPP source was inspected. The successful reference image is
`wbpp/master/masterLight_BIN-1_9600x6422_EXPOSURE-600.00s_FILTER-H_mono.xisf`.
The GLASS master is `glass/run/integration/resident_master_H.fits`.

```powershell
dist/GLASS-Agent-0.2.0a1-win64-cp312/runtime/Scripts/python.exe -I -m glass.agent_cli run --request C:/wbpp195_benchmark_20261008/evidence/glass_request.json

.venv/Scripts/python.exe benchmarks/validate_aligned_reference.py --candidate C:/wbpp195_benchmark_20261008/glass/run/integration/resident_master_H.fits --reference C:/wbpp195_benchmark_20261008/wbpp/master/masterLight_BIN-1_9600x6422_EXPOSURE-600.00s_FILTER-H_mono.xisf --coverage C:/wbpp195_benchmark_20261008/glass/run/integration/resident_coverage_map_H.fits --min-coverage 190 --scope fresh-installed-release --out C:/wbpp195_benchmark_20261008/evidence/aligned_comparison.json
```

For another fresh GLASS run, give the request a new empty output directory.
The historical 233.484 s GLASS and 1092.541 s FastIntegration reference in
the release acceptance report remain historical results, not this test.
