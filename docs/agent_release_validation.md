# GLASS Agent 0.2.0a1 validation

Release date: 2026-10-07 (America/Chicago). API version: `1`.

This document describes the historical a1 artifact. Current native-assisted
delivery and its independent evidence are in [0.2.0a2 release validation](wbpp_agent_release.md).

Subsequent verification: [PixInsight 1.9.5 / WBPP 3.1.2 GPU test](wbpp195_gpu_benchmark.md)
records a fresh 73.672 s installed GLASS run on physical C: SSD, a successful
WBPP cached retry, and output comparison. The historical ratio below is not
a performance claim against that new baseline.

The later [step audit](wbpp_algorithm_audit.md) found unequal actual calibration
inputs (6/11/4 selected from 20/20/20 scanned in the C: run), as well as substantial
algorithm differences. Neither historical ratio nor output correlation establishes
WBPP-equivalent work. The explicit grouping correction was separately rerun with
20/20/20 sources and is included in the separate a2 release. The a1 bundle is unchanged.

This alpha release delivers a local JSON CLI and Python API for the
`mono-fits-v1` profile. Scientific processing runs in an isolated subprocess.
The distributable includes a core wheel, a Windows x64 CPython 3.12 native CUDA
wheel, pinned offline dependency wheels, checksums, source snapshot, examples,
and validation evidence. No website or remote service was published.

## Fresh full-resolution release acceptance

The installed wheel scanned the original M38 H-alpha input directory:
200 light, 20 bias, 20 dark and 20 flat frames, each 9600 x 6422. It rebuilt
calibration masters without using the historical shared master cache.
These are input counts, not proof that every calibration frame was selected.

| Measurement | Result |
| --- | ---: |
| Public API wall time, including subprocess | 233.484 s |
| Recorded WBPP reference wall time | 1092.541 s |
| Observed ratio against that reference | 4.68x |
| Positive / zero integration weights | 193 / 7 |
| Coverage >=190 after geometric alignment | 97.5141% |
| Matched stars / fit RMS | 42 / 0.388909 px |
| Pearson correlation | 0.995744 |
| Residual RMS | 0.000444580 |
| Absolute residual P99 | 0.000260629 |

All public success checks passed: pipeline, StackEngine, resident result, warp,
local normalization, and resident mainline framework. Six FITS maps were
produced: master, weight, coverage, low rejection, high rejection, and DQ.

The reference comparison measured a similarity transform from stars, refined
centroids at full resolution, and resampled the candidate once with cubic
interpolation. It then fitted positive linear intensity scale/offset and
compared all finite common pixels with coverage >=190. The predeclared limits
were star-fit RMS <=1 pixel, common coverage >=95%, positive scale, image
RMS/P99 <=0.01, and Pearson >=0.95. All passed. This validates one dataset and
configuration, not exact WBPP algorithm identity or universal equivalence.

Machine evidence under `runs/agent_delivery/`:

- `full_frame_response_guarded.json`
- `full_frame_reference_validation_guarded.json`
- `full_frame_job_guarded/run/` contains full scientific artifacts.

These JSON summaries are also included in the release bundle's `evidence/`.

## Corrections found during acceptance

The historical raw WBPP comparison omitted geometry and intensity alignment.
The images differ by nearly 180 degrees and a small additional rotation and
translation. Comparing unaligned pixels explained the previously negative
photometric fits and large raw residuals. A retained Gate719 result also passed
the corrected comparison (RMS 0.000450258, Pearson 0.995628).

The first fresh release run completed in 245.469 s but failed the common-coverage
criterion (81.74%). A newly generated plan serialized the 0.5 rejection guard
as an explicit policy, bypassing the established large-stack 0.015 guard.
The v1 profile now explicitly writes 0.015 for winsorized stacks above 64 lights.
The final run above passed the unchanged acceptance limits. Initial failed
evidence remains in the bundle for traceability.

Real metadata also exposed 0.1-degree sensor-temperature grouping differences.
The public interface now accepts compatible acquisition settings that share
the same matched calibration masters. A regression test preserves that case
while rejecting incompatible exposures. Automatic reference scouting is kept
coupled to resident triangle registration; missing quality/reference artifacts
cannot be hidden as a successful public job.

## Runtime and interface verification

- Fresh installation: imports resolve inside a new venv, using `-I`, without
  source directories or CUDA Toolkit directories on PATH.
- Installed synthetic CPU and CUDA jobs both succeed.
- With `CUDA_VISIBLE_DEVICES=-1`, an explicit CUDA job returns exit 3 and
  `cuda_unavailable`; no implicit CPU fallback occurs.
- A 200-light +60-calibration 512x512 crop job succeeds through the installed
  API. This is frame-count regression evidence, not a full-frame speed claim.
- API tests cover strict requests, Unicode/space paths, read-only input files,
  output collisions, invalid metadata, calibration omissions, temperature
  jitter, rejection-guard preservation, structured errors and timeout cleanup.
- Final full pytest: **1519 passed in 103.03 s**, no skips. The focused public
  API suite has 22 passing tests. Logs and installed acceptance are shipped in
  `evidence/`.
- Ruff checks for added implementation, tests and packaging tools pass.

Validated machine: NVIDIA RTX PRO 6000 Blackwell Workstation Edition, about
96 GiB VRAM, Windows x64, Python 3.12.10, NVIDIA driver 596.21. Earlier tests
were skipped while other workloads occupied VRAM; after it became available,
the full native suite passed without skips. The 233.484 s timing includes cold
master construction and must not be replaced by the older 18–19 s cached-master
timing when describing this release's from-scratch run.

## Reproduction

1. Build the core wheel with `python -m build --wheel`.
2. Package the tested native binary with `packaging/build_native_wheel.py`.
   This step packages a prebuilt binary; it does not certify source-to-binary
   reproduction. The native wheel records binary/DLL hashes.
3. Install both wheels and the pinned dependencies into a new venv.
4. Run `packaging/validate_agent_release.py --python <venv-python> --out <new-dir>`.
5. Submit the full-resolution request through the installed `glass.agent_cli`.
6. Run `benchmarks/validate_aligned_reference.py` with candidate master,
   reference master, coverage map, `--min-coverage 190`, and
   `--scope fresh-installed-release`. A failed quality gate returns nonzero.
7. Assemble offline artifacts with `packaging/assemble_agent_bundle.py`.

The release manifest identifies the source base commit and hashes every bundled
file. `source_snapshot.zip` captures the actual working source including the
pre-existing Gate720 candidate edits. The public profile explicitly selects
the accepted `host_full_frame` path; the experimental chunked candidate is not
promoted by this release.

## Scope limits

The first public profile accepts 2–512 compatible monochrome FITS lights with
matching bias/dark/flat. It does not expose CFA/OSC, drizzle, mosaics, comet
alignment, XISF input, source-DQ sidecars, arbitrary experimental flags, HTTP,
MCP, automatic crash recovery, or cross-process cancellation. Runtime success
is reported separately from dataset-specific reference-quality evidence;
responses retain `wbpp_equivalence: not_certified`.
