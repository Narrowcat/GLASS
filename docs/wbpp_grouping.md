# WBPP 3.1.2 raw-frame grouping profile

`build_processing_plan(..., grouping_profile="wbpp-3.1.2")` now implements the
raw monochrome **PRE/calibration group** rules described below. The default remains
`mono-fits-v1`, including its historical group IDs and matching behavior. Selecting
this profile changes calibration inputs; it does not certify WBPP algorithm parity.

```python
from glass.planner.plan_builder import build_processing_plan

plan = build_processing_plan(
    manifest,
    "manifest.json",
    grouping_profile="wbpp-3.1.2",
    dark_exposure_tolerance_s=10.0,
    light_exposure_tolerance_s=2.0,
)
```

Omitting the two tolerance arguments selects the WBPP defaults shown above. A
nonempty `grouping_keywords` argument raises `ValueError`: custom keyword grouping
has not been implemented. Tolerance options on the legacy profile also raise an
error rather than being silently ignored. New group IDs include the profile name
so corrected groups do not reuse legacy group identity.

## Cause of the incomplete calibration inputs

The old planner groups frames by **exact measured temperature** and sorts those
groups. Its calibration matcher ignores temperature and selects the first matching
group. Consequently, normal cooler temperature fluctuations split one intended
calibration set, and the light plans select only one fragment.

The 2026-10-08 benchmark input contained 20 bias, 20 dark, 20 flat and 200 light
frames, all from a QHY600M at gain 56 and offset 12. The saved legacy plan selected:

| Master input | Legacy selected group | Selected/input | Explicit WBPP profile |
| --- | --- | --- | --- |
| Bias | `G4ed2155578`, measured -19.5 C | 6/20 | 20/20 |
| Dark | `G59e41ba802`, measured -19.9 C | 11/20 | 20/20 |
| Flat | `G4f1de65e6a`, measured -20.0 C | 4/20 | 20/20 |

The earlier output comparison and runtime describe this unequal-input execution.
They must not be interpreted as algorithm or speed parity for equal WBPP work.
The parent task subsequently reran the complete 200-light CUDA pipeline on C:;
actual master builder evidence confirms 20/20/20 source frames and 193 integrated
lights in 94.437 s. This validates input selection, not algorithm parity or a
WBPP speedup. See `wbpp195_gpu_benchmark.md` for the new evidence paths.

## Implemented rules and limits

These rules were independently implemented after inspecting the installed
PixInsight 1.9.5 build 1706 / WBPP 3.1.2 script interfaces on 2026-10-08.

| Item | Rule in this profile |
| --- | --- |
| All raw groups | Separate by frame type, geometry and binning. |
| Bias | Ignore filter and exposure; nominal exposure is zero. |
| Dark | Ignore filter; exposure difference from group nominal must be at most `max(0.01, dark_exposure_tolerance_s)`. |
| Flat | Separate by filter; exposure is not a grouping criterion. |
| Light PRE group | Separate by filter; exposure difference from group nominal must be at most `light_exposure_tolerance_s`. |
| Group nominal exposure | First frame in manifest order; later members do not move it. Among overlapping candidate groups, choose nearest nominal exposure, preserving group order on ties. |
| Temperature | Not a grouping criterion. Differing readings are retained on frames; group temperature becomes `None`, and an explicit warning records the merge. |
| Light-to-dark match | Nearest nominal exposure among compatible geometry/binning groups; tie uses group order. Each light in a PRE group uses that PRE group's nominal exposure for matching. |
| Light-to-bias/flat match | Compatible geometry/binning; flat also matches filter. |
| Camera/gain/offset | Mixed values, including known/unknown mixtures, are rejected. WBPP supports user keyword mechanisms for this; this profile has no such mechanism yet. |

The profile assumes **raw monochrome frames, no custom grouping keywords, no
overscan geometry changes and no master-frame overrides**. It rejects unknown frame
types, duplicate IDs, missing/invalid geometry or binning, asymmetric binning,
missing/nonpositive exposure for dark/flat/light, and known CFA or multichannel
markers supplied in a manifest. The current metadata scanner does not preserve all
CFA/multichannel markers, so a manifest alone cannot certify that input is mono;
callers must enforce that input constraint separately. All-missing sensor fields
are not proof of a common sensor; only supplied metadata can be compared.

This is **not** WBPP's complete group model. Separate POST/integration groups,
registered images of different sizes, keyword priority and inheritance, manual
master overrides, masters mixed with raw files, CFA/debayer groups, unknown-exposure
fallback planning and overscan-aware matching remain unsupported. The profile
does not implement flat-to-dark matching, WBPP's conditional removal of bias when
an unoptimized dark includes it, dark optimization, auto pedestal, flat integration
or other calibration mathematics. Existing GLASS calibration policies remain in
effect. A `matching_bias_group` remains available for GLASS flat construction; it
is not a claim that WBPP would separately subtract bias from each light.
The resident master builder also reports the median input dark exposure for its
scaling math, even though this grouping profile uses the first frame's nominal
exposure for selection. Mixed-duration dark calibration therefore needs separate
pixel-stage validation; the real dataset's dark frames are all exactly 600 s.

## Source evidence

The installed files below were inspected in place; no vendor source was copied
into this repository. Paths are relative to
`C:/Program Files/PixInsight/src/scripts/BatchPreprocessing/`.

| Source | Relevant behavior |
| --- | --- |
| `BPP-FrameGroup.js:1201`, `:1430` | `sameParameters`, nominal exposure and exposure-list maintenance |
| `BPP-FrameGroupsManager.js:100` | Raw inputs create PRE groups; lights additionally create POST groups |
| `BPP-StackEngine.js:378`, `:430` | Candidate grouping, nearest exposure and keyword precedence |
| `BPP-CalibrationMatcher.js:100`, `:320`, `:347`, `:433` | Calibration selection, conditional bias, nearest-dark and flat rules |
| `BPP-Global.js:89`, `:237`, `:252` | Minimum exposure precision 0.01 s, default dark tolerance 10 s, light tolerance 2 s |

SHA-256 of the inspected files:

```text
BPP-FrameGroup.js         6cffb0393606608e8eac19dbb026d3acd25752b28810feac413d990d4ed509f6
BPP-FrameGroupsManager.js 8af7cfa206d06901b3ea5db6938ee81eaffd35a730064cfd60448b986095b66e
BPP-CalibrationMatcher.js 23bb209e17f0b4f7da0cbfa1376c3ecf776c083203d7dc907b4aedd9154a2c6e
BPP-StackEngine.js        e7e9bb5b25dcf2f8c53546f973cf3f74c9cf2d9225f4cd85502f76b9362caadb
BPP-Global.js             0872b4108032866d2bee5d64aa148c47845b7cc92956ff6c68a1df0ff86848f6
```

## Validation

`tests/test_wbpp_grouping.py` covers the measured temperature populations, exact
legacy IDs, complete calibration source coverage, exposure boundaries, overlapping
group selection, first-frame exposure, shared light PRE matching, shape/binning
isolation, mixed sensor rejection and unsupported configuration errors. Together
with the existing grouping and planner tests: **27 passed**. Ruff passed for the
modified planner files and new tests.

The actual existing manifest was also planned without loading image pixels:

```text
Manifest: C:/wbpp195_benchmark_20261008/glass/run/manifest.json
SHA-256: df03f452efb1aa5d59c7c2edf996671de5cb58472a1975558d9875013c43c806
Default groups equal saved processing_plan.json: true
Default light_plans equal saved processing_plan.json: true
WBPP-profile group counts: bias=1 dark=1 flat=1 light=1
WBPP-profile selected bias IDs: F000001..F000020 (20/20)
WBPP-profile selected dark IDs: F000021..F000040 (20/20)
WBPP-profile selected flat IDs: F000041..F000060 (20/20)
Every one of 260 input IDs assigned exactly once: true
Light plans: 200; executable: true
Resident _records_for_group counts: bias=20 dark=20 flat=20 flat_bias=20
Resident flat-to-bias lookup selects the same complete bias group: true
```

This verifies planner selection, not a new GPU run or numerical equivalence of
calibrated pixels. Pixel-stage acceptance must follow under the corrected profile.
