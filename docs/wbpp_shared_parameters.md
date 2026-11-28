# WBPP / GLASS shared external parameter contract

Baseline: installed PixInsight 1.9.5 build 1706, WBPP 3.1.2 released 2026-09-28. The module
`glass.wbpp_parameters` preserves native parameter names, value types and indexing.
This is an audited **automation subset**, not all WBPP UI controls, a certified
algorithm implementation, or a PixInsight launcher. No vendor implementation is
copied into this repository.

## Python use

```python
from glass.wbpp_parameters import (
    parameter_catalog, parameter_schema, validate_parameters,
    build_wbpp_arguments, glass_option_overrides, inspect_local_catalog,
)

params = {
    "outputDirectory": "C:/astro/output",
    "localNormalization": True,
    "localNormalizationMethod": 0,
    "localNormalizationReferenceFrameGenerationMethod": 1,
    "localNormalizationMaxIntegratedFrames": 20,
    "localNormalizationGridSize": 4,
    "subframesWeightsMethod": 0,
    "rejection_4": 999,
}
validated = validate_parameters(params, target="wbpp")
arguments = build_wbpp_arguments(validated, directories=["C:/astro/input"], load_only=True)
# Runtime.jsArguments tokens only; no subprocess, shell command, or disk write.

schema = parameter_schema(target="wbpp")
catalog = parameter_catalog()
disabled_ln = glass_option_overrides({"localNormalization": False})
# {'local_normalization': False}; the caller must actually apply this result.
grouping = glass_option_overrides(
    {"darkExposureTolerance": 10, "lightExposureTolerance": 0.25},
    grouping_profile="wbpp-3.1.2",
)
# {'dark_exposure_tolerance_s': 10, 'light_exposure_tolerance_s': 0.25}
```

The shared namespace uses `localNormalization`, not a second spelling of the
same setting. Backend-specific GLASS resource controls (VRAM budget, tile memory
size, timeouts) remain separate. Existing GLASS option names are not silently
accepted as native WBPP parameters.

There are 197 expanded, audited parameter names in this initial catalog. Unknown
names and group-only fields fail explicitly. Types are strict JSON types:
`false` is a boolean, whereas `"false"` and `0` are rejected for a boolean field.
NaN/infinite numbers and integers outside JavaScript's exact range fail. Known
script-defined enums and runtime-verified integration enums are checked. Catalog
version 2 rejects undefined `combination_N` and `rejection_N` values. Unresolved
native process enums such as `pixelInterpolation` remain explicitly marked as
integer-only validation. Validation does not replace WBPP diagnostics
or establish that every numerical threshold is scientifically sensible.

Defaults are intentionally not inserted: omitted settings remain the receiving
backend's responsibility. A reproducible run must capture effective settings,
group settings, selected frames, reference choices and software versions.

## Indexed and common parameter semantics

| Native parameter | Meaning and limits |
| --- | --- |
| `combination_N`, `rejection_N`, `sigmaLow_N`, `ESD_Significance_N`, etc. | `N=1` Bias, `2` Dark, `3` Flat, `4` Light. Neither zero-based indices nor unindexed aliases are accepted. |
| `overscanRegionEnabled_N`, `overscanSourceX0_N`, etc. | Here `N=1..4` identifies an overscan region, not an image type. |
| `localNormalizationMethod` | `0` PSF flux, `1` multiscale analysis; GLASS tile mean/std is neither. |
| `localNormalizationReferenceFrameGenerationMethod` | `0` single best frame, `1` integration of best frames. |
| `localNormalizationBestReferenceSelectionMethod` | `0` PSF signal weight, `1` PSF SNR, `2` MSTAR, `3` median, `4` star count. |
| `localNormalizationMaxIntegratedFrames` | Requested cap: with at least three eligible frames, select `max(3, min(cap, floor(eligible_count/3)))`; otherwise use one frame. |
| `localNormalizationGridSize` | Both reference pre-normalization and final light normalization use `min(reference_width, reference_height) / grid_size`, before native process assignment; the current UI range is 3..32. |
| `localNormalizationPsfType` | WBPP choice index `0..6`, mapped explicitly to native PSF symbols. This is not a native process enum value. |
| `subframesWeightsMethod` | `0` PSFSignal, `1` PSFSNR, `2` PSFScaleSNR, `3` SNREstimate, `4` formula. |
| `minWeight` | A light integration weight threshold. Its meaning depends on the weighting method. |
| `darkExposureTolerance`, `lightExposureTolerance` | Exposure tolerance in seconds; GLASS supports these only under `grouping_profile="wbpp-3.1.2"`. Post-calibration tolerance remains unsupported. |
| `pedestal` | Weight-formula baseline; this is not the calibration output pedestal. |
| `frameSelection.<metric>.compareMode` | `0` less than, `1` greater than; supported metrics come from the actual importer. |
| `keywords` | Automation's semicolon-separated grouping names and optional `pre`, `post`, `prepost` modes. |

## Discrepancies found while auditing WBPP's interface

The LN grid tooltip describes division along the larger image dimension, but
**both execution paths use the shorter reference dimension**: composite-reference
pre-normalization (`BPP-Processing.js:538`) and final light normalization
(`BPP-Operations.js:2387`) each compute `min(width,height)/grid_size`. For a
9600-by-6422 reference and grid size 4, the script expression is 1605.5; the
exported effective integer process scale must be inspected separately (the
benchmark export recorded 1605). Neither path uses 9600/4. The catalog follows
the execution paths and records the tooltip conflict.

`localNormalizationPsfType` is a script choice index. In both LN paths, indices
0..6 map to `PSFType_Gaussian`, `PSFType_Moffat15`, `PSFType_Moffat4`,
`PSFType_Moffat6`, `PSFType_Moffat8`, `PSFType_MoffatA`, and `PSFType_Auto`.
Index 5 has the UI label Moffat beta=10. This index-to-symbol mapping is
explicit metadata; it must not be interpreted as knowledge of the process
module's numeric enum values. PSF indices outside 0..6 are rejected.

Do not derive process enum values from displayed UI order. The installed
automation help describes `rejection_N` using list positions `0..5`. However,
the actual importer assigns the received integer directly to `engine.rejection`;
the GUI separately converts a list position through `rejectionFromIndex()`.
The verified Auto sentinel is **999**, not 5. Runtime queries of the installed
ImageIntegration module established the following values; `.xpsm` symbolic names
alone were insufficient evidence for these integers.

| `combination_N` | Native symbol |
| --- | --- |
| 0 | `ImageIntegration.Average` |
| 1 | `ImageIntegration.Median` |
| 2 | `ImageIntegration.Minimum` |
| 3 | `ImageIntegration.Maximum` |

| `rejection_N` | Native symbol |
| --- | --- |
| 0 | `ImageIntegration.NoRejection` |
| 1 | `ImageIntegration.MinMax` |
| 2 | `ImageIntegration.PercentileClip` |
| 3 | `ImageIntegration.SigmaClip` |
| 4 | `ImageIntegration.WinsorizedSigmaClip` |
| 5 | `ImageIntegration.AveragedSigmaClip` |
| 6 | `ImageIntegration.LinearFit` |
| 7 | `ImageIntegration.CCDClip` |
| 8 | `ImageIntegration.Rejection_ESD` |
| 9 | `ImageIntegration.Rejection_RCR` |
| 999 | `BPP.REJECTION_AUTO` (WBPP script sentinel) |

These sets apply to each image-type suffix `1..4`. Other values are rejected by
validation, JSON Schema and argument construction. The catalog records the
verified symbols, values, native build and evidence hash. This verifies the
parameter representation; it does not promise every process algorithm is
available in GLASS or exposed by WBPP's UI. The bounded native-assisted CUDA
profile imposes additional restrictions, including Auto or explicit ESD only.

The help also lists `frameSelection.SNR`, but the 3.1.2 importer enumerates only
`FWHM`, `eccentricity`, `PSFSignalWeight`, `median`, `numberOfStars`, and `custom`.
The catalog rejects `frameSelection.SNR.*` rather than forwarding a silently
ignored field. A formula can reference supported measurements, but formula
evaluation is not implemented in GLASS by this adapter.

Group properties such as dark optimization, CFA pattern, debayer method,
calibration output pedestal and explicit master overrides live in serialized
group state. They cannot safely be flattened into invented global CLI flags.
They remain an explicit missing scope.

## GLASS support and execution boundary

`validate_parameters(..., target="glass")` accepts `localNormalization=false`
without additional context: disabling that stage can be translated without
claiming that the enabled algorithms match. `glass_option_overrides()` returns
the corresponding existing option. The caller must apply it; these functions
do not execute the GLASS pipeline or mutate any request.

`darkExposureTolerance` and `lightExposureTolerance` have conditional GLASS
support: pass `grouping_profile="wbpp-3.1.2"` to both validation and translation.
Their values must be finite numbers >=0 and map to internal
`dark_exposure_tolerance_s` / `light_exposure_tolerance_s`. Missing context,
`legacy`, or another profile yields `unsupported_parameter`; the adapter does
not silently change the grouping profile. Target-GLASS schema metadata exposes
`requires_grouping_profile`, which must be enforced in addition to structural
JSON Schema validation. `lightExposureTolerancePost` remains unsupported.

`localNormalization=true`, all LN tuning parameters, weighting methods,
rejection selections and other native algorithm controls fail with
`unsupported_parameter` for the GLASS target. A similarly named GLASS algorithm
does not count as a faithful implementation. This is distinct from WBPP
transport support, and is discoverable in the catalog and target-specific schema.

`build_wbpp_arguments()` emits `automationMode=true`, sorted settings, repeated
`file=...` and `dir=...` tokens, and optional `loadOnly`. It emits neither an
executable invocation nor shell quoting. WBPP discovers image roles from file
metadata; a file path is not an explicit frame-role manifest. The installed
parser splits each token at `=` and the host's script argument syntax uses
commas. Therefore commas, equals signs, NUL and line breaks are rejected in
transport values. Paths with spaces and Unicode are preserved.

## Local provenance and verification

`inspect_local_catalog("C:/Program Files/PixInsight/src/scripts/BatchPreprocessing")`
reads the caller's licensed installation and returns hashes, literal getter
names/types/lines, indexed declarations and observed script version. It does not
execute scripts, copy source bodies or automatically expand the allowlist. The
lexical inventory does not claim to discover conditional semantics, renamed
aliases, all UI fields or process-module algorithms.

Relevant installed source locations:

- `BPP-Automation.js:34`: indexed declarations; `:150`: suffix parsing;
  `:308`: scalar/dotted parsing; `:362`: repeated file and directory parsing.
- `BPP-ParametersManager.js:248`: direct integration enum imports; `:348`: LN
  imports; `:414`: accepted frame-selection metrics; `:676`: group import boundary.
- `BPP-Global.js:100`: Auto sentinel; `:103`: image type indexing;
  `:146`: script-defined weight and LN enums.
- `BPP-StackEngine.js:1171`: UI rejection-index conversion;
  `:1224`: symbolic rejection choices.
- `BPP-FrameGroup.js:178`: per-group dark optimization and following CFA/pedestal
  settings; `:1411`: automatic rejection choice.
- `BPP-GUI.js:6361`: LN grid scale semantics and `:6380`: UI bounds.
- `BPP-Processing.js:538` and `BPP-Operations.js:2387`: effective LN scale uses
  the shorter reference dimension; `:554` and `:2405`: explicit PSF choice mapping.
- `BPP-SubframeAnalyzer.js:679`: LN reference metric direction;
  `:718`: effective composite-reference frame-count selection.

Local runtime enum evidence:
`C:/wbpp195_benchmark_20261008/native_probes/native_enums_v1/native_report.json`,
SHA-256 `86346ee4adf2d013d791d2d193658b72fcdde3a9b1307fbd5ebe114abb61daea`.
The enum regression test checks this evidence when present; the static mapping
and invalid-value tests also run on machines without PixInsight.

Source hashes recorded during the audit:

| File | SHA-256 |
| --- | --- |
| BPP-Automation.js | `663e5d53cd4cf49e44e2c6f2a02d9b0771cd5fe99dff167e2b281377f55f7660` |
| BPP-ParametersManager.js | `7d34b4a8419318999a2bdaba755a2932e34bedea1cada8e138af580824fa90e4` |
| BPP-Global.js | `0872b4108032866d2bee5d64aa148c47845b7cc92956ff6c68a1df0ff86848f6` |
| BPP-FrameGroup.js | `6cffb0393606608e8eac19dbb026d3acd25752b28810feac413d990d4ed509f6` |
| BPP-Processing.js | `49763980f8443ed1003b846287c925fe9bd002b7140d256c45e0e8fa627237c6` |
| BPP-Operations.js | `04d4dda932b4c1511feae8b9c85d8e90b1a8c8f341fdae57cc733eecd1f3ebb4` |
| BPP-GUI.js | `603cd814d6b359d218a005a8ee35eab03f03987f941b540cbd41ec06e9aa885d` |
| BPP-SubframeAnalyzer.js | `d603ffc6930ae89e77116593572c864083d7dae8187702da797512296ad421d9` |

Run `python -m pytest tests/test_wbpp_parameters.py`. The optional installed-source
check skips when that licensed installation is absent or is a different version.
