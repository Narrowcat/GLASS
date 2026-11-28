# Native WBPP measurements, reference selection, and integration weights

This module is a precise input bridge for isolating WBPP stages. It imports native
measurements and implements the published weight equation and reference ordering;
it does not substitute GLASS `simple_snr`, fit native PSFs itself, or certify the
complete pipeline. Baseline: installed PixInsight 1.9.5 build 1706 / WBPP 3.1.2.

## Python interface

```python
from glass.engine.wbpp_measurements import (
    import_wbpp_measurements,
    integration_weights_from_xisf,
    select_registration_reference,
    select_ln_reference,
)

# Explicit IDs and full paths are mandatory. Preserve calibrated input/cache
# provenance; basename matching is not accepted by the importer.
measurements = import_wbpp_measurements(
    "snapshot/WeightedBatchPreprocessing-001-cache_v3-pxi.cache",
    {"F000061": "run/calibrated/LIGHT_H_0001_c.xisf"},  # Add every measured input.
    cache_key="native configuration hash",
)

# Eligible IDs must come from actual registration outcomes in group order.
ln = select_ln_reference(measurements, registered_ids,
                         metric="PSFSignalWeight", max_integrated_frames=20)

# This is a different stage: derive II weights from its exact image input table.
# Do not glob a registered directory, which may include stale/failed outputs.
weights = integration_weights_from_xisf({
    "F000061": "run/registered/LIGHT_H_0001_c_r.xisf",  # Add every II input.
})
```

All functions return JSON-compatible dictionaries except
`select_registration_reference`, which returns one source ID. Native failure,
ambiguous cache configuration, missing measurements, duplicate IDs/paths, invalid
numbers, and unsupported property encodings raise `ValueError`. Failed native
measurements must be excluded explicitly; their records cannot be invented.

The measurement document has `kind="wbpp_subframe_measurements"`, a cache SHA-256,
the exact cache key, explicit `source_id`/`measured_path` rows, numeric `metrics`,
native rejection flags, and cached file modification times. It does not assert
that current image pixels still match the cached measurements. For the baseline
WBPP configuration, FWHM is in pixels; median, MAD, Mstar and noise use normalized
sample units. Console median/MAD/Mstar are multiplied by 65535 and printed with
three decimals, so parsing those displayed values loses precision.

Automatic registration reference selection chooses the largest detected star
count among frames at the lowest binning, preserving original order for ties.
Manual reference selection overrides this rule and should be passed through.
LN selection supports `PSFSignalWeight`, `PSFSNR`, `Mstar`, `median`, and
`numberOfStars`. Mstar and median sort ascending; the others sort descending.
Integrated LN references select `max(3, min(max_frames, floor(active_count/3)))`
frames if at least three are active; otherwise the single best frame is used.
The API models normal active frames, excluding the interactive dialog's internal
`__integrated__` sentinel objects.

## PSF weight is a specific calculation

`integration_weights_from_xisf` decodes exact inline Float64 vectors for
`PCL:Signal:PSFTotalFlux`, `PCL:Signal:PSFTotalMeanFlux`, `PCL:Noise:MStar`,
`PCL:Noise:NStar`, and `PCL:Noise:Sigmas`. It evaluates the published PCL equation:

```text
PSFSW = (5.326e-6 * totalFlux * totalMeanFlux) / (9.0e6 * sigmaN * MStar)
```

The Nstar estimate substitutes for nonpositive sigmaN. Results are normalized by
the maximum in each channel, as in the observed ImageIntegration report. The
document has `kind="wbpp_integration_weights"`; each row provides raw
`psf_signal_weight`, `normalized_weight`, native properties, and XISF header
SHA-256. Both weight fields are per-channel arrays, including monochrome images.
Rounded FITS keywords and console values are refused. Unsupported compressed or
non-inline vectors fail explicitly; they are not silently approximated.

SubframeSelector descriptors and ImageIntegration weights remain separate inputs.
In this benchmark the registered images retained ImageCalibration's native PSF
and noise properties; ImageIntegration reused these estimates, so its computed
absolute weights happen to agree exactly with the corresponding descriptors.
This equality is verified for this input lineage, not assumed for other pipelines.

## Real 200-frame evidence

Artifacts on the physical C drive:

- `C:/wbpp195_benchmark_20261008/evidence/wbpp_native_measurements.json`: all 200
  full-precision descriptors, raw-to-calibrated bindings, registered eligibility,
  reference rankings and native cache hash.
- `C:/wbpp195_benchmark_20261008/evidence/wbpp_native_integration_weights.json`:
  the final ImageIntegration table's exact 193 image IDs, matching XNML/XDRZ
  paths, full-precision weights and header hashes.

All 193 computed normalized weights agree with the native log's six-decimal
values to rounding error (maximum absolute difference `4.994890407949981e-7`).
The largest raw weight is `1.4687054106185975`, from `LIGHT_H_0135`.
The selected LN 20-frame set and ordering exactly reproduce the native LN
reference ImageIntegration input table. There are 194 files in the registered
directory, demonstrating why a directory glob is insufficient to establish the
native 193-frame input set.

Automatic reference choice would be `LIGHT_H_0135`; the successful native run
explicitly used manual registration reference `LIGHT_H_0001`. These are recorded
as different rules, not treated as a discrepancy in the automatic ranking.

## Registration facts for the next implementation step

The same native log contains 193 executed entries reporting homographic
projection with Lanczos-3 interpolation and clamping threshold 0.30. Thus `Auto`
resolved to Lanczos-3 for this dataset, while a full automatic policy for other
scales still needs verification. The installed 2026 PCL Lanczos implementation
also corrects the zeroth and first kernel moments before convolution. Merely
adding clamping to GLASS's current normalized Lanczos kernel cannot reproduce
that implementation. Native star matching used five-sided polygons and a
homography, while existing GLASS matching uses triangles and a similarity model.

Local primary sources inspected (vendor code is not copied into this project):

- `C:/Program Files/PixInsight/src/scripts/BatchPreprocessing/BPP-SubframeAnalyzer.js`:
  lines 83–136 (automatic registration reference), 378–633 (SubframeSelector
  measurements and console units), 671–737 (LN ranking/count).
- `C:/Program Files/PixInsight/include/pcl/PSFSignalEstimator.h`: line 261,
  the documented PSFSW equation.
- `C:/Program Files/PixInsight/include/pcl/LanczosInterpolation.h`: lines 76–112,
  moment conditions; lines 367–391, negative-lobe clamping and convolution.
- `C:/wbpp195_benchmark_20261008/wbpp/logs/20261008134030.log`: line 3616 (`Auto`),
  line 3726 (executed interpolation), final integration process at line 18039
  onward (consult exported input-table line provenance for the exact location).

The installation also contains PCL `StarDetector.cpp`, `PSFFit.cpp`,
`PSFEstimator.cpp` and `PSFSignalEstimator.cpp`. These make deeper measurement
analysis possible; the native SubframeSelector process implementation is not in
the installed process source tree. Importing its results closes the input
ambiguity for stage tests, while an independent full native-measurement algorithm
remains separate work.
