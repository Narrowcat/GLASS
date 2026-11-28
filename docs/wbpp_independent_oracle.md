# Independent implementation: native development oracles

`tools/wbpp_independent_oracle.py` launches a fresh hidden PixInsight instance to
generate numerical reference data. This tool is **development-only**. It is not
part of the independent GPU runtime and does not implement scientific algorithms.
It never attaches to or terminates an existing user instance. A timeout stops only
the child PID it created. Concurrent small jobs require distinct output directories;
do not share mutable process caches or invoke WBPP settings persistence.

The verified local baseline is PixInsight 1.9.5 build 1706, PJSR 2.0, WBPP 3.1.2.
The harness uses the **built-in native** `StarDetector`, `PSF` and
`RANSACPointMatcher`. Do not include their legacy same-named `.jsh` implementations:
these can shadow the built-in objects and generate a different reference.

## Run a probe

Create a fresh directory on the actual C: SSD, with `config.json`:

```json
{
  "root": "C:/wbpp195_benchmark_20261008/native_probes/example_v1",
  "cases": [
    {
      "name": "stars",
      "kind": "StarDetector",
      "image": "C:/path/to/input.xisf",
      "parameters": {"fitPSF": false},
      "fit_functions": ["Moffat4", "Auto"],
      "fit_limit": 32,
      "fit_tolerance": 0.000001
    }
  ]
}
```

```powershell
.venv/Scripts/python.exe tools/wbpp_independent_oracle.py --root C:/wbpp195_benchmark_20261008/native_probes/example_v1 --timeout 300
```

Existing reports are never overwritten by the launcher. To regenerate only the
NumPy exports from existing native results, use `--collect-only`.

`prepare_raw_crop(root, source_root, crop_xywh, counts)` is a Python development
utility for shared end-to-end inputs. It copies unscaled FITS stored samples and
preserves their BITPIX/BZERO/BSCALE/ROWORDER cards; it changes only dimensions,
removes stale checksums and appends crop history. Every crop is reread and checked
byte-for-byte, and `input_manifest.json` records source/output hashes and metadata.
Do not read scaled unsigned pixels and then accidentally discard BZERO: prior
legacy crop fixtures had that issue. The new 84-frame fixture is under
`C:/wbpp195_benchmark_20261008/independent_pipeline_crop_v1/input`, with 20 bias,
20 dark, 20 flat and 24 light raw crops at x=3776,y=2187,w=2048,h=2048. It contains
no native calibration or registered intermediates.

The 84-raw native baseline completed in `independent_pipeline_crop_v1`: 24/24
light registrations and LN models succeeded. `native_baseline` contains actual
WBPP preparation and logs; `native_final/final_light` contains the separate native
final integration and both rejection maps. `native_evidence.json` lists stage
artifacts/hashes, all 24 native homographies, exact reference selection and actual
process parameters; `native_exports` includes all master images and embedded
rejection maps. Registration selected LIGHT_H_0019. The native LN reference uses
8 of 24 images, with Winsorized rejection; maxIntegratedFrames=20 is a cap. Final
24-frame rejection resolves to ESD. This is development truth data, not a claim
that the independent pipeline already matches all of these stages.

`launch.json` records the exact command, owned PID, elapsed wall time, exit state,
executable/config/script hashes, and hashes of existing absolute input file
references. Native case failures cause exit code 1 even when PixInsight exits 0.
`native_report.json` records per-case success, effective parameters, full-precision
measurements and errors. `native.log` contains the platform console. Each native
process additionally saves its before/after `toSource()` with table column names.

The collector saves native XISF samples as `.npy` without normalization or changing
their dtype; Float64 remains Float64 and UInt8 maps remain UInt8. It supports native
uncompressed attachment and embedded-base64 storage. `.header.xml` preserves exact
metadata. `pixel_summary.json` hashes both native files and decoded sample bytes.

## Supported cases

| Kind or process | Inputs and output |
| --- | --- |
| `StarDetector` | `image`, optional `parameters`; captures native defaults, effective controls, full star catalog, `structureMap()` and `structures()` images. Optional `fit_functions`, `fit_limit` run high-level `PSF.fitSource()` on the detected catalog. |
| `PSF` | `image`, `sources` or `source_file` containing `sources`, `function`, `circular`, `tolerance`, `growth`. Each source has `center:[x,y]`, `rect:[x0,y0,x1,y1]`, or scalar x/y/x0/y0/x1/y1 fields. `center_offset` only affects scalar x/y inputs; default 0. Records exact inputs and all native PSF fields. |
| `PSFSamplingAudit` | `image`, `source_file` with centers and rectangles. Reconstructs the public PSFEstimator adaptive control loop with native `Image.median` calls. This is an explicit audit, **not** hidden PSF state or a native FMatrix median oracle. |
| `ImageStats` | `image`; median/MAD/Sn/mean/stdDev/two-sided MAD/BWMV, default noiseKSigma and noiseMRS layers 2–6. `background_scale` exports native MMT background residual. Optional `mmt_layers:[1,2,...]`, `mmt_resample:0.25` exports nearest-neighbor resample and each native MMT residual. |
| `WaveletTransform` | `image`, `kernel_file` with `shape` and coefficient array selected by `kernel_key` (default `raw_float32`), optional `layers` and `layer_state`. Exports native `Image.aTrousWaveletTransform()` layers. Also records source `Image.noiseKSigma(j=1)` explicitly labeled as the built-in scaling function, not custom-layer KSigma. |
| `GaussianConvolution` | `image`, `sizes:[3,5,...]`; native square median3, Gaussian matrix and central row, full/separable smooth images and high-pass truncate/rescale images. Optional `kernel_file` injects explicit matrix/row arrays by size, and `horizontal_only:true` also exports separable convolution with an identity column kernel. Public API kernels must be checked against detector-internal kernels before claiming equivalence. |
| `RANSACPointMatcher` | `fixture` JSON with `reference`/`source` Nx2 arrays; optional `parameters`. Records exact native H, index, RMS, iterations, validity and defaults. |
| Native process | `process` is ImageCalibration, ImageIntegration, SubframeSelector, StarAlignment or LocalNormalization; `parameters` has exact native names. Enum values use `{"enum":"Moffat4"}`. Executes globally; `dump_only:true` exports defaults without execution. Captures all generated windows, including IC cosmetic maps. |

Top-level `conversions:[{"source":"...fits","target":"...xisf"}]` uses native
open/save before cases. This is necessary for some synthetic master files: IC
rejects minimal XISF masters without native metadata. Cases execute in list order,
so later cases can consume a preceding native master or calibrated output.

## Semantic limits established by probes

- PJSR `PSF.fitSource()` is a **high-level adaptive fitting wrapper**, not a direct
  fixed-rectangle call to C++ PSFFit. It applies the internal half-pixel center
  transformation and adaptive sampling. Pass detector `pos` unchanged when testing
  that wrapper. `bounds()` and `fwtmBounds()` are fitted PSF width bounds, not the
  final sampling rectangle. Fit failures remain in the per-source output.
- The public `StarDetector.structureMap()` path must be distinguished from every
  preprocessing option used internally by `stars()`; a map match alone does not
  prove catalog or noise-reduction parity.
- `mmtBackgroundResidual()` can return a compact vector shorter than the source
  image. Such output is exported through JSON to a 1-D Float32 `.npy`, preserving
  native order without inventing pixel positions. PJSR's typed-array file writer
  caused a caught native access violation on this build; JSON export avoids it.
- Configuration defaults are captured from the actual installed module. Current
  IC defaults include saturationThreshold=1, saturationRelative=false,
  noiseLayers=1, PSFType_Moffat4. StarAlignment.Auto=10 and Lanczos3=4.
- Convolution cutover is host performance data, not universally the PCL fallback.
  This machine's read-only `performance-pxi.settings` reports separable versus
  nonseparable cutover **17**, FFT versus nonseparable **65**. The XML fragments
  and file hash are in `independent_gaussian_horizontal_v1/host_convolution_cutover.json`;
  native size9/full and size17/separable probes independently corroborate it.
- Native process output tables contain 64-bit counters; exactly representable
  integers become JSON numbers, larger values become decimal strings. Nonfinite
  measurements become explicit strings, preserving the distinction from zero.

## Executed evidence

All following directories are under `C:/wbpp195_benchmark_20261008/native_probes`.

| Directory | Reference captured |
| --- | --- |
| `independent_masters_v1` | 20 bias WSC, 20 dark WSC, 20 native flat calibration, flat ESD and no-rejection integrations. |
| `independent_masters_median_v1` | Small WSC median/threshold ULP boundary cases. |
| `independent_cc_v3`, `independent_cc_v4` | 8 and 12 small IC correction combinations, exact maps and calibrated pixels; native-converted synthetic masters. |
| `independent_cc_full_v1` | 61,651,200-pixel real raw/master calibration with high-pixel correction and correction map. |
| `independent_cc_tiny_v1` | Two tiny-scale dark-map cases probing the DLL wrapper's scale-degeneracy condition. |
| `independent_measurement_v1` | Synthetic 256×192 star catalog/structure maps and 8 PSF fits. Stats case failed only at export of additional MMT layers; completed rerun below. |
| `independent_measurement_v2` | Complete small image statistics, MMT residual, resampled image, layers 1–6. |
| `independent_psf_centers_v1` | Same 8 PSF inputs with no explicit added center offset. |
| `independent_real_stars_v1` | Real 2048² calibrated image: 57 detections, first 32 Moffat4 and Auto fits. |
| `independent_detector_edges_v1` | Ten small clean/noisy boundary, saturation, clustered-star and filter-control cases. |
| `independent_gaussian_v1` | Native Gaussian kernels and full/separable smooth/high-pass images; IC default instance. |
| `independent_gaussian_float_v2`, `independent_gaussian_horizontal_v1` | Explicit independently derived Float32 kernels passed into native convolution; isolated horizontal outputs. |
| `independent_measurement_process_v1` | Synthetic IC/SS full metric tables and IC metadata. |
| `independent_noise_algorithms_v1` | Synthetic and real IC KSigma, and real IC NStar, all with evaluateSignal=false. |
| `independent_real_measurement_v1` | Real 1024² crop IC, standalone SS and inherited-metadata SS metrics; source crop/hash explicit. |
| `independent_real_measurement_v3` | Real crop compact MMT residual vector; native StarAlignment default instance. |
| `independent_mmt_zero_v1` | 512² positive-background and zero-border/hole MMT residuals. |
| `independent_ransac_v1` | 400 point native RANSAC correspondence fixture, H/index/iterations/RMS. |
| `independent_registration_pair_v1` | Two real 2048² catalogs (57/74 sources) plus actual native StarAlignment H, matched coordinates and Lanczos3/clamp0.3 registered output. |
| `independent_psf_sampling_v1` | Public-loop/native Image median adaptive sampling audit for 32 real sources; explicitly not hidden PSF state. |
| `independent_additive_scale_v3` | Equal-weight AdditiveWithScaling output and local rejection normalization, 3/20 frame no-rejection and 20-frame ESD. |
| `light_rejection_auto_v1` | Algorithm selections for 3/6 percentile, 7/14 WSC, 15 ESD samples, including clipped/threshold ULP edge pixels. |
| `independent_ln_wavelet_v1` | Four native layer1 outputs for the explicit decimal-rounded 5×5 LN kernel. |

Failed attempts remain in their original directories. They are not numerical
acceptance evidence. Numerical comparisons and implementation acceptance belong
to each algorithm's separate test report; this exporter only generates truth data.

Expansion probes also support native `CosmeticCorrection`, `FastIntegration`,
and `DrizzleIntegration`. Each process records its actual constructor defaults,
enum values named by its default instance, configured values, and result fields.
An `enum_names` list requests additional constructor constants without execution;
`dump_only: true` records the instance and returns.

For development scripts that need installed JavaScript engines or a custom
output protocol, use `--root <fresh-launch-directory> --script <script.js>`.
The script is run in a new hidden PixInsight process, with startup scripts and
update checks disabled. It owns its output files; this mode does not assume a
`native_report.json` schema or automatically collect image data. The launch record
captures the script and executable hashes, exact arguments, owned PID, elapsed
time, and exit/timeout status. A timeout terminates only that owned process.
Existing launch records are rejected to preserve earlier evidence.

In the native report, `ok: true` means that the native call returned successfully.
Inspect its per-frame output table, log and output files before treating it as a
successful scientific result: FastIntegration can return success after excluding
every input and generate no integration. Invalid-data LocalNormalization results
can likewise contain an XNML file with zero geometry; preserve that failure
evidence instead of treating it as a usable normalization model.
