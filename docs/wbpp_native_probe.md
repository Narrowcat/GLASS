# Native WBPP numerical reference probes

`tools/wbpp_native_probe.py` runs explicit ImageCalibration / ImageIntegration
instances in a separate hidden PixInsight process. It writes deterministic small
inputs, a JSON configuration, requested process instances, actual output arrays,
native console logs, checksums and a per-case completion report. It does not
implement those native algorithms or certify whole-pipeline equivalence.

```powershell
.venv/Scripts/python.exe tools/wbpp_native_probe.py --root C:/wbpp195_benchmark_20261008/native_probes/new_calibration
.venv/Scripts/python.exe tools/wbpp_native_probe.py --root C:/wbpp195_benchmark_20261008/native_probes/new_integration --suite integration
```

Each new run needs a fresh root. `--prepare-only` writes inputs/configuration;
`--existing-config` executes an explicit existing configuration; `--collect-only`
extracts `.npy` arrays and pixel summaries from saved native outputs. Native
enumeration values use `{"enum": "Rejection_ESD"}` in the configuration rather
than guessed GUI indices. `native_report.json` exports observed numeric enums.
The launcher uses `-n --automation-mode --no-startup-scripts` and `--force-exit`;
a timeout terminates only its own process. A zero PixInsight exit code is not
treated as proof that every native process succeeded.

Reference evidence from PixInsight 1.9.5 build 1706 is kept on the physical C:
SSD under `C:/wbpp195_benchmark_20261008/native_probes/`:

| Evidence directory | Actual scope and finding |
| --- | --- |
| `native_v4` | 18 successful small IC/II cases. Literal/automatic pedestal, nonlinear flat scaling, dark-based high-pixel correction, GESD and range rejection. |
| `calibration_edge_v2` | Constant and stepped flat masters confirm inclusive trim-boundary treatment, including the surprising constant-flat scale. |
| `calibration_edge_v1` | Small 64x64 automatic-pedestal probes returned 1 DN; an earlier small-FITS fixture returned 1000 DN. Rank-zero behavior is not a stable algorithm contract. Two initial master-format cases failed and remain recorded as failures. |
| `integration_v2` | Independent 3/8/15/50-frame stacks, GESD alpha/fraction changes and Winsorized sigma clipping; all 16 native runs completed. |
| `integration_edges_v2` | Native readback proves nominal-range XISF input values below 0/above 1 are clipped before integration. Zero/one/two accepted samples and all-statistical-rejection cases are separately represented. |
| `ln_constant_v1` | Three identical constant 9600x6422 images with a real saved XNML isolate coefficient application; no output rescaling occurs. |
| `ln_apply_v1` | Three identical real registered images with the same XNML; native II rescales the result and treats original zero samples specially. |
| `native_enums_v1` | Runtime enum values, including Average=0, ESD=8, PSFSignalWeight=7, LocalNormalization=5, LocalRejectionNormalization=3. |
| `ln_rejection_v1` | Controlled constant XNML offsets separate local rejection normalization from output normalization. A normalized zero sample is excluded from a weighted denominator: the native result is 0.375, not 0.25. |
| `ln_application_recovery_v1` | Twenty independent no-rejection native integrations preserve Float64 outputs, allowing rescaling to be inverted when investigating rejection-normalization rounding. |
| `hybrid_api_crop_final_v1` | Native final II on the exact nine registered/XNML pairs produced by the public API smoke job. Master and both rejection maps each match all 4,194,304 GPU output pixels bit-for-bit. Explicit ESD, PSFSignalWeight, local output/rejection normalization and minimum weight zero. |

The raw artifact reports distinguish successful cases from failed experiments.
Numerical implementation comparisons are separate artifacts produced by the
calibration/integration/LN tests. Rounded console statistics are not pixel truth.
The collector preserves native Float32/Float64 storage in its NPY exports.

## Native preparation adapter

`glass.wbpp_native.prepare_config()` and `launch_prepare()` invoke the installed
WBPP script through calibration, measurement, frame rejection, registration,
LN-reference construction and full LN model estimation. `tools/wbpp_native_prepare.py`
is the source-checkout command entry point. The JavaScript adapter is packaged
with GLASS and includes the locally installed vendor script at execution time.

The adapter starts with WBPP defaults, imports explicit shared parameters, and
keeps the WBPP cache and running configuration in the job directory. It builds
the native pipeline with **`integrate=true`**, then removes only the final light
ImageIntegration operation. This preserves WBPP's pre-registration bad-frame
rejection and the native integration used to construct the LN reference.
`integrate=false` would omit bad-frame rejection and is not an equivalent
preparation method.

Input file/directory lists travel in the job's JSON configuration. The adapter
adds explicit files first, then expands directories with WBPP's native format
filters and FileList helper, retaining the vendor header reader and grouping
behavior. Only parameter arguments remain on the operating-system command line;
512 long input paths therefore do not consume the Windows 32767 UTF-16-unit
command-line budget. A final length check rejects oversized remaining arguments
before launch. Launch evidence includes transport kind, configuration hash,
input counts and exact command-line length.

The exported manifest comes from WBPP's actual groups and frame objects, including
all source files, surviving registered/XNML paths, exact SubframeSelector
descriptors, operation status and the deferred final integration. No directory
glob is used to infer accepted membership. Descriptors are not substituted for
final ImageIntegration PSF weights; those can be recovered from native Float64
XISF properties by `integration_weights_from_xisf()`.

`input_groups` is captured before any native operation executes. This preserves
raw bias/dark/flat membership even when WBPP later replaces a calibration group's
file list with the generated master. `input_inventory.json` deduplicates the
same light files appearing in PRE and POST groups; enabled flags are retained.
This inventory is input provenance, while process logs and operation outcomes
remain the evidence for which frames were actually processed.

The fixed profile disables final autocrop, RGB recombination and plate solving,
and rejects unsupported queued FastIntegration/Drizzle branches. Those derivative
outputs need separate support in the eventual integration backend. Preparation
uses native PixInsight processes and is not a GPU-only pipeline.

Actual crop runs:

- `wbpp_prepare_crop_v4`: 3 bias, 3 dark, 3 flat and 9 real 2048x2048 light crops;
  all nine reach registration and full LN, with final light integration deferred.
- `wbpp_prepare_filter_v1`: the same nine lights with `minWeight=0.8`; native WBPP
  rejects six before registration, then registers and normalizes the three survivors.
  The manifest records nine original members and three active members.
- `wbpp_prepare_esd_v1`: nine lights with explicit `rejection_4=8`; the manifest
  records requested/resolved ESD=8, Average=0, disabled fast/drizzle branches,
  native enums, successful operation status and one deferred final integration.

Auto rejection is resolved using the actual surviving group size. These 9/3-frame
preparation tests select Winsorized/Percentile rejection, respectively, when the
final algorithm is Auto. They do not certify a GESD-only final integration backend;
that backend must require explicit ESD or a sufficiently large surviving group.

## Group calibration settings

`prepare_config(..., group_overrides=[...])` carries native FrameGroup settings
separately from the 197 automation parameters. `--group-overrides file.json`
provides the same list to the source-checkout preparation CLI. For example:

```json
[
  {
    "selector": {"image_type": 4, "filter": "H"},
    "expected_matches": 1,
    "parameters": {
      "lightOutputPedestalMode": 0,
      "lightOutputPedestal": 100,
      "lightOutputPedestalLimit": 0.001,
      "ccData.enabled": false,
      "ccData.highSigma": 7,
      "optimizeMasterDark": true
    }
  },
  {
    "selector": {"image_type": 3, "filter": "H"},
    "parameters": {"overrideDark": {"image_type": 2, "exposure_s": 5}}
  }
]
```

Image types are native values: Dark=2, Flat=3, Light=4. Selectors only match PRE
groups; the second entry assigns a five-second dark group to flats. Selectors
can also include the actual group ID, binning, dimensions, exposure or an absolute
source-file path. Targets must match `expected_matches` (default one); references
must match exactly one compatible group. Unknown settings, ambiguous matches,
overlapping assignments and settings inapplicable to the target image type fail.

The native adapter applies the settings before execution initialization,
reconstructs groups through the vendor method, then reapplies and verifies them.
This is necessary because WBPP 3.1.2's reconstruction cache omits
`lightOutputPedestalLimit`. The manifest records `group_override_evidence` and
pre-execution `input_groups[].calibration_parameters`; `verify_group_overrides()`
checks those snapshots against the request. Native ImageCalibration instances are
also captured for nonempty override requests, including their actual target list,
master assignments, optimization, pedestal and automatic pixel-correction fields.
An empty list introduces no extra reconstruction or calibration-instance capture.

`group_parameter_catalog()` and `group_override_schema()` describe this bounded
interface. Nonempty `ccData.CCTemplate` is rejected: a template refers to a native
process icon, which must be explicitly imported into the isolated process before
it can be used. It is distinct from automatic high-pixel correction inside IC.
The global automation parameter `pedestal` remains a subframe-weight formula
parameter and is never used as an alias for calibration output pedestal.

Verified native transport runs under `native_probes/`:

- `wbpp_group_overrides_v2`: literal pedestal 100 DN, preserved nondefault limit,
  automatic correction disabled, dark optimization enabled; Flat dark usage
  disabled. All nine real crop lights reached full LN. Native calibrated output
  headers carry PEDESTAL=100. The initial calibration-instance capture attempt
  did not intercept the native container and is recorded as an empty list.
- `wbpp_group_overrides_v3`: automatic pedestal limit 0.002, automatic high-pixel
  correction with sigma 6, explicit Light dark/flat references, and explicit
  Flat-to-dark assignment. The additional three dark fixtures use the real crop
  dark pixels with exposure metadata changed to 2.0625 seconds solely to test
  assignment. All nine lights reached full LN. The corrected container wrapper
  captured actual native IC instances; all ten process-parameter checks passed.
  Native IC stores the limit as Float32 (0.0020000000949949026), while the native
  FrameGroup retains the requested JavaScript value 0.002.

These validate parameter transport and native execution. They do not establish
standalone GPU implementations of calibration or cosmetic correction templates.
