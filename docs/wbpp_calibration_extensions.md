# Independent ImageCalibration branch extensions

`glass.engine.wbpp_calibration_extensions.calibrate_light` performs master
preparation, grouped overscan subtraction/cropping, optional true dark
optimization, flat calibration and normalization, target calibration, IC
cosmetic correction, and a common output pedestal/truncation on CUDA. Native
PixInsight is used only to generate development oracle fixtures.

The baseline `wbpp_gpu.calibrate_light` API remains unchanged. The extended API
accepts the same master arrays, pedestal and flat-clipping controls, plus:

| Argument | Meaning |
|---|---|
| `calibrate_bias`, `calibrate_dark`, `calibrate_flat` | Apply overscan/crop to the corresponding master. Dark also subtracts prepared bias; flat also subtracts prepared bias and dark. |
| `overscan_config` | Native `overscanEnabled`, `overscanImageX0/Y0/X1/Y1`, `overscanRegions` fields. |
| `optimize_darks` | Estimate dark scale independently for each target and calibrated master flat. |
| `dark_optimization_low/threshold/window` | Native optimization controls, passed to the independent optimizer. |
| `cfa_pattern` | Resolved row-major Bayer 4-character or X-Trans 36-character RGB tile. |
| `separate_cfa_flat_scaling_factors` | Estimate independent R/G/B flat factors for a CFA mosaic. |
| `channel_axis` | Explicit channel axis for 3-D arrays; 2-D arrays are monochrome. |
| `cosmetic_low/high`, `cosmetic_low/high_sigma`, `cosmetic_kernel_radius` | ImageCalibration's built-in dark-derived correction. |

The return type is `CalibrationResult`. Its audit contains the cropped origin,
prepared master controls/geometry, flat scaling factors, target dark factors,
optimization diagnostics, cosmetic map statistics and output `PEDESTAL` keyword.
It does not debayer the image. File adapters must resolve CFA metadata, input
pedestal keywords and normalized floating-point image decoding before calling.

`validate_overscan_config` and `validate_cfa_pattern` do not import CUDA or launch
processes. Rectangles are half-open. Each overscan row is
`[enabled,sx0,sy0,sx1,sy1,tx0,ty0,tx1,ty1]`, at most four rows. The target is
always overscan-processed when enabled; a master whose `calibrate_*` flag is
false must already match the cropped dimensions.

Overscan groups source rectangles by equal target rectangle, preserving first
occurrence order. Each source contributes one median, with strict normalized
sample bounds `float32(0.00002) < sample < float32(0.99998)`. Groups subtract the
Float32 average of those medians. A later group reads prior modifications.
Cropping follows all region subtractions. Negative samples remain available to
later calibration stages.

CFA flat scaling is not equivalent to casting each factor to Float32 and
dividing. Current native IC divides the Float32 sample by its Double-precision
color factor, then rounds once to Float32. Mono/RGB normalization instead uses
the audited vector reciprocal arithmetic. The two routes intentionally differ.
All factor estimation and normalization are performed on the GPU.

Ordinary calibration supports native mono-master broadcasting to an RGB target.
Built-in IC cosmetic correction requires a dark channel for every target
channel. The native mono-dark/RGB cosmetic case raises an access violation
(`channels_native_v1/native.log:175`); this API rejects that unsafe combination
with a stable `UnsupportedCalibration` error instead of emulating invalid reads.

The WBPP 3.1.2 script at `BPP-Processing.js:1925` sets `calibrateBias=true`,
`calibrateDark=overscan.enabled || masterBiasEnabled`, `calibrateFlat=false`,
and `optimizeDarks=frameGroup.optimizeMasterDark`. Flat frames are calibrated
individually before integration; callers must not calibrate their resulting
master a second time. IC noise/signal metadata is measured after this function
and then preserved through LPS and external CosmeticCorrection.

## Reusing fixed preparation within one job

For multiple targets in the same calibration group, the caller can prepare the
masters once without changing the scientific kernels:

```python
from glass.engine.wbpp_calibration_extensions import (
    prepare_calibration_context, calibrate_with_context,
)

# Use the original, uncropped target shape. Options are exactly the keyword
# arguments accepted by calibrate_light, including this job's generated masters.
context = prepare_calibration_context(raw_shape, **calibration_options)
for raw in this_jobs_raw_frames:
    result = calibrate_with_context(raw, context)
    # Consume result.pixels and the independent result.audit for this frame.
del context
```

The fixed dependency boundary is explicit:

| Prepared once | Fixed dependencies |
|---|---|
| Master pedestal removal, overscan and crop | The selected master pixels, their input pedestals, calibration flags and overscan configuration |
| Prepared dark bias subtraction | Prepared dark, prepared bias and `calibrate_dark` |
| Optional master-flat optimization and calibration | Prepared flat/bias/dark, `calibrate_flat`, optimization controls and CFA sampling |
| Flat scaling factors and normalized pixels | Prepared/calibrated flat, clipping factor and resolved CFA tile/scaling choice |
| IC cosmetic defect maps | Prepared dark, low/high toggles and sigma thresholds; target channels select the maps |

Every target still performs input pedestal/overscan/crop, its own dark factor
estimate, pixel calibration, ordered cosmetic replacement, output pedestal
selection and final truncation. Target IC measurements stay outside this API
and must still run for each frame. `input_pedestal_dn=` on
`calibrate_with_context` can override only that target's input pedestal; it
does not mutate the context. To change any other control, master, shape or
channel layout, construct a new context.

`PreparedCalibrationContext` is frozen. Its master pixels and masks own
immutable bytes, so modifying the original master arrays cannot alter a later
target and `setflags(write=True)` fails. Nested configuration/audits are frozen
internally. Both `context.audit` and each returned `result.audit` are detached,
ordinary JSON-safe dictionaries. Existing per-target audit fields and logical
operation order are preserved. Contexts cannot be pickled; there is no module
cache, disk cache or implicit cross-job reuse. The runner owns the lifetime and
must discard a context when its job/group ends. The original `calibrate_light`
signature remains a one-shot wrapper around the same two operations.

This first optimization retains prepared masters in host memory and still
uploads them for each target. The CUDA prepared-calibration kernel takes
constant master pointers and writes only its independent target buffer. No new
device-resident cache or kernel/reduction order is introduced. Memory retained
per context is the sum of its prepared Float32 master arrays and uint8 defect
maps, plus small metadata. It must not be shared across unrelated jobs.

The existing full200 `gpu_focus25_200/job.json` was inspected only as external
evidence: its first eight completed frames share flat scale
`0.46850362390896905`, while their target dark factors vary from
`1.0170481204986572` to `0.9999341368675232`. These observations support the
dependency separation; old numerical products are never inputs to a new job.
CPU-only orchestration tests verify call counts, target recomputation, immutable
ownership, geometry/type guards, no-pickle behavior and detached audits. They
do not establish GPU numerical parity or a speedup; those require a fresh run
from original inputs and external comparison by the integration owner.

Native oracle fixtures live outside the repository at
`C:/wbpp195_benchmark_20261008/expansion_v2/calibration/`:
`overscan_native_v1`, `overscan_boundaries_v1`, `cfa_native_v1`, and
`combinations_native_v1`, `channels_native_v1`, and
`optimized_combinations_native_v1`, and `rgb_flat_native_v1`. These cover 40 successful
native cases with complete-array bitwise equality on build16c. The unsafe
mono-dark/RGB cosmetic case has a preserved native access-violation trace and
is tested as an explicit rejection. `extensions_gpu_comparison.json` records
per-case pixel counts, hashes and processing audits.

`optimizer_combined_gpu_comparison.json` additionally verifies 21 native mono,
RGB, Bayer and X-Trans cases through the complete GPU optimization/calibration
wrapper: all 25 Float32 factors and 440,860 final pixels are bitwise equal.
This includes disabled optimization, absolute thresholds, odd/one-pixel
windows, negative correlation and a large-factor search bracket. The optimized
bias/flat cases above separately verify calibrated master-flat optimization
and the branch-specific fused/separate Float32 arithmetic.

Set `GLASS_WBPP_PARITY_ROOT` to the benchmark root to
enable complete-array native comparison tests. Evidence is reported separately
from code availability; a branch is not certified by compilation alone.
