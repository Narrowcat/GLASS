# Executable WBPP calibration primitives

`glass.engine.wbpp_calibration` implements calibration operations that can be
called independently and connected to the resident engine. It changes no legacy
default. It is an independent NumPy reference implementation with float32 pixel
arithmetic, explicit units and per-call audit metadata. The separate CUDA port
executes image arithmetic and pixel statistics on the GPU; neither implementation
requires PixInsight at runtime. Native software is used only to capture test oracles.

## Implemented corrections

| Previous resident behavior | New executable operation |
| --- | --- |
| Stack raw flats, then subtract bias and normalize the master | `calibrate_flat` subtracts the selected masters and truncates each individual flat before any integration. |
| Normalize the resulting master by its median | `flat_normalization_coefficients` computes individual calibrated-flat locations and separate output/rejection multipliers relative to a chosen reference frame. These feed the integration engine before rejection and combination. |
| Interpret `0.05` as a minimum flat response | `flat_scale` treats `flatScaleClippingFactor=0.05` as two-tail sample trimming. `calibrate_light` normalizes the master flat by that robust mean, retaining responses below 0.05. |
| A zero-valued flat effectively becomes 0.05 | Calibration divides by `max(normalized_flat, 1e-15)` and truncates the final image, matching tested native behavior. |
| Output pedestal is an arbitrary addition in legacy DN units | Literal and automatic pedestals use explicit 16-bit DN units divided by 65535, are added after calibration, and are followed by truncation to [0,1]. |
| Exposure ratio automatically scales an unoptimized dark | The supplied unoptimized dark has factor 1. Native optimization is explicitly unsupported instead of being substituted with exposure-ratio scaling. |

## Callable API and integration

All image arguments use **normalized floating-point intensity units**, with 1.0
representing full scale. The caller must convert unsigned 16-bit detector DN with
division by 65535 where appropriate; do not infer that conversion from an image's
maximum pixel or apply it to data already normalized by its reader.

```python
from glass.engine.wbpp_calibration import (
    calibrate_flat, calibrate_light, flat_normalization_coefficients,
)
from glass.engine.wbpp_integration import AffineNormalization, integrate_stack
import numpy as np

# All arrays are normalized float32 images. The matching planner selects masters.
flats = [calibrate_flat(raw, master_bias=bias).pixels for raw in raw_flats]
normalization = flat_normalization_coefficients(flats, reference_index=0)

# Integration's rejection policy must also be explicitly selected and validated.
# Use normalization.output_scale and normalization.rejection_scale independently;
# do not normalize the images twice. See wbpp_integration's API for its policy.
output_transform = AffineNormalization(
    mode="multiplicative", scale=normalization.output_scale,
    source="calibrated_flat_locations",
)
rejection_transform = AffineNormalization(
    mode="equalize_fluxes", scale=normalization.rejection_scale,
    source="calibrated_flat_locations",
)

# master_flat is the calibrated-flat integration result, before IC robust scaling.
light = calibrate_light(
    raw_light,
    master_dark=raw_master_dark,  # already includes bias: do not subtract bias again
    master_flat=master_flat,
    flat_scale_clipping_factor=0.05,
    output_pedestal_mode="auto",
    auto_pedestal_limit=0.0001,
)
calibrated_pixels = light.pixels
per_frame_pedestal_dn = light.audit["output_pedestal_dn"]
```

`calibrate_flat` and `calibrate_light` return `CalibrationResult(pixels, audit)`.
The audit records the actual pedestal, clipping counts, enabled masters, flat
scaling factor and divisor guard. `flat_scale` returns a scalar;
`normalize_master_flat` applies the native vector/remainder arithmetic, and
`flat_reciprocal_coefficients` exposes both scalar coefficients for independent
verification. The normalization
helper returns `FlatNormalization(locations, output_scale, rejection_scale, audit)`.
The two normalization vectors are separate arrays even when their values agree.
Their reference brightness is retained, rather than setting every flat to unit
median. Explicit `location_estimates` can be injected from independently verified
measurements. Otherwise locations are medians after excluding samples at/beyond
one DN from either normalized range endpoint, following the public PCL reference.

Input pedestals are removed before master subtraction. The helper
`resolve_input_pedestal_dn` supports literal, `PEDESTAL`, and custom keyword modes.
Default `PEDESTAL` uses the absolute value of a negative acquisition keyword;
custom keywords preserve sign. The caller resolves **each target and each master**
independently and passes the corresponding `*_pedestal_dn` arguments. No metadata
is silently consumed twice or inferred from filenames.

When both bias and dark are supplied, both are enabled. `calibrate_dark=True`
subtracts the supplied bias from the dark before calibrating the target. The WBPP
matching caller normally omits bias when a nonoptimized dark already includes it.

Resident integration points:

1. `_load_or_build_matching_masters`: replace the raw-flat stack followed by
   `_normalize_resident_master_flat` with per-flat calibration and the two explicit
   normalization streams before integration. Preserve every source frame ID and
   every normalization scalar in master cache provenance; bump the cache builder.
2. Light calibration: use robust master-flat scaling, the 1e-15 divisor guard,
   unoptimized dark factor 1, and per-frame output pedestal/truncation. Port this
   reference arithmetic to GPU kernels and compare stage outputs before promoting
   the route. A legacy `flat_floor=0.05` must not reappear in the new route.
3. Preserve pedestal metadata through registration/LN. Removing pedestal later is
   an explicit integration-stage operation. Do not remove it before LN merely
   because it was recorded here.

## Native 1.9.5 observations and limits

The probes use the installed PixInsight 1.9.5 build 1706 executable in a separate
instance managed by the native-probe agent. This implementation does not launch
PixInsight. Captured inputs, parameters and outputs are under
`C:/wbpp195_benchmark_20261008/native_probes/`.

| Fixture | Result against native float32 output |
| --- | --- |
| `native_v2` and `native_v4`: literal pedestal 0 and 100 DN | Bitwise equal, all pixels |
| Both versions: automatic limit 0.0001, 0.001, 0.01 | Pedestals 254, 209, 155 DN; bitwise equal, all pixels |
| `native_v2`: flat clipping fractions 0, 0.05, 0.25 | Bitwise equal, all pixels |
| Nonlinear `native_v4`: fractions 0, 0.05 and 0.25 | Bitwise equal, all pixels |
| `native_v4/ic_dim_flat`, responses down to 1e-6 | Bitwise equal; no artificial 0.05 floor |
| `calibration_edge_v2/flat_constant` | Bitwise equal |
| `calibration_edge_v2/flat_step` | Bitwise equal |
| `flat_scalar_rounding_v1/tail1`, 129x129 | Bitwise equal, including the one-pixel scalar remainder |
| `flat_scalar_rounding_v2/trim29_tail8`, 10x20, clipping 0.145 | Bitwise equal; float32 trimming count 29 and eight-pixel scalar remainder verified |
| Full 6422x9600 light with supplied native masters | Independent CPU and CUDA each match all 61,651,200 native Float32 bit patterns; automatic pedestal 1 DN |

The former 1–2 ULP discrepancies have been eliminated. Tests compare `uint32`
representations without tolerances. No fitted intensity transform or excluded
border was used. Full-image evidence is recorded in
`evidence/independent_calibration_cpu_full_comparison.json` and
`evidence/independent_calibration_gpu_full_comparison_v2.json` under the benchmark
root. This verifies calibration of one light using supplied masters; master
generation, cosmetic correction and measurement were explicitly outside this run.

Native robust flat scaling has a significant boundary-tie behavior: it includes
**all samples equal to the two selected order-statistic boundaries**, but still
divides by the nominal `N-2*trim` count. For a constant 0.5 master flat with 16384
pixels and 5% clipping, native scaling is about 0.55554 rather than 0.5. Native
constant and stepped-flat probes confirm this behavior, so the implementation
preserves it instead of substituting a conventional trimmed mean. Native clipping
is restricted to [0,0.25]. Its trimming count multiplies float32 pixel count by
float32 clipping fraction before truncation, unlike Python double arithmetic.

Automatic pedestal converts its limit to float32, promotes that value to double,
then multiplies by the integer pixel count. The selected tail sample is converted
to DN using a float32 multiplication by 65535, then a signed-int32 conversion
rounded to nearest even. Finite in-range results are clamped to 1–1000 DN.
**Integer overflow produces INT_MIN and therefore 1 DN**, which was necessary to
match the full-image oracle containing negative values divided by zero flats.
For **rank zero** (for example 64x64 or 100x100 at limit 0.0001), the old public
source indexes before the tail array. Native probes
returned both 1 DN and 1000 DN under these conditions. This unstable edge raises
`UnsupportedCalibration`; the implementation does not fabricate a deterministic
equivalent. Explicit literal pedestal remains available for such small images.

### Exact native flat reciprocal model

Read-only inspection of the installed `ImageCalibration-pxm.dll` establishes a
vectorized path that differs from ordinary correctly rounded division. For a
positive float32 scale with exponent bits `e` and mantissa bits `m`, the audited
Intel Core i9-14900KF reciprocal estimate is reconstructed with integer arithmetic:

```text
bin = m >> 12
d = 4097 + 2*bin
q = (33554432 + d//2) // d
seed_bits = ((253-e) << 23) | ((q-4096) << 11)
r = float32_from_bits(seed_bits)
square = RN32(r*r)
twice = RN32(r+r)
vector_coefficient = FMA32(-square, scale32, twice)
scalar_coefficient = RN32(1/scale32)
```

All 8,388,608 float32 mantissas in [1,2), plus 200,000 samples across exponent
fields 75–189, matched the hardware estimate bit for bit. The production code
uses the integer formula; it executes no x86 instruction, native DLL or lookup
table. Float64 exactly represents the intermediate product/subtraction here,
followed by a single Float32 rounding, so the Python reference also needs no
platform-specific FMA library. CUDA uses explicit round-to-nearest operations
and a float32 fused multiply-add.

The vector coefficient applies through `16*floor(N/16)` samples; the remainder
uses the scalar coefficient. Installed PCL `Image.h:279-287` and
`src/pcl/Image.cpp` align thread partitions to 64 samples, retaining this boundary
independently of thread count. The two new small native probes verify both paths.
This is a model of the audited build and host arithmetic, not a claim that every
CPU implements the same approximate reciprocal. Scales whose reciprocal square
would enter unverified subnormal arithmetic are rejected.

The native module SHA256 is
`b095e2fe091b184bcad297d4eab44e74d0cfc3d83364db404fd55d890230103a`.
`evidence/calibration_arithmetic_audit.json` records the hardware enumeration,
hash and inspected RVAs: flat vector reciprocal `0x5acb9..0x5acc9`, scalar
remainder `0x5ad35..0x5ad39`, flat trimming `0x795ba4..0x795bd3`, and pedestal
conversion `0x2069e..0x206bf`.

These fixtures do not certify complete ImageCalibration or WBPP equivalence.
Dark optimization, overscan, CFA, cosmetic defect detection/correction, native
noise/PSF measurements and final master rejection are outside this module. Missing
or nonfinite data is rejected rather than silently approximated. The flat location
estimator's full native range-boundary behavior still needs dedicated II probes.

## Evidence and validation

The installed WBPP `BPP-Processing.js:875` configures flat output Multiplicative
and rejection EqualizeFluxes normalization. Lines 1926-1932 configure master
calibration and `flatScaleClippingFactor=0.05`; lines 1954-1956 configure light
pedestal. The actual benchmark process declarations are in
`wbpp/logs/20261008132740.log`, at flat calibration line 690, master-flat integration
line 1091 and light calibration line 1446.

The installed `doc/tools/ImageCalibration/ImageCalibration.html` describes
trimmed-mean flat scaling, DN16 pedestal units and operation order. Installed
`include/pcl/Math.h:3781` gives the boundary-tie trimmed-mean rule. The official
[2023 ImageCalibration source](https://gitlab.com/pixinsight/PCL/-/blob/def4aea37a7b8214ae0a68645ff6d72192c8cfc6/src/modules/processes/ImageCalibration/ImageCalibrationInstance.cpp)
and [IntegrationFile source](https://gitlab.com/pixinsight/PCL/-/blob/def4aea37a7b8214ae0a68645ff6d72192c8cfc6/src/modules/processes/ImageIntegration/IntegrationFile.cpp)
provided mathematical candidates, then current native probes checked them. No
vendor implementation was copied into the project; native-version parity is not
inferred from the older source alone.

Provenance hashes:

```text
native_v4/config.json
a828db2170ed4fa82d5ca52dba5263fa6af2e704e2d755cdede61c432cf57d61
calibration_edge_v2/config.json
e0939abb7a59b574ec3a16edb61c820bd3105b2a2041c7180d2a3823a89b5323
```

`tests/test_wbpp_calibration.py`: **43 passed**, including available native oracle
cases. External native fixtures are explicitly skipped when absent on another
machine; deterministic arithmetic and order-of-operations tests remain portable.
Ruff passes. The full-image CPU and CUDA comparisons are separate recorded
experiments, not implicit claims about the legacy resident pipeline.
