# WBPP / StarAlignment homography resampling reference

As of 2026-10-08, `glass.engine.wbpp_resampling` applies injected projective
transforms with the installed PCL 2.11 Lanczos-3 mathematics. It has a CPU
reference, independent installed-PCL numerical checks, and comparisons against
real PixInsight 1.9.5 / StarAlignment 1.5.4 registered images. It does **not**
estimate transforms or establish complete StarAlignment equivalence.

## Implemented interface

```python
from glass.engine.wbpp_resampling import read_xdrz_alignment, resample_homography

alignment = read_xdrz_alignment("registered_frame.xdrz")
# calibrated_image is a monochrome Float32 or Float64 NumPy array in image units.
registered = resample_homography(calibrated_image, alignment)
patch = resample_homography(calibrated_image, alignment,
                            output_origin=(4800, 3200), output_shape=(64, 64))
```

The public `HomographyAlignment` also accepts a caller-supplied 3-by-3 matrix,
reference width and reference height. `interpolate_lanczos3(image,x,y)` exposes
the unbounded interpolator separately. `lanczos3_weights(phase)` exposes the six
corrected filter coefficients. Source arrays are not modified. Output dtype
defaults to the input dtype; internal coordinates, coefficients and sums are
Float64. `rows_per_chunk` limits temporary memory but does not alter the result.

Default behavior is Lanczos-3, threshold 0.3, mirrored support, zero outside the
source domain, [0,1] clipping of interpolated output, and explicitly fused
homography coordinates. Float32 selects the real LUT; Float64 selects direct
evaluation. Parameters allow these choices to be explicit, including unbounded
output for diagnostics. This implementation does not choose the interpolation
method for StarAlignment's `Auto` setting in arbitrary geometry.

## Source evidence and resolved conventions

Installed sources are under `C:/Program Files/PixInsight`. These are source
references, not vendor implementation files copied into this repository.

| Detail | Independent implementation and evidence |
| --- | --- |
| Moment correction | Six offsets `[-2,-1,0,1,2,3]`, raw `sinc(t)*sinc(t/3)`, followed by the minimum affine adjustment whose zeroth moment is 1 and first central moment is 0. `include/pcl/LanczosInterpolation.h:76` documents the constraints; correction entry point at line 98. Ordinary truncated Lanczos does not satisfy these constraints. |
| Real LUT | Float32 uses 4096 phase intervals and 4097 Float64 nodes, with linear interpolation between corrected nodes. `LanczosInterpolation.h:64`, constructor at line 220; `src/pcl/LanczosInterpolation.cpp:70`, correction at line 100. `include/pcl/PixelInterpolation.h:823` selects this interpolator for Float32. This is distinct from PCL's integer Lanczos LUT. |
| Deringing | Accumulate positive/negative **weighted samples**, not just positive/negative kernel coefficients, in row-major order. Apply the nonlinear negative-contribution suppression, including the empty and ratio>=1 cases. Threshold 0.3 passes through Float32 before Float64 arithmetic, matching the native constructor. `LanczosInterpolation.h:119`, line 220 and lines 368-391. |
| Tap boundaries | Reflect a negative tap index once, or reflect around the final pixel center at the opposite border, then clip the reflected index for tiny images. This is not edge replication or periodic reflection. `LanczosInterpolation.h:295`, line 313, line 533 and line 553. |
| Matrix direction | The tested XDRZ `AlignmentMatrix` and XISF `PCL:AlignmentMatrix` are exactly equal. They map **output/reference pixel indices to input/source coordinates** directly; inversion is incorrect. This direction is established by real image comparison, not inferred from the field name. |
| Pixel coordinates | Apply the matrix directly to zero-based integer pixel coordinates. XDRZ `AlignmentOrigin=(.5,.5)` is retained as drizzle metadata; applying it as a pre/post resampling offset is wrong. `include/pcl/DrizzleData.h:483` describes the drizzle origin, but does not prescribe such a shift for registered-image resampling. See convention experiment below. |
| Coordinate arithmetic | `include/pcl/Homography.h:192` explicitly fixes nested FMA order: inner y term plus translation, outer x term, then division by the projective denominator. `include/pcl/Math.h:562` uses single-rounding FMA on enabled builds. Python 3.13 `math.fma`, or a C99 runtime `fma` via ctypes on older Python, supplies this operation. `fused_coordinates=False` represents PCL builds without the hardware flag. |
| Outside source | Transform-domain coordinates outside `[0,width) x [0,height)` become zero by default. Interpolation support inside the domain is mirrored. A singular projective denominator also produces fill. |
| Output range | Real StarAlignment clamps resampled overshoot to [0,1]. Observed unbounded convolution peaks up to 1.4676 become exactly 1 in native registered files; enabling clipping eliminates these differences. This is a process-level observation, separate from the unbounded PCL interpolator. |

The successful WBPP log
`C:/wbpp195_benchmark_20261008/wbpp/logs/20261008134030.log:3616` records
`pixelInterpolation=Auto`; line 3617 records clamp 0.30. Line 3726 resolves that
actual operation as homographic projection with Lanczos-3 and c=0.30. The same
log at line 3592 selects polygons rather than triangles. Transform estimation
and polygon matching are outside this module's scope.

## Independent numerical oracle

The oracle was built on the physical C: SSD under:

`C:/wbpp195_benchmark_20261008/evidence/pcl_lanczos_probe/`

`probe.cpp` includes installed `pcl/LanczosInterpolation.h`, constructs
`pcl::LanczosInterpolation<float>`, and calls it on supplied samples and
coordinates. It is linked with the **original installed**
`src/pcl/LanczosInterpolation.cpp`, so both coefficient construction and
interpolation run vendor code. Only three `pcl::Exception` user-interface
methods receive empty standalone stubs; no interpolation functions are stubbed.
`compile.cmd` uses Visual Studio 2022 BuildTools, `/std:c++20`, `/D__PCL_WINDOWS`
and the installed include directory. No PixInsight process is launched.

Artifacts there include `probe.cpp`, `compile.cmd`, `probe.exe`,
`comparison.json`, and `golden.json`. The latter records the exact 7-by-9
Float32 synthetic source, eight sample coordinates and 48 native output values.
These 48 original-PCL values are embedded as portable regression fixtures in
`tests/test_wbpp_resampling.py`; the tests do not require a PixInsight install.

For 104 deterministic random/border points, direct and real-LUT modes, and
thresholds -1, 0, .3 and 1, nonnegative samples agree within **4.45e-16** absolute
image units. Signed test data also agree at numerical precision: cases near a
vanishing clamped weight denominator amplify the small arithmetic differences
to a maximum **7.84e-10** absolute difference. This signed stress behavior is
not a claim of meaningful astronomical output for negative calibrated samples.

## Real registered-image evidence

Source and native target images come from:

`C:/wbpp195_benchmark_20261008/wbpp/{calibrated,registered}/Light_BIN-1_9600x6422_EXPOSURE-600.00s_FILTER-H_mono/`

For frame 0002, `PCL:AlignmentMatrix` decoded from inline Base64 Float64 XISF
property data exactly equals the XDRZ decimal matrix. A 32-by-32 center patch
initially distinguished matrix conventions:

| Candidate | Maximum absolute difference | Identical Float32 pixels |
| --- | ---: | ---: |
| Direct matrix, integer coordinates, real LUT | 0 | 1024 / 1024 |
| Direct matrix, integer coordinates, direct filter evaluation | 2.3283e-10 | 882 / 1024 |
| Direct matrix, pre/post .5 shift, real LUT | 1.6671e-7 | 3 / 1024 |
| Inverse matrix, integer coordinates, real LUT | .00245686 | 0 / 1024 |

The persisted `transform_conventions.json` contains all twelve tested
combinations, including -.5 shifts. That experiment preceded the additional
FMA ordering correction described above.

Final validation compared **35 64-by-64 patches / 143,360 pixels** in frames
0002, 0003, 0050, 0100 and 0200. Each frame includes all four corners, two
interior patches, and a bright-star patch selected from a deterministic sparse
scan. With output clipping and fused coordinates:

- **142,560 pixels are Float32 bit-identical** to native StarAlignment output.
- One ordinary sample differs by **1.862645149230957e-9**, exactly one Float32
  ULP at that sample's value.
- Remaining differences are near-zero values in frame 0100's almost-identity
  transform, with absolute differences below **4.34e-19**.

`real_registered_fma_patch_comparison.json` records per-frame/per-patch counts,
maxima, RMS differences and ranges. Earlier unbounded and unfused comparisons
are retained as `real_registered_patch_comparison.json` and
`real_registered_clipped_patch_comparison.json`, documenting why clipping and
FMA are necessary rather than silently hiding those discrepancies.

Reproducible repository checks:

```powershell
$env:PYTHONPATH = 'src'
$env:GLASS_WBPP_PARITY_ROOT = 'C:/wbpp195_benchmark_20261008'
.venv/Scripts/python.exe -m pytest tests/test_wbpp_resampling.py -q
.venv/Scripts/python.exe -m ruff check src/glass/engine/wbpp_resampling.py tests/test_wbpp_resampling.py
```

Result: **37 passed**, including five real-image cases. Without the optional
benchmark root, **32 pass and five skip**. The portable suite additionally
checks moment constraints, affine-ramp reproduction, small-image borders,
Float32/Float64 mode selection, out-of-domain errors, exact FMA cancellation,
matrix direction, cropping, clipping and unsupported spline rejection.

## Remaining boundary

This CPU module replaces none of the legacy resident CUDA registration code.
It supplies an executable reference for a later GPU port and for external
matrix-injection workflows. It does not implement star detection, PSF fitting,
polygon matching, RANSAC, homography estimation, distortion splines, drizzle
integration, mosaics, RGB dispatch, CFA handling, arbitrary Auto interpolation
selection or native integer-sample LUTs. Float64 direct interpolation is tested
mathematically but the real-image native oracle here uses Float32 inputs.
Nonfinite source samples and unsupported XDRZ spline transforms fail explicitly.

The evidence establishes numerical agreement for the tested resampling branch,
with the small stated differences. It does not establish universal bit identity,
performance equivalence, or complete WBPP/StarAlignment algorithm parity.
