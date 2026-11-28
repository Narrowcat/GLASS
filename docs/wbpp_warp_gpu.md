# Independent CUDA homography resampling

`glass.engine.wbpp_warp_gpu.warp()` applies an explicitly supplied reference-to-source
homography with the installed StarAlignment interpolation choices. Lanczos-3
remains the default. Runtime needs the
optional `_glass_wbpp_native` extension and a compatible NVIDIA device; it does
not invoke PixInsight. Missing CUDA or an older extension raises an error.

```python
import numpy as np
from glass.engine.wbpp_warp_gpu import warp

result = warp(
    source_float32, matrix_float64_3x3,
    reference_shape=(reference_height, reference_width),
    output_origin=(0, 0), clamping_threshold=0.3,
    pixel_interpolation=4,
)
registered = result.pixels
source_domain = result.valid
evidence = result.audit
```

The matrix maps **zero-based integer reference/output pixels to source pixels**.
It is used directly: no inversion, matrix rescaling, or half-pixel shift. An
existing `HomographyAlignment` may supply the matrix and reference dimensions.
`reference_shape` and `output_shape` are `(height,width)`; `output_origin` is
`(x,y)`. The source array contains one monochrome Float32 or Float64 channel in
image sample units. Integer ADU arrays and nonfinite samples are rejected.

The output dtype defaults to the input dtype. Float32 defaults to a 4096-interval
Float64 filter lookup table, and Float64 defaults to direct Lanczos evaluation.
`use_lut` can override this choice. Output samples are clipped to `[0,1]` unless
`clip_output=False`. A nonfinite projective coordinate or a coordinate outside
the source domain receives `fill_value` and `valid=False`; fill is not clipped.

## StarAlignment interpolation controls

`pixel_interpolation` uses the actual WBPP/StarAlignment enum values, confirmed
against the installed WBPP automation/GUI sources and process module:

| Value | Kernel |
| --- | --- |
| 0 | Nearest neighbor, arithmetic half-up coordinate rounding |
| 1 | Bilinear |
| 2 | Bicubic spline with linear clamping |
| 3 | Bicubic B-spline |
| 4, 5, 6 | Moment-corrected Lanczos-3, Lanczos-4, Lanczos-5 |
| 7 | Mitchell-Netravali cubic filter, B=C=1/3 |
| 8 | Catmull-Rom cubic filter, B=0 and C=1/2 |
| 9 | Cubic B-spline filter, B=1 and C=0 |
| 10 | StarAlignment Auto |

The cubic filters are scaled filters with a radius derived from the global
homography. Define `d=H(1,1)-H(0,0)` using the native fused evaluation and shared
reciprocals. The radius is `max(2, round_even(norm(d)*0.8485281374238569))`.
Auto selects kernel 9 when this radius exceeds 4, kernel 7 when it exceeds 2,
and kernel 4 otherwise. Explicit modes 7–9 use the same radius. The public
`filter_radius` override is for callers implementing a separate resampling
policy; it is recorded in the audit and is not a WBPP parameter.

For Lanczos, `clamping_threshold=1` disables the transition clamp, as the native
process does. Bicubic spline retains its native linear-clamp semantics at 1;
the other kernels ignore the setting. This differs from treating every kernel's
similarly named generic library parameters as interchangeable. The recovered
native arithmetic and boundary rules are recorded in
`C:/wbpp195_benchmark_20261008/expansion_v2/warp/audit/expansion_audit_summary.json`.

## Nonlinear coordinate maps and distortion grids

`warp_coordinates(image, coordinates, global_matrix=H, ...)` samples an explicit
Float64 `[tile_rows, full_reference_width, 2]` mapping from reference pixels to
source pixels. The first coordinate row corresponds to `output_origin.y`.
Complete reference rows are required even when requesting an x crop, preserving
Lanczos's native valid-point grouping. The global matrix supplies only Auto or
cubic-filter radius selection; it does not transform the provided coordinates.

`interpolate_coordinate_grid(nodes, reference_shape=(H,W), delta=8, ...)` evaluates
the native StarAlignment distortion grid on CUDA. The upstream TPS stage supplies
unpadded mapped-source nodes at `(grid_origin.x+i*delta, grid_origin.y+j*delta)`;
the required dimensions are `[1+ceil(H/delta), 1+ceil(W/delta), 2]`. CUDA adds two
quadratically extrapolated border cells on each side, then uses the native
Float64 B-spline arithmetic to generate coordinate rows. No half-pixel shift is
applied. Grid generation and final interpolation remain separate audited stages.

`interpolate_grid_points(nodes, xy, delta=8, grid_origin=(0,0))` evaluates the same
grid at arbitrary Float64 `[N,2]` reference coordinates, including Drizzle's
fractional vertices. It preserves complete support through one cell before the
first node and one cell after the last node (the latter boundary is exclusive).
CUDA rejects nonfinite nodes or queries and queries beyond that padded support.
The upstream native grid-node profile combines the projective pre-model and TPS
residual with `fma(H_numerator, 1/H_denominator, residual)`; the scalar multiply
followed by addition is not interchangeable at rounding boundaries.

## Actual execution

CUDA computes source finite validation, homogeneous coordinates, the source
domain mask, valid-point pairing, all 36 sample products and accumulations,
clamping, output conversion, and pixel counters. The host validates parameters,
constructs image-independent filter constants, allocates buffers and transfers
arrays. It never calls the CPU resampling reference or calculates image-derived
statistics. The audit reports these boundaries explicitly.

Each call uploads the complete source image, so callers should favor full images
or large output tiles. A tile preserves the original reference geometry and the
absolute origin. In the LUT profile CUDA also evaluates the complete reference
row's domain, including columns outside the requested crop, so a crop retains
the same arithmetic choices as a full output. Peak device storage is the source,
output, validity bytes, reference-row pairing bytes and a 196,656-byte constant
table. No source-image cache persists between calls.

## Recovered arithmetic profile

The installed Windows StarAlignment/PCL 2.11 (2026-09-27) row evaluator has
compiler-dependent arithmetic details beyond the mathematical Lanczos formula:

- Coordinate numerators and denominator use nested Float64 FMA. Both coordinates
  multiply one shared rounded reciprocal of the denominator.
- Valid points are packed in reference-row order and evaluated in pairs. A pair
  with both complete 6×6 supports inside the source uses FMA for horizontal LUT
  interpolation and separate multiply/add for vertical LUT interpolation.
- A border-containing pair and an unpaired last valid point use FMA on both LUT
  axes. Pair ordinal is based on valid points, not absolute column parity.
- Sample products and positive/negative sample and weight sums retain their
  sequential, separate-operation order. Product sign controls classification.
- The transition clamp factor uses explicit FMA `1-r*r`. Border taps use one
  reflection followed by clipping for source images smaller than the support.

Production source is an independent implementation of these recovered rules.
`--fmad=false` disables other implicit contractions; the host table builder uses
strict floating-point semantics. No vendor headers, DLL calls, coefficient
tables copied from vendor binaries, or compiled oracle executables are runtime
dependencies.

## Evidence and limits

The development oracle corpus is on C: under
`C:/wbpp195_benchmark_20261008/evidence/warp_precision/`:

- `audit_summary.json` records original source/binary identities, build flags,
  hashes, derivation, and experiment paths.
- `branch_comparison.json` and `real_edges_comparison.json` establish the
  independent formula against real native StarAlignment images. The corrected
  formula matched all 143,360 pixels of 35 patches from five real frames and all
  89,908 pixels of a full-height boundary-strip experiment; these sets overlap.
- `matrix_group_golden.json` and `adversarial_group_golden.json` are outputs from
  separately compiling the original installed PCL evaluator. They isolate odd
  widths, singleton tails, boundary neighbors and crop grouping. The fixed
  Float32 bits are covered by the CUDA test suite.
- `independent_lut_comparison.json` verifies all 24,582 independent constant
  table entries against an original-header strict-arithmetic build. Native fast
  table entries can differ by Float64 rounding; the recorded Float32 corpus is
  unchanged by that difference.

The central CUDA build passed **37 tests without skips**, including the real
35-patch native corpus. A subsequent complete-image run compared frames
0002, 0003, 0050, 0100 and 0200, each 9600×6422 Float32 pixels: **all 308,256,000
output pixels were bitwise identical to their native StarAlignment images**
(zero differing pixels, zero maximum ULP). Its source/native/XDRZ/module hashes,
per-frame execution audit and comparisons are recorded in
`C:/wbpp195_benchmark_20261008/evidence/warp_gpu/full_comparison.json`.

The expansion's shared CUDA build 15c additionally matched all
23 native StarAlignment cases in `expansion_v2/warp/native_v1`: all 11 enum
choices at clamp 0.3 plus bicubic spline/Lanczos-4/Lanczos-5 at clamps
0, 0.1, 0.7 and 1. All **96,468,992 Float32 output pixels** matched bitwise.
`cuda_comparison.json` records the actual shared module hash, matrices,
parameters and complete-image comparisons. The existing five-image Lanczos-3
corpus was also rerun after the expansion: all 308,256,000 pixels still match
bitwise (`expansion_v2/warp/full_comparison.json`). Distortion solver/grid
integration is a separate acceptance step.

Two independent synthetic star fields also exercise Auto's downsampling
branches: source/reference scale 2.5 selects radius 3 and Mitchell-Netravali;
scale 5 selects radius 6 and the cubic B-spline filter. Auto and the corresponding
explicit kernels match native output in all **262,144 Float32 pixels**, recorded
in `expansion_v2/warp/auto_scaling_v1/cuda_comparison.json`. Inputs use separately
recorded native FITS conversions with the same input hints as StarAlignment,
so FITS image orientation is established independently of the resampler.

The shared CUDA build 16c also reproduces three native distortion images
(ordinary, rigid, and triangle matching): all **12,582,912 Float32 pixels** match
bitwise in `expansion_v2/warp/distortion_grid/comparison.json`. This check isolates
the GPU grid and resampling stages with nodes recovered from native development
fixtures; independent TPS estimation is validated separately by the registration
component. Portable tests additionally compare fractional grid coordinates with
the original installed Double B-spline evaluator's exact Float64 output bits.

The FastIntegration branch independently reused the supplied-matrix Lanczos-3
path on three 1024×1024 native images and found zero differing pixels; its
policy-specific validation is recorded in `expansion_v2/fast/warp_comparison.json`.

On the tested RTX PRO 6000 Blackwell, individual complete-image calls took
0.131–0.173 seconds including host/device transfers. This is the supplied-matrix
resampling primitive only; it excludes homography estimation and file reads and
is not an end-to-end WBPP speed comparison. The original compiled evaluator
establishes arithmetic behavior, not a blanket claim of bit identity on
untested platforms or data.
Float64/direct interpolation is a mathematical implementation; its device sine
routine is not claimed to reproduce the Windows runtime sine bit for bit.

This operation does not detect or match stars, solve a homography, fit a
distortion spline, debayer CFA data, transform RGB channels, or emit drizzle
metadata. Those are separate pipeline stages.
The API exposes only implemented controls, and rejects incompatible inputs.

## Build and tests

The central optional module adds `cpp/src/wbpp_warp_bindings.cpp` and
`cpp/cuda/wbpp_warp_kernels.cu`, includes `wbpp_warp.hpp`, and invokes
`glass_wbpp_register_warp(module)`. Keep explicit CUDA double arithmetic and
`--fmad=false`; no new external dependency is needed.

The grid component adds `cpp/src/wbpp_warp_grid_bindings.cpp` and
`cpp/cuda/wbpp_warp_grid_kernels.cu`, and registers
`glass_wbpp_register_warp_grid(module)`.

```powershell
.venv/Scripts/python.exe -m pytest -q tests/test_wbpp_warp_gpu.py
$env:GLASS_WBPP_NATIVE_BENCHMARK = 'C:/wbpp195_benchmark_20261008'
.venv/Scripts/python.exe -m pytest -q tests/test_wbpp_warp_gpu.py
```

The native-corpus check is opt-in because the raw calibration/registration
fixtures are large local benchmark data. Default tests include portable compiled
oracle bits, real CUDA execution, domain and crop behavior, validation and a spy
that forbids CPU reference calls.
