# Independent WBPP DrizzleIntegration

The component consumes our calibrated **unresampled** source images, independent
reference-to-source H or TPS mappings, frame weights, reference-grid pixel
rejection masks and independent LN models. It has no PixInsight process, XDRZ,
XNML or PCL runtime dependency. The implementation integrates source drops over
the projected output-pixel footprint, never resampling source pixel values.

`glass.engine.wbpp_drizzle_integration.integrate_drizzle_gpu` returns a float32
image, normalized float32 drizzle weight map and an audit record. Images are
H,W or C,H,W; metadata vectors use frame,channel axes. Nonzero rejection bytes
reject the full reference pixel and its scaled output descendants. Input order
is preserved because each source contribution rounds the running sum to float32.
The GPU retains input pixels and computes all footprint areas, normalization,
weighted contributions, coverage normalization and final range correction.

## WBPP mappings

`drizzleData` has enabled, fast, scale (1–4), dropShrink, function (0–8) and
gridSize. Kernels are square, circular, Gaussian and variable shape with beta
1, 1.5, 3, 4, 5 and 6. WBPP's current doDrizzleIntegration assigns fast, scale,
dropShrink, function and CFA enablement. Although its GUI edits gridSize, that
function does not assign kernelGridSize; the actual process retains 16. The
component's direct API exposes grid_size, while config_from_wbpp follows the
script's actual assignments.

Drizzle runs after ordinary integration, which supplies its frame weights,
global normalization and per-frame rejection maps. CFA drizzle selects each
source mosaic site by its declared CFA color, instead of integrating an
interpolated RGB image. Split-channel CFA output uses cfa_channel 0/1/2.

## Exact and LUT footprint paths

The slow path projects all four output-pixel corners. Square drops use polygon
intersection area, circular drops use circular segments plus polygon area,
and smooth kernels integrate on the native discrete microdrop lattice.

The installed fast path uses a different native algorithm: source-center
fraction bins are 100 × 100, rotation bins are one degree, and footprint side
length has 11 bins over [0.9 / scale, 1.1 / scale]. Our CUDA reconstructs these
quantized footprints directly instead of depending on native lookup tables.
This path includes zero-valued source pixels, whereas the native slow path
skips values whose absolute magnitude is at most double epsilon. That behavior
is preserved rather than treating the two options as interchangeable.

Explicit source_vertices supports independent nonlinear mappings on the slow
path. Fast nonlinear geometry uses source_centers and source_edge_centers for
the mapped output center and right-edge midpoint. These inputs contain source
pixel boundary coordinates, including the alignment origin offset. Their
producer must apply the native eight-pixel spline grid interpolation; a direct
TPS evaluation is a different path. Supplying only corners for fast nonlinear
integration raises an error.
The slow helper emits `[outputH,outputW,4,2]` quads in bottom-left, top-left,
top-right, bottom-right order. This preserves the native `x1=x0+pixelSize`
rounding at scale 3, where a shared corner grid can round differently.
`distortion_geometry_gpu(model, reference_shape=(H,W), config=config)` performs
this mapping for one independent registration model. Alternatively pass the
frame-aligned `distortion_models` sequence to `integrate_drizzle_gpu`; it builds
each frame's mappings when needed. `None` entries use that frame's homography.
Both grid evaluation and the mapped source origin addition run on CUDA. The
reference corner is `(ox/scale-originX, oy/scale-originY)`; the center and
right-edge midpoint add `(0.5/scale,0.5/scale)` and `(1/scale,0.5/scale)` before
evaluation. The mapped point then receives the alignment origin offset.
Zero drop shrink is rejected because it makes native output normalization
undefined. Shared production build17 matches all 213 recorded cases against PI
1.9.5 build 1706, including the independent TPS model consumer. Pedestal and
projective fast-path rounding causes were corrected in the kernel. This is finite-case evidence,
not a guarantee for every possible input or transform.

Development evidence lives at
`C:/wbpp195_benchmark_20261008/expansion_v2/drizzle`. The first native corpus has
54 cases spanning every kernel, slow/fast, scales 1/2 and shrink 0.5/0.9/1.
The second corpus has 90 cases covering rotation, projective geometry, global
normalization, input pedestals, reference-grid rejection, RGB CFA, split CFA,
and LN with or without global normalization.
The third corpus adds 57 cases: scales 3/4; shrink 0.1/0.65/0.87; smooth-kernel
grids 4/37/100; RGB channel weights, normalization and rejection; negative range
rescaling and truncation. All comparisons include borders and uncovered pixels,
with no tolerance, image fitting or post-comparison adjustment. The test suite
also records 21 native full-array SHA256 values for all nine kernels in both
modes and the pedestal/projective rounding cases, so those regressions require
neither PixInsight nor external fixtures. Four 2048-square native spline cases
also match exactly for square/circular drops in both slow and fast modes;
the final gate generates grids from independently estimated GPU TPS models.
Eight further cases test spline geometry at scales 3/4 using independently
estimated grid nodes and the public geometry helper. Across all five corpora,
35,629,184 float32 image and weight values match with no tolerance. The standalone
verification script `expansion_v2/drizzle/verify_shared.py` reruns all corpora,
uses the fully independent TPS model for the four large cases, and runs the
49 repository tests against the shared production extension. All 49 tests pass
without skips. The validation binary SHA256 is
`1e38a93e0b5a0fa754bbecdac48f9ea0a3cb7eee429d034ba2b95d8120a0f6ae`.
These native files are development comparisons, never production inputs.

Source pedestal values use normalized sample units. CUDA converts each source
pedestal to float32, then subtracts it in float32 before normalization, matching
the native FloatPixelTraits subtraction operator. Drizzle frame
weights must preserve the integration stage's native reference division order;
arbitrarily renormalizing weights can change the rounded running sums. The
slow and fast paths also preserve their different source-contribution orders.

The residency update is implemented but awaits the root's shared build and GPU
parity run. It does not yet claim a measured acceleration factor. The driver
loads and normalizes one current-job source at a time, closes its temporary file
mapping, and releases that host image after the owned GPU upload. Two float32
accumulators stay on the creating GPU until one final image/weight download.
No full population of normalized source images is retained.

`create_drizzle_workspace(channels,height,width,budget_bytes=None)` creates a
job-local native workspace. Its lifecycle is `begin_frame`, ordered
`accumulate_rows`, `end_frame`, repeated for each frame, then `finalize` and
`close`. An owned completion event protects input/geometry reuse and release;
each operation selects the creating CUDA device and restores the caller's
device. Python closes the workspace in `finally`, including failed frames.
The legacy transfer path remains available with `resident=False` for exact
comparisons.

TPS geometry is generated and consumed by output rows; the default is 64 rows,
capped conservatively at 64 MiB of slow-path quads. The 14.7 GiB full quad
allocation at roughly 61 MP and scale 2 is avoided. `drizzle_memory_requirements`
provides an allocation-free stage reserve for the root scheduler. Native
allocation checks keep at least max(1 GiB, 5% of total VRAM), in addition to the
owned working buffers. Insufficient working memory raises an explicit budget
error; it never silently switches scientific arithmetic to the CPU. Other
stages' population caches must yield this reserve before DI starts.

The CPU-only scheduling/lifetime tests are in `test_wbpp_drizzle_residency.py`.
GPU tests in `test_wbpp_drizzle_integration.py` add resident-versus-legacy exact
comparisons for every kernel, both modes, scales 1/3, rejection/pedestal, and
grid/quad/fast nonlinear mappings. These tests and the 213-case corpus must run
after the shared extension is rebuilt. Build 28b repeated the 213-case native
corpus (35,629,184 Float32 samples) with every image and weight map bit-exact,
and passed 88 component GPU tests. A fresh 24-light calibrated pipeline with
independent TPS registration, LN, II and resident DI also matched the recorded
native pipeline and final output exactly. This validates the recorded cases,
not arbitrary inputs or a claim of sustained 100% GPU activity.

## Attribution

The slow overlap geometry is adapted from the publicly released
[ImageIntegration module, June 2024](https://gitlab.com/pixinsight/PCL/-/blob/fd570d584a7f3799f435482c27afde5625e568b9/src/modules/processes/ImageIntegration/DrizzleIntegrationInstance.cpp).
Its complete license notice is retained in the CUDA source. Current LUT
behavior and floating-point ordering are independently recovered from the
installed 1.9.5 build 1706 module and tested against that installation.

This product is based on software from the PixInsight project, developed
by Pleiades Astrophoto and its contributors (https://pixinsight.com/).
