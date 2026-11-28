# Independent linear pattern subtraction

`glass.engine.wbpp_linear_pattern` implements the non-CFA WBPP 3.1.2 LDD/LPS
branch for the PixInsight 1.9.5 build 1706 baseline. Native PixInsight is only
a development oracle; the production module uses the independent CUDA module.
Numerical acceptance is recorded separately below; an implementation is not
considered equivalent merely because it uses similar median statistics.

## External controls and workflow

The UI names are `linearPatternSubtraction` (boolean),
`linearPatternSubtractionMode` (0 columns, 1 rows, 2 columns then rows), and
`linearPatternSubtractionRejectionLimit` (integer 0 through 15, default 5).
The last field sets LDD's detection threshold and LPS's iterative rejection
limit. LDD's local rejection remains fixed at 3. LPS's global rejection limit
is `max(5, rejection_limit)`.

WBPP performs LPS after light calibration, including its built-in dark-derived
cosmetic correction, pedestal, and clipping. It precedes standalone
CosmeticCorrection templates, debayering, measurement, and registration.
WBPP's source filters PRE groups with `!g.isCFA`; despite the local variable
being named `isMono`, this does not exclude non-CFA RGB files. This independent
implementation accepts 2-D mono arrays and 3-D RGB arrays with an explicit
`channel_axis=0` (CHW) or `channel_axis=2/-1` (HWC). `apply()` returns the input
layout. A defect table records its channel count and rejects mismatched targets.
For each binning/image-size pair, WBPP
chooses a group with at least three active frames and maximum total exposure.
It integrates this unregistered group with Average/DontCare overrides while
retaining the applicable light integration options. The pipeline must create
that reference independently; `detect()` does not substitute a single light,
a row mean, or a native-generated defect table.

Both orientations are detected from the same original reference. Correction
then runs in order: mode 2 recomputes the row correction on the output of the
column correction, including its background and multiscale decomposition.

## Resident two-direction correction

New CUDA modules expose `cuda_linear_pattern_resident_sequence` and
`linear_pattern_apply_sequence(image, rejection_limit, column_lines, row_lines,
diagnostics=False)`. The Python `apply()` facade selects this entry for mode 2.
Single-direction calls remain unchanged; older modules retain the existing
two-call CUDA path.

The combined entry uploads the image once, runs columns, swaps device source
and destination buffers, then runs rows on the corrected image. Each direction
recomputes its own background and wavelet decomposition. The second direction
checks that the intermediate samples remain finite; both directions preserve
the native background failure, including empty defect tables. The sparse model
is reset to zero before each direction so column corrections cannot leak into
unselected row pixels. Final image download occurs once. Per-direction
statistics and audit fields retain the existing structure.

Image buffers, wavelet working arrays, median/MAD sort arrays and line working
arrays are reused within that call. Their lifetime ends with the call: there is
no process-global cache or hidden reuse across jobs/devices. The `execution`
audit reports transferred image bytes and allocated workspace bytes excluding
Thrust's internal sort temporary storage. Diagnostic mode additionally downloads
the large-scale, small-scale and pattern images for each direction; production
mode does not transfer these images or the intermediate corrected frame.

For `N` Float32 samples, production image transfers decrease from `16*N` bytes
to `8*N` bytes. A 61,651,200-pixel mono frame avoids 493,209,600 bytes of PCIe
traffic (about 470.36 MiB); 200 such frames avoid about 91.87 GiB. RGB scales by
three. These are byte counts, not measured speedup claims.

This entry currently uses the default CUDA stream and returns synchronously.
It accepts no external stream and makes no asynchronous or stream-overlap
claim. A future stream extension must move every kernel, copy and Thrust policy
to the same stream and synchronize the actual result dependencies; changing
only kernel launches would be incorrect.

The resident change has CPU facade tests for dispatch, layout, stage audits,
single-direction compatibility and error propagation. GPU tests compare both
directions' intermediate arrays and audits against the original two calls,
including RGB and an empty row table. Compilation and GPU acceptance for this
new scheduling path remain pending; historical numerical acceptance below
applies to the previously built implementation.

## Job-owned DeviceTensor handoff

`query_device_context_memory(reference_tensor, mode=1, rejection_limit=5)`
performs CUB scratch-size queries without allocating image storage. Its
`initialization_peak_workspace_bytes` and `persistent_upper_bound_bytes` exclude
the caller's existing input/reference and per-frame output. `output_bytes` is a
separate reservation required before applying a frame. The global scheduler
owns admission, eviction, hydration and writeback; this component has no frame
cache or independent memory budget.

`prepare_device_context(reference_tensor, ...)` evaluates LDD once directly from
the reference. It retains the detected line tables and one reusable workspace,
including CUB radix-sort alternate arrays and exact queried temporary storage.
All allocations inherit the reference's job accounting domain through
`allocate_like`. A one-byte private allocation preserves only that accounting
domain; the reference image itself is not retained. `context.info()` reports
actual `persistent_device_bytes`, `template_device_bytes` and `workspace_bytes`.
It also reports retained C++ line/audit array payload bytes; Python audit-object
overhead is separate bookkeeping, and no host image buffer is retained.
Initialization's full line-statistic workspace is released before retaining the
smaller selected-line workspace used for target frames.

`context.apply_device(input_tensor)` returns `DeviceLinearPatternResult` whose
`pixels` is a new published DeviceTensor. Mono `(H,W)` and planar RGB `(3,H,W)`
Float32 inputs are accepted. A different shape, GPU, unpublished input, or job
accounting domain is rejected. Input storage is borrowed with `read(nullptr)`;
it is never mutated. Columns and rows still execute in sequence, with the
intermediate image resident in a private workspace. The output is independent
of the context and remains valid after `context.close()`.

There are no whole-image H2D/D2H transfers in context preparation or per-frame
application. Preparation transfers only line-control tables and detection
metadata. Application uploads no parameters and reads back `20 + 24*L` bytes
per direction, where `L` is the selected segment count: finite validation,
background median/MAD, and the existing line audit. Those readbacks synchronize
only the default compute stream; no new device path uses
`cudaDeviceSynchronize`. Every explicit copy is counted after successful enqueue
through `record_transfer_bytes`. Job transfer streams continue to own H2D/D2H
of actual frame storage, with producer/consumer event dependencies supplied by
DeviceTensor leases and `publish`.

LPS consumes ordinary process pixels and returns its unclipped result. It does
not apply XISF normalization at this boundary; the subsequent CosmeticCorrection
device context performs its own established internal read clipping/counting.
The existing host APIs and their numerical parameters are unchanged.

Source/CPU contract checks for these new device adapters are complete. Their
CUDA compilation, numerical/ownership/transfer-overlap acceptance are pending
the root agent's serial validation; the historical reports below do not certify
these new device adapters.

## Numerical steps

1. All image working buffers are Float32. Background median/MAD and line
   statistics use Double values, including the average of two central samples.
   RGB background and line statistics pool all three nominal channels. The
   median-wavelet transform instead works separately on each channel. The same
   pooled line median is written to each channel's correction pattern.
2. A nine-layer median-wavelet transform isolates the residual. Each detail
   scale uses a two-way circular median filter (dyadic widths 3 through 257),
   significant residual replacement at `5 * MAD / 0.6745`, then a separable
   Gaussian of the same width. Larger median structures use Mitchell-Netravali
   reduction, a size-nine median, and clamped Keys reconstruction.
3. LDD detects partial segments using a six-layer transform, five passes of a
   25-pixel line median, a 50-pixel shift difference, a three-layer transform,
   MAD thresholding, a bright-structure exclusion mask, and line morphology.
   It constructs whole/partial segments and evaluates each by iterative
   one-sided median/MAD rejection. The full model image's median/MAD supplies
   the defect significance threshold, so longer segments carry more weight.
   RGB partial detection averages the binary mask across all channels, then
   selects the first channel's maximum position in native channel order.
4. LPS multiplies its small-scale residual by the large-scale background and
   divides by the original full-image background median. Its global mask
   rejects bright pixels above median plus the configured raw MAD multiple.
   Each detected segment is evaluated with at most ten rejection iterations;
   the native signed-ratio convergence condition and strict Float32 high bound are
   retained. Its final median is written to a Float32 pattern image.
5. The pattern is subtracted from the target. WBPP uses the file-output branch:
   it does **not** apply the interactive display branch's median recentering or
   final `[0,1]` truncation.

```python
from glass.engine.wbpp_linear_pattern import detect, apply

defects = detect(independent_ldd_reference, mode=2, rejection_limit=5)
result = apply(calibrated_light, defects)
corrected = result.pixels
```

The current geometry contract requires both spatial dimensions greater than 257,
with finite real samples. CFA exclusion is the caller's responsibility: an array
alone does not carry the CFA metadata needed to distinguish Bayer and mono.
Unsupported geometry or ambiguous channel layout rejects explicitly.
A zero background median (less than 1e-7) fails as it does in native LPS.
Defect segments are bounds-checked and overlapping manually supplied segments
reject explicitly, preventing CUDA write races. No numerical CPU fallback is
provided. The original input is not modified.

## Validation

Native diagnostic fixtures and comparisons live under
`C:/wbpp195_benchmark_20261008/expansion_v2/calibration/linear_pattern`.
The native script captures complete median-wavelet layers, detected segments,
partial masks, line models, corrected images, and line statistics. It uses
installed scripts in an isolated oracle instance. Build 16c passes complete
mono acceptance: 6,088,192 image samples across intermediate and final images,
2,258 Double statistics, and every detected segment match literally. Four
additional cases cover rejection limits 0/15 and sequential columns-then-rows;
their 1,058,816 final pixels match literally. All 31 tests pass without skips.
The fixtures are 512 by 517 pixels with gradients, noise, bright sources,
positive/negative lines, and partial lines; these are complete fixture images,
not a full camera-frame performance claim. Reports:
`comparison_c6770c20e7c5.json` and `broad_comparison_c6770c20e7c5.json`.

The global small-scale normalization converts the background median to Float32
and multiplies by a reciprocal. Complete 16-sample blocks use the native CPU
profile's AVX reciprocal estimate and one FMA refinement, independently
reconstructed with integer arithmetic on CUDA. Each channel's incomplete final
block uses a correctly rounded Float32 reciprocal. Both direct division and an
unconditionally exact reciprocal can produce one-ULP errors. The RGB fixture
exposed this distinction after mono examples had coincidentally equal
reciprocals. Native scalar probes `v6` and `v7` confirm the scalar conversion,
vector behavior, and channel-local tails at multiple geometries.

RGB oracle fixtures `v4` and `v5` additionally cover different per-channel
backgrounds, positive/negative defects, partial segments with different
per-channel endpoints, and CHW/HWC interchange. The isolated component build
`a5a3ddecb32f` matches all 36,529,152 image samples across those fixtures and
passes all 42 tests, including the mono regressions. Its reports are
`rgb_v4_comparison_a5a3ddecb32f.json` and
`rgb_v5_comparison_a5a3ddecb32f.json`.

Shared production build 18 (`bf2bd92f5eb68222253e18152144a7a37dfe34ba6f2d3675d5b9b64d84a2a696`)
passes all 42 tests without skips and all four complete comparison scripts:
mono intermediates/statistics, mode/rejection boundaries, RGB, and RGB partial
segments. Every compared image sample, Double statistic, and detected segment
matches literally. `validation_summary.json` records the module identity, test
logs, and the four production reports with suffix `bf2bd92f5eb6`.

The baseline includes `pjsr/process/LinearPatternSubtraction.js`,
`LinearDefectDetection.js`, and `LinearEngineBase.js`, released 2026-09-24.
The similarly named legacy `.jsh` files are not the WBPP 3.1.2 implementation:
their iterative statistics use a different convergence condition and numeric
range-bound type. The oracle therefore loads the same process scripts as WBPP.
LPS modifies the existing target window's image and saves that same window;
IC properties and the PEDESTAL keyword remain attached. The pipeline must not
replace these pre-LPS IC measurements with newly measured values.
