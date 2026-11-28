# Independent GPU ImageCalibration cosmetic correction

`glass.engine.wbpp_cosmetic` implements the monochrome ImageCalibration cosmetic
correction used by WBPP 3.1.2. Production calls never launch PixInsight, load its
DLLs, or consume an externally generated defect map. Native PixInsight 1.9.5
build 1706 is used only as a development oracle.

```python
from glass.engine.wbpp_cosmetic import calibrate_light

result = calibrate_light(
    normalized_float32_light,
    master_dark=normalized_float32_master_dark,
    master_flat=normalized_float32_master_flat,
    cosmetic_high=True,
    cosmetic_high_sigma=10,
    cosmetic_kernel_radius=1,
    output_pedestal_mode="auto",
)
pixels, provenance = result.pixels, result.audit
```

Other calibration arguments preserve the names and defaults of
`glass.engine.wbpp_gpu.calibrate_light`. This API requires supplied masters; it
does not generate them. Inputs use normalized image intensities. The input file
reader's range policy must be applied before passing arrays: native IC clips
out-of-range file samples on input, whereas an arbitrary NumPy array has no file
reader metadata or range policy.

The lower-level `build_cosmetic_map(prepared_master_dark, ...)` and
`apply_cosmetic_map(calibrated_unclipped_image, model, ...)` APIs support reuse of
one master-derived map across targets. Their explicit `backend="cpu_reference"`
option provides a slow numerical reference; the default is CUDA, with no CPU
fallback. Map codes are 0 (unchanged), 1 (low), and 2 (high).

## Recovered native algorithm

Read-only inspection of the installed module located these operations:

1. Build a map from the prepared **master dark**, before per-target calibration.
   Filtering a light to identify its outliers would be a different algorithm.
2. Subtract a 7-by-7 circular median-filtered dark from the dark. The circle has
   37 samples (`dx²+dy² <= 12`) and uses half-sample symmetric borders, including
   duplicated edge samples.
3. Compute the high-pass residual median, separate low/high median absolute
   deviations, and separate biweight midvariances with tuning constant 9.
   The square roots are the two dispersion estimates. Float32 thresholds are
   formed with double fused multiply-adds around the median. High defects use
   `residual >= high_threshold`, low defects `residual <= low_threshold`; high
   has priority when both comparisons hold. Zero dispersion is not an excuse
   to suppress the map: a constant dark can mark every pixel.
4. Calibrate the target by subtracting its masters and dividing by the flat.
5. Visit marked coordinates **in row order, updating the target in place**.
   Replace each value with the median of its square neighborhood excluding the
   central sample. Image borders shorten this neighborhood; replacement does
   not mirror the border. A later defect sees earlier corrected neighbors.
6. Select/apply the output pedestal from the corrected image, then truncate to
   `[0,1]`. Performing CC after the existing finalized calibration would change
   negative samples, automatic pedestal, and potentially all output pixels.

The CUDA implementation filters, sorts, estimates location/dispersion, and
classifies the map on the GPU. Its biweight reduction retains native sixteen
interleaved lanes per row, balanced lane sums, fused arithmetic, and compensated
row reduction. A GPU compaction identifies defects; an ordered sparse CUDA
kernel preserves the replacement dependencies. This ordered portion is not a
massively parallel stencil and can be slow for pathological dense maps. The
combined calibration API keeps its image and masters on the device across the
calibration/CC/pedestal insertion point.

## Shared DeviceTensor handoff

The separate `CosmeticDeviceContext` accepts a published **HW float32
DeviceTensor** for a prepared dark. It creates its map and row-ordered sparse
index list once. Subsequent frames stay on the device:

```python
from glass.engine.wbpp_cosmetic import CosmeticDeviceContext, estimate_cosmetic_device

admission = estimate_cosmetic_device(prepared_dark_device.shape)  # pure CPU metadata
with CosmeticDeviceContext(prepared_dark_device, high=True, high_sigma=10) as cc:
    result = cc.apply_device(calibrated_device, kernel_radius=1, sampling_step=1)
    corrected_device = result.pixels
    # Hand corrected_device directly to output-pedestal/truncation processing.
```

This API performs no complete-image or mask H2D/D2H transfer. The caller's job
store supplies the resident tensors. Preparation downloads only 88 bytes of
statistics/counts; each apply downloads one 8-byte finite-input validation
counter. Applying correction performs one D2D image copy because source tensors
are immutable. The existing ordered kernel then updates the private output and
publishes it. Map filtering, statistics, thresholds and replacement arithmetic
are shared with the existing host APIs; no alternate scientific algorithm is
introduced. CUB radix sorting and stable flag selection use an explicit caller
arena rather than implicit Thrust temporary allocations in this new route.

The context retains only the published map, compact indices and a private
8-byte validation counter. It retains neither the prepared dark nor any frame.
All persistent, temporary and output allocations use `allocate_like` in the
input tensor's job accounting domain. Temporary preparation allocations are
retired between phases. No stage-local frame cache is created. Outputs remain
valid after context closure; `mask_tensor()` optionally returns an immutable
diagnostic handle whose explicit download belongs to the caller.

`estimate_cosmetic_device((height,width))` performs no CUDA calls and reports
conservative admission bounds. With `N=height*width`, the CUB arena bound is
`A=16*N+1 MiB`; exact CUB storage is queried without allocating or computing
samples and must fit this admitted bound. Preparation's additional peak is
`max(9*N+48*height+80+A, 17*N+8+A)`. Persistent memory is
`N+8*max(1,defect_count)+8` bytes; apply needs only its `4*N`-byte output.
Inputs are excluded from these additional bounds because the job already owns
them. `info()` reports actual persistent bytes, workspace bytes, preparation
peak, scalar traffic, D2D traffic and apply count. Existing global allocation
counters include every real allocation. Every explicit stage copy also records
its exact bytes in the job's transfer counters immediately after successful
enqueue, including copy prefixes preceding a later validation/CUDA failure.
The small traffic totals in context `info()` describe completed context stages;
job transfer counters remain authoritative for failures. Transfer-context and
`copy_rows` operations are not counted twice.

Compute and publication use `nullptr` only. Every immutable input is consumed
through `read(nullptr)`; each read lease records completion. Small scalar
copies use `cudaMemcpyAsync` followed by `cudaStreamSynchronize(nullptr)` and
do not call `cudaDeviceSynchronize`. Private scratch uses the common allocator
and lifetime rules, including asynchronous allocation when enabled by the job.
The context serializes its own submissions and rejects closed contexts,
nonfinite inputs, wrong dtype/geometry and tensors from another device.
It also compares the input's accounting domain with its private map tensor and
rejects another job on the same GPU before allocating or copying. This domain
check retains no original master or frame.

Native callers can use the exported `cosmetic_map_device`,
`cosmetic_compact_indices_device`, `cosmetic_apply_indices_device`, and
`cosmetic_apply_device` functions in `wbpp_cosmetic.hpp`. These require explicit
caller-owned device workspaces and never allocate or download a complete image.
`CosmeticDeviceWorkspace` specifies every buffer size; the exact arena query is
`cosmetic_algorithm_scratch_bytes(N)`. RGB callers extract/join channels with
D2D operations and construct one map context per dark channel. CFA sampling
steps 2 and 3 preserve the existing replacement behavior and do not debayer.
Raw-pointer callers should supply the optional borrowed `accounting` tensor
(or `CosmeticDeviceWorkspace.accounting` for map preparation). Then enqueue
accounting is automatic and must not be repeated by the caller. If omitted,
the caller owns telemetry: a successful map reports 80 D2H bytes, index
compaction 8 D2H bytes, indexed apply 8 D2H plus `4*N` D2D bytes, and the
mask-based apply convenience function 24 D2H plus `4*N` D2D bytes. A supplied
receiver is preferable because it also captures partial work on error.

For this handoff change, 16 CPU contract tests and Ruff checks passed. Nine GPU
ownership/transport/numerical tests have been added to
`tests/test_wbpp_cosmetic_device.py` for the root's unified build and acceptance;
they have not been run by this implementation agent. Existing host APIs/tests
remain unchanged, and their earlier scientific evidence below is not a claim
that this new handoff has already passed GPU acceptance.

## Evidence and boundaries

The module SHA256 is
`b095e2fe091b184bcad297d4eab44e74d0cfc3d83364db404fd55d890230103a`.
Audited RVAs include map generation `0x79a4d0`, circular diameter 7 construction
`0x79a7db`, median/MAD/biweight calls `0x79ab97..0x79abd9`, threshold formation
`0x79abde..0x79ac1f`, classification `0x79aca0..0x79acda`, and ordered replacement
`0x24df0`. The correction call at `0x20226` precedes output pedestal handling.
The installed PCL 2026 `StructuringElement.h`, `MorphologicalTransformation.cpp`,
`Image.h`, `Statistics.cpp`, and `StatisticsEngine.h` establish the mathematical
filter/statistics definitions. The implementation is independently written CUDA;
no vendor source files or binary code are bundled.

Native test artifacts are in
`C:/wbpp195_benchmark_20261008/native_probes/independent_cc_v4`. Twelve cases
cover low/high flags, radii 1/2/3, dense adjacent defects, every image corner,
constant darks, bias-prepared darks, flat division, automatic/literal pedestal,
and disabled correction. Earlier v3 probes also exposed IC input-reader
clipping and confirm why raw array handling must be distinguished from file
input policy. Native GUI maps are display-rescaled (for example codes 1 and 2
become 128 and 255), while the computational API preserves defect codes.

`tests/test_wbpp_cosmetic.py` checks CUDA against both the CPU reference and the
native cases; external oracle tests use `GLASS_WBPP_PARITY_ROOT`. Evidence is
saved separately under the benchmark root's `evidence` directory.

The complete 9600-by-6422 real-light experiment matches **all 61,651,200 Float32
bit patterns**, with zero maximum error and no fitted transform or excluded
borders. Its independently generated map also matches every native map
coordinate, with 242,308 high defects. Combined calibration, flat division,
ordered correction, automatic pedestal (1 DN), and output clipping run on CUDA.
The native output has 597,021 low-clipped and 84,859 high-clipped samples, matching
the independent output counters. Inputs use supplied native masters; this test
does not prove independent master generation.

Full-image evidence:

- `evidence/independent_cc_full_map_comparison.json`
- `evidence/independent_cc_gpu_full_comparison.json`
- `native_probes/independent_cc_full_v1/native_report.json`

Two additional native cases use residual dispersion near `1e-22`. These confirm
that the installed wrapper treats strictly positive MAD as usable; the
source-level `1 + 9*MAD == 1` expression is not the actual DLL behavior.
Both native maps match exactly, including 343 low / 313 high flags at sigma 1
and four high flags at sigma 10. Evidence is
`evidence/independent_cc_tiny_comparison.json`.

The recorded CUDA combined-call wall time is 1.093 seconds under concurrent
development load. It is not an isolated benchmark or an end-to-end speedup
claim. The full output is retained in
`independent_cc_gpu_full_v1/pixels.npy`. The 43 cosmetic tests plus the 43
existing calibration reference tests passed together without skips.

This implements the ImageCalibration low/high master-dark correction controls.
It does **not** implement a separate CosmeticCorrection process template,
arbitrary defect lists, automatic target-based CC, CFA/Bayer/X-Trans sampling,
dark optimization, or overscan. The API rejects unsupported options. A GUI
template identifier must never be silently translated into this algorithm.
Complete WBPP equivalence remains a separate pipeline-level acceptance task.
