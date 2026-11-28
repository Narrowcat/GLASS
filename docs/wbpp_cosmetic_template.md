# Independent CUDA CosmeticCorrection templates

`glass.engine.wbpp_cosmetic_template.cosmetic_correct(image, config, master_dark=None,
channel_axis=None, master_dark_channel_axis=None)`
implements the separate CosmeticCorrection process, independently from
ImageCalibration's cosmetic map. The result provides `.pixels` and `.audit`.
The default execution uses CUDA and never invokes PixInsight, a native vendor
module, or a CPU scientific fallback. Image I/O and template identifiers are
resolved by the caller. `validate_config()`, `validate_geometry(shape, config)`,
and `config_schema()` can be used without importing the CUDA extension.

```python
from glass.engine.wbpp_cosmetic_template import cosmetic_correct

result = cosmetic_correct(image, {
    "useAutoDetect": True, "hotAutoCheck": True, "hotAutoValue": 3,
    "coldAutoCheck": True, "coldAutoValue": 3, "amount": 1,
})
```

Science parameters retain native names: `cfa`, `amount`, `useMasterDark`,
`masterDarkPath`, `hotDarkCheck`, `hotDarkLevel`, `coldDarkCheck`,
`coldDarkLevel`, `useAutoDetect`, `hotAutoCheck`, `hotAutoValue`,
`coldAutoCheck`, `coldAutoValue`, `useDefectList`, `defects`.
`defects` is an array of objects with `defectEnabled`, `defectIsRow`,
`defectAddress`, `defectIsRange`, `defectBegin`, and `defectEnd`.
Coordinates are native unsigned 16-bit integers. `amount` and dark levels use
[0,1], automatic sigma parameters use [0,50]. Scalar science parameters are
stored as Float32 by the native process, which the validator reproduces.
Output paths, filenames, history properties and the template identifier belong
to the surrounding file-processing interface, not this array-based function.
`masterDarkPath` is recorded, but this function reads no files; supply the
decoded corresponding normalized array as `master_dark`.

Native file output preserves the input image properties and FITS keywords.
In particular it retains ImageCalibration's `PCL:Signal*`/`PCL:Noise*`
measurements and `PEDESTAL`; it does not recompute them after correction.
Only the process signature and, when enabled, processing history are appended
or updated. The surrounding runner must preserve this distinction from later
SubframeSelector measurements of the cosmetically corrected pixels.

The array contract accepts a monochrome 2-D image or a three-channel RGB array,
with both spatial dimensions at least 13. RGB requires an explicit
`channel_axis` (0, 1, 2 or an equivalent negative index). The original layout is
restored on return. A 2-D master dark broadcasts to all target channels; a color
master selects channel `min(target_channel, master_channels-1)`. An explicit
`master_dark_channel_axis` permits a different master layout, or a color master
with a monochrome target. Otherwise a color master uses the target's axis.

Filtering, statistics and correction are independently applied to each target
channel in native order. The same defect list applies to every channel.
CFA neighborhoods sample every second coordinate and preserve parity. With
CFA enabled, a color master's samples that quantize to UInt16 zero are excluded
from both hot and cold maps; a monochrome master's zeros remain eligible.
That distinction is based on the master's color space, not the target's.

Finite floating samples outside [0,1] are accepted. The native process's
Float32 XISF reader truncates these values before any filters or statistics;
the CUDA entry point reproduces that truncation and records low/high counts.
This is required when receiving an unclipped LinearPatternSubtraction result.
The output of LPS itself must remain unclipped. Nonfinite samples are rejected.

Both row and column defects support rectangular images.
The native row-defect call interchanges neighborhood width/height bounds while
retaining the actual image stride. Defined results of this behavior are
reproduced, including empty neighborhoods becoming zero. A configuration that
would request a source sample outside the whole image allocation fails with
`NativeCosmeticGeometryError.code == "native_cosmetic_undefined_geometry"`;
uninitialized native memory is never read or simulated. `validate_geometry()`
can identify that condition from dimensions and parameters before loading any
pixels. The CUDA binding independently enforces the same allocation boundary.
Four-channel/alpha arrays and X-Trans-specific sampling are outside this array contract.

The algorithm is derived from the documented mathematical behavior and the
public process source, and written independently for CUDA:

1. Native file-reader truncation happens on CUDA; automatic filters then
   snapshot the initial image: sorted eight-neighbor mean and
   median, plus a 7-by-7 background median excluding its central 3-by-3 square.
   Filtering uses half-sample symmetric boundaries. CFA doubles offsets.
2. Master-dark samples are converted to UInt16. Direct hot/cold thresholds are
   converted to histogram indices; both comparisons are inclusive. This is not
   ImageCalibration's circular high-pass residual and biweight algorithm.
3. Dark hot corrections use the mean of diagonal 3-by-3 neighbors. Dark cold
   corrections use a 5-by-5 median excluding the central row and column. Both
   run in native row order and see previously corrected target values.
4. The automatic scale uses the median excluding the minimum/maximum by 1 DN,
   then the average absolute deviation over its asymmetric 90% trimmed range.
   Native hot conditions compare the target, neighborhood mean and median, and
   background using this deviation; cold conditions compare target plus sigma
   against both the background and neighborhood median. Hot then cold order
   and the original filter snapshots are retained.
5. Explicit defects execute in list order with inclusive, reordered and clipped
   coordinate ranges. Repeated entries apply repeatedly. Disabled and out of
   bounds entries are skipped. Replacement uses the same 5-by-5 stencil.
6. Each replacement uses the native Float32 amount blend. All scientific pixel
   computations, histogram decisions, filtering, statistics and replacements
   occur on CUDA. Ordered sparse correction is intentionally sequential on the
   GPU to preserve dependencies; it is not a parallel stencil approximation.

Reference sources: [CosmeticCorrection 1.4.1 official source](https://gitlab.com/pixinsight/PCL/-/blob/master/src/modules/processes/contrib/nvolkov/CosmeticCorrection/CosmeticCorrectionInstance.cpp),
the installed PixInsight 1.9.5 build 1706 process defaults and documentation,
and the historical 1.4.0 source. Vendor source and binaries are not bundled.
The historical source carries the following requested acknowledgment:

> This product is based on software from the PixInsight project, developed
> by Pleiades Astrophoto and its contributors (https://pixinsight.com/).

Native development fixtures and comparisons reside under
`C:/wbpp195_benchmark_20261008/expansion_v2/calibration/cc_template`.
`gpu_comparison.json` records 14 cases totaling 57,344 pixels, all bit-identical
to the installed native process. These include master hot/cold, both automatic
branches, CFA sampling, constant data, non-unit/zero amounts, border defects,
row and column lists, reversed ranges, duplicate entries, and all branches
combined. `gpu_full_comparison.json` records a full 9600-by-6422 real image:
**all 61,651,200 Float32 bit patterns match**, with no excluded borders or fitted
transform. The combined full-image case corrects 82,350 master-hot, 11,351
master-cold, 19,414 automatic-hot, 95,730 automatic-cold, and 401 listed samples
at amount 0.65. Counts can overlap because correction passes are sequential.

The full comparison records input and output hashes and CUDA module SHA256
`1e38a93e0b5a0fa754bbecdac48f9ea0a3cb7eee429d034ba2b95d8120a0f6ae`.
The measured 1.874-second CUDA call occurred under concurrent development load;
it is not an isolated benchmark or end-to-end speedup claim.

`native_row_geometry_audit.json` records the separate rectangular-row audit.
Eight cases with valid source addresses cover wide/tall images, top, middle and
bottom rows, and CFA offsets. Their additional 12,288 pixels match bit for bit
on CUDA, recorded in `gpu_rect_comparison.json`. A 48-wide, 32-high image with a full defect at row
31 triggers 250 native out-of-allocation reads. Two native executions of the
same input and parameters in separate processes differ in **four output
pixels**. This directly demonstrates why that configuration has no deterministic
native result to reproduce and receives a precise error instead of a pixel
approximation. Both native outputs, launches and parameters are retained in
`native_rect_v1`.
`gpu_rgb_comparison.json` adds eleven native cases and 29,696 samples, all
bit-identical: RGB automatic/master/list/combined correction, monochrome-master
broadcast, CFA color-master zero exclusion, CFA monochrome-master behavior,
monochrome targets with color masters, and out-of-range target/master inputs.
The last two cases establish the [0,1] reader truncation rather than global
rescaling. Across the small cases, 99,328 defined sample results match; the two
native undefined-geometry cases are diagnosed separately.

The 86 component tests pass without skips with `GLASS_WBPP_PARITY_ROOT` set;
the source hash manifest and test record are in `validation.json`.
Whole-pipeline WBPP equivalence remains `not_certified`.

## DeviceTensor adapter and reusable template context

The host-array `cosmetic_correct()` API remains available with its existing
numerical behavior. The device adapter accepts an existing published Float32
`DeviceTensor` in HW or CHW layout (three RGB channels). Upload, download,
spill/hydration and cache policy belong to the job runtime:

```python
from glass.engine.wbpp_cosmetic_template import (
    query_device_context_memory, prepare_device_context,
)

# anchor and master_dark already belong to the job's shared allocation domain.
reservation = query_device_context_memory(anchor, parameters, master_dark)
# The caller reserves these bytes through its GLOBAL budget before constructing.
with prepare_device_context(anchor, parameters, master_dark) as template:
    result = template.process(lps_device_output)
    corrected_device_tensor = result.pixels
    retained_bytes = template.info()["persistent_device_bytes"]
# corrected_device_tensor remains valid and immutable after template.close().
```

The anchor supplies shape, GPU identity and allocation accounting. It is not
retained by the context. An optional master is read through a null-stream lease
once, producing compact, ordered hot/cold coordinate lists on the GPU; the
context retains neither the master frame nor its lease afterward. CFA color
master zero exclusion and mono-master broadcasting retain the host API's rules.
The defect list has one small configuration upload, not a per-frame upload.

All persistent coordinates, defect data and reusable workspaces are private
unpublished tensors allocated with `anchor.allocate_like()`. This includes CUB
scratch and both float radix-sort buffers; no implicit Thrust temporary
allocator or stage-owned raw CUDA allocation is used in the device adapter.
There is one workspace per context and no cache indexed by frame. Calls on the
same context serialize. `close()` is idempotent and releases the context's own
buffers; independent outputs remain owned by their consumers.

Each process call obtains `input.read(nullptr)`, creates a new output through
`input.allocate_like()`, copies device-to-device, runs the existing CC kernels,
and publishes the result. Published inputs are never modified. The CC-internal
`read_normalized` clipping and its low/high counts remain **inside CC before
the filter snapshots**. Passing LPS output through an earlier XISF-normalize
operation would lose these counts and is not part of this adapter. Finite-input
validation also runs on the GPU; nonfinite input is rejected as in the host API.

Compute uses only the null stream. Small audit transfers use
`cudaMemcpyAsync(..., nullptr)` and `cudaStreamSynchronize(nullptr)`, without
device-wide synchronization. There is no per-frame whole-image H2D or D2H.
The per-frame scalar D2H volume is `8 + 80*C` bytes for `C` target channels:
one finite-input flag, then four double statistics and six UInt64 counters per
channel. Input/output transfers remain exclusively in the caller's runtime.

`query_device_context_memory()` performs CUDA/CUB storage-size queries without
allocating image/tensor storage or reading pixels. For `N = H*W`, its workspace
is exactly 88 bytes without automatic detection, or
`88 + 20*N + 16*H + radix_scratch_bytes` with automatic detection. RGB channels
reuse that same workspace sequentially. The 20*N term includes three filter
images and both radix-sort buffers. This is the same CUB float radix sort used
by the existing Thrust implementation; stable CUB selection preserves row-order
master-defect processing.

The compact-map size is data dependent, so the pre-construction reservation uses
`sizeof(size_t)*N*used_master_channels*enabled_dark_sides` plus the enabled
defect-table bytes as a conservative template bound. Master-map construction
temporarily needs `sizeof(size_t)*(N+1) + selection_scratch_bytes`. These
temporaries are also allocated in the anchor's accounting domain. The query
reports persistent, construction-peak and process-peak bounds separately;
`output_bytes` accounts for one independently owned result. Existing input,
anchor and master storage is excluded from these stage requirements because the
global runtime already accounts for it.

After construction, `info()` reports the exact `persistent_device_bytes`, with
`workspace_bytes` and `template_device_bytes` as its two components. It also
reports cumulative small metadata/audit transfer bytes, D2D bytes, processed
frames, and zero whole-image host transfers. Every explicit metadata H2D,
scalar D2H and process D2D copy records its exact byte count in the common job
counters immediately after successful enqueue. Root accounting remains the
source of truth for global lifetime and pending asynchronous frees. Master
and input tensors from a different job are rejected even when their dimensions
and GPU match: the context checks `shares_accounting_domain()` using its own
private statistics tensor, without retaining an anchor frame.

This adapter has CPU facade/ownership and static allocation/transfer checks.
It has deliberately **not** been compiled or GPU-tested in the adapter task.
The older image parity results above validate the host API's scientific kernels;
they do not replace the root's required shared-build device parity, output
lifetime, memory-budget, and transfer/compute/write-overlap acceptance tests.
