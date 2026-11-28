# Independent CUDA large-scale pixel rejection

`glass.engine.wbpp_large_scale_rejection.expand_rejection_gpu` processes one
statistical rejection side as `uint8`/`bool` `(height,width)` or
`(frames,height,width)`. It returns `expanded`, the union with the initial
statistical mask, `support`, the multiscale support alone, and GPU counts in
`audit`. `apply_large_scale_rejection_gpu` accepts the six original
`largeScaleClipLow/High`, `largeScaleClipLow/HighProtectedLayers` and
`largeScaleClipLow/HighGrowth` control names.

Range rejection is a separate policy. Its mask must never seed this spatial
operation. Callers combine range rejection with the expanded statistical
masks in the second integration pass. The caller also applies the native
activation condition: statistical rejection is enabled and the corresponding
`clipLow`/`clipHigh` and large-scale switch are all enabled.

The CUDA device helper declared in `cpp/include/wbpp_large_scale_rejection.hpp`
accepts a complete single-plane input mask and writes support only. It owns
temporary allocations, uses the default stream, and returns after device
completion. This enables master generation and light integration to share the
same implementation. The binding streams full planes rather than allocating
the whole frame stack on the GPU. The scientific operations run on CUDA;
Python performs shape/control validation and transport only.

The recovered algorithm is a residual multiscale median transform followed by
UInt8 quantization and circular dilation. Protecting `L` layers means applying
median filters of diameters 3,5,9,17,33,65 through the requested layer, retaining
only the residual. Up to diameter 9, each filter computes the median over each
of two concentric disk footprints, then averages those two medians. The disk
radii are respectively half the odd diameter and half the diameter minus one.
For diameters above 11, the native transform instead downsamples with a
Mitchell-Netravali filter, applies the two-disk 9x9 median, then upsamples using
a clamped cubic spline. Dilation uses diameter `2*growth+1` and radius
`growth+0.5`, which differs from the common integer-radius disk definition.

Supported native bounds are 1..6 protected layers and 1..20 growth. Full image
planes are required: row tiles without spatial context change the algorithm.
The working allocation is two full Float32 planes and one UInt8 plane, plus
two smaller Float32 planes for the downsampling branches. Bindings additionally
allocate three full UInt8 planes for input, support and union.

The flow was recovered from the official historical
[ImageIntegration source](https://gitlab.com/pixinsight/PCL/-/blob/03b86b51a6628d1459fc3e9b49faa065c491eca0/src/modules/processes/ImageIntegration/LargeScaleRejectionMapGenerationEngine.cpp)
and the installed PCL 2.11.0 sources for `MultiscaleMedianTransform`, morphology,
resampling and cubic interpolation. These are development references only;
the production extension has no PCL or PixInsight dependency. Implementations
are independently written from the mathematical behavior, with no vendor
source included in this repository.

Native validation evidence is maintained under
`C:/wbpp195_benchmark_20261008/expansion_v2/integration/large_scale`.
`private_gpu_comparison.json` records **48 complete mask planes and 3,195,024
mask pixels with zero differences** against installed PixInsight 1.9.5 build
1706. The fixture tests both sides, all six protected-layer settings, and
growth 1,2,5,20, with no border exclusion, fitting or tolerance. The 25 native
jobs include the baseline that proves the authored statistical masks were
actually generated. Native totals also equal the per-side union populations
on this fixture.

The CUDA tests were executed by privately linking copies of the exact two
production object files compiled by shared build14. This development-only
probe avoids waiting for unrelated modules to link; it does not modify the
production extension. All **30 tests passed, with no skips**. The shared
extension still needs its normal integration rebuild; run
`pytest tests/test_wbpp_large_scale_rejection.py` and the evidence-directory
`compare.py` without `--private` after that rebuild. `source_audit.json` records
all inspected native source and module hashes. This finite native fixture
validates the stated cases, rather than certifying every possible image.
