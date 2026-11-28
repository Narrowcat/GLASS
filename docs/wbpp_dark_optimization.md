# Independent CUDA dark optimization

`glass.engine.wbpp_dark_optimization.optimize_dark(target, prepared_dark, ...)`
returns per-channel float32 factors and an audit. Inputs are normalized float32
intensities, HW monochrome or planar CHW (one to three channels). The dark must
already have its own pedestal, overscan and optional master bias removed. The
target is at the native optimization insertion point, before bias subtraction.
The returned factors apply to the complete, unthresholded prepared dark.

The default implementation distributes objective evaluation across image rows.
Each row retains the original 16-lane compensated arithmetic, followed by an
ordered cross-row reduction; bracketing and golden-search state remain on CUDA.
The host only dispatches kernels and reads completion flags. All pixels remain
in the objective, including positions whose thresholded dark value is zero.
`parallel_rows=False` selects the retained serial diagnostic implementation.
Current-job master preparation can be reused through `PreparedCalibrationContext`.

Build26 passes serial/parallel and native-oracle regression, including factors,
thresholds and evaluation counts. Two fresh original-input 61MP calibration
runs also produce byte-identical masters/calibrated images and identical IC
metrics. The second frame's calibration, IC measurement and I/O wall time drops
from 60.4488 s to 4.04887 s with row parallelism, detector scheduling, job-local
master preparation and bounded I/O overlap. This is a combined stage measurement,
not a claim that dark optimization alone achieved that ratio.

The production path has no PixInsight dependency and no CPU scientific fallback.
Sorting, median/MAD, thresholding, CFA binning, objective evaluation and the
optimizer all execute on CUDA. CPU work validates inputs, allocates memory,
launches kernels and returns audit metadata. Missing CUDA fails explicitly.

## Algorithm and native build evidence

Read-only inspection of `ImageCalibration-pxm.dll` from PixInsight 1.9.5 build
1706 confirms the following behavior. The former public-source description of
multiscale noise is misleading: the actual objective is ordinary standard
deviation, with no wavelet transform in this optimization path.

1. CFA mode first averages nonoverlapping 2x2 Bayer or 3x3 X-Trans blocks, in
   float64 followed by float32 rounding. Incomplete edge blocks are discarded.
2. Independently for each dark channel, calculate its median and MAD, then use
   `clamp(FMA64(low, 1.4826*MAD, median), 0, 1)` as threshold. Replace samples
   strictly below this threshold with zero. Statistics precede window cropping.
3. The deprecated positive absolute threshold applies to the first dark channel.
   Its derived float32 low value is reused for subsequent channels, matching the
   native process's parameter mutation.
4. Fewer than 16 retained pixels in any dark channel disables optimization for
   the whole image, returning factors of one. A centered window is then selected;
   zero window size uses the whole binned image.
5. For each target channel, minimize the standard deviation of
   `FMA32(-factor, thresholded_dark, target)`, including the zeroed dark samples.
   Native row statistics use sixteen lanes and compensated row aggregation.
6. Start with factors 0.5 and 2, bracket the minimum with golden-ratio and
   safeguarded parabolic extrapolation, then apply golden-section minimization
   until the absolute interval width is at most 0.0005. Factor arithmetic is
   float32; specific native fused operations are reproduced explicitly. Clamp
   the selected factor to nonnegative values.

The native binary's golden complement is float32 `0.3819660246372223`
(`0x3ec3910d`). It comes from folding `1 - 0.61803399` before float32 rounding;
subtracting the rounded float32 ratio produces a different constant by one ULP.
This distinction propagates into final factors and can change a search decision
on a nearly flat objective. The CUDA implementation preserves both independently
rounded constants rather than recomputing one from the other.

Controls correspond to `darkOptimizationLow`, deprecated
`darkOptimizationThreshold`, and `darkOptimizationWindow`. `cfa_bin=1` disables
binning; 2 and 3 require monochrome CFA input. A monochrome dark can serve all
target channels; otherwise each target uses the corresponding dark channel,
reusing the last available dark channel.

`validate_parameters(mapping)` validates these three native fields without an
image or CUDA access and fills the ImageCalibration defaults (3, 0, 1024).
WBPP 3.1.2 uses its own window default **0** (`BPP-Global.js:236`), which
`BPP-Processing.js:1930` passes explicitly to ImageCalibration. The WBPP workflow
must therefore pass `window=0` instead of relying on this lower-level default.

Audited RVAs: threshold generation `0x794b50..0x794cdc`; golden minimization
`0x79b1b0..0x79b6dc`; bracketing `0x79b6f0..0x79bce0`; standard-deviation objective
`0x79bcf0..0x79bdef`; fused scaled subtraction `0x79dc70..0x79de1c`.
The native module SHA256 is
`b095e2fe091b184bcad297d4eab44e74d0cfc3d83364db404fd55d890230103a`.
Local analysis and native fixtures are under
`C:/wbpp195_benchmark_20261008/expansion_v2/calibration/dark_optimization`.

## Applying the factor

Calibration arithmetic depends on the enabled masters. For factor unequal to
one: with bias and flat, subtract bias then use fused dark subtraction and flat
division; with bias but no flat, subtract `FMA32(factor,dark,bias)` from the raw
target. Without bias, use fused dark subtraction followed by optional flat
division. Factor one retains the existing native unscaled arithmetic branches.
This distinction is required to avoid one-ULP changes and is independently
visible at native RVAs `0x79cf05`, `0x79d105`, `0x79d72a`, and `0x79d8b5`.

The module does not certify all ImageCalibration/WBPP options. The independent
raw workflow must explicitly integrate these factors and preserve the native
master-preparation and calibration insertion points. Native comparisons are
development oracles, never production inputs.

## Validation

Build16c passed **36 tests with no skips** and all 21 native oracle cases:
25 float32 factors were identical bit for bit. Coverage includes monochrome and
three-channel images, absolute-threshold reuse across channels, negative/zero
correlation, expanded bracketing, small centered windows, the one-pixel variance
edge, fewer-than-16 disabling, Bayer binning and X-Trans binning. The CUDA
calibration facade also consumed these factors and reproduced all **440,860
native output pixels** bit for bit, with no fitted transform or excluded border.

Evidence is `dark_optimization_v2`, `_v3`, `_v4`, and `_v6` under the expansion
calibration directory, each containing `gpu_comparison_build16c.json`. These
component reports use a CPU FMA reference only to cross-check application of the
GPU factors. The separate `optimizer_combined_gpu_comparison.json` verifies
actual GPU factor estimation plus actual GPU calibration, without CPU fallback.
`dark_optimization/validation_summary.json` records their hashes and source
identity. CUDA module SHA256:
`c6770c20e7c5d6e7952856c8e19998aed7436a98fd07f7d7ce669222d4384a85`.

The first candidate used the wrong one-ULP golden complement and failed the
factor comparisons. Its reports are retained; build16c corrected the constant,
without weakening the exact-equality assertions. This evidence concerns the
tested fixtures and controls, not arbitrary-image certification or a speedup
claim. Full-resolution window-zero optimization has not been benchmarked here.
