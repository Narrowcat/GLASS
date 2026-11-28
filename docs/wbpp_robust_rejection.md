# Independent CUDA Linear Fit and Robust Chauvenet rejection

`cpp/include/wbpp_robust_rejection_device.cuh` supplies the mathematical
rejection core used by the common ImageIntegration launcher. Production performs
the fitting, selection, scale estimation and rejection on the CUDA device. It
does not call PixInsight or read its output files.

The caller supplies ascending eligible Float32 rejection values promoted to
Float64, original frame indices and two strided work arrays. Results are ORed
into flags in original frame order: bit 1 is low rejection and bit 2 is high
rejection. Inputs may be compacted. The supported population is 0–4096; this
limit does not require a per-thread array of 4096 elements.

## Linear Fit

The estimator fits the sorted values against their integer ranks using a robust
absolute-deviation line. It starts from least squares, selects the intercept as
the median residual, brackets the slope objective and bisects to one percent of
the estimated slope error. Float32 product/residual rounding, ordered reduction
and explicit double FMA operations preserve the installed PCL arithmetic
contract. The rejection scale is `2 * mean_absolute_deviation * sqrt(1+b*b)`.
Both tail thresholds are inclusive. Each successful rejection pass compacts and
refits. Fewer than five initial samples are unchanged; iteration stops below
three retained samples.

The slope map is the positive fitted slope mapped through `atan(b)/(pi/4)`.
Constant or insignificant-scale samples leave a zero slope. The map is set only
after a fit that rejects no further values, matching the native control flow.

## Robust Chauvenet

RCR proceeds from a robust median/quantile-line scale, through a median/68.3%
absolute-deviation scale, to mean/corrected sample deviation. The finite-sample
correction is `1/(1 - 2.9442*N**-1.073)`. A Gaussian tail probability times the
current population must be strictly below the configured limit. A pass removes
one enabled tail; equal tail probabilities select the low tail. An insignificant
scale terminates the algorithm rather than falling through to a different
estimator. Low/high enable flags are independent.

The optional Gaussian-quantile table contains parameter-only data. Row `N`
starts at `N*(N-1)/2`; element `i` is
`sqrt(2)*erfinv((i+1-0.317)/N)`. The common launcher can calculate it once on the
GPU and reuse it across pixels, avoiding repeated inverse error functions during
line fitting. Omitting the table computes the same formula on demand.

The inverse error function uses an explicit central rational approximation and
pinned FMA rounding, rather than the CUDA library approximation. A real bias
sample showed that a 1–3 ULP quantile difference can change the robust line's
sign objective and produce a spurious high rejection. The installed native
module evaluates its polynomial in paired terms, calculates the probability
argument by multiplying by `1/N`, and divides the estimated scale directly by
a fused finite-population denominator. Those details are preserved. Only the
central branch is required because RCR fits the lowest 68.3% of deviations.

## Evidence and scope

Algorithm and floating-point behavior were examined in the installed PCL 2.11
headers and `LinearFit.cpp`, released 2026-09-27, and the previously captured
ImageIntegration rejection engine. The implementation is an independent CUDA
formulation of the mathematical operations and control flow, not a copied native
implementation. Native comparison fixtures are development-only evidence under
`C:/wbpp195_benchmark_20261008/expansion_v2/integration/robust_rejection`.

`private_gpu_comparison_v2.json` records 32 native ImageIntegration cases with
5, 12, 20, 41 and 128 frames. Low/high rejection maps, enabled Linear Fit slope
maps, disabled-tail zero slope maps, and means reconstructed from the GPU flags
match all 22,528 compared Float32 samples bit for bit. This validates the device
helpers and their decisions; the reconstructed mean is a diagnostic and is not
claimed as validation of the production output-combination kernel. The run uses
the GPU-built quantile table. Separate constant-column tests exercise 513 and
4096 frames without a fixed local-array ceiling. The original failed fixture
read (missing mandatory XISF floating-point bounds) is preserved separately;
only the corrected `oracle_v2` cases contribute to the successful comparison.

The additional `master_bias_quantile_fix.json` covers the failing real-style
bias stack from the master combination matrix: 256 pixels, both rejection maps
and four output combinations reconstructed from GPU flags, with zero differences
in all 1,536 Float32 samples. The twenty-value counterexample is embedded in
`test_native_rcr_inverse_erf_rounding_boundary`, so this numerical behavior does
not depend on an optional external fixture. Binary evidence is recorded in
`disasm_871e0.txt` (inverse erf), `disasm_86300.txt` (RCR quantiles and scales).
The audited ImageIntegration module SHA-256 is
`9403b53189107696aec5cce430fde5f84baa3d5f3731c46c55c5e7d47145e58f`;
relevant RVAs are `0x86765..0x867a0`, `0x87278..0x873bd`, and
`0x86887..0x868ab`.

`verify_all_quantiles.json` independently calls the audited native numerical
entry at RVA `0x871e0` in a development process. All 5,730,028 Gaussian quantiles
used by populations 12 through 4096 match the CUDA implementation bit for bit
(maximum error 0 ULP). This exhaustively verifies the parameter-only quantile
domain; it does not claim exhaustive verification of all possible image stacks.

Raw/range validity, normalization, full-row pedestal raising, output combination
and image rescaling belong to the common integration caller, not these helpers.
In particular, calling these helpers on arbitrary unnormalized samples does not
by itself reproduce a complete ImageIntegration process.
