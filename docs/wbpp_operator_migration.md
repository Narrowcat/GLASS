# Native implementation to CUDA mapping

The implementation authority is the installed PI 1.9.5 build 1706 execution:
WBPP 3.1.2 selects processes and effective controls; native modules implement
the numerical operators. Source inspection establishes algorithm structure.
Retained disassembly establishes compiled arithmetic and branch behavior.
Internal-array comparisons validate the port at those boundaries.

The current source audit reuses the existing reverse-engineered implementations
and concentrates on algorithm dependencies and parallel execution. It does not
adjust scientific controls to fit a final output. Full-chain equivalence and the
10x runtime requirement have not passed.

The current fixed-family PSF preparation port retains every fitting and
photometry field in the actual 2669-star full-resolution IC witness. Normal
PSF call time changes from 0.376590 to 0.147802 seconds; complete IC from
1.120586 to 0.904334 seconds. Fresh constrained cropped small50 v12 completes
in 42.997933 seconds with all six final arrays exact to the prior GPU baseline.
Latest fresh full20 v14 takes153.971411s (3.461x official WBPP), versus v13
156.246272s. All20 IC/SS scientific fields and six final arrays remain exact.
FixZero geometry uses parallel exact-integer coordinate sums under a proved
binary64 bound; independent moment components retain their compensated row order.
It includes the following operator and ownership work;
whole-native equivalence remains uncertified and the 10x target is unmet.

Current circular SA uses parallel preparation and a 256-pixel evaluation
window with the original 64-pixel reduction order. Two full-resolution SA
witnesses take 0.990167 and 0.728067 seconds versus 1.203150 and 0.879312,
with all ten scientific array groups exact. Fresh cropped small50 v14 is
41.502696 seconds, with six final arrays exact and zero resource closure.
The current LPS module below has now repeated the fresh full20 benchmark.

| Native boundary | Native authority | CUDA implementation | Preserved semantics / current evidence |
| --- | --- | --- | --- |
| IC star detection | ImageCalibration DLL b095e2fe…, detector RVA 0x668340; PCL StarDetector.cpp | wbpp_star_detector_kernels.cu | Structure/noise filtering, scan-line growth, candidate photometry, size/conflict filters and native flux ordering. Build1706 zero-median convergence branch is explicit. Full-frame16 ordered 13-field catalog is exact. |
| IC signal PSFs | IC DLL estimator RVA 0x495270; PSFEstimator.cpp / PSFFit.cpp / PSFSignalEstimator.cpp | wbpp_psf_kernels.cu, PSF cooperative headers, wbpp_measurement_gpu.py | Adaptive rectangles, Float32 control quantization, F64 analytic-Jacobian LM, native termination/centroid/duplicate rules and source-pixel photometry. Frame16 accepted fits exact; all20 counts exact; F17 aggregate residual remains. |
| SS robust summaries | PCL signal/statistical estimators and retained RCR intermediate-vector oracles | wbpp_measurement_rcr_cooperative.cuh and measurement RCR context | Retained-order/statistic arithmetic unchanged; independent vectors are batched across frames. This is operator batching, with validation distinct from full-chain speed. |
| SA descriptors and votes | ImageRegistration DLL bcb11156…, RVAs 0x7f79e0, 0x37a70, 0x7f7640, 0x82e950 / 0x24c4f0 | wbpp_registration_kernels.cu and polygon arithmetic helpers | Native neighbor/window enumeration, Float32 descriptor coordinates, nonstable deduplication, ties and mutual-vote finalization. Existing direct-function oracles are retained. |
| Robust global transform | PCL RANSACPointMatcher.cpp / Homography.cpp / Random.h and retained DLL arithmetic audits | wbpp_registration_kernels.cu | Hypothesis/search order, random state, local growth, DLT/SVD, acceptance/error metrics and propagated uncertainty. Current one-thread control is a performance limitation. |
| Distortion matching loop | Actual StarAlignment controls and retained outer-loop reverse map | wbpp_registration_outer_model.cuh / outer_device.cuh | Matched versions, density outlier filtering, iterative correction/convergence, final forward/reverse residual models; actual fixture uses 20 iterations, 4000-point limit, .005 smoothing. |
| Node simplification and normalization | PCL SurfaceSimplifier.h / SurfaceSpline.h and direct DLL primitives | distortion_simplifier.cuh / distortion_normalize.cuh | Independent X/Y simplification, native ordering/unique nodes and normalized coordinates. Dependency order must precede any solver optimization. |
| Dense spline solve | PCL SurfaceSpline.cpp DenseSplineFactor / DenseSplineSolver | distortion_dense.cuh / distortion_bk.cuh | F64 kernel/QR/reflections, blocked Cholesky and Bunch-Kaufman failure fallback. FMA sequences remain explicit. |
| DDM block LU | SurfaceSpline.cpp LUFactor / LUSolve (lines 2883 / 2996) | distortion_ddm.cuh / registration_lu_parallel.cuh | Pivot ties choose the first row, rows swap across the whole matrix, panel updates retain ascending-column F64 FMA. New parallel panel is bit-identical to the prior port on 51 factor/pivot/status cases. |
| DDM iteration | SurfaceSpline.cpp DDM preconditioner / GMRES | distortion_ddm.cuh / distortion_ddm_tree.cuh | Same KD grouping, cardinal/CSR ordering, LU block solves, coarse correction, four-lane dot products, cycle/iteration/threshold/fallback rules. Six fresh direct-DLL coefficient cases remain bit-identical after the panel port. |
| Coordinate sampling | Retained native grid/interpolator arithmetic audits | wbpp_warp_grid_kernels.cu / wbpp_warp_kernels.cu | Forward/reverse model direction, padded spline grid, source dtype and native Lanczos phase/clamping behavior. Full20 geometry/pixel equivalence remains to be revalidated. |

## Parallel LU panel dependency proof

At step j, the native factorizer chooses the first largest absolute pivot in
rows j..N-1, swaps two complete rows, computes 1/A[j,j], and updates every later
row. Different rows are independent after the pivot row is final. The CUDA port
therefore performs deterministic max/index selection and parallel swaps, then
assigns independent later rows to 128 threads. All threads finish before j+1.
Every element receives the same multiply and ascending-column FMA operations;
no floating sum is reduced in a different order. The matrix layout, pivot
indices, block size 64, singular status 7 and downstream U12/trailing updates
are unchanged. The production job workspace and allocation domain are retained.

The native DDM preconditioner also processes disjoint KD partition groups in
parallel. GLASS now assigns one CUDA block to each group instead of queuing the
groups serially; each group's F64 substitution order and scatter remain unchanged.
This uses the existing group metadata and adds no device allocation.

The installed spline implementation specifies double-precision computation for
the linear systems. Image planes remain Float32. Mixed precision is a separate
future evaluation requiring coordinate-error and branch-convergence evidence;
it is not an implicit conversion made during this parallel port.

## Evidence boundaries

The next actual owned-workspace Nsight Systems capture attributed 9.706 of
16.461 summed GPU kernel seconds to eight single-thread simplifier calls.
Source inspection confirmed that native medians and the capped-rejection cutoff
use order-statistic selection. GLASS now selects only the required scalar ranks
instead of repeatedly insertion-sorting complete large arrays; the complete
tolerance-threshold list uses heap sort. Point/index ordering, plane arithmetic,
rejection traversal and output emission are unchanged. Short sequences and
signed-zero/nonfinite ordering retain the previous stable path. There are no
additional device allocations.

Latest local evidence is in
C:/wbpp195_benchmark_20261008/official20_algorithm_v1/operator_parity_v1/:

- lu_parallel_v1/comparison.json: 51 factorization cases, exact factors/pivots/
  errors and independent residual checks. The 1000-row dense GPU factorization
  changed from about 1064 ms to 22.9 ms; this is a primitive measurement.
- ddm_parallel_v1/comparison.json: six fresh actual native-DLL coefficient
  comparisons at 2000–4000 nodes, including zero smoothing, clusters and a grid.
  All coefficients are bit-identical. This standalone numeric witness does not
  validate tensor-owner accounting or full-pipeline throughput.
- ddm_parallel_groups_v2/comparison.json: the same six native coefficient cases
  remain bit-identical with concurrent preconditioner groups.
- owned_distortion_groups_v2/comparison.json: the actual production distortion
  API on identical 4500-source catalogs, using the job workspace, changed from
  28.953 to 16.473 seconds. Matched pairs, forward/reverse matrices, four spline
  coefficient arrays and normalization values are byte-identical. All four
  splines have 2013–2724 nodes, exercising DDM. Peak admitted scratch is
  94,258,972 bytes; all resources close cleanly. This is a 1.758x operator gain,
  not the whole-pipeline 10x requirement. The updated extension passes 130
  registration, workspace and device-grid tests.
- actual_ic_internal_comparison_fixed.json and ic20_fixed_scalar_validation_v1:
  actual IC intermediate arrays and separately scoped calibrated-input replay.
- order_statistics_v1/comparison.json and
  ddm_order_statistics_v3/simplifier_comparison.json: 372 scalar statistic cases
  and 54 fresh direct-native simplifier cases are bit-identical, including
  4500 nodes and different point limits.
- owned_distortion_statistics_v3/comparison.json: complete owned 4500-source
  distortion now takes 7.974 seconds versus the former 28.953 seconds (3.631x).
  All eleven compared outputs remain byte-identical, admitted peak remains
  94,258,972 bytes and closure is zero. The updated extension passes all 130
  registration/workspace/grid tests. These are still operator results.

The fresh full-resolution 20-Light+5-each-calibration chain completed separately
as operator_full20_v2, with independent raw inputs and verified frozen source
and native module. CLI wall time was 428.833 seconds, versus the previous
597.480 seconds and official 532.952 seconds. Match-callable time fell from
244.132 to 81.881 seconds. This is not a 10x pass.

Final scientific comparison still fails: II/DI maximum errors are about
.230/.210. Only 654 II and 2308 DI samples exceed absolute error 1e-5; the
rejection maps differ at 216/404 samples. DI weights now differ at 16365 of
246604800 samples. Differences occur in the interior as well as near borders.
Subsequent identical-input boundary checks passed current II, per-frame mask
handoff and DI, and localized a reproducible upstream weight-to-LN propagation.
Literal pixel differences are retained without exclusion or rescaling. See
operator_full20_final_comparison_v2.json and operator_full20_delta_locations_v2.json.

The matched-input operator evidence, controlled causal witness and practical
impact assessment are documented in [Full20 impact](wbpp_full20_impact.md).
The user accepts insignificant final differences; remaining bit-exact work is
currently secondary to SA/measurement throughput. This does not certify the
whole chain or change the 10x objective.

Existing complete registration reverse maps and direct-function evidence remain
under evidence/registration_binary and expansion_v2/registration/distortion in
C:/wbpp195_benchmark_20261008/. Their module identity must match before reuse.

The next production port parallelizes the Cholesky diagonal panel and DDM
farthest-point selection. A diagonal pivot remains ordered; its later rows run
on 64 threads with the same ascending Float64 FMA and reciprocal multiplication.
The greedy farthest-point sequence remains ordered; its maximum/first-index
selection and independent distance updates use 128 threads. The centroid sum,
KD layouts, tie rules and strict minimum updates remain unchanged. Neither
port adds a global workspace allocation.

Validation covered 68 complete-factor/failure cases, 56 geometry cases through
8192 points including ties/duplicates, six fresh actual native DDM coefficient
oracles through 4000 nodes, and all 130 registration/workspace/grid tests. The
same owned 4500-source operator measured 7.973803 → 6.622964 → 5.330009 seconds;
all eleven model outputs remain byte-identical, admitted peak remains
94,258,972 bytes, and resource closure is zero. This is a 1.496x improvement
over the preceding operator version, not a new full-workflow time. The combined
extension `77961c6dfde2c7ef85fd1397ae36d0607ca74b85e928a64cc7badaa9d3b7cdd9`
is installed, with the preceding `af958eac…` module preserved externally.

The matched Nsight Systems captures show Cholesky kernel duration falling from
1.535055 to 0.174135 seconds and geometry from 1.369149 to 0.088032 seconds.
Kernel union fell from 7.877262 to 5.258839 seconds. Profile measurements are
separate from the normal operator times above.

One actual remaining `ddm_lu_solve_groups` call was profiled with Nsight Compute
2026.1.1. The raw counters show 188 SMs, grid size 4, block size 1, one executed
thread per Warp instruction and 0.144498% SM throughput relative to peak over
elapsed cycles. This sample identifies under-parallelization, not a full-job
throughput metric. Fifteen counter-collection passes were used; their duration
is excluded from formal performance. Nsight's bundled Python rule analysis
reported an encoding-initialization error, retained in the logs. The raw
counter report and CSV export succeeded; no failed rule output supports this
conclusion. Remaining work includes parallel triangular solves and profiling
the measurement/PSF path.

Evidence under `official20_algorithm_v1/operator_parity_v1`:
`cholesky_parallel_v1/comparison.json`, `geometry_parallel_v1/comparison.json`,
`ddm_geometry_parallel_v4/comparison.json`,
`owned_distortion_geometry_v5/comparison.json`,
`nsys_owned_distortion_current_v2/analysis.json`,
`nsys_owned_distortion_geometry_v3/analysis.json`, and
`ncu_group_solve_v1/metrics.json`.

The subsequent triangular-solve port keeps pivot application and every
ascending Float64 FMA chain unchanged. Independent forward rows use a shared
RHS; backward coefficients are fetched cooperatively while lane zero retains
the ordered dot product. Large groups use 128 threads; groups at most 32 or
above the 1000-element shared-RHS contract keep the original scalar helper.
Fifty-five primitive cases verify solution/scatter/scratch bits and independent
L/U residuals. Six fresh native DDM coefficient cases and all 130 production
tests pass. The same owned 4500-source operator drops from 5.330009 to
4.580356 seconds with unchanged output bytes and 94,258,972-byte peak.

Convex-hull scratch ordering also replaces quadratic insertion sorting for
finite, unsorted large inputs. The original position breaks coordinate ties;
short/nonfinite inputs keep insertion, and already ordered inputs take a linear
fast path. Ninety order cases and 54 fresh native simplifier cases pass. This
removes a worst-case cost, but the default owned operator remains 4.588157
seconds; no further measured default-case gain is attributed to hull sorting.

The installed combined module is
`03a7ade8f8b5386d8c441c29cd051daacf6fef16d39e67b06b455cae96aa3477`;
the preceding 779 module is preserved externally.

## Operator workspace batching

The global SA adapter's fixed 512 MiB PSF scratch ceiling forced a full-size
12227-candidate image into 12 batches. With the same source, detector result,
sample capacity and fitting controls, independently admitted 2/4 GiB scratch
uses 3/2 batches and measures 1.277600/1.095824 seconds versus 2.400897 seconds.
All ten result arrays are byte-identical; native scratch and owner resources
close at zero. This is a matched-input operator measurement.

`operator_payload_budget` now plans useful scratch from the whole-job budget,
deducting active workspace, producers and pending retirement. The hint uses at
most one quarter of the remaining operator domain and no more than the actual
candidate payload. The adapter still admits all fixed/preprocessing/scratch
buffers before borrowing inputs or computing. The scientific candidate/sample
limits are unchanged; no separate stage cache is introduced.

Fresh 50-Light+10-each-calibration, 2048-square paired raw runs under an explicit
3 GiB managed GPU budget keep all six final arrays byte-identical. Baseline and
observed candidate walls are 52.005807 and 52.008774 seconds: no end-to-end gain
is claimed on this pressure fixture. The initial one-eighth policy reduced SA
scratch below its previous useful batch size; changing the resource share to
one quarter restored that regression. Thirty-three runtime/assembly tests pass,
including complete-catalog reservation at 4/64 GiB with existing reservations
deducted. Full-resolution performance remains to be rerun after further work.

The candidate's near-launch 1 Hz observer captured 53 samples, with median
sample cost 15.154 ms. The normal elapsed includes its shared-system effects.
Managed cache peak is 2.981 GiB, while system NVML VRAM peaks at 13.166 GiB;
system GPU metrics include driver/context allocations and other processes and
must not be presented as owned cache bytes. Startup job-file absence and
terminal PID disappearance remain in the diagnostic record.

Additional evidence under `official20_algorithm_v1`:
`operator_parity_v1/triangular_parallel_v1/comparison.json`,
`operator_parity_v1/hull_order_v2/comparison.json`,
`operator_parity_v1/ddm_hull_order_fast_v7/simplifier_comparison.json`,
`operator_parity_v1/owned_distortion_hull_v7/comparison.json`,
`operator_parity_v1/sa_psf_workspace_v1/report.json`, and
`operator_small50_v6/{comparison.json,probe_analysis.json,probe_curves.png}`.

## Measurement/LN batching and exact segment search

The shared payload hint now reaches the existing IC/SS workspace planner. LN
accepts a separate optional PSF scratch payload, while its complete workspace
requirement includes PSF catalog/result/flag bytes. Reference and target maps
and generated model outputs remain separately charged to the whole-job domain.
Host/default callers retain their existing behavior. Seventy-eight orchestration
and dispatch tests, 218 LN/measurement/PSF tests, and the larger-batch GPU model
test pass. Full-size matched-input IC metrics and LN A/B/bias remain exact.

Changing only scratch improves a complete IC call from 3.047635 to 2.878322
seconds and LN reference-plus-one-target from 5.013929 to 4.690502 seconds.
The larger fitting-only improvements must not be attributed to whole stages.

A gated full-size IC Nsight Systems capture identified segment growth at
1.060535 seconds and candidate characterization at 0.766327 seconds; the fitted
catalog kernel was 0.354854 seconds. Next-row segments are disjoint and ordered
by horizontal position. The exact growth port binary-searches the first run
whose right endpoint exceeds the current left edge, then scans until the left
endpoint cannot overlap. It retains the first unowned child, owner/entry/link
updates, shape ordering, final-row behavior and capacity failure. It does not
replace native downward scan-line growth with connected-component labeling.

Sixty-three growth cases match both the prior kernel and an independent CPU
oracle. The production extension passes 104 detector/dispatch tests including
recorded native fixtures. On the same full-size original image boundaries, IC
detection measures 1.899280 → 0.892056 seconds and SA detection
1.715570 → 0.846680 seconds. All seven catalog/selection arrays are byte-identical
and closure is zero. The installed extension is
`0c59aad3ff2e1c4ce83770664317f615bf6c5234474a06fe776c1e3a306eef2e`,
with 03A preserved externally.

Fresh normal-capacity small50+10each raw processing retains all six final arrays
and outcomes, closes all resources, and measures 52.006634 seconds. Its
3 GiB baseline is not a matched-budget timing comparison; no small-fixture
end-to-end gain is claimed. Its 27.764 GB managed peak includes declared
reservations, while sampled system NVML VRAM peaks at 13.135 GiB. These measure
different domains and must not be equated. A fresh full20 original-raw run is
executing separately with actual frozen-source/native pins and near-launch
observation; no 10x result is yet available.

Evidence: `operator_parity_v1/{signal_psf_workspace_v1,signal_batch_pipeline_v1,
nsys_ic_fullsize_v1,segment_growth_v1,detector_fullsize_after}` and
`operator_small50_v7/{comparison.json,probe_analysis.json,probe_curves.png}`
under the current C-drive evidence root.

The fresh full20 v3 run has now completed from all 35 original raw inputs, with
new masters/intermediates and verified actual source/native/request identities.
CLI entry through required-output completion is 289.224131 seconds, versus
428.833421 for the preceding GPU version and 532.951539 for original WBPP:
32.6% less wall time than the prior GPU run and 1.84269x versus WBPP. The 10x
objective remains unachieved.

All six final arrays match the preceding independently generated GPU run byte
for byte. The native comparison's literal errors and rejection differences are
unchanged; the optimization introduces no additional final numerical variance.
This does not upgrade the native strict comparison to a pass.

Measured phase walls are: masters 7.449457s; Light calibration/IC 39.094961s;
LPS-reference through SS completion 66.738883s; registration including reference
98.086421s; LN reference 16.881072s; LN targets 26.839007s; II 5.659099s;
DI 17.170429s. These phase spans are not a complete additive decomposition of
total elapsed time. Registration remains slower than native 31.132s, and its
match/model callable accumulation of 64.047716s is the largest remaining hotspot.

H2D/D2H/write payloads are 8,631,168,000 / 5,918,832,000 / 5,918,859,600 bytes;
temporary writes, redundant writes and allocation failures are zero. Managed
admission peak 37,127,662,944 bytes includes workspace/output reservations;
observed system NVML VRAM peak is 28,533,837,824 bytes. All owned cache/tensor/
event/pinned resources close at zero. The 290 near-launch observer samples have
median cost 10.951ms, recorded separately; normal wall includes observer effects.

Completed-run evidence: `operator_full20_v3_summary.json`,
`operator_full20_gpu_comparison_v3.json`, `operator_full20_final_comparison_v3.json`,
`operator_full20_stage_comparison_v3.{json,png}` and
`operator_full20_v3_evidence/probe_curves.png` under
`C:/wbpp195_benchmark_20261008/official20_algorithm_v1/`.

## Independent simplifier-node fits

The current 0C59 model timeline still spent 1.121777 of 4.483258 kernel seconds
inside a single-thread simplifier. The new port preserves ordered partitioning
and emission, but assigns each node its own packed residual/absolute-residual/
selection/inlier scratch. Independent fits run together, then a stream barrier
allows independent nonleaf flatness calculations to read the completed leaf
planes and sigmas. Each node retains its original Float64 operation and
rejection order. Small inputs below 128 points retain the scalar path.

Packed lengths are computed on the device; only two allocation-size integers
cross to the host. Temporary slices end before dense/DDM factorization. The
global reservation includes a conservative 64 node visits per source point:
catalog coordinates are bounded by 1e7 and subdivision stops at 1e-8. Offset
overflow fails explicitly rather than allocating an incorrect scratch slice.

Fifty internal cases compare named node fields, child ranges, tree order,
leaf mapping and output points byte-for-byte against the serial path, including
duplicate/collinear/deep-cluster geometry. Fifty-four fresh direct native
simplification oracles preserve coordinates, counts and tolerance exactly.
The first development harness accidentally retained the scalar entry because
a whitespace-sensitive replacement missed; its passing cases are excluded
from parallel-port evidence. The corrected ABI/kernel path was checked before
compilation and all claimed comparisons use that version.

The complete owned 4500-source model now measures 3.826452 seconds versus
4.588157 in the preceding implementation. All eleven model outputs remain
byte-identical, peak remains 94,258,972 bytes, and resource closure is zero.
All 130 production registration tests pass, with 42 installed workspace/grid
checks repeated after installation. The installed module is
`bfcda914e624d8692b58e4c058555af266785c99775bfbaa00f6f019dc548ef3`,
with 0C59 preserved. This operator result does not replace the last full20
measurement of 289.224131 seconds.

Evidence under `official20_algorithm_v1/operator_parity_v1`:
`nsys_owned_distortion_current_v4/analysis.json`,
`simplifier_parallel_v2/simplifier_comparison.json`,
`simplifier_debug_v3/comparison.json`,
`owned_distortion_nodes_v8/comparison.json`, and
`installed_simplifier_nodes.json`.

## Ordered cooperative dense solve

Dense forward substitution now updates independent rows in parallel after each
pivot is ready. Backward substitution prefetches coefficients together, while
lane zero keeps the original ascending-column Float64 FMA chain. Householder
dot products keep their order; independent updates share the same completion
barriers. Small systems, sizes above 4096, and packed Bunch-Kaufman factors retain
the scalar implementation. Shared RHS storage adds no job workspace allocation.

Thirty-three paired cases preserve coefficients and intermediate solved vectors
bit-for-bit, including the size fallback, error status, and three forced valid
Bunch-Kaufman paths. The latter have independent matrix residuals below 3.6e-14.
Twenty-six fresh native dense coefficient oracles, six fresh native DDM oracles,
and all 130 production registration tests pass.

The complete owned 4500-source model measures 3.506518 seconds versus the
preceding 3.826452 seconds, with all eleven outputs byte-identical and unchanged
94,258,972-byte peak and zero resource closure. The current instrumented timeline
reduces dense solve kernel time from 0.586295 to 0.266136 seconds; profiling time
is separate from the normal operator measurement. Installed module:
`b65703de0c10ae7d5a1aa64efe4dbb9bf0394b938c2379eba4e8b3688dbf9e8b`.
The latest complete full20 result remains 289.224131 seconds; this port has not
yet been measured in a fresh whole-chain run.

Evidence: `operator_parity_v1/dense_cooperative_v1/dense_comparison.json`,
`owned_distortion_dense_v9/comparison.json`, `installed_dense_cooperative.json`,
and `nsys_owned_distortion_dense_v5/analysis.json`.

## Stable sparse transpose

The DDM sparse transpose now counts and scatters entries in parallel. Scatter
stores original entry indices in the existing output index array; each column
sorts those indices before copying values and recovering source rows. This
restores the original serial traversal order, including duplicate columns,
empty rows, and arbitrary value bit patterns. A small-column/entry fallback
avoids extra launches where the parallel path would be slower. The same buffers
and final fill cursors are retained; no workspace allocation is added.

Fifty primitive cases match both the preceding CUDA implementation and an
independent CPU stable ordering exactly. A representative 4096-row, 4099-column,
409600-entry DDM-style input decreases from 79.05 to 5.99 milliseconds. This is
a scoped operator result, not a whole-chain speedup. All six fresh native DDM
coefficient oracles and all 130 production registration tests pass.

The complete owned 4500-source model decreases from 3.506518 to 3.146341 seconds,
with all eleven outputs byte-identical and unchanged peak and zero resource
closure. Together with the dense solve port, this is an 18% decrease from the
preceding 3.826452-second implementation. Installed module:
`8ed3f7149acf63e4be5899e2377e14e35a0f843adb0f8fd25f4899c4edb00051`.
The full20 timing and native-output acceptance have not been replaced by this
synthetic model validation.

Evidence: `operator_parity_v1/transpose_parallel_v1/transpose_comparison.json`,
`owned_distortion_transpose_v10/comparison.json`, and
`installed_transpose_parallel.json`.

## Cardinal right-hand sides and neighborhood scheduling

Each cardinal basis right-hand side now uses an independent cooperative block,
sharing the audited dense-solve implementation. Its factor remains immutable;
CSR target rows and temporary vectors remain disjoint. Thirty-two primitive
cases compare all scratch and CSR bytes for 32-, 64-, and 128-lane variants;
selected basis coefficients also match fresh native oracles. The 128-lane
variant was fastest in these cases and is used for local sizes 33 through 1024.
Tiny/oversized systems retain the preceding kernel; packed Bunch-Kaufman and
error paths retain their behavior. The extracted dense helper separately passes
the preceding 33-case validation. Native DDM oracles and 130 registration tests
pass. The owned model decreases from 3.146341 to 2.962223 seconds.

The neighborhood algorithm itself is unchanged. Each variable-length recursive
KD traversal is scheduled in its own one-thread block, exposing independent
batches instead of forcing up to 32 divergent traversals into the same Warp.
Seventeen paired cases preserve complete centers, lengths, scratch distances,
candidate buffers, and flags, including grid, clustered, duplicate, collinear,
and zero geometry. The nonzero cases show a median 18.42-fold kernel speedup;
zero geometry remains approximately unchanged. This figure is not a whole-job
speedup or proof of high SM throughput. Fresh native DDM coefficients and 130
production tests pass again.

With both ports, the complete owned model measures 2.656752 seconds, all eleven
outputs remain byte-identical, and peak remains 94,258,972 bytes with zero
resource closure. The current Nsight timeline reports 2.548832 kernel-union
seconds; cardinal kernels decrease from 0.421121 to 0.235902 seconds. Installed
module: `43f580fcd6ef0e01de69cb3b3074eed203211e4cae8b6e0ac69d4b9f5da6627e`.
The independently frozen full20 v4 run is separately responsible for any
whole-chain performance and output claim.

Evidence: `operator_parity_v1/cardinals_parallel_v1/cardinal_comparison.json`,
`neighborhood_launch_v1/neighborhood_comparison.json`,
`owned_distortion_cardinals_v11/comparison.json`,
`owned_distortion_neighborhood_v12/comparison.json`, and
`nsys_owned_distortion_neighborhood_v7/analysis.json`.

## Fresh full20 v4 workflow

A new frozen native module and otherwise unchanged Python code/parameters ran
all 35 original inputs independently. No previous processed product was a run
input. The actual worker source, binary, request and raw metadata were verified
after completion. Normal CLI time, including required persistence and the
near-launch 1 Hz observer, is **270.205298 seconds**, versus 289.224131 previously
and 532.951539 for native WBPP. This is **1.9724-fold native speed**, not the
required tenfold result. The goal remains incomplete.

| Measured phase | Native WBPP seconds | GPUWBPP seconds |
| --- | ---: | ---: |
| Masters and flat calibration | 17.655 | 7.993 |
| Light calibration and IC measurement | 51.603 | 39.857 |
| LPS reference, LPS, cosmetic correction and SS | 313.872 | 66.337 |
| Registration, including reference detection | 31.132 | 79.385 |
| LN reference | 25.596 | 16.921 |
| LN target models | 20.497 | 26.842 |
| ImageIntegration | 25.522 | 5.684 |
| DrizzleIntegration | 38.068 | 16.080 |

These phase spans are not an additive decomposition of total time. Native WBPP
persists intermediate images; this GPU run omits optional image checkpoints.
All six final arrays and the 18 accepted input identities match the preceding
independent GPU run exactly. Existing native differences are unchanged; native
whole-frame bitwise equivalence remains uncertified, with practical impact
documented separately in `wbpp_full20_impact.md`.

Global H2D is 8,631,168,000 bytes, D2H is 5,918,832,000 bytes, and persisted
writes are 5,918,859,600 bytes. Logical decoded disk reads equal H2D; they are not
physical SSD traffic. Temporary/redundant writes and allocation failures are
zero. Cache, tensors, events, queued/pinned bytes and leaked allocations all
close to zero. Managed peak is 37,127,662,944 bytes, including reservations;
system NVML VRAM peak is 28,236,435,456 bytes, including driver/other-process
state. These are different accounting domains. The 271 observer samples take
11.23 ms median each; compute admission wait totals 8.625 seconds.

Actual registration metadata shows 66 of 72 spline solves have fewer than 2000
nodes and use the dense path. The slowest match is the reference frame F000029
at 7.869839 seconds, with approximately 4000 nodes per spline. Future profiling
must cover these actual sizes and the native reference-frame path; the 4500
synthetic catalog alone does not represent the remaining 45.304788 seconds of
matching/model calls.

Evidence under `official20_algorithm_v1`: `operator_full20_v4_summary.json`,
`operator_full20_gpu_comparison_v4.json`, `operator_full20_final_comparison_v4.json`,
`operator_full20_stage_comparison_v4.json/png`, and
`operator_full20_v4_evidence/probe_curves.png`. The initial v4 report readers
retained v3 destination names; v4 evidence was preserved and v3 reports were
regenerated from immutable products. `operator_parity_v1/comparison_filename_correction_v4.json`
records that correction. No image inputs or outputs were modified.

## Actual catalog profiling and native-order parallel sorting

Full20-sized catalogs were recreated from the original native post-CC reader
views: reference F000029 has 5061 refined stars and target F000034 has 2295.
Their public matching/model replay reproduces all serialized full20 v4 model
arrays and matching summaries exactly. These are scoped diagnostic inputs,
never inputs to a fresh whole-chain run.

The actual target timeline identifies 0.787185 seconds in single-thread vote
finalization and 0.157102 seconds in descriptor deduplication. The previous
synthetic distortion-only benchmark omitted both costs. The new sorter retains
PCL's exact median pivot, scan, swaps and nonstable equal-key permutation, but
schedules disjoint descendant partitions independently. Ranges of at most 256
elements keep the original scalar helper. Only partition counts cross the host;
there is no CPU numerical sorting. Reference/source best choices are read from
completed sorted groups; native ordered emission and final match sorting remain.

The two partition queues are bounded by `N / 257 + 1` live ranges, each at least
257 elements. The global planner explicitly reserves their bytes. Descriptor
and vote queues have separate lifetimes and use the maximum reservation. A
forced undersized frontier detects overflow without overwriting its sentinel.

Sixty vote cases preserve reordered records, choice scratch and full output
buffers and match fresh native final-pair oracles, including dense equivalent
keys. Sixty descriptor cases preserve complete index arrays, not just retained
IDs, and agree with independent CPU canonical unique rows. Both candidate
builds pass all 130 production registration tests.

Normal actual target matching/model time decreases from 2.271496 to 1.549380
seconds, and reference self-matching from 7.832376 to 7.152330 seconds. All model
arrays remain byte-identical and owned resources close to zero. Current target
Nsight kernel time is 1.506294 seconds: vote sort partitions take 0.149962
seconds, descriptor partitions 0.047064 seconds and compacting 0.015847 seconds.
The remaining matching solve is 0.634545 seconds in one thread and requires
substep profiling before the next port. The reference's DDM group solves remain
a separate 1.760609-second hotspot. Profiling time is not normal wall time.

Installed module: `cf68a3945f66c61fd47c095b3d31df552c55cfc3e18e0564053cd9b94b123938`.
The latest whole-chain result remains **270.205298 seconds**; this sorter has
not yet run in a fresh full20 chain. Native WBPP's script includes the reference
among all active target frames (`BPP-Operations.js:1935,2040`), so the reference
model is not skipped solely because it is expensive.

Evidence: `operator_parity_v1/actual_sa_catalogs_v1/report.json`,
`actual_sa_replay_v1/report.json`, `vote_parallel_v1/comparison.json`,
`descriptor_parallel_v1/descriptor_comparison.json`,
`descriptor_parallel_v1/partition_guard.json`,
`actual_sa_vote_descriptor_v3/report.json`,
`nsys_actual_sa_F000034_v2/analysis.json`,
`nsys_actual_sa_F000029_v2/analysis.json`, and
`installed_vote_descriptor_parallel.json`.

## Prepared and cached RANSAC neighborhoods

A diagnostic-only copy of the actual matching source added leaf/inclusive
`clock64` timers. Its matrices, masks, residuals and summaries match captured
production output exactly. For actual F000034, neighborhoods account for 51.6%
of solver cycles and fitting for 43.8%; 50 queries visit 29 distinct points.
F000029 visits 28 points, with neighborhoods at 62.0% and fitting at 33.0%.
These cycle fractions are diagnostic, not formal stage wall times.

The solver now prepares the first `min(50, max_iterations)` local-search requests
on the device using the same xoshiro/prosac sequence and two random draws. It
computes unique neighborhoods in independent blocks before the unchanged
sequential search. The cache keys immutable input points, point count, query
index and fixed width 24. Later requests use the original function lazily;
zero/negative result counts remain valid cached results. Grid validation and
tiny-input behavior remain. Temporary scratch is private per prepared query.
Default compute-stream ordering publishes prepared results before the solver.

The global reservation adds `4 * (75 * max_reference_count + 52)` bytes beyond
the previous work buffer. No image, checkpoint or disk cache policy changes.
Unused private scratch tails may differ on a cache hit; all consumers use the
freshly written prefix with its explicit count. Consumed neighbor IDs/counts,
random requests and full solver outputs are tested separately.

Fifty-four cases match the original neighbor function and an independent CPU
random/pool sequence, covering repeats, unprepared queries, iteration limits,
tiny/rigid inputs, duplicate/cluster/zero geometry and wide collinear inputs.
Actual cached solver spans, including preparation, are 313.72 and 235.46 ms,
versus approximately 635 and 601 ms before. Both actual matrices, masks,
residuals and summaries remain byte-identical. All 130 production registration
tests pass. Full actual target matching/model time decreases from 1.549380 to
1.229517 seconds; reference self-matching decreases from 7.152330 to 6.788276
seconds, with every serialized model array unchanged.

A real owned call limited to 21 MB raises the typed budget error, releases all
workspace, and recovers on the same owner with a 40 MB limit. The audit reports
22 preceding allocations and a 20,618,148-byte peak. Constructor ordering
identifies the next 624,208-byte solver work allocation as the rejected request;
this size is an inference from pinned source, not an API-reported error field.
Final tensors, events, device/pinned bytes and leaked allocations are zero.

Installed module: `540265882e0a08686a6ae2e6dc43d4950b122443bc851a2b122aecfaa8091682`.
The latest whole-chain result remains 270.205298 seconds until a fresh complete
full20 run validates this version. Diagnostic code is external and uninstalled.

Evidence: `operator_parity_v1/engine_profile_v1/analysis.json`,
`neighbor_cache_v1/cache_comparison.json`, `neighbor_cache_v1/solver_comparison.json`,
`actual_sa_neighbor_cache_v4/report.json`, `neighbor_cache_budget_failure.json`,
`installed_neighbor_cache.json`, and `nsys_actual_sa_F000034_v3/analysis.json`.

The fresh cropped 50 Light plus 10 of each calibration type workflow also
passes with this module under a 3 GiB global data budget and 64 MiB RAM cache
budget. Normal CLI time is 49.001498 seconds versus the older matched-budget
52.005807-second GPU baseline; this measures cumulative ports, not just the
neighbor cache. All six final arrays are byte-identical. H2D is 1,342,177,280
bytes, D2H is 403,185,664 bytes and writes are 403,256,478 bytes; temporary writes
are zero. Managed peak is 3,200,270,336 bytes and all resources close to zero.
The 50 observer samples take 16.49 ms median each, included in normal wall time.
The observed 13.17 GiB system VRAM peak includes driver/context/other-process
state and is not the managed 3 GiB cache budget. Evidence:
`operator_small50_v8/comparison.json`, `candidate.controller.json`,
`probe_analysis.json` and `probe_curves.png` (rendered and inspected).

## Fresh full20 v6 and signal-profile robust statistics

With D563, all 35 original inputs run independently with unchanged Python code
and scientific parameters. Normal CLI time is **193.135983 seconds**, versus
247.179662 previously and 532.951539 for native WBPP: **2.7595-fold speed**.
All six final arrays remain byte-identical to independent GPU v5; acceptance
identities, known native differences and native bitwise uncertified status are
unchanged. This does not meet the required tenfold result.

| Measured phase | Native WBPP seconds | GPUWBPP seconds |
| --- | ---: | ---: |
| Masters and flat calibration | 17.655 | 7.513 |
| Light calibration and IC | 51.603 | 30.114 |
| LPS reference, LPS, cosmetic correction and SS | 313.872 | 54.344 |
| Registration including reference detection | 31.132 | 44.441 |
| LN reference | 25.596 | 9.703 |
| LN targets | 20.497 | 14.616 |
| ImageIntegration | 25.522 | 4.871 |
| DrizzleIntegration | 38.068 | 17.089 |

Phase spans are not an additive total; native WBPP persists intermediate
images while the GPU run omits optional image checkpoints. H2D/D2H/write volumes
remain 8,631,168,000 / 5,918,832,000 / 5,918,859,600 bytes, with zero temporary or
redundant writes, allocation failures and final live resources. Managed peak is
37,127,662,944 bytes; system NVML VRAM peak is 28,269,989,888 bytes in a different
accounting domain. The 194 observer samples take 14.76 ms median each, included
in normal elapsed time. Graphs were rendered and inspected.

A separate current IC timeline preserves all F000016 scalar metrics. Its
kernel union is 1.003015 seconds; PSF fitting takes 0.355190 seconds, scalar
signal RCR 0.172908 seconds and cooperative characterization 0.101134 seconds.
This identified signal RCR as a remaining hotspot. Its scientific settings are
threshold 0.5 and large-sample size **1**, unlike SS's size **20000**.

Signal metrics now reuse the existing cooperative robust implementation with
the original 0.5/1 settings, complete scalar numerical guard and capacity
fallback. No samples, sorting, winsorization or weight formulas change. Forty-two
old/new signal cases from 0 through 10000 inputs preserve all nine outputs,
including range and weights, across the 64/8192 routing boundaries. All 253
related production tests pass. Actual complete IC F000016 measures 1.120586
seconds, with all scalar and detector outputs unchanged and owned closure zero.
The installed module is
`53a545db464ec118e96e67b849181c09dcc90ba3eeec090475eee9fe9633cfe6`;
it has not replaced the D563 full20 v6 timing.

Fresh constrained small50 v11 completes in 44.500050 seconds versus 45.000048
for v10, with all six final arrays byte-identical, unchanged transfer/write
volumes and 3,200,270,336-byte managed peak, and zero resource closure.
Evidence: `operator_full20_v6_summary.json`, final/GPU comparison and stage/probe
plots; `operator_parity_v1/nsys_ic_fullsize_current_v3/analysis.json`,
`ic_fullsize_profile_current_v3/full20_metric_comparison.json`,
`signal_rcr_candidate_v1/comparison.json`, `actual_ic_signal_rcr_candidate_v1/report.json`,
`installed_signal_rcr_cooperative.json`, and `operator_small50_v11/comparison.json`.

## Cooperative ordered DLT fitting

The scalar static-column rewrite preserves all 74 complete QR/H/status cases
but is about 20% slower and is excluded from production. A real Nsight Compute
sample of the original direct-homography kernel shows one thread, 164 registers
and zero register-spilling bytes. The main problem is serialized arithmetic.

The new DLT helper retains ordered centroid/norm calculations and each column's
ascending-row dot product. Independent column dots and matrix row updates run
together; the original SVD, ordering, denormalization and failure tests remain.
Seventy-four cases preserve the complete QR workspace, transform and status
bit-for-bit. Actual 1687/2000-pair fits decrease from approximately 28.7/34.0 to
3.86/4.53 milliseconds in the paired witness.

RANSAC retains its single control thread and random sequence, requesting the
same large fits from workers. Thread zero has its own warp; 128 workers occupy
threads 32 through 159. A CUDA thread-level block barrier counts these 129
participants. Explicit shared request/scratch storage avoids separate inlined
shared objects. Only the control thread writes its local output matrix. Direct
homography uses a complete 128-thread block and parallel independent residuals.
No global workspace or scientific parameter/precision changes are introduced.

The first controller prototype stalled with divergent CTA synchronization; only
its owned test processes were stopped. A generated first witness also retained
the old scalar source path; those results are excluded. Corrected compilation
asserts the actual entry and shared-state route, and validation runs in a private
Windows job with a 30-second deadline. No failing prototype was installed.

Corrected real whole-solver spans, including neighbor preparation, are 77.42 and
67.06 milliseconds, with matrices, masks, residuals and summaries unchanged.
All 130 production tests pass, including nondefault options. Real full target
matching/model computation decreases from 1.229517 to 0.894556 seconds, and
reference self-matching from 6.788276 to 6.387809 seconds; every serialized model
array remains byte-identical and owned resources close to zero.

Installed module: `a24929d48587ae40b2ee8e969c20027484aef739f5d8bae4b7025c3bc8bd56b0`.
Whole full20 timing remains 270.205298 seconds until this version runs the full
raw chain. Evidence: `operator_parity_v1/ncu_actual_dlt_v1/metrics.json`,
`dlt_register_v1/comparison.json` (rejected performance),
`dlt_cooperative_v1/comparison.json`, `dlt_solver_v3/solver_comparison.json`,
`dlt_solver_v3/controller.json`, `actual_sa_dlt_cooperative_v5/report.json`, and
`installed_dlt_cooperative.json`.

Fresh constrained cropped small50 v9 completes in 48.005260 seconds versus
49.001498 for v8 and 52.005807 for the older matched-budget baseline. All six
final arrays remain byte-identical, including Drizzle. H2D/D2H/write volumes and
the 3,200,270,336-byte managed peak are unchanged; resource closure is zero.
The 49 sidecar samples take 16.79 ms median each and their effects are included
in normal wall time. This is cropped cumulative-port validation, not the full20
native tenfold acceptance. `operator_small50_v9/comparison.json` and
`probe_curves.png` record the result; the rendered plot was inspected.

## Fresh full20 v5 workflow and current IC hotspot

The A249 module and current reservation planner run all 35 original files
independently with unchanged scientific parameters. The pinned worker source is
`controlled_operator_source_v8/src`. Normal CLI time, including required save
completion and the near-launch observer, is **247.179662 seconds**, versus
270.205298 previously and 532.951539 for native WBPP: **2.1561-fold speed**.
The tenfold target is still unfulfilled. All six final arrays, including both
Drizzle products, match the preceding independent GPU run exactly; existing
native differences are unchanged and whole-frame native bitwise equivalence
remains uncertified.

| Measured phase | Native WBPP seconds | GPUWBPP seconds |
| --- | ---: | ---: |
| Masters and flat calibration | 17.655 | 8.170 |
| Light calibration and IC | 51.603 | 38.849 |
| LPS reference, LPS, cosmetic correction and SS | 313.872 | 66.483 |
| Registration including reference detection | 31.132 | 56.500 |
| LN reference | 25.596 | 16.896 |
| LN targets | 20.497 | 26.811 |
| ImageIntegration | 25.522 | 5.678 |
| DrizzleIntegration | 38.068 | 16.265 |

Registration decreases from 79.385 to 56.500 seconds, with matching/model
call durations totaling 22.603 seconds versus 45.305 before. Call-duration sums
are not an additive phase decomposition. Native WBPP persists intermediates;
the GPU run omits optional image checkpoints. H2D/D2H/write volumes remain
8,631,168,000 / 5,918,832,000 / 5,918,859,600 bytes. Logical decoded reads equal
H2D and are not physical SSD bytes. Temporary/redundant writes and allocation
failures are zero, with all cache/native resources closed. Managed peak is
36,881,044,944 bytes including reservations; system NVML VRAM peak is
28,269,989,888 bytes including driver/other processes. Compute admission wait
totals 7.813 seconds. The 248 observer samples take 12.05 ms median each.

After normal completion, a separate current-module Nsight Systems sample of
fullsize IC F000016 preserves every scalar IC metric from this fresh run.
Its kernel union is 1.662989 seconds and span 1.906011 seconds; these are
instrumented diagnostic measurements. Candidate characterization takes
0.761799 seconds across 12 batches of 1000/1024 one-thread blocks (about 46%
of kernel union), PSF fitting 0.355283 seconds, and the robust summary 0.172901
seconds. Previously costly structure growth is now 0.046851 seconds. Next work
must target characterization's ring statistics, rank selection and centroid
without changing candidates, parameters or ordered scientific accumulations.

Evidence: `operator_full20_v5_summary.json`,
`operator_full20_gpu_comparison_v5.json`, `operator_full20_final_comparison_v5.json`,
`operator_full20_stage_comparison_v5.json/png`,
`operator_full20_v5_evidence/probe_curves.png` (rendered and inspected),
`operator_parity_v1/nsys_ic_fullsize_current_v2/analysis.json`, and
`ic_fullsize_profile_current_v2/full20_metric_comparison.json`.

## Cooperative characterization rings and exact medians

Actual F000016 detector pixels/maps and all 12264 candidates were captured.
An exact CPU translation reconstructs 75800 published segments and native
growth order; a source-only diagnostic reproduces every catalog column,
pre-neighbor-rejection status and validity flag. Median selection accounts for
69.1% of aggregate candidate cycles and ring collection 23.8%. The hottest
candidate expands 71 rings to 27232 pixels. Cycle aggregates are not wall time.

For rings and medians of at least 1024 samples, an independent controller and
128 workers prepare packed rows together and select exact Float64 radix ranks.
Warp-aggregated histogram counts preserve exact rank values. Exceptional signed,
signed-zero or nonfinite inputs use the preceding scalar selector. Smaller
tasks keep their original path. Source ring iteration, convergence, capacity,
candidate ordering and parameters remain. Ordered flux, stdev and centroid
accumulations remain scalar. Rank selection is read-only; ring/MAD permutations
are not consumed by any ordered accumulation. Discarded scratch may differ on
ring overflow, whose failure status is unchanged.

All 12264 actual catalog rows (24 columns), statuses and valid flags match the
preceding implementation bit-for-bit. The instrumented characterization span
decreases from 768.30 to 102.36 milliseconds. Primitive validation covers 112
median cases, including independent CPU finite medians and exact exceptional
mutation fallback, plus 80 clipped/capacity-limited ring cases with independent
CPU packed pixels. Production passes 253 detector/measurement/dispatch/PSF tests.

Normal complete IC F000016 decreases from 1.875914 to 1.220695 seconds, with
all scalar metrics, full detector catalog, status, validity and sorting exact.
Actual reference/target SA detection measures 0.334385/0.267475 seconds versus
1.608713/1.269522 in the captured preceding module; subsequent PSF refinement's
ten arrays remain byte-identical. No profiler code is installed, no global
workspace allocation is added, and owned resources close to zero.

Installed module: `d563daae8b5a5add9e1e8e21b96ffb1c4f0970d4cf2d25c72f941b15bd138071`.
The latest whole full20 result remains 247.179662 seconds until this version
runs the fresh full chain. Evidence: `operator_parity_v1/actual_characterization_v1`,
`characterize_profile_v1/analysis.json`, `characterize_cooperative_v1/analysis.json`,
`characterize_primitives_v1/{median_comparison,ring_comparison}.json`,
`actual_ic_characterization_baseline_v2/report.json`,
`actual_ic_characterization_candidate_v1/report.json`,
`actual_sa_catalogs_characterization_v2/report.json`, and
`installed_characterization_cooperative.json`.

Fresh constrained cropped small50 v10 completes in 45.000048 seconds, versus
48.005260 for v9 and 52.005807 for the older matched-budget GPU baseline. All six
final arrays are byte-identical. The managed 3 GiB/RAM 64 MiB policy, H2D/D2H/write
volumes and 3,200,270,336-byte managed peak remain unchanged; temporary writes
and final live resources are zero. The 46 observer samples take 16.16 ms median
each, included in normal time. The 13.14 GiB system VRAM peak is a different
domain from the managed cache budget. This cumulative cropped result does not
replace the full20 native speed comparison. Evidence:
`operator_small50_v10/comparison.json`, `candidate.controller.json`,
`probe_analysis.json` and `probe_curves.png` (rendered and inspected).

## Fixed-family PSF preparation: measured bottleneck and retained arithmetic

The actual full-resolution F16 witness contains 2669 retained stars, with a
median sampling region of 1681 pixels and a largest region of 24025 pixels.
Limited Nsight Compute capture of the original 64-thread implementation reports
162 registers/thread, 15.695% achieved Warp occupancy and 8.366% compute
throughput. Per-star GPU timestamps isolate the kernel's 354.616 ms tail:
star343 takes 291.967 ms in adaptive preparation, 27.416 ms fitting and
35.233 ms finishing. Per-star interval sums are not a stage wall-clock measure.
The diagnostic module deliberately overwrites four width columns with timestamps
and is never installed or used as a scientific result.

A 32-thread trial preserves every array byte but takes 0.394824 seconds versus
0.376590 seconds, so it is rejected. The production port instead gathers sample
pixels in parallel while preserving row order. Large nonnegative finite median
vectors use read-only IEEE64 radix selection; small, negative and signed-zero
vectors retain the original quickselect path. Stable retained-sample compaction,
maximum scan, adaptive stopping, initial parameters, LM arithmetic/evaluation
limits, ordered MAD, flux and signal sums all retain their original behavior.
Only median values are consumed from preparation scratch: its partition ordering
is not used by fitting or ordered photometry.

Normal actual PSF call time is 0.147802 seconds (2.548x in this scoped witness).
All 2669x29 fields, including sampling boundaries, failure statuses, iteration
counts and photometry, are byte-identical. Complete IC is 0.904334 seconds versus
1.120586 seconds on the preceding signal-RCR module, with every scalar metric
and detector array exact. All 277 related tests pass, including new cases around
1023/1024/1025 samples, odd/even ranks, plateaus, negative and signed-zero data,
nonfinite pixels and capacity rejection. Replay-only NCU timing is 137.527 ms;
compute throughput is 17.758%, occupancy 14.770% and registers/thread 142.
These hardware diagnostics do not replace normal elapsed-time measurements.

Installed native SHA256:
`0976e2328d82afd872a68115cbc99cd99678651ae7f922d4bdcf4ef52b84f133`.
Fresh small50 v12 uses 50 Light plus 10 each calibration frames, 2048-square,
3 GiB GPU data budget and 64 MiB RAM cache budget. CLI time is 42.997933 seconds
versus v11's 44.500050. All six final arrays match the prior GPU baseline exactly.
Managed peak remains 3,200,270,336 bytes, H2D 1,342,177,280 bytes,
D2H 403,185,664 bytes and writes 403,256,478 bytes; temporary writes and
all final live resources are zero. All required persistence completes. The
44 observer samples take 16.11 ms median / 25.40 ms maximum; system VRAM peak
13.047 GiB includes the CUDA context/driver/other allocations and is a different
domain from the managed data budget. Startup missing-job and terminal PID
absence diagnostics are retained. The probe plot was rendered and inspected.

Evidence under `C:/wbpp195_benchmark_20261008/official20_algorithm_v1/`:
`operator_parity_v1/actual_fixed_psf_baseline_v1/report.json`,
`actual_fixed_psf_phase_v1/phase_analysis.json`,
`actual_fixed_psf_warp_v1/comparison.json`,
`actual_fixed_psf_prepare_v2/comparison.json`,
`actual_ic_psf_prepare_v2/report.json`,
`fixed_psf_prepare_tests_v2_controller/run.log`,
`ncu_actual_fixed_psf_v2/summary.json`,
`ncu_actual_fixed_psf_prepare_v2/summary.json`,
`installed_fixed_psf_prepare.json`, and
`operator_small50_v12/{comparison,probe_analysis}.json`.
The first NCU attempt captured no kernels because its name filter used the
function-name base; only the explicit demangled v2 capture supports conclusions.
No final-size timing or tenfold speed claim is made for this module yet.

## Auto PSF immutable preparation reuse and fresh full20 v7

Source dependency inspection confirms that preparation uses the model only as
an output label; samples, geometry, initial background and eight initial
parameters are otherwise identical for all five Auto candidates. The port
prepares these once, restores all 29 initial output fields and eight parameters
before each ordered fit, and retains candidate order {1,2,3,5,0}, every fit,
all failure fields and strict minimum-MAD selection. Fitting reads the source
samples; finishing modifies only its separate scratch plane. No global buffer,
workspace reservation, public control or precision changes. The model label has
one writer. The pre-review prototype with two possible writers was never loaded
for GPU validation or installed; only the reviewed v2 is production evidence.

On the full-resolution native registered F16 read-view with the actual LN
configuration, all 421-star catalogs for five fixed families and Auto remain
byte-identical. Explicit selection from the five fixed outputs also exactly
reproduces Auto. Normal Auto call time is 0.224117 to 0.221267 seconds: this small
change is not evidence of a substantial speedup. All 301 tests pass (19.45s),
including Auto sampling/rank/IEEE/capacity boundaries. Complete IC and every
2669x29 PSF field remain exact to the independently generated prior witness.
Fresh cropped small50 v13 takes 43.005262 seconds versus v12's 42.997933;
all six final arrays, transfer/write volumes and managed peak remain unchanged,
and all resources close to zero. The 44-sample probe plot was inspected.

Installed native SHA256:
`26ddbb9b7e3745da21f6e2c29d0e19a4a931c28431e80ec2933c8dc76b6724d0`.
The independently regenerated full-resolution 20 Light + 5 each Bias/Dark/Flat
run freezes source v10, changes only the native module, and retains all Python
module hashes and scientific request controls. All 35 originals are inputs;
processed prior results are external comparisons only. Normal CLI entry-to-exit
is **181.624268 seconds**, API 181.266 seconds, versus prior GPU v6 193.135983
and official WBPP 532.951539 seconds. That is **5.960% less time than v6** and
**2.934x WBPP**, still outside the required <=53.295154-second tenfold target.
All six final arrays match independently generated GPU v6 byte-for-byte; the
same 18 frames are included and F000025/F000031 still fail registration.
The native comparison is complete but remains uncertified; previous practical
impact and border excursions are unchanged, not erased by these optimizations.

| Aligned phase wall | WBPP seconds | GPU v7 seconds |
| --- | ---: | ---: |
| Masters plus flat calibration | 17.655 | 7.039676 |
| Light calibration plus IC | 51.603 | 23.920407 |
| LPS reference/LPS/cosmetic correction/SS | 313.872 | 53.709874 |
| Registration including reference | 31.132 | 44.467211 |
| LN reference generation | 25.596 | 7.869455 |
| LN target models | 20.497 | 12.479722 |
| ImageIntegration | 25.522 | 4.579087 |
| DrizzleIntegration | 38.068 | 17.282353 |

Phases do not sum to the complete workflow due to interleaving/boundaries.
WBPP persists intermediate images; GPU v7 omits optional image checkpoints.
Synchronous callable intervals identify current costs: SA matching 22.627s
(maximum single frame 6.418s), LPS 20.769s, IC 19.599s, SS preparation 19.330s,
Drizzle 17.281s, final LN models 12.372s, SA PSF 11.926s and batched RCR 7.098s.
These sums include internal waits and are not additive phase wall clocks.
Registration remains slower than WBPP. Circular-Gaussian SA preparation still
uses scalar sampling/medians, unlike the newly optimized fixed family; it
requires its own real-kernel phase/counter evidence before a shared-helper port.

H2D remains 8,631,168,000 bytes, D2H 5,918,832,000 bytes and writes
5,918,859,600 bytes; logical decoded disk reads are not physical SSD traffic.
Temporary/redundant writes and allocation failures are zero. All cache, tensor,
device/event/pinned resources close to zero and mandatory persistence completes.
Managed peak is 37,127,662,944 bytes; the separate NVML system peak is
28,538,425,344 bytes. There are 183 sidecar samples at 15.269 ms median and
29.893 ms maximum, included in normal elapsed time. The owned process-tree
working-set peak is 517,898,240 bytes. Physical C has 88,425,402,368 bytes free
at exit. Both stage comparison and resource plots were rendered and inspected.
The owned benchmark and all post-processing are terminal with return code zero.

Evidence under the existing official20 base: `operator_parity_v1/`
`actual_ln_auto_baseline_v1/report.json`, `actual_ln_auto_reuse_v2/comparison.json`,
`auto_psf_reuse_tests_v2_controller/run.log`, `actual_ic_auto_reuse_v2/report.json`,
`installed_auto_psf_reuse.json`; `operator_small50_v13/comparison.json`;
`operator_full20_v7_summary.json`, `operator_full20_gpu_comparison_v7.json`,
`operator_full20_final_comparison_v7.json`, `operator_full20_stage_comparison_v7.json`,
`operator_full20_callable_breakdown_v7.json`, `operator_full20_v7_evidence/timing.json`.

## Circular SA preparation and ordered four-tile evaluation

Actual native post-CC read views establish the before/after SA workload:
F000029 has 19770 candidates/5061 retained stars, F000034 has 14516/2295.
The original circular PSF calls take 1.203150 and 0.879312 seconds. A separate
GPU timestamp plane in isolated module3A7D preserves all ten scientific arrays.
The reference has 6231 eligible preparations; summed per-star preparation,
fitting and finishing intervals are 35.687,20.994,13.499 seconds, not phase
wall clocks. The target has 3417, with sums31.931,17.613,10.055 seconds.
Their timeline spans are1.132/.815 seconds. Last reference/target failures spend
416/473 ms in the existing 600-evaluation solver; preparation is53.9/68.4 ms.
Both preparation and long-tail fitting require attention.

The port shares row-ordered sample gathering and exact nonnegative IEEE64 rank
selection with fixed PSFs through typed scratch storage. It preserves negative,
signed-zero and small-vector scalar fallback, all sample capacity/rectangle
limits, the circular minimum of five samples, requested versus clipped regions,
stable background filtering/max scan and the original initial parameters.
The circular five-parameter LM tolerance1e-8,600-evaluation limit, finishing
MAD/flux/signal sums, Float32 attribute boundaries and final selection are intact.

An actual edge candidate exposed an unsafe Warp-aggregated histogram path in
the first trial: initial median .000586080772 was correct, but MAD sigma became
zero instead of .000968400271, retaining1414 instead of2596 samples and changing
background .000548500742 to .000337353347. Full-frame trial hit an illegal access.
Scoped original cooperative/serial/CPU witnesses agree, and replacing only rank
selection with the original scalar median restores all fields. Per-thread integer
atomic histogram counts restore every field, including iterations and failed
rows; the input rank, formulas and precision do not change. Fixed actual2669x29
PSFs stay exact at0.147271s. Rejected binaries are never installed. The initial
no-fit diagnostic with a mutable ready flag timed out at120s; its owned job53492
was terminated and verified absent. Later trials use30s owned-job deadlines.
An unconditional-return initial/stage diagnostic resolves preparation values
without entering fitting. Separate solver/sampling storage did not itself fix
MAD and is not claimed as the cause.

The shared sampling workspace is now compact. Circular pixel evaluation uses
256 threads/256-pixel windows. Each native 64-pixel Jacobian bulk/tail flag,
eight-FMA dot chain/merge/tail, ascending tile addition and four residual sum
chains are preserved exactly. The circular solver and its probe both use the
new window; explicit global workspace, sample capacity and public controls
remain unchanged. The13,240-byte solver state plus compact sampling scratch is
private block shared memory, distinct from global cache/workspace accounting.

Reference/target normal calls become0.990167/.728067s:17.702%/17.200% less time,
1.215x/1.208x operator speedup. All ten array groups (full candidates/PSFs,
regions/status/validity/order/retained stars/xy/flux/source IDs) remain byte-exact.
All306 related tests pass in19.83s, including new actual-device normal/negative/
signed-zero/nonfinite/capacity and edge-region paths compared to the scalar
implementation, with resource closure checked. Complete IC metrics and every
2669x29 PSF field remain exact. No scientific precision/threshold/sample cuts.

One real8192-block NCU capture reports replayed239.730ms versus266.040ms before,
96registers/thread,29.779% achieved occupancy versus17.457%,8.216% compute
throughput versus9.478%, and barrier issue ratio62.405 versus16.587. These
hardware metrics show remaining inefficient work despite the normal-time gain;
they do not certify full SM throughput or replace unprofiled benchmarks.

Installed native SHA256:
`6b10b041a5022e78f06c0e7f73f3c92e1547f0450b277f0c13c1b22fbdebc359`.
Fresh cropped small50 v14 (50 Light+10 each calibration/2048-square) takes
41.502696s versus v13's43.005262s and the older matched-budget52.005807s.
Its49 SA PSF calls sum0.988360s versus1.956613s in the older baseline and
2.056735s in v13. Callable sums are not phase wall clocks. All six final arrays
are byte-exact. Managed peak3,200,270,336B, H2D1,342,177,280B,
D2H403,185,664B and writes403,256,478B are unchanged. Temporary writes and all
final live resources are zero; mandatory persistence finishes. The43 observer
samples take16.266ms median/23.896ms maximum, system VRAM peak12.672GiB and
owned RSS .436GiB are separate domains from the3GiB GPU/64MiB RAM cache budgets.
The probe plot was rendered and inspected. All owned jobs are terminal.
Fresh full20 still refers to v7/181.624268s; current6B is not yet full20-tested
and the tenfold objective remains unmet.

NVIDIA Compute Sanitizer13.2.23 was obtained from the official CUDA13.2 redist
manifest and archive; verified SHA2566e72ae25bc47b058b0f77b046e7cfa414349dd27bf1d355bbb4d27155d2a172c.
On this WDDM configuration it requires the GPUDebugger EnableInterface registry
setting before precise memory checking. No administrator/registry change was
made; an optional user setup question is pending. Numeric isolation and the
passing proofs above do not rely on a successful sanitizer run.

Evidence under operator_parity_v1: `actual_circular_psf_baseline_v1/report.json`,
`actual_circular_psf_phase_v1/phase_analysis.json`,
`ncu_actual_circular_psf_v1/summary.json`,
`circular_preparation_stages_single_v1/report.json`,
`circular_single_scalar_median_v1/report.json`,
`actual_circular_window256_v1/{report,comparison}.json`,
`circular_window256_tests_v1_controller/run.log`,
`actual_ic_circular_window256_v1/report.json`,
`ncu_circular_window256_v1/summary.json`, `installed_circular_window256.json`.
Fresh chain evidence: `operator_small50_v14/{comparison,probe_analysis}.json`.

## LPS exact median networks and cooperative line statistics; full20 v8

The current before/after witness uses the native LDD integration reference,
default clipped reference read view, and untruncated calibrated process targets
F000016/F000029. Complete calls take1.085645/1.017022s initially. Reference
setup is outside the profiled apply interval. Nsight Systems identifies467
kernels,1.079873s union/1.092612s span: disk medians .418020s, line statistics
.291520s, double radix sweeps .099369s, Gaussian .094025s and Keys .077056s.
Thus full-image sorting is a smaller bottleneck than median/line evaluation.
One actual fullsize9x9 median NCU capture has28registers/thread,91.715%
achieved occupancy,17.119% compute throughput and long-scoreboard issue ratio
63.716. High occupancy is not evidence of effective throughput.

For fixed3/5/9-pixel disks, a generated rank-selection network replaces dynamic
per-thread array partitioning. Virtual +infinity padding is propagated
symbolically; outputs outside the selected rank dependency cone are removed.
Each reflected source offset and odd central rank remain unchanged. Finite
Float32 min/max exchanges do no arithmetic on source values. Signed-zero and
nonfinite cases use the original source-order CUDA quickselect. The two disk
values still receive the original Double sum/mean and final Float32 conversion.
The checked-in generator exhausts binary patterns for disks of<=13 samples and
checks1000 random/tie/order cases per disk against a full CPU sort. Nine MWT
layers and large/small scales match the preceding GPU version byte-for-byte
for noise, plateaus/negative values, RGB, signed-zero and subnormal witnesses.

Job-owned line evaluation now assigns128 threads to each defect segment.
Stable channel-major filtering keeps the original Float32 high-range bound.
Signed finite IEEE64 rank selection retains exact median/MAD values; small,
signed-zero and exceptional vectors use the original scalar middle function.
The ten-pass cap, signed former/high convergence, thresholds, arithmetic order,
model conversion and iteration output remain identical. Only medians are
consumed from partition scratch; its internal permutation is not used in a
floating sum. Explicit global workspace and public controls remain unchanged;
legacy host entry points retain the original scalar line kernel for comparison.

Network-only calls are .701643/.632298s. With cooperative lines they are
**.414394/.412557s**,2.620x/2.465x the preceding fullsize LPS operator speed.
Every final pixel, background scalar, detected segment, line median/MAD,
iteration count and complete audit is exact. Mono/RGB device contexts in all
three modes preserve negative/signed-zero/out-of-unit cases, the explicit
column-to-row read normalization, zero-background failure/recovery and zero
resource closure. Four added true-CUDA row/column cases compare full device
pixels and staged statistics with the independent legacy scalar implementation.
All85 LPS tests pass in3.34s, including external native oracle checks.

Post-port NSys still has467 kernels; union .401502s/span .414112s. Median
kernels .418020->.027992s (~15x), line kernels .291520->.004587s (~64x).
Remaining costs are double radix sweeps .098556s, Gaussian .093584s and
Keys .077104s. These are instrumented kernel sums, not formal workflow time.
No scientific samples, controls, precision or required computations are omitted.

Installed module SHA256:
`4cb5a37390b602269439d3c73871555e039857bc919000723aeae29ce5f182c5`.
Fresh small50 v15 (50Light+10each/2048-square) completes in40.496905s versus
v14 41.502696s and older matched-budget52.005807s. Six final arrays are exact.
Its50 LPS callable intervals sum1.439799s versus2.852743s previously, not a
phase wall clock. Managed peak3,200,270,336B, H2D1,342,177,280B,
D2H403,185,664B and writes403,256,478B remain unchanged; temp writes and all
final resources are zero. The42 probe samples take16.342ms median/28.559ms
maximum, system VRAM12.672GiB/RSS .469GiB are separate accounting domains.
The probe plot was rendered and inspected.

Fresh full20 v8 freezes sourcev11/Python hashes and the same scientific request.
It independently regenerates all35 original inputs' masters/intermediates,
uses no prior processed input, and verifies source/request/raw metadata after
exit. Normal CLI **166.609154s**, API166.313s, versus GPUv7 181.624268s and
official WBPP532.951539s: **8.267% less time than v7**, **3.199x WBPP**.
Tenfold <=53.295154s remains unmet. All six final arrays are byte-identical to
independently generated GPUv7, same18 accepted/F000025+F000031 SA failures.
Native comparison is complete but uncertified; old practical-impact/border
differences are unchanged and are not dismissed by the new optimization proof.

| Aligned phase wall | WBPP seconds | GPU v8 seconds |
| --- | ---: | ---: |
| Masters plus flat calibration | 17.655 | 7.987805 |
| Light calibration plus IC | 51.603 | 23.817458 |
| LPS reference/LPS/CC/SS | 313.872 | 39.597716 |
| SA including reference | 31.132 | 42.581092 |
| LN reference | 25.596 | 7.888269 |
| LN target models | 20.497 | 12.468222 |
| ImageIntegration | 25.522 | 4.586534 |
| DrizzleIntegration | 38.068 | 16.983329 |

Phases are not additive to workflow wall time due to interleaving/boundaries;
WBPP saves intermediate images while GPU omits optional image checkpoints.
Actual callable sums now prioritize SA matching22.625s(max6.429), IC19.508s,
SS preparation19.292s, Drizzle16.982s, final LN12.360s, SA PSF9.996s,
LPS8.272s and batched RCR7.075s; these include internal waits, not additive
phase walls. LPS20.769->8.272s explains most of the whole-workflow reduction.

H2D8,631,168,000B/D2H5,918,832,000B/writes5,918,859,600B remain unchanged;
logical decoded reads are not physical SSD traffic. Temporary/redundant writes
and allocation failures are zero. Managed peak37,127,662,944B vs separate NVML
system peak27,632,455,680B. All native/cache/device/event/pinned resources close
to zero and mandatory persistence completes (final wait6.285635s). There are168
sidecar samples,15.569ms median/30.681ms max, included in normal wall time;
owned working-set peak495,390,720B. Physical C free at exit78,433,804,288B.
Stage/resource plots were rendered and inspected. Owned root51660 creation
134361520881424125 and all six post-processing scripts are terminal rc0.

Evidence under the official20 base: `operator_parity_v1/actual_lps_baseline_v1`,
`actual_lps_line_cooperative_v1/comparison.json`, `lps_mwt_baseline_v1`,
`lps_mwt_network_v1`, `lps_device_cases_{baseline,cooperative}_v1`,
`lps_extended_tests_v1_controller/run.log`,
`nsys_{actual_lps,lps_cooperative}_v1/analysis.json`,
`ncu_lps_median9_v1/{summary,memory_details}.json`, `installed_lps_cooperative.json`;
`operator_small50_v15/comparison.json`, `operator_full20_v8_summary.json`,
`operator_full20_gpu_comparison_v8.json`, `operator_full20_final_comparison_v8.json`,
`operator_full20_stage_comparison_v8.json`, `operator_full20_callable_breakdown_v8.json`.

### DDM backward substitution: bounded floating reassociation

The grouped DDM triangular solve retains grouping, LU factors, pivots,
forward elimination, convergence tests, iteration limits and Float64 precision.
Backward dot products now use 32 lanes instead of lane-zero serial summation.
Rows are prefetched cooperatively; no extra global allocation or transfer is
introduced. This changes floating association and is explicitly not a bitwise
claim for coefficients. The user permits negligible final scientific impact.

A 55-case primitive check covers random/pivoted/diagonal factors, mixed groups,
sizes 1 through 1001 and scalar fallbacks. Relative solution difference is at
most 3.54e-15 with independently reconstructed pivoted residuals below 1e-12.
Four 1000-row groups take 2.395 ms versus 15.786 ms in normal primitive timing.
Six fresh direct native-DLL DDM cases retain successful solves; the largest
shared-interpolant difference is 2.70e-10. These are operator checks, not a
whole-workflow speed or universal conditioning guarantee.

Actual F23 has nonzero distortion and 2110/2096-node DDM splines. Matching
summaries, matrices, normalization and nodes are exact; relative coefficient
difference is at most 9.62e-13. Across the full forward and inverse coordinate
grids the largest displacement difference is 3.64e-12 pixels. F29 matching
changes from 6.429 to 5.012 seconds; F34's non-DDM coefficients remain exact.
All 130 registration/workspace/device regression checks pass in 0.92 seconds.

Nsight Systems F29 has the same 23,513 kernels. Group triangular solves change
from 1.759 to 0.363 seconds; overall kernel union 6.308 to 4.914 seconds.
Instrumented spans and replayed counter timings are not formal performance.
The remaining 3571 scratch retirements still spend about 1.63 seconds in event
synchronization: safe operator-private reuse is a separate next optimization.

Installed native SHA256 is
`5a637335b77985cecfabd4f2188fa7d066d602b69914204aa96b863aa301bc8f`.
Fresh cropped small50 v16 takes 39.997 seconds; six final arrays are exact,
traffic unchanged, temporary writes zero and all resources close to zero.
Fresh original35-raw full20 v9 independently regenerates all masters and
intermediates with the same Python/scientific controls, no prior products as
input and verified source/request/raw metadata after exit. Normal CLI takes
**163.616227 seconds**, API 163.109, versus v8 166.609154 and WBPP 532.951539:
1.80% less time than v8 and **3.257x WBPP**, still above the tenfold target.
Of 61,651,200 ordinary integration pixels, exactly two change by **one Float32
ULP each**, max absolute 5.8208e-11, MAE 1.8883e-18, RMSE 1.0484e-14.
Coverage, both rejection arrays and both Drizzle arrays are byte-identical.
The same 18 frames are included; F25/F31 registration failures are unchanged.
This port's increment is accepted under the user's practical-impact tolerance;
existing native differences, including large border excursions, remain reported.

Aligned phase walls (not additive) are masters 8.062, calibration/IC 23.425,
LPS/CC/SS 39.631, SA 41.067, LN reference 7.915, target LN 12.484, II 4.584,
Drizzle 15.997 seconds. SA matching callable sum is 21.087 versus 22.625.
H2D 8,631,168,000 / D2H 5,918,832,000 / writes 5,918,859,600 bytes remain
unchanged; temporary/redundant writes and allocation failures are zero.
All required saves and zero resource closure pass. The 165 sidecar samples
cost 15.478 ms median / 24.277 ms maximum; normal wall includes their effects.
Resource and aligned-phase plots were rendered and inspected. All owned run
and six post-processing scripts are terminal rc0. No 200-frame run or release.

Evidence: `operator_parity_v1/triangular_row_probe_v1/comparison.json`,
`ddm_backward_native_v1/comparison.json`, `actual_sa_f23_warp_v1/report.json`,
`actual_sa_ddm_warp_v2/report.json`, `registration_ddm_warp_tests_v1_controller/run.log`,
`nsys_sa_ddm_backward_v1/analysis.json`, `ncu_ddm_backward_v1/summary.json`,
`installed_ddm_backward_warp.json`, and `operator_small50_v16/comparison.json`.


### Registration-private scratch reuse and its measured limit

Registration opts into exact-capacity reuse of private, unpublished default-
stream buffers within one admitted operator call. Active and retained capacity
both count against the reservation. Unused blocks are retired under pressure;
all free blocks retire before success/error audits. No cross-job ownership,
published image version, numerical kernel, stream or scientific control changes.
Host bookkeeping resides in an opaque C++ implementation, keeping it out of
CUDA translation units after NVCC13.2 crashed on the first header-only trial.
Other measurement operators retain immediate retirement as their default.

New audits count physical allocations, requests, reuse, evictions and final
retained bytes. Four added real-CUDA regression cases cover reuse/exact results,
partially allocated cap failures, unchanged catalogs and same-job recovery.
All134 registration/workspace/device checks pass in1.29s. Actual F23/F29/F34
matching summaries, complete spline coefficients and full forward/inverse grids
are byte-identical to freshv9. F29 reuses2908 allocations and evicts155 unused
blocks; retained peak1,340,149,100B stays below1,340,151,480B cap, then closes0.

F29 scoped normal matching4.993766s is essentially unchanged from5.011663s.
NSys retains23,513 kernels and4.917267s union versus4.913866s. Kernel span changes
5.049982->5.009103s: only about41ms less nonkernel gap. Event retirement waits
3571->655 and1.632->.144s, but pageable control-result copies now wait on the
same GPU work. Removed synchronization intervals cannot be called1.5s saved
wall time. This exposes computation as the remaining bottleneck.

Fresh cropped small50v17 completes39.995288s versusv16 39.997033s, six arrays
exact, same traffic/managed peak, zero temp writes and all resources closed.
Fresh full20v10/sourcev13 independently regenerates all35 originals with unchanged
Python/science controls and post-run source/request/raw metadata verification.
CLI165.157290s/API164.579s versus prior163.616227s and official532.951539s;
**3.227x WBPP, no end-to-end improvement demonstrated, tenfold still unmet**.
Six final arrays are exactv9, same18accepted/F25+F31fail; existing native
practical-impact and border differences remain unchanged, not certified.
Aligned phase walls: masters7.884/calIC24.153/LPSCCSS39.495/SA40.988/LNref7.865/
LNtargets12.456/II4.580/DI17.235s, not additive. SA matching callable sum21.078s
versus21.087s, also effectively unchanged. Normal timings include observer
and persistence effects; no profiling timing is substituted for this result.

All mandatory persistence and native/cache resource closure checks pass;
traffic/managed peak remain unchanged and temporary writes are zero.166probe
samples cost16.152ms median with one511.235ms maximum; the observer is separate
from compute, and its maximum is retained rather than hidden. Resource/stage
plots were rendered and inspected. Root82908 and all six post scripts are
terminalrc0; no200/agents/publication or debugger registry changes.

Next source dependency audit identifies a separate possible waste: with validated
prior IC metadata, SS uses only its required trimmed pixel location/deviation
from the23-field statistics packet; wavelet/background/IC diagnostic values are
recomputed anyway. Any demand-specific endpoint must share the existing required
arithmetic, preserve all scientific metrics/catalogs/selection, and keep full
public diagnostics and standalone/no-calibration behavior available. This is
currently read-only analysis, not an implemented or measured speedup.

Evidence: `operator_parity_v1/registration_scratch_host_build.json`,
`registration_scratch_reuse_tests_v1_controller`, `actual_sa_scratch_reuse_v1`,
`actual_sa_scratch_reuse_f23_v1`, `nsys_sa_scratch_reuse_v1/analysis.json`,
`installed_registration_scratch_reuse.json`, `operator_small50_v17/comparison.json`,
`operator_full20_v10_summary.json`, `operator_full20_gpu_comparison_v10.json`,
`operator_full20_final_comparison_v10.json`, `operator_full20_stage_comparison_v10.json`.


### SS demand-specific statistics: required science retained

The complete statistics packet previously recomputed IC noise/wavelets/background
on post-CC pixels although validated prior IC metadata supplied every downstream
signal/noise weight. The global frame-selection document consumes SS metrics;
SS needs only its range median and trimmed mean absolute deviation from that
packet. A shared CUDA helper now computes its extrema, range thresholds, median,
trimming and deviation identically for full fields19..22 and the new four-field
endpoint. Float32 pixels, Float64 scalar arithmetic, traversal and conversion
boundaries are unchanged. Detector profiles, PSF models/fit limits, RCR inputs,
selection and weights are not reduced or adjusted.

`include_statistics_diagnostics=True` remains the complete public API default.
False explicitly requires a DeviceTensor and validated same-frame independent
IC metadata. Global execution selects False only for that inherited case;
standalone/no-calibration or missing IC metadata retains full computation.
Required-only packets name their scope and report omitted diagnostics explicitly
rather than inventing values. Suggested statistics admission is32*pixels+64MiB
versus128*pixels+64MiB; actual native caps remain enforced, and insufficient
admission errors never change scientific parameters. Detector/PSF/RCR bounds and
caps remain unchanged. Full/default statistics keep their previous interface.

141 component/dispatch/global-store checks pass4.94s, including exact full-packet
subsets at trimming0/.1/1, real-device budget failure/recovery/zero closure,
no implicit CPU image conversion and validation of the inherited-metadata gate.
Real F16/F29 prepare times .958494->.547261s and1.184358->.771188s; pixel statistics
.422601/.425455->.013943/.013925s. All scientific IC/signal/SS fields, complete
PSF/detector arrays and RCR vectors are byte-identical;1958/6231 detected and
1730/5979 fitted stars are retained. Shared batch RCR is still executed.

F16 Systems captures612->165kernels, union .760338->.470662s/span .973608->.550915s.
These are scoped instrumented comparisons, not workflow timing. Remaining fixed
PSF cost is .2955s (~63% of required-path kernel union), characterization .0968s,
structure growth .0443s. One real fixed PSF NCU capture records162registers/thread,
9.122% active occupancy,11.208% SM/FP64-pipeline elapsed throughput, issue fraction
.07 and12.87 predicated threads per instruction. Its327.052ms replayed duration
and16passes are not formal performance. No WDDM debugger registry changes occurred.

Fresh cropped small50v18 takes37.492171s versus39.995288s; six outputs exact,
unchanged traffic/managed peak, temporary writes0/resources all0. Fifty SS prepare
callable intervals sum3.577215s versus6.164812s, not a phase wall clock.
Fresh full20v11/sourcev14 freezes exactly two changed Python modules plusABb04
native, with unchanged scientific request, all35 original raws, independently
regenerated masters/intermediates and verified source/request/raw identity after
exit. CLI **155.099138s**, API154.406s, versusv10 165.157290s: **6.09% less time**,
**3.436x official532.951539s**, tenfold target<=53.295154s still unmet.

Every one of20 IC metric/full-statistics packets and20 SS scientific/required-
statistics packets is exact before selection. All six final arrays matchv10,
same18accepted/F25+F31SAfails. Prior native practical-impact/border differences
remain unchanged and equivalence is not certified. SS prepare callable sum is
11.047689s versus19.216798s; LPS/CC/SS aligned wall31.338741s versus39.495344s.
Other aligned walls: masters7.478/calIC22.849/SA40.922/LNref7.922/LNtargets12.420/
II4.570/DI16.903s. Phases interleave and these rows do not sum to total.

All mandatory saves and cache/native resource closure pass; traffic remains
unchanged and no temporary/redundant write or allocation failure is introduced.
156probe samples15.854ms median/23.719ms maximum, included in normal elapsed;
resource and stage plots rendered/inspected. Root45672 and all six post scripts
are terminalrc0; the separate NCU capture is terminal and scientific checks pass.
No200/agents/release/deletion. Next focus is fixed-family PSF register/serial work
and operator parallel efficiency; no speculative speedup is counted.

Evidence: `operator_parity_v1/ss_required_build.json`, `ss_required_store_tests_v1_controller`,
`actual_ss_required_{F16,F29}_v1/report.json`, `nsys_ss_{full,required}_v1/analysis.json`,
`ncu_ss_fixed_psf_v1/summary.json`, `installed_ss_required.json`,
`operator_small50_v18/comparison.json`, `operator_full20_v11_summary.json`,
`operator_full20_ss_intermediates_v11.json`, `operator_full20_gpu_comparison_v11.json`,
`operator_full20_final_comparison_v11.json`, `operator_full20_stage_comparison_v11.json`.


### Fixed-family PSF scheduling: preserve arithmetic, measure each profile

Trials first moved lane-zero solver scratch into shared memory.162->143registers
still allowed only six64-thread blocks, real-call times were unchanged and
shared-memory limits worsened. That trial is rejected. A model-broadcast-only
trial is also insufficient by itself. Neither solver or precision changes are
included in the final implementation.

The retained wide SS path constructs invariant model coefficients once per
star block, prepares256 pixels concurrently, and stores the Jacobian interleaved
by sample to improve matrix reads. Every eight-FMA dot chain/merge/scalar tail,
sequential64-sample tile accumulation and four residual accumulation chains
remain in their original order. Per64-tile Jacobian tail flags are explicit.
Float64 solver equations, pivots, trust-region update and800 elliptical evaluation
cap remain unchanged. Existing global samples/work buffers, image versions and
transport are unchanged. Six new real-CUDA256/323/594-sample Gaussian/Moffat tests
compare all fields against the independent scalar path;245 checks pass19.83s.
The128-pixel trial is slower on both real fixtures and is not selected.

Actual F16/F29 wide prepare calls .482182/.707259s versus .547261/.771188s,
with complete IC/signal/SS/catalog/PSF/RCR fields exact and same star counts.
NCU wide capture249.957ms versus327.052ms, active occupancy13.586% versus9.122%,
FP64 elapsed throughput14.315% versus11.208%;162registers and one-block launch
limits remain. These16-pass replay timings are not normal workflow evidence.
One early candidate replay overlapped GPU regression and its elapsed is explicitly
invalid for performance; it was repeated serially. All owned jobs are terminal.

Broad wide dispatch initially makes fresh full20v12 **158.231468s**, worse than
v11 155.099138s. SS callable sum11.047689->10.550988s, but IC19.532526->20.256473s
and LN targets12.313115->13.365134s. Scoped speed does not justify slowing other
profiles. The final dispatcher uses wide preparation only at tolerance<=1e-8
without centroid filtering; IC/LN/other profiles retain the exact original
64-lane path. These are execution choices, not changes to supplied controls.

Fresh cropped small50v20 is36.994168s versus broadv19 36.996063s and older37.492171s;
six arrays exact, same traffic/managed peak, temporary writes0/resources0.
Fresh original35-raw full20v13/sourcev16 changes only the native module, preserves
Python/scientific request, independently rebuilds every master/intermediate and
verifies source/request/raw identity after exit. CLI **156.246272s**, API155.844s,
versus broad158.231468s, v11 155.099138s and official532.951539s: **3.411x WBPP,
no demonstrated end-to-end improvement over v11, tenfold still unmet**.
All20 IC/SS science/required statistics and all six final arrays matchv12 exactly,
same18accepted/F25+F31SAfail. Prior native/border differences remain unmodified.

Final IC callable sum19.564001 and LN12.341322 recover their previous costs;
SS prepare10.577589 retains the scoped improvement. Other callable costs are
SA matching21.076366, Drizzle16.675086 and SA PSF9.962684s. Aligned phase walls
masters8.765/calIC23.643/LPSCCSS30.838/SA40.938/LNref7.881/LNtargets12.448/II4.585/
DI16.677s are not additive. All required persistence and cache/native resource
closure checks pass.157probe samples15.885ms median with600.235ms maximum retained;
normal wall includes observer/persistence effects. Plots rendered and inspected.

The previous disk forecast charged80 optional intermediate image planes even
though the pinned request uses global final-checkpoint policy. Code and completed
inventory establish18 NPY files/24 four-byte plane equivalents (5,918,515,200B).
A new request-fingerprint/source-policy-guarded forecast adds1GiB metadata plus
16GiB temporary cache and16GiB physical C reserve:41,351,995,392B. The old61.530GB
all-checkpoint forecast is preserved. No raw/user/result file deletion, pagefile
change or blind reserve reduction occurs. This smaller forecast is valid only
for the unchanged final-policy request and formats.

Installed native SHA256:
`0f4fed8dab4f4a9ff59872e4a601c928857b844ac28f8940de79ec75336f8c65`.
Evidence: `operator_parity_v1/psf_*_build.json`, `psf_window256_extended_v1_controller`,
`psf_profile_dispatch_tests_v1_controller`, `actual_psf_window_*`, `actual_psf_profile_F16_v1`,
`actual_ic_psf_profile_v1`, `ncu_psf_window256_v1/summary.json`,
`installed_psf_profile_dispatch.json`, `operator_small50_v20/comparison.json`,
`global_final_disk_budget_v1.json`, `operator_full20_v{12,13}_summary.json`,
`operator_full20_ss_intermediates_v13.json`, and full13 comparisons/plots.


### IC geometry and independent moment components

The current fullsize IC witness takes .892855s: statistics .429076s, detection
.236439s, PSF .149883s and signal .077372s. Systems kernel union .677316s/span
.899337s identifies46.346ms in single-thread background FixZero geometry and
33.284ms across17 single-thread final moment aggregations. Required scientific
fields are retained; no diagnostic omission or precision reduction is used here.

Sampler coordinates are nonnegative integers. Parallel geometry is selected
only when total_nodes*max(width,height)<=2^53, proving every partial coordinate
sum exact in binary64. Counts/extrema and radius maximum are order-independent;
each radius, center division and normalization retains its original Float64
operations. Small grids and unsafe bounds keep the original serial path.
Four partial/final kernels use owned small workspace and leave sampled nodes,
traversal order, interpolation and image version unchanged.40 current-GPU cases
(all/none/ragged/15/16 valid nodes, odd/even grids through262656 samples) compare
every one of eight geometry fields bitwise to the old scalar kernel. Centers
are independently checked, and exact-bound/unsafe-bound routing is tested.
At60300nodes, kernel scope44.751ms->.034944ms is not a workflow speedup claim.

The three image-moment components now occupy three lanes. Each retains its
original ascending-row compensated sum; no tree reduction or reassociation of
these sums occurs. Final Systems moment kernels33.284->10.886ms; combined kernel
union .677316->.610038s/span .899337->.833620s. Normal IC witness .892855->.828150s
with the complete23-field statistics packet, every IC metric, detector and PSF
array exact.144 measurement/dispatch/store tests pass, including3 new pre-port
bit-pattern packet fixtures (513x512 holes, constant and zeros), budget failures,
recovery and existing native mathematical oracles. No sanitizer claim is made.

Fresh cropped small50v21 takes36.492458s versus36.994168s, six arrays exact,
unchanged traffic/managed peak, temporary writes0/all resources0. Fifty IC
callable intervals sum5.259232s versus5.538943s, not phase wall clock.
Fresh original35-raw full20v14/sourcev17 changes only the native module, preserves
Python/science controls, independently generates all masters/intermediates and
verifies source/request/raw metadata after exit. CLI **153.971411s**, API153.5s,
versus156.246272s: **1.46% less time**, **3.461x official532.951539s**, still above
the tenfold target53.295154s. Every20 IC full-statistics/scientific packet and20
SS scientific/required-statistics packet is exact; all six final arrays matchv13,
same18accepted/F25+F31SAfails. Prior native/border differences remain unchanged.

IC callable sum19.564001->17.931592s. Aligned phase walls masters8.054/calIC22.009/
LPSCCSS30.717/SA40.899/LNref7.794/LNtargets12.427/II4.522/DI16.910s are not additive.
Traffic remains H2D8,631,168,000/D2H5,918,832,000/write5,918,859,600B; no temporary,
redundant writes or allocation failures. All required saves and zero cache/native
resource closure checks pass.155probe samples15.982ms median/31.314ms maximum
are included in normal elapsed. Plots rendered/inspected; owned root46944 and
all six post scripts are terminalrc0. A separate combined trace is also terminal.

Installed native SHA256:
`94ccf32b6036f0ce8d43324a55abc0ad3507e09b7afe3a538ff61490b7794e2d`.
Evidence: `operator_parity_v1/actual_current_ic_substeps_v4`,
`actual_geometry_moments_ic_v2`, `fixzero_geometry_probe_v1/comparison.json`,
`geometry_moment_extended_v1_controller`, `nsys_current_ic_v4/analysis.json`,
`nsys_geometry_moments_ic_v1/analysis.json`, `installed_geometry_moments.json`,
`operator_small50_v21/comparison.json`, `operator_full20_v14_summary.json`,
`operator_full20_ss_intermediates_v14.json`, full14 comparisons/resource/stage plots,
and `tests/fixtures/wbpp_measurement_geometry_legacy.json`.

### Dense backward reassociation rejected after whole-chain validation

The 32-lane FP64 dot-product trial passed 134 registration checks, 33 paired
native-coefficient cases, and three real coordinate-grid comparisons. The
maximum native relative coefficient difference was 9.35e-15; real grid changes
were at most 1.82e-12 pixels. Independent TPS equation checks include the 4097
node scalar fallback, packed Bunch-Kaufman fallback, and untouched-output error
paths. The largest normwise backward error was 2.19e-16. An initial blanket
RHS-relative residual gate failed on an unregularized 1900-node system; the
ordered solver also had a 2.01e-8 residual on the same independent equations.
The original failed witness is retained alongside the paired residual report.

Fresh original-35-input full20 v15 on the physical C SSD took 150.602600 seconds
versus v14's 153.971411. All twenty IC and SS scientific packets remained exact.
All eighteen matching summaries, matrices, normalization fields and node
populations remained exact, with maximum relative spline coefficient change
7.90e-13. This did not preserve the downstream image or rejection decisions:
101 coverage samples, 38 low-rejection samples, 75 high-rejection samples, and
484 Drizzle weight samples changed. Ordinary/Drizzle image MAE was
9.48e-10/7.49e-10; total intensity changed +0.252/+0.247 ppm. Maximum image
changes were 2.06e-4/2.04e-4; 117/435 samples exceeded 1e-5, mostly in the interior.

A fixed-aperture check used all 10,321 stars detected in the old final image,
with identical aperture centers and old-image background for both images.
Across radii of 5, 8 and 12 source pixels, median flux change was about 0.93 ppm,
but one star at (1551,6146) changed by as much as 0.342% in ordinary integration
and 0.219% in Drizzle. The 110–111 unavailable edge apertures and 1–2 nonpositive
background-subtracted fluxes are reported separately. Final PSF count changed
9959 to 9956. Aggregate intensity alone does not justify calling these changes
harmless. The trial was rejected and the dense header restored to the audited
v14 implementation; the installed native module remained 94CC. This trial's
150.60-second result is not the accepted implementation or a tenfold pass.

Evidence: `operator_full20_densewarp_impact_v15.json`,
`operator_full20_densewarp_apertures_v15.json`,
`operator_full20_registration_intermediates_v15_Crun.json`, full15 comparisons,
and `operator_parity_v1/dense_warp_residual_v3/report.json`. The rejected source
and binary snapshots are retained. A physical-E pilot failed at store setup
before master generation and is excluded from numerical and timing evidence.

### Temporary numerical payload retention

The user explicitly requires timely cleanup of old test temporary data and
rejects compression as a capacity workaround. Obsolete self-generated full20
NPY payloads from thirteen completed runs were removed: 234 files, 76.94 GB
logical data. Actual C free capacity increased from 35.47 to 108.19 GB after
undoing the temporary compression of three v14 maps; their hashes were unchanged.
Raw inputs, official WBPP products, logs, scientific reports, small model exports,
and the v14 reference and then-current v15 candidate were preserved. Historical job
metadata stays intact; per-run cleanup sidecars mark the retired payloads.
The audit manifest is `operator_parity_v1/temporary_payload_cleanup_20261011_v1.json`.
New iterations retain necessary reference/candidate payloads and retire obsolete
ones after their consumers and validation processes terminate.

After v16 validation terminated, another 342 obsolete NPY payloads were retired:
the rejected v15 chain and obsolete cropped test runs, 13.17 GB logical data.
Compact old/new patches around the rejected trial's worst star and largest pixel
difference remain available. Current large payloads are v14/v16 full-resolution
and v21/v23 cropped reference/current pairs. Logs, reports, models, all original
inputs and official products remain. C free capacity is now 114.82 GB.
Evidence: `operator_parity_v1/temporary_payload_cleanup_20261011_v2.json`.

### Exact monochrome Drizzle LN surface reuse

The LN scale and offset at a reference coordinate depend on the output pixel
and channel, independently of which source drops overlap that pixel. The
monochrome path now evaluates those two binary64 B-spline surfaces once per
output pixel. Source sample normalization, drop geometry, rejection handling,
and every Float32 accumulation retain their original arithmetic and order.
Multichannel execution retains the original route. No workspace, transfer,
precision, population or scientific parameter change is introduced.

135 Drizzle scientific, device/auxiliary handoff, residency and failure checks
pass. One existing CPU test double lacked the current store status/discard API;
its failure reproduced on the old binary. The double now checks zero references
and pins before discarding, and the driver test requires three source retirements.
Production lifetime handling was unchanged by this test repair.

With identical original official pre-registration images, native TPS models,
six-bit rejection memberships, scalar metadata and final LN models, both old
and new modules produce the entire image and weight planes bit-exact to native
WBPP: 246,604,800 Float32 samples per plane. Scoped operator time is
16.738984 to 15.402206 seconds; this is not an end-to-end speedup measurement.
Fresh cropped 50-Light plus 10-each-calibration v23 takes 36.499788 seconds
versus 36.492458 and preserves all six arrays, traffic and resource closure.
The small workflow does not demonstrate a timing improvement.

Fresh physical-C original-35-input full20 v16/source19 takes **152.097567 seconds**
(API 151.421) versus v14's 153.971411: 1.217% less time and **3.504x** the official
532.951539-second baseline. All twenty full IC packets and twenty SS scientific
packets remain exact, as do all six final arrays, with the same eighteen accepted
frames and F25/F31 registration failures. This is equality to the prior GPU
implementation; prior native/border differences remain and full native scientific
equivalence is not certified. The **53.295154-second tenfold goal remains unmet**.

Drizzle callable/phase wall decreases from 16.908430/16.910 to
15.661665/15.663 seconds. Aligned phase walls are masters 7.468, calibration/IC
22.220, LPS/CC/SS 30.851, registration 40.873, LN reference 7.854, LN targets
12.454, II 4.543 and DI 15.663 seconds; these are not an additive decomposition.
H2D is 8,631,168,000 bytes; D2H 5,918,832,000; logical source reads 8,631,168,000;
writes 5,918,859,600. Temporary writes and allocation failures are zero. Managed
GPU peak is 37,127,662,944 bytes, distinct from the 28,613,488,640-byte observed
system VRAM peak. All tracked native/cache resources close to zero; required
persistence wait is 5.362051 seconds. The 153 near-launch probe samples have
14.714 ms median and 21.383 ms maximum observer overhead; normal time includes
observer effects. Resource and stage plots were rendered and inspected.

The new 59BF module was installed only after these gates, with the prior 94CC
module preserved. A GBK encoding error in a generated post-analysis script was
fixed by explicitly writing UTF-8; its failed record and successful resumed
analysis are retained. It did not require repeating or changing the scientific
pipeline.

Evidence: `operator_parity_v1/drizzle_ln_cache_native_comparison_v4.json`,
`installed_drizzle_ln_cache_v1.json`, `operator_small50_v23/comparison.json`,
`operator_full20_v16_summary.json`, `operator_full20_ss_intermediates_v16.json`,
full16 GPU/native/stage comparisons and plots, and the original and resumed
`operator_parity_v1/full20_v16_post*.json` records.

### Exact static overlap preparation for stellar structures

The detector grows scan-line segments downward by choosing the leftmost
unowned overlapping child. Segment row/left/right coordinates are immutable.
Their next-row search lower bounds are now prepared independently in parallel;
ownership, child choice, link entry, last-row behavior and candidate ordering
still execute in the original serial order. This is the same greedy algorithm.
The pixel-prefix buffer is reused only after its final consumer, `make_segments`,
and released after growth finishes. There is no added allocation, image copy,
transfer or workspace peak. Fewer than 128 segments retain the original route.

75 primitive cases compare every prepared lower bound against an independent
linear search, and every link, owner, entry, shape, count and capacity-failure
state against the old CUDA kernel and a separate CPU oracle. They include branch
joins, empty rows, one-row images, checkerboards and last-column structures.
110 recorded native-detector and measurement-dispatch checks pass. Real full-size
F16 IC gives every full statistic, scientific metric, detector field, ordering
and PSF field exactly as before, with all tracked resources released.

Instrumented F16 growth falls from 46.734 to 26.239 ms, with a 2.72 microsecond
preparation kernel. Kernel union/span is 0.588241/0.811299 seconds versus
0.610038/0.833620; instrumented time is not a workflow claim. Normal IC is
0.805984 versus 0.828150 seconds. Cropped small24 preserves all six arrays,
traffic and managed peak, but 36.997880 versus 36.499788 seconds does not establish
a small-workflow timing improvement.

Fresh original-35-input full20 v17/source20 takes **150.598864 seconds** (API
150.047), versus v16's 152.097567: **0.985% less time**, **3.53888x** the official
baseline. All twenty IC full-statistics/scientific packets and twenty SS
scientific packets remain exact, as do the six final arrays and eighteen-frame
selection. Original native/border differences persist; full native equivalence
remains unproven and the **53.295154-second tenfold goal remains unmet**.

IC, SS preparation and SA detection callable sums decrease respectively from
18.203/10.544/4.491 to 17.914/10.104/4.104 seconds; these are not phase walls.
Aligned walls are masters 7.573, calibration/IC 21.183, LPS/CC/SS 30.673,
registration 40.653, LN reference 7.710, LN targets 12.174, II 4.501 and DI
15.521 seconds. Traffic and managed GPU peak remain those of v16, with zero
temporary writes/allocation failures and zero tracked native/cache resources at
closure. Required persistence wait is 5.955906 seconds. The 152 observer samples
have 15.491 ms median/22.868 ms maximum overhead; system VRAM peak is
28,253,761,536 bytes and owned process-tree working set peak 503,541,760 bytes.
Normal wall includes observer effects. All seven analysis steps and plots passed;
the 113A module was installed with its 59BF predecessor preserved.

A separate private Drizzle layout trial was rejected. Its first 16-slot bound
assumed ideal geometric intersections; a literal call bound allowing independent
binary64 corner rounding is 24. A correct Quad4/Polygon24 variant preserved both
whole native image/weight planes and passed 245 combined checks, but took
16.066370 seconds versus a fresh 59BF control's 15.321639. Static registers fell
166 to 128 and stack bytes 1600 to 896, without a demonstrated speedup. The old
layout was restored; neither compact-layout trial is included in v17.

Evidence: `operator_parity_v1/segment_children_probe_v2/comparison.json`,
`actual_segment_children_ic_v1/report.json`, `nsys_segment_children_ic_v1/analysis.json`,
`installed_segment_children_v1.json`, small24 comparison, and full17 summary,
IC/SS, GPU/native comparisons, stage walls and plots. Rejected Drizzle layouts
and same-input reports remain under `di_native_quad4_polygon24_v5` and
`di_native_quad_control_59bf_v6`. The twelve v14 master planes were also compared
bitwise to v16 before retiring their obsolete payloads.

After all v17 consumers terminated, 36 more obsolete generated NPY files were
retired (v14 full-resolution and v21 cropped reference payloads), 6,321,172,992
logical bytes. C free capacity is 114.54 GB; current retained numerical payloads
are full16/full17 and small23/small24. Original inputs, official products, logs,
models and comparison reports remain. The cleanup manifest and per-run sidecars
record the retirement: `operator_parity_v1/temporary_payload_cleanup_20261011_v3.json`.

### Exact constant-byte skipping in large-ring median ranks

The cooperative detector median keeps nonnegative finite binary64 keys intact.
OR-reducing every key XOR the first key identifies bytes that are identical
across the complete input. Such a byte is also identical in each later prefix
subset, so it can be retained verbatim without a histogram or rank adjustment.
Every input still contributes to the variation mask and every varying-byte
histogram. The odd/even median arithmetic and original negative/nonfinite
fallback are unchanged. Scalar ranks below 1024 samples keep their old path.
The request uses sixteen extra shared bytes; no device allocation, image copy,
transfer, precision reduction or floating-point reassociation is introduced.

100 direct cases compare full result bits and buffer contents to the old GPU
routine, plus an independent sorted ordinal oracle for finite nonnegative
inputs. They cover empty/small/1023/1024/1025/odd/even inputs, Float32-promoted and
arbitrary Float64 keys, zeros, constant values, holes, deviations, subnormals,
near-overflow medians, negative inputs, signed zero, infinity and NaN payloads.
The large tests reach the 4,194,304-sample capacity. All results, buffer mutation
and independently computed varying-byte counts match. A 65,536-sample Float32
case uses four rather than eight byte passes: 2.134230 to 1.179506 ms across
sixteen replays. An all-eight-variable-byte control is essentially unchanged
at 2.080850/2.082648 ms. These primitive timings are not workflow speedups.

110 recorded detector/measurement-dispatch checks pass. Real full-size F16 IC
is 0.782584 versus 0.805984 seconds, including detector 0.195841 versus 0.215272,
with all twenty-three statistics, scientific metrics, detector fields and PSF
fields exact and zero tracked resources after closure. Instrumented
characterization kernels take 82.495 versus 101.312 ms; kernel union/span is
0.578044/0.802482 versus 0.588241/0.811299 seconds. Other kernel variation is kept
in the reports. Cropped small25 takes 36.490941 versus 36.997880 seconds; all six
arrays, transfers and managed peak remain exact/unchanged with zero closure.

Fresh original-35-input full20 v18/source21 takes **148.592824 seconds** (API
148.343), versus v17's 150.598864: **1.332% less time**, **3.586657x** the official
532.951539-second baseline. All twenty full IC packets, twenty SS scientific
packets and six final arrays remain bit-exact to v17, with the same eighteen
accepted frames and F25/F31 failures. This does not certify native whole-chain
parity; the existing native/border differences remain. The **53.295154-second
tenfold objective remains unmet**.

IC/SS preparation/SA detection callable sums are 17.532/9.859/3.745 seconds
versus 17.914/10.104/4.104. Phase walls are masters 7.737, calibration/IC 21.187,
LPS/CC/SS 30.468, SA 40.235, LN reference 7.457, LN targets 11.790, II 4.472 and
DI 15.077 seconds; they do not sum to total. Traffic, managed GPU peak and zero
RAM cache peak remain those of v17. Temporary writes/allocation failures and
all tracked native/cache live resources are zero. Persistence wait is 5.880858
seconds. The 150 observer samples have 14.931 ms median/26.867 ms maximum overhead;
system VRAM peak is 28,623,122,432 bytes and owned process-tree working set peak
541,908,992 bytes. Normal wall includes observer effects. All analysis steps and
plots passed before the AAD7 module was installed with its 113A predecessor kept.

Evidence: `operator_parity_v1/radix_constant_probe_v2/{comparison,large_comparison}.json`,
`actual_radix_constant_ic_v1/report.json`, `nsys_radix_constant_ic_v1/analysis.json`,
`installed_radix_constant_v1.json`, small25 comparison, and full18 summary,
IC/SS, GPU/native comparisons, stage times and plots. The first standalone probe
build failed only because CUDA barriers required the conforming MSVC preprocessor;
the explicit `/Zc:preprocessor` build and its independent validation are retained.

After all v18 consumers terminated, 36 obsolete full16/small23 NPY reference
payloads were retired, 6,321,172,992 logical bytes. The twelve master planes were
first compared bitwise to v17; previous comparisons already establish equality
of the final arrays. C free capacity is 114.31 GB, with only full17/full18 and
small24/small25 numerical payloads retained. Original inputs, official products,
reports, model coefficients and source/binary snapshots remain.
Evidence: `operator_parity_v1/temporary_payload_cleanup_20261011_v4.json`.

### Ordered sibling dense solves and the remaining phase concurrency limit

Full20 v19/source22 takes **146.593264 seconds** (API 146.016), versus v18's
148.592824: 1.35% less total time and **3.635580x** the official baseline.
Registration wall is **37.998241 versus 40.234921 seconds**; matching/TPS
callable sums are 18.899510 versus 21.113979. PSF refinement remains 9.945822
seconds. Callable sums are not a disjoint wall-time decomposition. Registration
still exceeds the official 31.132-second phase; **53.295154 seconds is unmet**.

The accepted 3A8C module batches independent X/Y dense factors and solves on the
default stream. Nodes, sizes, smoothing, factors, RHS buffers and statuses remain
independent, with each original FP64 accumulation order retained. Normalized Z
has private storage because the DDM path clears its coefficient output before
reading Z. Workspace admission covers both matrices; pressure falls back to the
original serial path without increasing the cap or changing star selections.

34 direct cases preserve complete initialized factor/RHS/coefficient bits and
statuses, including unequal sizes, singular systems, packed BK and blocked
solves. Fresh native coefficient comparisons in this witness are exact. The
large-pair median speedup is 1.919828x, confined to that primitive. 134 existing
registration tests pass. F23/F34/F29 complete models and both coordinate grids
are bit-exact to full18. F34 benefits; F29 uses roughly 4000-node DDM models and
is essentially unchanged. A 20 MiB cap cannot admit F34's 24,932,200-byte pair,
but serial recovery succeeds with all model bits intact. Early/partial budget
failures and subsequent reuse in the same context release all tracked capacity.

Fresh cropped small26 preserves all six final arrays under 3 GiB GPU pressure;
its 36.489127 seconds is effectively unchanged. Fresh original-35-input full19
preserves all twenty IC full/scientific packets, twenty SS scientific packets,
six final arrays and the same eighteen accepted/F25/F31 failed frames relative
to full18. This certifies the change against the prior GPU implementation;
native whole-chain equivalence remains uncertified. Transfer/read/write bytes,
37,127,662,944-byte managed GPU peak, zero RAM cache peak, zero temporary writes,
zero allocation failures and zero tracked closure are retained. Persistence wait
is 5.628708 seconds; 148 observer samples have 15.195/20.964 ms median/max overhead.

The user subsequently directed the work away from changes saving only a few
seconds. Further throughput work must address the complete phase structure:
the store runner executes frames serially, JobRuntime enforces a single
scientific owner, and the measurement scratch allocator/reuse/Thrust policy use
the default stream. A thread pool alone does not provide safe scientific
concurrency. Next work is budgeted native cohorts across independent frames,
covering measurement and TPS/DDM states, retaining per-frame native arithmetic,
error priority, reference-selection barriers, reader versions and retirement.
This is a new implementation priority, not a claim of an achieved speedup.

Evidence: `operator_parity_v1/{dense_batch_probe_v1,dense_batch_pressure_v1,
actual_dense_batch_sa_v1,actual_dense_batch_sa_v2}/`, `installed_dense_batch_v1.json`,
small26 comparison, full19 summary/ICSS/GPU/native/stage comparisons and plots.
All seven post steps and plot review completed before installation; AAD7 is kept.
36 obsolete full17/small24 NPY payloads were retired after checking their twelve
master planes per run, freeing 6,321,172,992 logical bytes. Only full18/full19 and
small25/small26 numeric payloads are retained, with raw/official data, metadata,
model coefficients and source/native snapshots preserved. C free is 113.89 GB.
Evidence: `operator_parity_v1/temporary_payload_cleanup_20261011_v5.json`.

### Multi-frame distortion cohorts: verified framework, insufficient total gain

Candidate 4969/source24 exposes a native complete-frame distortion cohort.
Each frame keeps its original full catalog, initial matrix, matching iterations,
node simplifications, forward/inverse surfaces, convergence and failure status.
Independent KD geometry, cardinal factors, LU partitions, coarse correctors and
GMRES work share default-stream launches; per-model arithmetic remains that of
the prior accepted GPU path. This includes the previously accepted DDM group
backward reduction. No new floating-point reassociation or image format change
is introduced. The Python adapters retain one scientific owner, reserve the
cohort's scratch and input bytes, reduce width on admission pressure, and record
shared workspace traffic once. Reference selection and scientific barriers stay.

Four complete-operator witnesses preserve coefficients, residual bits, iteration
counts and statuses. Four 4000-node models take 1.863499 to 0.365980 seconds in the
standalone witness, 5.092x; mixed sizes and independently terminating models also
match. This is an unowned numeric witness, not a whole-job measurement. Actual
F23/F34/F29 complete distortion states take 6.575132 to 3.029993 seconds in a
job-owned cohort, with every model and both grids bit-exact to the prior GPU.
Peak workspace is 2,054,163,772 below 2,755,039,200 bytes. Full frontend matching
and cohort construction take 3.933075 seconds. Real 20 MiB F34 admission forces
serial fallback with exact model bits; early/partial budget failures recover in
the same job. 142 numerical, dispatch, failure and ownership checks pass.

Cropped small27 preserves all six arrays under 3 GiB GPU/64 MiB RAM pressure.
The 49 selected frames form cohorts of 28 and 21, with unchanged transfer bytes,
managed peak, zero temporary writes/allocation failures and zero resource closure.

The first full20 v20 run fails resource acceptance: two retained scientific
exception objects keep their native producer's borrowed image dictionary alive
through traceback ancestor frames. Twenty source tensors/events and
4,932,096,000 bytes remain referenced at the success snapshot. The worker exits;
this is a failed closure check, not a claim of permanently lost device memory.
Its job, timing and failed post report remain intact. Transport now clones only
scientific failure data and detaches the original traceback/context/cause;
handled frame failures also drop execution frames. A real job-tensor witness
proves release without relying on garbage collection. The guard was not relaxed.

Fresh original-35-input full20 v21/source24 then passes all seven post steps and
visual plot review: **142.082695 seconds** (API 141.406), **3.750995x** official,
versus installed v19's 146.593264. Registration wall is 32.247457 versus 37.998241
seconds; cohort matching is 15.024113 versus 18.899510. PSF remains 10.033515 and
detection 3.716576 seconds. All twenty IC full/scientific packets, twenty SS
scientific packets, six final arrays and eighteen accepted/F25/F31 failed outcomes
are exact to v19. Native whole-chain equivalence and **<=53.295154 seconds** remain
unmet. Only 4.510569 seconds of total gain is insufficient for the user's requested
large throughput improvement; retain this as a cohort framework and proceed to
complete measurement/PSF/stage dataflow. Do not resume local tuning around this
small total gain. The prototype native binary remains uninstalled; root keeps
accepted 3A8C, with candidate 4969 pinned in source24 and its build evidence.

Image H2D/D2H/read/write bytes and 37,127,662,944-byte managed GPU peak remain
unchanged; RAM cache peak, temporary writes, allocation failures and every native
and cache live resource are zero. Persistence wait is 5.704024 seconds. The 143
observer samples have 16.026/21.357 ms median/max overhead, with owned working-set
peak 626,782,208 and system VRAM peak 26,037,465,088 bytes. Phase intervals are not
additive and normal wall includes the observer. Actual full20 uses one cohort
of twenty input/eighteen distortion frames: workspace peak 3,536,310,048 below
9,444,298,252 bytes.

Evidence: `operator_parity_v1/ddm_cohort_probe_v2`, `registration_cohort_{baseline_v2,
actual_v1,frontend_v1,pressure_v1}`, small27 comparison, full21 summary/ICSS/GPU/native
comparisons/stage times/plots, failed full20 v20 post report, and
`tests/test_wbpp_registration_cohort.py`. Full21 source delta explicitly records
only the two scheduling adapters; original request, raw manifest and persistence
module hashes retain their prior fingerprints. No native/runtime dependency,
scientific control, precision reduction or optional diagnostic suppression was added.

After consumers terminated and twelve master planes per run were checked, 54
obsolete full18/failed20/small25 NPY payloads were retired: 12,239,690,496 logical
bytes. Only full19/full21 and small26/small27 numerical references remain, with
raw/official data, reports, logs, model coefficients and source/native snapshots
preserved. C free is 113,820,434,432 bytes. Cleanup manifest:
`operator_parity_v1/temporary_payload_cleanup_20261011_v6.json`.


### Combined measurement, IO and Drizzle: fresh full20 v22/source25

The independently rebuilt original-35-input chain now takes **94.564795 seconds**
(API94.25), versus142.082695 for v21: **47.517900 seconds less**, or
**5.635835x** the532.951539-second official baseline. It crosses the numerical
fivefold ceiling but does not establish that tenfold is impossible. The preferred
**53.295154-second target remains active**, requiring another41.269641 seconds.
No package, release,200-frame run or native-module installation was performed.

Source25 pins A6F5 and ten explicit Python module changes; the scientific request,
raw35 manifest, sample formats and complete steps remain unchanged. Both runtime
and integration-store persistence-module fingerprints changed explicitly; the
demand scheduler fingerprint did not. Every20 IC scientific/full23-statistics
packet,20 SS scientific/required-statistics packet and all six final arrays are
bit-exact to independently generated v21. The same18 inputs are included and
F25/F31 retain their scientific registration failures. Twelve master planes
were compared bytewise to v19 and v21. This is previous-GPU parity; current
official II/DI edge, rejection and weight differences persist.

The combined implementation uses same-job fixed/Auto PSF pools, CPU-only
measurement phase drafts, original-pivot/whole-permutation cooperative RCR
selection, exact native cooperative matching sorts, version/control-bound LN
catalogs in FrameStore RAM, exact35raw reader lookup and parallel provenance,
and FP64 Drizzle overlap/LN-row caches inside existing reserves. Scientific
models, samples, rejection and convergence rules remain. GPU->RAM->disk,
resource lifetime and one scientific host owner remain. FP32 geometric Drizzle
was not enabled.

Aligned phase wall seconds old->new: masters7.960081->0.991410; calibration+IC
21.356723->15.602644; LPS/CC/SS30.115128->22.435920; registration32.247457->
20.689354; LN reference7.470287->5.915884; final LN11.972573->8.129897; ordinary
II4.455318->4.458777; DI15.915838->9.735102. IC fitting now follows all
calibration rows and final LN catalogs precede ln progress rows, so old label-only
spans undercounted moved work; the reporter now includes it. Phase windows are
not added as a disjoint total. The end-to-end result includes required persistence.

Cache H2D8631168000/D2H5918832000/read8631168000/write5918859600 bytes,
temporary writes0; managed GPU peak37127662944 and RAM601440 bytes. Allocation
failures/redundant writes and all native/cache live/pending/pinned/leaked resources
are zero. Compute/background cache waits are0.655/3.688 seconds, not additive
stage time. Observer96samples have13.839ms median/28.211ms maximum overhead;
owned process-tree RSS peak669220864 and system VRAM27319959552 bytes. The
normal wall includes observer effects, and system VRAM is not an owned peak.

Current source25/A6F5 three-real-frame DI CUDA profiling gives8673 kernels in
1.510309 seconds, kernel union0.897494, kernel+copy union0.898024 and0.612286
seconds without either.714 row chunks cause2892 allocations and2890 retirement
stream creations/destructions,2900 stream synchronizations and3616 event
synchronizations. Only230376 copy bytes were captured, while CPU memcpy
durations total0.600578 seconds: these durations include waits and are not
communication cost. Current code retires each tensor on a fresh stream after
producer/consumer waits. Research should address whole-operator scratch reuse
and chunk organization while preserving actual retained-byte admission and
completion obligations. Removing lifetime barriers or changing shared counters
without proof is not an optimization. The existing private default-stream
workspace recycling option is already used by registration but not measurement
statistics; broader phase evidence must decide its use. No additional full20
will be run for an isolated seconds-scale tweak.

Evidence: full22 summary, stage/native/GPU comparisons, ICSS packets,
`full22_major_gain_audit_v1.json`, `full22_master_final_retained_comparison_v1.json`,
and `di_current_a6_nsys_v1/{controller,analysis}.json`. After all consumers ended,
18 obsolete generated v19 NPYs (5918517504 bytes) were retired using explicit
fixed paths, preserving raw/official/JSON/log/model/source/native data. Current
large references are full21/full22; cleanupv7 records hashes and proofs.

## Full23: combined phase gains, original 35-input independent gate

Full23/source26/native6E45 takes **80.034752500 seconds**, **6.659002x** the
532.951539-second official baseline, saving14.5300428 seconds versus full22.
The53.295154-second preferred10x target remains26.7395985 seconds away. Crossing
the conditional5x numerical threshold does not establish10x impossibility or
complete native scientific alignment.

This combines6881 exactSimplifier,9C51 exactLN,3454 bounded four-frame preparation
and Claude6882c60a frame-local DI lifecycle/fused geometry, merged by root400870a6
after independent PRO6000 representative checks. Real three-frame DI improves
1.539742->.851162 seconds (44.72%) with1.973GB outputs byte-identical.45 versus
2892 allocations,53 versus2900 stream synchronizations and.058947 versus.614392
seconds idle explain the material phase gain.137 related tests, low-cap fallback,
invalid-grid/sequence/growing-chunk failures and same-context recovery pass.
No geometry-row, precision-policy,fsync or stage-overlap change was introduced.

Full23 independently rebuilds all masters and20lights from35raw.12masterplanes,
20IC full23statistics/science,20SS science/requiredstatistics and6finalarrays are
byte-identical to full22;18included/F25F31 registration failures are unchanged.
Official differences remain IImax.2298483,DIimage.2104547/weights.1543807 and
216low/404high rejection pixels: previousGPU preservation is not officialparity.
Walls include moved cohort work: calibration/IC13.378878,LPS/CC/SS20.804861,
registration16.305160,LNreference4.443762,finalLN4.930270,II4.471783,DI5.472481
seconds. These windows and overlapping per-frame calls are not additive totals.

CacheH2D/read8.631GB,D2H/write5.919GB,temp/redundantwrite/allocationfailure0;
managedGPUpeak38.492GB/RAM601440B,nativeownedpeak21.455GB.18121 allocations and
49030 events retire;all live/pending/pinned/leaked counters close0. Native
internalD2D244.392GB is distinct from FrameStore image transport. Installed3A8C
is unchanged. Current bottleneck evidence and normal/NCU scope distinctions are
in docs/wbpp_current_parallel_limits.md; merely widening4->8 yields only4.67%
IC/3.48%SS whole-stage gains and is not adopted.

Full21's18obsolete generated NPYs (5918517504 bytes) were verified SHA256-equal
to currentfull23 and directly retired. Retainfull22/full23,allraw/official inputs,
oldmetadata/evidence/sourcepins. Evidence: full23 summary/stage/final/GPU/ICSS
comparisons,full23_master_comparison_v1.json,di_lifecycle_root_gate_v1.json and
obsolete_full21_npy_cleanup_v1.json. No200frames,packaging or publishing.
