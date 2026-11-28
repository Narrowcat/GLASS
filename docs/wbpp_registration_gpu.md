# Independent CUDA registration

`glass.engine.wbpp_registration_gpu` provides an independent catalog matcher and
projective or rigid estimator, plus independent nonlinear distortion correction.
Production code neither launches PixInsight nor reads
XDRZ/transformation caches. A CUDA device and the optional `_glass_wbpp_native`
module with `cuda_registration` are required; unavailable CUDA is an explicit
error, not a CPU fallback.

```python
from glass.engine.wbpp_registration_gpu import match_catalogs, RegistrationSettings
from glass.engine.wbpp_warp_gpu import warp

solution = match_catalogs(reference_catalog["xy"], source_catalog["xy"],
                          settings=RegistrationSettings())
registered = warp(source_image, solution["matrix"],
                  reference_shape=reference_image.shape)
```

The shared detector supplies Float64 `xy` coordinates in descending flux order.
Catalog limiting follows the native automatic matching schedule; the audit
records every attempted limit and both retained catalog sizes. `matrix` is a Float64 3×3 map **from reference/output coordinates to
source coordinates**, exactly the direction required by inverse resampling.
Returned pairs contain original reference/source catalog indices, votes, an
inlier mask, per-pair Euclidean residuals and a structured audit. Failure raises
`RegistrationError` with an audit instead of returning an identity or similarity
matrix as a successful registration.

For original UInt16 FITS passed directly to SA, decode the unsigned samples with
`decode_star_alignment_uint16(raw_uint16)` before detection and resampling.
This file-decoding helper multiplies by a Float32 reciprocal, matching PCL
`FloatPixelTraits::ToSample(uint16)`. Float64 division followed by a cast differs
for 512 of the 65,536 possible input codes. A retained raw reference self-alignment
confirms all 4,064,256 interior native pixels equal the Float32 reciprocal result;
the old decoding differs on 561,976 of those pixels. The helper accepts only
original uint16 planes, after the FITS unsigned BZERO convention is applied.
It must not be applied to calibrated or LPS/CC Float32 intermediate images.
External original UInt16 SA references use the same boundary. FI's raw integer
reader needs separate evidence and does not inherit this SA rule automatically.
The original UInt16 codes must also be preserved for `warp_uint16` or
`warp_coordinates_uint16`. Native integer-source Lanczos uses a 65535-phase
Float32 table, source-unit interpolation and UInt16 rounding before the final
Float32 reciprocal conversion. The Float32 image sampler uses a different
4096-phase table; rounding its result afterward is not equivalent.

Build24's fresh 24-Light raw run reproduces all 24 native homographies and all
100,663,296 registered pixels exactly. This is registration-stage acceptance;
Build25 also reproduces the full LN models, reference, final rejection maps and
integrated image exactly; only SS measurement scalars differ by up to four
Float64 ULPs. Evidence:
`full200_v1/reader_fix_registration_comparison_build24_prod.json`.

## Implemented numerical stages

All nearest-neighbor enumeration, descriptor geometry, range matching, voting,
pair selection, robust model estimation, refinement and acceptance calculations
execute on CUDA. Host code validates inputs, allocates buffers and schedules
kernels. The robust solver currently preserves sequential control on one CUDA
thread; it is a correctness implementation, not a claim of optimal GPU speed.

The descriptor implementation was reconstructed from the installed
`ImageRegistration-pxm.dll` 1.5.4.0, with a direct internal-function development
oracle. This is stronger evidence than interpreting the GUI option names:

Exact-grid regression additionally covers the last-equal-longest-edge rule and
the native merged-sine orientation calculation. Two native fixtures (a nine-star
grid and a five-star diamond) exercise 50 complete descriptor rows; Float32
coordinates, canonical vertex IDs and rounded scales match bit for bit in the
private CUDA comparison. The production SA and FI descriptors share only this
scalar angle arithmetic; their nearest-neighbor and candidate-ordering rules
remain separately implemented. Evidence:
`expansion_v2/registration/sa_grid_private_comparison.json`.

Shared build 20b confirms both grid regressions and all 80 SA tests. The retained
real-data regression has zero differences in 24 default matrices, 64 rigid-model
matrices and inlier sets, and all 12,582,912 pixels across the three existing
triangle/rigid image branches. The accompanying 27 FI tests also pass. Module
SHA256 `4b5d67c0eff9c9f6b05588c45a884515e52f5540b27d14339a6a777af46a8c4b`;
evidence `expansion_v2/registration/registration_build20_acceptance.json`.

| Function | Module RVA | Recovered behavior |
| --- | --- | --- |
| `PolygonStarMatcher::BuilderThread::Run` | `0x7f79e0` | Each anchor plus sliding windows of four consecutive nearest neighbors; 20 descriptors need 23 neighbors |
| Descriptor construction | `0x37a70` | Most distant pair forms the local diagonal from (0,0) to (1,1); remaining three coordinates rounded to Float32; reverse diagonal when mean x exceeds 0.5; selection-sort by x |
| Neighbor enumeration | `0x37730` | Distance order, preserving input order at equal distance |
| `MatcherThread::Run` | `0x7f7640` | Float32 per-dimension closed search box; optional rounded-scale difference filter; one vote for each corresponding vertex |
| Descriptor uniqueness | native builder sort | Sort canonical five-index vectors with native nonstable QuickSort and retain the first descriptor instance |
| Mutual vote finalization | `0x82e950`, `0x24c4f0` | Both sides must prefer the same pair; exact nonstable tied-vote ordering; final quality order by votes and runner-up votes |
| RANSAC neighborhoods | `0x51d2f0`, `0x51e630` | Native cell dimensions, ring order and two extra rings; exact distance ties, including explicit fused distance evaluation |

Defaults exposed here are pentagons, 20 descriptors/star, descriptor tolerance
0.05, RANSAC tolerance 1.9 and maximum 2000 hypotheses per search stage. Scale
filtering is explicit. `use_triangles=True` selects the native triangle
descriptor branch; `rigid_transformations=True` selects rotation/reflection
and translation without scale. Both controls can be combined with
`distortion_correction=True`. Polygon orders other than WBPP's fixed five sides
are not exposed by this API.

Triangle matching builds disjoint pairs of nearest neighbors around each
anchor. It retains two Float64 length ratios, canonical ordered vertex IDs,
and optional low-30-bit rounded perimeter. The native triangle search uses
the fixed Float32 value `0.003`, independently of `descriptor_tolerance`.
Inclusive component ranges, canonical nonstable deduplication, optional
Float32 scale rejection and mutual voting all execute on CUDA. The audit
reports the effective descriptor tolerance explicitly.

The rigid solver uses native two-point rotation/reflection hypotheses and
least-squares 2×2 covariance SVD. It permits reflections, as the native model
does. Its significance sample size is two and minimum accepted count is
three. Native rigid search has no projective four-point fallback, propagated
projective uncertainty or final projective refinement; these are bypassed
only for the rigid branch.

The expansion evidence is in
`C:/wbpp195_benchmark_20261008/expansion_v2/registration/`. Direct native
triangle builder/sort/range/vote oracles match 169,002 raw descriptors,
164,359 unique descriptors, and 433,945 vote cells across 260 voting cases.
The rigid numerical oracle matches all matrix components for 400
least-squares fits and 800 two-point hypotheses, including reflections.
Build 15c additionally passed all 71 registration tests, 64 complete rigid
engine oracles, all 216 default real-catalog matrix values, and three real
triangle/rigid branch images totaling 12,582,912 bit-identical pixels.

The actual WBPP 3.1.2 execution script fixes distortion correction to
`DDMThinPlateSpline`, order 2 and `maxSplinePoints=4000`. Its saved GUI
`maxSplinePoints` value is not forwarded. Distortion also leaves `maxStars`
at its native default and enables distortion-only circular Gaussian PSF
refinement. An adapter must retain requested versus effective controls;
changing these ignored GUI values must not silently change the computation.

## Distortion correction

```python
from glass.engine.wbpp_psf import refine_star_alignment_psf_gpu
from glass.engine.wbpp_registration_gpu import distortion_grid
from glass.engine.wbpp_warp_gpu import interpolate_coordinate_grid, warp_coordinates

reference_psf = refine_star_alignment_psf_gpu(reference_image, reference_detector_result)
source_psf = refine_star_alignment_psf_gpu(source_image, source_detector_result)
solution = match_catalogs(reference_psf["xy"], source_psf["xy"],
    source_star_bounds=source_psf["stars"][:, 2:6],
    settings=RegistrationSettings(distortion_correction=True))
nodes = distortion_grid(solution["distortion_model"], reference_shape=reference_image.shape)
coordinates = interpolate_coordinate_grid(nodes, reference_shape=reference_image.shape)
registered = warp_coordinates(source_image, coordinates,
    global_matrix=solution["matrix"], reference_shape=reference_image.shape)
```

Pass complete detector results to PSF refinement, before any star limit. The
refiner recovers candidates preceding minimum-area filtering and duplicate
removal, fits circular Gaussian profiles, then applies the native Float32
attributes and ordering. `source_star_bounds` are the final PSF rectangles.
Distortion uses a catalog-balancing threshold of 24 stars instead of nine;
WBPP's `max_stars` request is retained in audit while its effective value is zero.

The CUDA model builder performs native ordered spatial matching, density-ratio
outlier rejection with median/Sn thresholds, normalized DLT correction, iterative
temporary TPS compensation, native convergence decisions, and independent final
forward and reverse residual splines around the original global homography.
It implements surface simplification, normalized unique nodes, dense QR and
Cholesky, pivoted Bunch-Kaufman fallback, and the native DDM/GMRES branch at 2,000
retained nodes. `distortion_pair_indices` are original complete-catalog IDs;
the original global matcher candidates remain separately available in
`pair_indices`. `audit.distortion` reports each iteration, failure code,
convergence, tolerance and effective fixed controls.

The transport model contains original forward/reverse homographies and four
independent spline arrays. It is generated from input images/catalogs and does
not require native serialized data. `distortion_grid` evaluates the native
eight-pixel grid with the exact fused incremental homography addition.
`evaluate_distortion(model, xy, reference_shape=...)` evaluates arbitrary
fractional coordinates through the same padded Double-BSpline grid used by
native image generation and DrizzleIntegration. For large images, retain the
grid once and pass it with `grid=nodes`; image warping can consume complete-row
tiles without allocating the whole dense coordinate image.

Three actual 2048-square distortion, distortion+triangle and distortion+rigid
branches have independently reproduced all 12,582,912 native output pixels,
all global homography values, and all final matched coordinates. Evidence is
`expansion_v2/registration/distortion/full_model_comparison.json`. Additional
primitive evidence covers 96 pivoted fallback systems, 15 near-collinear TPS
cases, seven DDM cases with 2,000–4,000 nodes, and a complete 4,500-input model
whose simplifier retains 2,367 nodes; these have zero numerical differences.
This is correctness evidence, not a speed claim: the current 4,000-node DDM
test takes about 9.55 seconds on GPU versus 0.71 seconds for the native oracle.

The same complete path passed the production build 17 public APIs with 78
registration tests and zero skips. `distortion/public_model_comparison.json`
records the module hash and all three complete image comparisons; no native
catalogs, matrices or splines are injected into those production calls.

`fit_homography` also exposes normalized direct DLT without robust rejection,
including the native unnormalized inverse and rounded-projection residuals.
It supports FastIntegration's target-to-reference fit followed by inversion.
Three real FastIntegration models reproduce all 27 inverse matrix components;
forward residual median/peak rounded to Float32 reproduce its output metrics.

Installed PCL 2.11.0, released 2026-09-27, supplies current
`RANSACPointMatcher.cpp`, `Homography.cpp` and `Random.h`. The independent CUDA
solver implements their local two-pair similarity hypotheses in both
orientations, growth with decreasing tolerance, affine fits below eight pairs,
projective fits thereafter, PROSAC pool growth, clipped MSAC cost, deterministic
xoshiro256** sampling, adaptive 99.99% stopping, four-pair fallback, final
all-inlier refinement, number-of-false-alarms rejection and propagated geometric
uncertainty checks. Accepted output uses the native metric convention of
per-axis tolerance; robust optimization uses Euclidean tolerance.

## Evidence and remaining certification limits

Development artifacts are under
`C:/wbpp195_benchmark_20261008/evidence/registration_binary/`. They include the
module hash, retained disassembly, a reproducible direct-DLL descriptor harness,
a 192-star / 3,840-descriptor / 23,040-Float32-value oracle, and the 400-pair
RANSAC fixture. `native_probes/independent_ransac_v1/native_report.json` is the
actual built-in native matcher result (the obsolete same-named `.jsh` wrapper
was deliberately not loaded).

The raw descriptor oracle has zero differences in all 23,040 Float32 values,
19,200 vertex IDs and 3,840 scales. Canonical deduplication yields 3,760 unique
descriptors and retains the native instance even where duplicate vertex IDs
have different rounded Float32 coordinates. The production vote resolver
matches 512 native cases containing 252,635 vote records and 5,188 final pairs.
The independent grid helper matches 605 native queries, including distance
ties, coincident points, collinear catalogs and a sparse counterexample where
global nearest-neighbor selection is demonstrably wrong.

Both actual 2048-square reference/target images produce GPU catalogs exactly
matching native Float64 coordinates (57 and 74 stars). Native StarAlignment
limits the target catalog to 71 stars before descriptor construction. Applying
that same limit gives 41 putative pairs and 30 accepted pairs, including exact
native ordering and coordinates. Before this step was reproduced, the GPU
model had 29 inliers and 4,190,185 of 4,194,304 registered pixels differed.
This is why checking only the interpolation kernel or a synthetic model is
insufficient.

Production build 10 passed 64 tests; build 11 passed 65 tests, including a retained real native
homography whose nine Float64 components must agree exactly. On all 24
2048-square native calibrated input images, the complete independent CUDA
path (detection, catalog balancing, polygons, RANSAC, model fitting and warp)
produced **216/216 matrix values and 100,663,296/100,663,296 pixels bit-for-bit
identically to native StarAlignment**. The reference frame was actually
matched and resampled too; substituting an identity copy is incorrect. The
separate 57/74-star image pair also matches every one of its 4,194,304 pixels.
These tests inject neither native point catalogs nor native transforms into
the production solver.

`build10_identity.json` and `build11_identity.json` retain the tested module/source hashes. Reports with
`_build10.json` / `_build11.json` suffixes preserve these results across development;
unsuffixed reports are the latest rerun. In contrast, the isolated numerical
oracles intentionally supply known points/matrices to locate an individual
algorithmic or arithmetic difference.

Native arithmetic was audited rather than hidden with looser tolerances:

- SVD uses the original FMA, reciprocal and vector-reduction order. Four
  hundred bidiagonal cases, four hundred Jacobi cases, and two hundred DLT
  cases (4?511 points) match native intermediate/final Float64 values exactly.
- The 400-pair RANSAC fixture agrees exactly on the full matrix, all 300
  inliers, 50 hypotheses, best hypothesis 4 and RMS 0.04207042029957063.
- Fused residuals are essential: rounding a projected coordinate before
  subtracting the target changes actual inlier decisions at tolerance
  boundaries. Final metrics use a different square-summation convention
  from search and local optimization, as confirmed by the binary oracle.
- The automatic `maxStars=0` schedule begins at 2000. If the smaller catalog
  has fewer than this and both catalogs have more than nine stars, the larger
  is limited to floor(1.25 * smaller). Failure retries the native sequence
  with repeated effective prefixes skipped. Explicit `max_stars` uses one
  cap without balancing or retries; the native parameter range is 0?262144.
  `audit.catalog_attempts` records the exact attempts.

Build 11 also preserves all 216 matrix values and 100,663,296 pixels exactly,
and all 24 significance/uncertainty/leverage values agree with direct native
primitive oracles. Numerical validation additionally covers 1,040 affine
cases, 800 full-pivot inverse cases, 426 uncertainty and significance cases,
and seven acceptance-threshold boundaries. The independent GPU log/log10
implementation matches 1,038,445 inputs per function; its tables are generated
mathematically at 120 decimal digits, not read from a production native DLL.

The final native adaptive-stopping expression uses `1 - 4/log10(1-pw)` and,
for four-point samples, `(w*w)*(w*w)`. Its GPU `k`, iteration count and PROSAC
pool match 1,003,528 cases against the binary-confirmed expression and actual
UCRT reference. This final change is prepared for central build 12; its full
production rerun belongs to the root integration task.

`audit.wbpp_equivalence` remains `not_certified` for the complete WBPP UI.
Alternate polygon orders remain outside the implemented API. The evidence above certifies the
observed inputs and settings, not every possible image or control setting.

All native DLL calls, native point/matrix exports and retained binary evidence
are development oracles. Production registration never loads the native DLL,
launches PixInsight, reads an XDRZ model or uses a precomputed native catalog.
