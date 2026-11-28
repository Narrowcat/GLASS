# Independent CUDA PSF fitting

`glass.engine.wbpp_psf.fit_psf_catalog_gpu` fits source catalogs on CUDA without
loading PixInsight, PCL, native PSF catalogs, or native measurement properties.
CPU work is restricted to validation, allocation, transfers, and column views.
There is no CPU fitting fallback.

The implementation follows the public mathematical behavior of PCL 2.11.0
`PSFFit`, `PSFEstimator`, and the analytic-Jacobian Levenberg–Marquardt solver,
audited from the installed 2026-09-27 sources. Product sources contain an
independent implementation of the model derivatives, pivoted Cholesky,
regularized QR solve, and trust-region iteration. PCL headers and libraries are
not build dependencies. Native code is used only to produce development oracles.

```python
from glass.engine.wbpp_psf import fit_psf_catalog_gpu

result = fit_psf_catalog_gpu(image_float32, detector_catalog, model="moffat4")
valid = result["valid"]
signal = result["signal"][valid]
```

Fixed noncircular models and Auto use 64 cooperating GPU threads per source by
default. Pixels and normal-matrix entries run in parallel while each source's
LM iterations retain their dependency order. The original Float64 reductions,
iteration limits, candidate selection and failure states are preserved.
`cooperative=False` explicitly selects the serial comparison implementation;
variable-beta and circular fits continue to use their existing CUDA solvers.
Workspace batches follow a device-memory budget capped at 512 MiB.

On one fresh original 2048-square Light, complete measurement fell from
17.1763 s to 1.19473 s (14.38x), with PSF fitting alone falling from 16.5450 s to
0.469907 s. Both runs independently detected their stars. All 29 fields of the
151- and 95-source catalogs and all SS metrics were bit-identical. These are
single-frame measurements, not a whole-pipeline speed guarantee. Evidence is
`full200_v1/psf_cooperative_real_comparison_v1.json` in the C-drive benchmark tree.
Build24 additionally passes 85 PSF tests, including Auto candidates, failed fits
and explicit serial/cooperative comparisons.

The input catalog has at least six columns: `x,y,x0,y0,x1,y1`. The first two are
detector index coordinates. Internally they gain 0.5 to become geometrical pixel
centers. The remaining four are half-open detector bounding boxes. Extra detector
columns are accepted and ignored. Source indices and failure rows are preserved;
the fitter does not truncate, sort, weight, or remove the bright tail.

For independent FastIntegration crops, `fit_psf_crops_gpu(images, catalog,
model="moffat")` accepts Float32-compatible `(N,H,W)` images and one catalog row
per crop. It uploads the batch once and fits the sources concurrently, with
`2*N*max_samples` Float64 workspace elements. Capacity defaults to `H*W` (at
least 16), so 40-by-40 crops use 1600 samples each. Every crop retains its own
origin and clipping bounds; no larger stitched image is formed. This direct
profile fixes `adaptive=False`, `center_offset=0`, and no centroid filtering or
cross-crop duplicate rejection. The default tolerance is `1e-8`. Its result has
the same 29 columns and named fields, with one row per crop.

Build20b batch validation reproduces 24 FastIntegration crops across all nine
PSF candidates: 216 validity decisions and 2,688 successful-fit numeric fields
are native bit-identical. The self-contained tests compare all 29 columns of
batch and separate calls for all nine models plus Auto, including out-of-image
sampling rectangles. Evidence: `expansion_v2/psf_variable/crops_comparison_build20.json`.

The explicit `center_offset=0` control supports the older SubframeSelector fit
initialization, while retaining the same detector-centered sampling expansion.
`centroid_filter=False` disables the PSFEstimator-specific center constraints;
`reject_duplicates=False` separately disables duplicate removal. These controls
let IC/SS/LN retain their individual process semantics.
SubframeSelector also passes `tolerance=1e-8`, the direct PSFFit default;
the PSFEstimator profile used by IC/LN uses this wrapper's `1e-6` default.
PSFEstimator also limits flux growth to `[0.5,2.0]` after Float32 conversion.
LN applies that profile when calling this primitive, even though its process
parameter permits values up to 4. The direct PSFFit primitive retains its own
`[0.1,10.0]` domain; applying the estimator's limit here would change its API.

Models are `moffat25`, `moffat4`, `moffat6`, `moffat8`, `moffat10`, `moffat15`,
`gaussian`, `lorentzian`, variable-beta `moffat`, and `auto`. Fits are elliptical by default;
`model="gaussian", circular=True` fits a single width with five parameters.
Auto tries Moffat
2.5, 4, 6, 10, then Gaussian and chooses the acceptable fit with strictly smaller
Winsorized absolute residual. Selection is executed on CUDA. IC/SS normally use
Moffat4, while native LN defaults to Auto; these must remain separate controls.

The variable-beta model is code 8 and has eight fitted parameters. It is not
included in the estimator's `auto` candidate set. FastIntegration calls the
direct primitive with `adaptive=False`, explicit center/rectangle,
`center_offset=0`, `tolerance=1e-8`, `centroid_filter=False`, and
`reject_duplicates=False`. Its process-level Gaussian/variable/fixed-family
selection belongs to the FastIntegration caller. Variable beta starts at 3;
trial beta is bounded to `[0,10]` and a five-percent change from the last
evaluated valid trial. The limit is 900 evaluations. A converged beta above
9.99 is rejected with `beta_upper_limit`, reproducing the native rejection.

Variable-Moffat bulk and tail evaluations use separate independent CUDA
log/exp implementations matching the audited arithmetic order. Its FWHM uses
`exp(log(2)/beta)` and its aperture/FWTM use `pow(10,1/beta)`, including the
native scalar rounding. No native math library is loaded at runtime.

Build18 actual CUDA validation compares 3,210,047 vector/scalar math outputs
with native development oracles, all bit-identical. Variable-Moffat fits of
eight noisy synthetic stars and 32 real stars reproduce all 40 validity
decisions and all 400 numeric fields of the 25 successful fits exactly.
The 72 FastIntegration crop fixtures also reproduce every native variable-fit
failure; the caller can then select its Gaussian or fixed-family candidate.
Evidence: `expansion_v2/psf_variable/gpu_comparison_build18.json` in the C-drive
benchmark tree. The self-contained eight-star native fixture is included in
`tests/test_wbpp_psf.py`; it does not require PixInsight or benchmark data.

The GPU computes adaptive sample expansion until its Float32 pixel median is
stable to one percent, robust median/MAD initial background, constrained fitting,
convergence status, geometry, residual statistics, and aperture photometry. The
fitter samples through the upper requested coordinate inclusively, after clipping
to image bounds. `adaptive=False` exposes the direct fitting primitive with that
same upper-sample rule. The working sample cap is explicit: oversized regions
fail with `sampling_capacity_exceeded` rather than being truncated.

`flux` sums positive source-pixel residuals above the fitted background throughout
the sampling region. `signal` and `signal_count` use an axis-aligned ellipse with
semiaxes `rounded_FWTM_radius * fitted_axis * growth + 1`; this is the audited
native fixed-family photometry behavior, including the six-digit radius constants.
Variable Moffat instead computes the radius from fitted beta. The public
`fwtmx/fwtmy` output uses the separate full-precision FWTM constants. Neither
photometric quantity is the integral of the analytic model. Background variation
is constrained after fitting without refitting the amplitude. The mean absolute
residual is Winsorized at both ten-percent tails.

Result fields include `B`, `A`, `cx/cy`, `barycenter_x/y`, `sx/sy`, `theta` in
degrees, `beta`, `mad`, `flux`, `signal`, `signal_count`, FWHM/FWTM axes, sampling
`rect`, source index, evaluation/iteration counts, and `model_code`. `catalog`
is a 29-column Float64 matrix; `columns` lists its schema. Prefer named fields.
The default duplicate filter removes **both** fits when their fitted centers
are within an inclusive one-pixel box. Two GPU passes use immutable status during
neighbor queries, then apply flags. Set `reject_duplicates=False` for individual
source oracle comparisons.

## StarAlignment PSF refinement

`refine_star_alignment_psf_gpu(image, detector_result, centroid_tolerance=0.5)`
implements the separate StarAlignment detector profile. Pass the original image
and the complete, unrefined `detect_stars_gpu` result, before a registration star
limit is applied. The caller chooses whether to invoke it from the unified
Never/Always/DistortionOnly setting. Installed StarAlignment uses circular
Gaussian fits at tolerance `1e-8`; the circular solver uses five parameters and
up to 600 model evaluations.

This entry point restores candidates rejected only by the initial detector's
minimum-area or duplicate filters, performs PSF fits, tests the refined center,
then repeats minimum-area and duplicate rejection. Fitted area, flux, background,
signal and residual are rounded to Float32 before selection and flux ordering,
as in native StarDetector. Duplicate queries use every successful PSF, including
neighbors subsequently rejected for small area. Both members of a conflicting
pair are removed. These operations execute on CUDA. CPU work gathers rows in the
GPU-selected order and returns them to the caller.

`stars` retains the detector's 24-column schema, with columns 22 and 23 replaced
by `psf_signal` and `psf_mad`. Its coordinates are pixel-index centers and its
sampling rectangle is the requested adaptive, half-open rectangle. The separate
`psf` matrix preserves all 29 fitter diagnostics; its sampled bounds may be
clipped to the image and include the upper coordinate. `status`, `valid`,
`source_index`, `sampling_regions`, `min_star_size`, and `successful_fits`
allow rejected candidates and sorting to be audited.

Native branch selection and Gaussian/circular settings were confirmed in the
installed ImageRegistration module's detector wrapper, RVA `0x8102e0` through
`0x8106c8`. Development evidence is under
`C:/wbpp195_benchmark_20261008/expansion_v2/psf_registration`; the independent
circular solver matches all 8,991 values in 243 native release LM states from
32 real sources. Actual CUDA catalog checks are recorded separately from this
CPU development audit.

Build15c actual CUDA validation reproduces four native catalogs from two real
2048-square calibrated images: circular Gaussian yields 21 and 35 sources,
and the diagnostic elliptical profile yields 19 and 34. All 1,635 binary64
catalog fields, including source ordering, are bit-identical. The self-contained
seven-source noisy fixture also matches all 105 fields. Reports and raw CUDA
catalogs are in `gpu_comparison.json` and the corresponding `*_gpu.npz` files;
the synthetic oracle is `native_synthetic_v1/native_report.json`. The PSF test
suite now passes all 36 tests, including restoration of pre-PSF candidates,
zero-tolerance rejection, and removal of both duplicate members.
The same build repeats the eight-family, 32-source regression with all 7,424
binary64 values unchanged (`gpu_fixed_families_build15c_comparison.json`).

Validation status remains `under_validation` because the tested fixtures do not
cover every image, edge condition, or native parameter combination. Actual CUDA
build11 checks against PixInsight 1.9.5 build1706 PJSR 2.0 `PSF.fitSource` establish:

- A real 2048-square calibrated field: 32 Moffat4 fits have identical validity
  (28 successful and four failed), and 32 Auto fits have identical validity and
  independently selected model. All sixteen numeric output fields per successful
  fit are Float64 bit-identical, including B/A, center, axes, angle, beta,
  residual MAD, flux, aperture signal/count, FWHM and FWTM.
- Eight noisy synthetic stars: all sixteen numeric fields are bit-identical.
  The same stars with wider sampling boxes exercise the pathological near-circle
  iteration and agree in all sixteen fields.
- Independently reconstructed merged sine/cosine on actual CUDA: 1,273,280 finite
  binary64 inputs and 2,546,560 outputs are bit-identical to the development
  compiler oracle. Inputs cover every finite exponent, both signs, branch
  boundaries, maximum finite values, and the real large fit angles.
- The independently reconstructed CUDA `atan2` also matches all 2,728,625
  native outputs, including fit-angle pairs, table boundaries, subnormal values,
  signed zeros, infinities, and NaN payload handling.
- All eight fixed families on the same 32 real sources match the development
  PCL release/compiler oracle in every one of the 29 output columns: 7424
  binary64 values, including convergence status, iteration counts and sampling
  bounds. This check is separate from the direct PJSR comparisons above.
- Actual downstream real LN uses the independently generated detections and
  PSF signals: all 1024 A and 1024 B coefficients are native bit-identical.
  This validates that case; it does not certify all possible LN configurations.

`tests/test_wbpp_psf.py` contains self-contained native golden fixtures, fitted
photometry tests, all eight fixed models, Auto selection, duplicate removal,
capacity/error cases, and CUDA trigonometric bit-pattern regressions. Build11
passes all 32 tests, with strict bit-pattern assertions on both noisy star fields.
None of these tests requires an installed PixInsight.

The PJSR `fitSource` wrapper itself adds 0.5 to its input point and expands the
sampling region adaptively. Reproduction passes the wrapper's recorded
`input_center` directly as detector coordinates to the GPU adaptive API; adding
another offset would compare different requests. Individual source comparisons
disable the separate centroid and duplicate filters.

Release compiler arithmetic is part of this numerical contract. Development
source/binary inspection found reciprocal hoisting, distinct fused operations
for four-pixel groups and scalar tails, eight-lane fused dot products, QR and
trust-region reassociations, and an ordered partition/sum for Winsorized MAD.
These operations are represented explicitly on CUDA, compiled with
`--fmad=false` and individually requested round-to-nearest FMAs.

The 43-square sampling case starts both axes at 6.3. Native compiled
`6.3 * (1 / 6.3)` is one ulp below one and creates a tiny initial rotation
derivative. Subsequent parameters can reach magnitudes of 1e13 to 1e14. The
merged native trigonometric cosine lane evaluates sine after binary64 rounding
of `abs(theta) + pi/2`, which then differs materially from ordinary cosine.
`cpp/include/wbpp_psf_sincos.cuh` preserves that arithmetic. Its phase/reduction
tables are independently generated by
`tools/generate_wbpp_psf_math_tables.py` using standard-library Decimal,
Chudnovsky pi, and Taylor series; no installed binary, library, or native model
is a build or runtime input. The final angle uses the independent UCRT FMA
`atan2` arithmetic in `cpp/include/wbpp_psf_atan2.cuh`; its split arctangent
table is regenerated by `tools/generate_wbpp_psf_atan2_tables.py` with Decimal.
Regenerating either set of tables produces identical bytes.

Before device verification, an independent portable development implementation
also matched all eight fixed models' 21,277 complete LM iteration states
(1,383,005 binary64 parameter/Hessian/gradient values). This CPU audit supplements
the actual CUDA evidence; it is not a production CPU fallback.

Evidence on physical C: is under
`C:/wbpp195_benchmark_20261008/native_probes/independent_real_stars_v1`:
`gpu_psf_comparison_v5.json`, `cpu_helper/explicit_m4_portable_comparison.json`,
`models_audit/verification_summary.json`,
`models_audit/gpu_fixed_families_build11_comparison.json`,
`cpu_helper/sincos_audit/sincos_comparison.json`, and
`cpu_helper/atan2_audit/atan2_comparison.json`. The v5 GPU report records both
math primitive checks and the full fits using the final production module.
Synthetic native reports are
`independent_psf_centers_v1` and `independent_psf_width20_v1`. Downstream LN evidence
is `C:/wbpp195_benchmark_20261008/evidence/independent_ln_real_build10.json`.
Earlier v2/v3 real-field reports and the v4 angle-only differences are historical
comparisons, superseded by v5; they must not be reported as parity passes.
