# LocalNormalization model-estimation evidence

Baseline: installed PixInsight 1.9.5 build 1706, audited 2026-10-09. This is an independently expressed behavioral specification, not a claim that every LN option has passed end-to-end validation. Development probes execute a separate, hidden PixInsight process. Production GLASS estimation must use neither PixInsight nor native-produced models or measurements.

## Provenance and reproducibility

The installed process implementation is in `C:/Program Files/PixInsight/bin/ImageCalibration-pxm.dll`, 10,726,592 bytes, SHA256 `b095e2fe091b184bcad297d4eab44e74d0cfc3d83364db404fd55d890230103a`. Addresses below are RVAs, relative to preferred image base `0x180000000`. Function identities were checked through call arguments, MSVC RTTI and native experiments; instruction listings remain outside the repository. Current local PCL headers/sources were consulted to identify library types and independently express mathematics; vendor implementation was not copied into production.

Development runner: `tools/wbpp_ln_model_probe.py` and `.js`. It records the exact process instance, opens a reference and target in a private process, executes LN on the target view to expose diagnostic maps, saves all diagnostic images, then executes the same configuration globally to obtain XNML. `global_targets` optionally supplies an ordered batch. Output paths must be unique. PJSR process table properties require assignment of a completed array; mutating the array returned by a getter does not update the process.

Evidence roots, all on the real C drive:

| Root under `C:/wbpp195_benchmark_20261008/native_probes/` | Contents |
|---|---|
| `independent_ln_geometry_v2` | 513 x 385 linear-plane inputs; scale boundary sweep; native backgrounds and XNML; binary function listings; `grid_math_candidate.json`; convolution analysis |
| `independent_ln_fields_v1` | Gaussian star grid, independent low noise, zero edges/holes and saturated patch; PSF/global/local-scale and rejection controls; native backgrounds/maps/models |
| `independent_ln_rejection_v3` | Distinct reference/target artifacts, ordered two-target batches, same-path reference-as-target; `observations.json`; nine successful cases |

`independent_ln_geometry_v1` was the initial view-only run. `independent_ln_rejection_v2` contains valid view maps but its global calls failed because of the PJSR table getter issue; v3 fixes this and is the batch oracle. V3 inputs intentionally reference the immutable files in v2's `input` directory. The tools record process PID, exact arguments, script hash, return code, duration, input hashes and output hashes.

Typical reproducible commands from the repository:

```powershell
.venv/Scripts/python.exe tools/wbpp_ln_model_probe.py --root C:/wbpp195_benchmark_20261008/native_probes/independent_ln_geometry_new
.venv/Scripts/python.exe tools/wbpp_ln_model_probe.py --root <new-directory-containing-config.json> --existing-config
```

## Geometry and scale

The supported scale table is `32,64,128,192,256,384,512,768,1024,1536,2048,3072,4096,6144,8192`. Requested scale is mapped to the nearest member, ties to the smaller member and out-of-table requests clamped to the endpoints. Native `0x7ca6a0` uses a strict greater-than comparison of lower and upper distances. Experiments confirm 48 -> 32, 49 -> 64, 96 -> 64, 97 -> 128, 160 -> 128 and 161 -> 192. Requested 1605 -> 1536.

Global execution requires `min(width,height) >= max(256,2*effective_scale)` (`0x7b8c84`, `0x7b8cd6`). Thus a 513 x 385 test accepts scale 192 and rejects 256. This is a native failure, not a reason to silently reduce scale.

The model grid uses `r=float32(modelScalingFactor/effectiveScale)`, then `gridWidth=round_even(double(width)*double(r))`, with height analogous. The default factor is 8. A scale-1536 model for 9600 x 6422 is therefore 50 x 33, rather than a grid with one node every 1536 pixels.

## Background estimator

Native helper `0x77380` accepts a Float32 working image and runs this sequence:

1. Relative nearest-neighbor resampling by D using `Resample`.
2. Pure multiscale median transform with the number of layers below; only the final residual is retained. The transform uses multiway structures, dyadic layer distances (`d=0`) and no median-wavelet hybrid.
3. Gaussian convolution of that residual.
4. Bilinear `Resample` back to the original absolute width and height.

| Effective scale | Layers | D |
|---:|---:|---:|
| 32 | 4 | 1/2 |
| 64 | 5 | 1/2 |
| 128 | 6 | 1/2 |
| 192 | 6 | 1/3 |
| 256 | 6 | 1/4 |
| 384 | 6 | 1/6 |
| 512 | 6 | 1/8 |
| 768 | 7 | 1/6 |
| 1024 | 7 | 1/8 |
| 1536 | 8 | 1/6 |
| 2048 | 8 | 1/8 |
| 3072 | 8 | 1/12 |
| 4096 | 9 | 1/8 |
| 6144 | 9 | 1/12 |
| 8192 | 9 | 1/16 |

Gaussian sigma is `float32((scale >> 2)*0.32950511449113046*D)`. Truncation epsilon is .01, axis ratio 1 and angle 0. Kernel size is `2*max(1,round_even(float32(sigma*3.0348541736602783)))+1`.

Gaussian dispatch is a consequential machine setting. Helper `0x77180` selects FFT if the kernel reaches either image dimension; otherwise it queries core performance-analysis value 10001 through `0x3b3cc0`. Null API or a nonpositive value falls back to 5; this is not necessarily the running core's threshold. This machine's persisted `SeparableConvolutionFasterThanNonseparable` is **17**, so the scale-32 9 x 9 kernel uses general 2D convolution and scale-64's 17-tap kernel uses separable convolution. The setting was read, never changed. Its path/hash and mathematical sum specification are recorded in `convolution_performance_evidence.json` and `convolution_reverse_spec.md` in the geometry evidence root.

General and separable convolution both reach summation dispatch `0x3bdf60` and generic Float32 helper `0x3c8d40`. The latter groups terms as 3, repeated 8, then 4, 2, 1. Native vector bodies use FMA only for the second term of a block, then separate multiply/add; scalar tails use sequential FMA. Completed blocks are added separately, except the final single term is an FMA. SIMD boundaries differ for the initial 3 terms (multiples of 16) and subsequent blocks (multiples of 8). A global compiler switch enabling or disabling FMA cannot reproduce both paths. The background agent's independent GPU implementation passes **1,580,040 / 1,580,040 Float32 samples bit-exactly** on the four accepted baseline scales, with its comparison in `evidence/independent_ln_background_comparison.json`.

## Clipping and zero replacement

Target preparation is `0x76200`, clipping thread `0x73d80`, and zero replacement `0x74770`. Every target sample `v<=float32(lowClippingLevel)` or `v>=float32(highClippingLevel)` is set to zero and marked rejected. Existing exact zeros are also marked. Reference clipping is inlined in `0x7f7b0` and compares `double(v)<=lowClippingLevel` at the low end; high-end comparison remains Float32. The auxiliary target used for reference rejection follows the reference path's Double low comparison. This asymmetry matters only near a nonrepresentable low threshold but is real.

`FixZero` is invoked even when clipping leaves no zero pixels: its initial background model is later used by rejection. It writes only pixels equal to zero; nonzero values remain unchanged. Its stages are:

1. For `delta=backgroundSamplingDelta`, sample centers start at `floor((width % delta)/2)` and the analogous y origin, then advance by delta while inside the image.
2. Skip a center whose own pixel is zero. Otherwise gather an inclusive square patch with radius `floor(delta/2)`, clipped at image boundaries. Only `0<v<1` values participate. Its scalar value is a Double median of Float32 values. An even-sized set averages its middle values in Double. Empty or zero-valued medians are omitted. At least 16 valid sample nodes are required.
3. Find the mean coordinate of valid nodes and the maximum Euclidean distance R from that mean. Normalize coordinates by R; degenerate R fails.
4. A query starts with support radius .1. For nodes at strict distance `d<radius`, weight is `(1-d/radius)^4`, not inverse-distance weighting. Accumulate weighted values and weights in Double. If fewer than three valid nodes contribute or the weight sum is zero, increase radius by .1 and retry. Node validity and zero-weight cases are distinct. The native degenerate zero-weight branch can return zero after radius reaches 1.
5. Evaluate this surface on a grid spaced **16 pixels**, with `ceil(height/16)+1` by `ceil(width/16)+1` interior nodes. Add two padded rows/columns on each side using quadratic extrapolation: `a+k(a-b)+k(k+1)/2*((a-b)-(b-c))`. Horizontal padding precedes vertical padding, including the already padded columns.
6. Fill zero pixels from Double bicubic B-spline interpolation at `(x/16+2,y/16+2)`, then cast once to Float32. Double B-spline RTTI vtable is `0x877fa0`, operator `0x9d7f0`; the fill thread is `0x741c0`. Binary y coordinate construction uses FMA while x uses separate multiply/add; integer x/y and delta 16 make those coordinate operations exact here.

Node sampling, Shepard evaluation and grid initialization are at `0x74310`, `0x72710`, `0x72bc0`, `0x88c20` and `0xa2df0`. These rules support falsifiable tests: a zero at a sample center removes that entire node even if neighboring patch pixels are valid; an all-zero input fails rather than emitting identity LN; changing backgroundSamplingDelta changes both support and fill.

## Rejection and parameter order

Reference and target are deliberately asymmetric. Reference PSF estimation uses original pixels before clipping. Target PSF estimation also uses original pixels: the working target copy is restored after background construction. LN hot-pixel/noise controls are separate from the PSF controls.

Reference preparation (`0x7f7b0`):

1. Estimate PSF data and original reference location as required; clip reference.
2. If rejection is enabled, estimate reference noise on the clipped reference before zero replacement.
3. If referenceRejection is enabled, clip and zero-fill an auxiliary target and zero-fill the reference. Estimate auxiliary-target noise after its fill. Let G_r/G_t be the initial fill background interpolators. Reject a reference pixel when both `double(targetFilled)<G_t+double(float32(referenceThreshold*targetNoise))` and `double(referenceFilled)>G_r+double(float32(targetThreshold*referenceNoise))`. The threshold names are intentionally cross-bound in this branch, confirmed at `0x8046c` and `0x8047e`; changing them to appear more intuitive changes behavior.
4. Save the current working reference, replace its zeros again, then run the MMT/Gaussian background estimator. When referenceRejection is enabled, the first FixZero has already filled initially clipped pixels; this saved image retains those filled values unless the new reference-outlier test rejects them. When referenceRejection is disabled, the saved image still has the initial clipping zeros. Reference background preparation does **not** apply target hot-pixel or noise-reduction filters.
5. Restore the saved reference for protection-mask generation. Mark protection 255 if it is zero or `ref>=float32(finalReferenceBackground+float32(referenceThreshold*referenceNoise))`; otherwise 0 (`0x81237` onward). This uses the final MMT background, not the initial fill surface.

Target preparation (`0x76200`): clip -> initial FixZero -> optional hot-pixel median -> optional Gaussian noise filter -> optional bright-outlier rejection -> second FixZero -> MMT/Gaussian background. Target noise is measured **after** hot/noise filtering (`0x76783`). For unprotected pixels only, reject when `double(targetWorking)>initialFillBackground+double(float32(targetThreshold*targetNoise))`. This is a one-sided upper outlier test, not a symmetric sigma clipping. Rejected pixels become zero, and the second FixZero refills them.

The second FixZero rebuilds its sampling model on the current working image (`0x77114` -> `0x74770`) with the same sampling delta. It neither reuses the initial grid nor clears every pixel flagged in the cumulative rejection map. Only a newly successful outlier test writes zero. An initially clipped pixel already has map value 255, so whether its filled value is rejected a second time is invisible in the final cumulative map. Exact rejection-map agreement alone therefore does not prove identical input to the second FixZero.

The hot-pixel helper (`0x75ae0`) binds `MedianFilter` (RTTI vtable `0x87c0b8`) to a one-way `CircularStructure` (`0x89b640`) of size `2*radius+1`. It filters every pixel, rather than conditionally replacing only large samples, and the footprint is circular rather than a full square. The optional noise filter uses Gaussian size `2*radius+1`, epsilon .01, ratio 1, angle 0 and **always** SeparableConvolution through `AsSeparableFilter(1e-6)`; the background-smoothing performance dispatch described above does not apply to this separate filter.

Noise helper `0x75cb0` runs an a-trous transform with two detail layers, retaining detail layer 1 for `NoiseKSigma(k=3,epsilon=.01,niter=10)` and multiplying by `4.982561038148384`, then casting to Float32. Its 5 x 5 scaling kernel stores decimal-rounded Float32 values:

```text
.003906 .015625 .023438 .015625 .003906
.015625 .062500 .093750 .062500 .015625
.023438 .093750 .140625 .093750 .023438
.015625 .062500 .093750 .062500 .015625
.003906 .015625 .023438 .015625 .003906
```

Thus corners and .023438 entries are not exact outer products of `[1,4,6,4,1]/16`. This is a full 2D KernelFilter, not a separable B3 filter. Its Float32 coefficients have Double sum `1.0000009965151548`; each applied coefficient is `float32(double(coefficient)/doubleWeight)` (`0x3dbe75`, `0x3dbe7e`). The two transforms use interlacing distances 1 and 2, with ordinary half-sample reflection of full image coordinates; distance-2 edges do not reflect within separate even/odd phases. The 25 taps use groups 3+8+8+4+2 with the same native vector/tail arithmetic described above.

Native NoiseKSigma entry is `0x2f7ba0`. After its Double result is multiplied by the correction factor, `0x760a7` casts it to Float32. Reference storage then promotes that Float32 value back to Double (`0x802be`); it does not retain the unrounded Double noise. In particular, reference protection uses `float32(double(referenceThreshold32)*double(noise32))`. Reusing a noise helper with exact separable B3 coefficients, or keeping the final noise in unrounded Double, changes rejection behavior.

Diagnostic images require care: exported reference background is zeroed at positions of the saved working reference described above, not at all pixels of its cumulative rejection map. Exported target background is zeroed at **original target zero** positions. The internal background used to build the model remains filled. Comparing diagnostic zero holes to a full internal GPU background would create a false mismatch.

## Batch reference dependencies and same-path behavior

Global execution prepares the reference **once before the target loop** (`0x7b8290`, `0x7b8f83` -> `0x73c60` -> `0x7f7b0`). When rejection and referenceRejection are enabled, it chooses the first enabled target for auxiliary reference rejection. If the reference is a file, it skips a target with the same reference path while selecting that auxiliary file (`0x7b8d41` through `0x7b8e8d`). No suitable auxiliary file is an error. A reference view has no same-file-path exclusion. The auxiliary image is released after reference preparation; all targets reuse the resulting reference background and protection mask. View execution instead uses its current target as the auxiliary image.

Consequently, reference-model cache identity must include the ordered batch's first eligible auxiliary target content and relevant parameters. In the rejection v3 experiment, swapping clean/matching first targets changes **all 3,072 B coefficients** of each otherwise identical target, with maximum differences .00159717 and .00163746.

The auxiliary selection exclusion is **not** a rule to skip normalizing the reference file itself. The native target loop processes a same-path target fully and writes XNML. Evidence:

| Case | Native result for reference-as-target |
|---|---|
| noScale=true, referenceRejection=false | A=1; 1,733 of 3,072 B coefficients nonzero, maximum .0001234919182 |
| referenceRejection=true, another clean target available | A=1; all 3,072 B coefficients nonzero, minimum -.0015975399874; self-first and self-last agree |

Reference and target preprocessing asymmetry explains why a same-path model need not be identity. No content-equality or path-equality identity shortcut is justified at the LN process layer. The installed WBPP script also preserves reference membership: `BPP-Processing.js:528` through `:622` passes the selected candidate frames, including the reference, after cache filtering; `BPP-Operations.js:2391` through `:2486` likewise passes all active target frames after cache filtering. The same-path exclusion applies only when choosing an auxiliary image for reference rejection.

## Coefficient fields and model reduction

`0x7a610` constructs functions; `0x799a0` is its per-pixel thread. For ordinary PSF scaling without local corrections, let s be the Double relative scale, and s32 its Float32 cast:

- `Afull=s32`.
- `Bfull=fma_float32(-s32,targetBackground,referenceBackground)`, including scalar tails.
- With noScale=true: A=1 and B is a separate Float32 subtraction.
- With localScaleCorrections=true: local interpolation is cast to Float32 first, then `Afull=float32(double(delta32)+s)`. In this branch, `Bfull=float32(referenceBackground-float32(Afull*targetBackground))`, using separate multiply/subtract, not FMA.

Both Float32 full-resolution fields are reduced with a wide separable B-spline filter, not direct bilinear sampling. At an output position j, use source coordinate `u=j*dimension/outputDimension` without a half-pixel offset, center `c=clamp(round_even(u),0,dimension-1)` and offset `d=u-c`. Radius is `min(dimension,effectiveScale)`. For integer k from -radius through +radius:

```text
z = abs((k-d)*2/(radius+.5))
B3(z) = (.5*z-1)*z*z + 2/3                 when z<1
        ((1-z/6)*z-2)*z + 4/3              otherwise within support
```

Samples beyond an edge reflect with half-sample symmetry: negative q -> -q-1, q>=dimension -> 2*dimension-q-1. Weights and sums are Double. Horizontal filtering stores unnormalized Double sums. Vertical filtering normalizes each horizontal sum, multiplies by the vertical weight, accumulates, then normalizes by vertical weight sum and finally casts to Float32.

Exact native horizontal reduction is helper `0x7bc9e0`: two four-lane Double FMA accumulators, combine the later four with the earlier four, then `(lane2+lane3)+(lane0+lane1)`; scalar tail terms use separate multiply/add. Vertical arithmetic uses separate multiply/multiply/add, not FMA. The coefficient-grid experiment using native full backgrounds reproduces **16,464 / 16,464 B coefficients bit-exactly** across scales 32,64,128,192 (`grid_math_candidate.json`). This isolates coefficient reduction; it does not substitute native backgrounds into production.

## Bias and optional global location

The model constructor passes an **empty bias vector** (`0x8c33f` through `0x8c380`), so current native-produced models use zero bias. RelativeScaleFactors stores s as metadata; it must not multiply an A field that already contains s a second time.

With globalLocationNormalization=false, global scale/reference-location/target-location fields are absent. If true, global scale is 1, reference location is the per-channel median of original reference samples strictly within `(0,1)`, and target location is the median within `(0,1)` of a target copy after application of the just-created LN model. The location helper is `0x7b6c60` -> image Median `0x30550`; the target branch starts at `0x8c933`, applies LN through `0x97a70`, then measures location. It is not iterative robust location estimation.

The star-grid fixture confirms exact numbers: reference median `.16038908064365387`, normalized target median before global correction `.1603804975748062`. XNML records these values, and the globally corrected native image's median equals the reference median.

The target location uses the LN process's own application arithmetic, which differs from both generic XY interpolation and ImageIntegration's row evaluator. `0x8c986` calls `0x97a70` with truncation disabled, regardless of the process's truncate parameter. Float32 ApplyThread is `0xa1ef0` (vtable `0x8cc530`). A raw zero sample is skipped without writing (`0xa21d5`), including signed zero. Nonzero input becomes `float32(fma(A,double(raw)-bias,B))` before location measurement. If global metadata already exists, the additional operation is separate Double `((value-targetLocation)*globalScale)+referenceLocation`; this is not ImageIntegration's folded affine expression.

Row preparation `0x6f5c0` computes model-space y as `y*(gridHeight/referenceHeight)`, takes a clamped integer center, and uses four clamped rows. All following operations are Double and each unmarked operation rounds separately. With `t=yModel-center`, `t2=t*t`, `t3=t2*t`, `q=1-t`, `c=1/6`, its weights are:

```text
q2=fma(-q,t,q); q3=fma(-q2,t,q2)
wy0=q3*c
wy1=fma(c,fma(3,t3,-6*t2),2/3)
wy2=fma(.5,t,fma(.5,t2,-.5*t3))+c
wy3=t3*c
```

For original model columns below `floor(gridWidth/4)*4`, vertical interpolation uses `((fma(wy1,v1,wy0*v0)+wy2*v2)+wy3*v3)` (`0x6fc20`). Remaining original columns use three successive FMAs after `wy0*v0` (`0x7007c`). Float32 coefficient samples are promoted before multiplication. Only after this computation is the row padded as `[C0,C0,C1,...,C(N-1),C(N-1),C(max(0,N-2))]`; replicated/reflected entries retain their source column's arithmetic.

Horizontal weights are precomputed by `0x97ca0` with `t=x*(gridWidth/referenceWidth)-clampedCenter`, using separate operations: `wx0=(q*q)*(q*c)`, `wx1=((3*t3-6*t2)*c)+2/3`, `wx2=((.5*t2-(3*t3)*c)+.5*t)+c`, `wx3=t3*c`. Both A and B then use three successive horizontal FMAs after `wx0*C0` (`0xa2213`, `0xa2237`). Width 523 at scale 64 gives 65 model columns and exercises the scalar tail; the purpose-designed `independent_ln_apply_ties_v1` fixture uses .25 background, nextafter(.25,+infinity) reference, and isolated .5 samples to expose Float32 midpoint rounding.

Empty strict `(0,1)` median support returns zero. Float32 selection helper `0x1c4fa0` initializes both endpoints and retained count to zero (`0x1c4ff9` through `0x1c500e`), and bypasses selection if no retained samples (`0x1c51ed`). This is a location-statistic rule, not permission to fabricate a valid LN background for an all-zero image.

## Additional background and default-filter evidence

`independent_ln_default_filters_v1` contains five synthetic default-clipping/filter combinations and a real 2048-square default PSF pair, including background/rejection maps as well as XNML. The real case's independent GPU A/B, diagnostic backgrounds and rejection maps agree bit-for-bit. The synthetic reference-rejection/hot-radius-2 case exposed three background samples differing by one ULP despite identical models and masks.

`independent_ln_filter_background_isolation_v1` applies native background extraction to the independently filled reference array. It reproduces those same three differences and excludes FixZero as their source. Native helper `0x77380` constructs BilinearPixelInterpolation vtable `0x8cc5a0` at `0x77b3c`; Float32 factory `0x71c40` creates vtable `0x8cc508`, whose interpolation operator is `0x9d000`. For fractional coordinates a,b and neighboring samples p00,p10,p01,p11, its exact Double expression is:

```text
top=fma(1-a,p00,a*p10)
bottom=fma(1-a,p01,a*p11)
out=fma(b,bottom,fma(-b,top,top))
```

Final output is cast to Float32. This replaces a four-weighted-corner reassociation.
The early private probe used implicit contraction and passed 27 background
comparisons, but this alone did not resolve the three samples in the production
build with `--fmad=false`. Root isolated the remaining operation in the preceding
Keys resampling: each pair is `fma(p1,w1,p2*w2)` and `fma(p0,w0,p3*w3)`, with the
second product rounded separately. Fusing the opposite product or only the
Mitchell polynomial retained the differences. Explicit first-product fusion
passes all 5,209,797 private stage samples and the production build13 full
default-filter API comparisons, including the formerly differing samples.
Evidence: `ln_root_isolation_variants.json`,
`independent_ln_bilinear_regression_keys_fma.json`, and
`independent_ln_filters_comparison_build13.json`. The nine previous complete
LN fixtures also remain exact in `independent_ln_complete_comparison_build13.json`.

## Validation limits

Background and coefficient-grid results above have separate, exact stage-level comparisons. Build 10's complete independent default LN estimator passes nine rejection/fill native fixtures, including masks, comparable diagnostic backgrounds and A/B coefficients; four native wavelet planes also match over 790,020 samples. Its real 2048-square default pair independently generates both 1,024-element coefficient arrays exactly. The local PSF correction surface, global application branch, nondefault scale-evaluation algorithms and all integer/Float64 specializations are not claimed fully validated by this document. This audit focuses on the registered Float32 scientific images used by WBPP.

Native failures, the machine convolution dispatch threshold, ordered auxiliary-target dependency and same-path target behavior must remain observable. Final acceptance requires independent estimation from images followed by downstream normalization/integration; existing success applying native XNML alone does not validate estimation.
