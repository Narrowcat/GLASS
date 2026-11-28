# Full20 scientific boundary isolation and practical impact

The current independent full-resolution fixture is 20 Light frames and five
each Bias, Dark and Flat, with 18 successful registrations. Both workflows
started from the same original raw inputs. The original comparison is
PixInsight 1.9.5 build 1706 / WBPP 3.1.2. The latest complete original-input rebuild (v22/source25/A6F5) takes
94.564795 seconds versus532.951539 for WBPP:5.635835x overall. The preferred
53.295154-second tenfold objective remains unmet; crossing the conditional
fivefold numerical ceiling does not prove tenfold impossible or complete
scientific acceptance. Current output arrays are byte-exact to v21, and the
existing native boundary/rejection/weight differences remain.

The quantitative causal/impact diagnostics below are historical operator
witnesses. They remain evidence of the identified mechanism, not a substitute
for the latest raw-chain comparison or per-star scientific certification.
Current full22 native comparison still reports maximum image errors0.2298483
(ordinary II) and0.2104547 (Drizzle).

This document records development diagnostics of the current native extension
`af958eacc7922a893cf006799873d3e8a32699745598aa6f6f173e51f7d9c342`.
Native intermediate images and models below are external comparison inputs,
never independent production inputs. These runs do not constitute another
fresh raw-input workflow or formal performance measurement.

## Boundaries verified with identical inputs

| Boundary | Evidence on this fixture |
| --- | --- |
| Final ImageIntegration with original registered images, final XNML and unrounded XISF weights | Main, low and high rejection planes: each 61,651,200 Float32 samples bit-exact |
| ImageIntegration → Drizzle rejection handoff | All 18 per-frame rejection memberships match original XDRZ six-bit rejection maps exactly; internal cause-bit encodings differ by design |
| DrizzleIntegration with original pre-registration sources, native spline coefficients, rejection masks, scalar metadata and final XNML | Image and weight planes: each 246,604,800 Float32 samples bit-exact |
| Six-input composite LN reference integration with identical registered images, pre-LN models and weights | All 61,651,200 reference pixels bit-exact |
| Full-chain serialized registration models | All 18 matrices, inverse matrices, four sets of TPS nodes and coefficients match original XDRZ exactly |
| Full-chain candidate LN models | All six candidate A/B grids and biases match original candidate XNML exactly |
| Final LN estimation on original final reference and four representative original targets | F000016, F000017, F000026 and F000030: A/B and bias bit-exact |

Identical registration coefficients alone do not prove all registered pixels
match. Four same-input LN cases do not prove the other fourteen cases. The
isolated comparisons establish where the operators agree; they do not erase
the actual full-chain differences.

The input/output reader conversions, complete-row rejection normalization,
complete-plane large-scale clipping and two integration passes were retained.
The isolated II runs omitted only final signal/noise diagnostics and make no
same-workflow timing claim. Successful owned-device runs closed with zero live
tensors, device bytes, events, leaked bytes and pinned bytes.

## Controlled propagation of a small weight discrepancy

The native F000017 PSF signal weight is `0.42990510029601353`; the current
independent value is `0.4299051002020039`, a difference of
`-9.400963341121837e-11`. The other five composite-reference input weights are
exactly equal.

Keeping all six original registered images and pre-LN models unchanged, and
changing only that weight, changed 2,310 reference pixels. The largest pixel
change was `2.3283064365386963e-10`. The resulting reference PSF catalog changed
65 signal values and selected a different model for three sources. Relative
scale estimation against the four unchanged target catalogs reproduced each
current full-chain scale exactly, including the much larger Float32 A-grid
difference for F000030.

This is a causal witness for the LN scale discrepancy, not a parameter fit to
the final image. It also demonstrates why a tiny upstream rounding difference
can cross a discrete fitting/selection boundary. It does not establish that
every differing final pixel has this single cause.

## Literal final-image impact

The statistics include every pixel; no geometric or intensity fitting was
performed. Values use the original normalized sample units.

| Statistic | Ordinary integration | Drizzle image |
| --- | ---: | ---: |
| Samples | 61,651,200 | 246,604,800 |
| Mean absolute error | 2.795415e-8 | 2.219997e-8 |
| Signed total-intensity difference / native total | +4.540415 ppm | +4.474247 ppm |
| Pixels with absolute error > 1e-5 | 654 | 2,308 |
| Pixels with absolute error > 1e-4 | 58 | 178 |
| Pixels with absolute error > 1e-3 | 27 | 108 |
| Pixels with absolute error > 1e-2 | 22 | 75 |
| Maximum absolute error | 0.2298483 | 0.2104547 |

The 27 ordinary-integration discrepancies above 1e-3 are within 64 pixels of an
image boundary. The 108 Drizzle discrepancies above 1e-3 are within 128 output
pixels of a boundary, corresponding to the same 64 source-pixel width at 2x.
The largest ordinary difference changes accepted-frame membership from eight
to nine at `(x=7189,y=6414)`. The largest separated patches show isolated
samples or short groups near the varying-coverage edge.

Rectangular interior statistics are diagnostic and do not replace the
whole-frame comparison. At a 64-pixel ordinary-image margin, the maximum error
is 0.0003953005; 607 pixels exceed 1e-5 and 25 exceed 1e-4. At the equivalent
128-pixel Drizzle margin, the maximum is 0.0003988612; 2,142 pixels exceed 1e-5
and 55 exceed 1e-4. There are still interior rejection and weight differences.

Total intensity and global average error do not establish per-star photometric
equivalence. Unrounded native final signal/noise metadata were not available
through the vector-property decoder used in this diagnostic; no exact final
photometric-metadata comparison is claimed.

The user permits differences whose final impact is insignificant. Accordingly,
the small aggregate difference and sparse edge discrepancies are recorded and
do not currently block throughput work. This is a priority decision, not a
claim that all differences are floating-point noise or that full scientific
acceptance has passed. Deep F000017 binary tracing is deferred while SA and
measurement throughput are optimized. The 10x objective is unchanged.

## Reproducible evidence

All paths below are under
`C:/wbpp195_benchmark_20261008/official20_algorithm_v1/operator_parity_v1/`:

- `ii_native_inputs_v2/report.json`: whole II planes and per-frame rejection membership.
- `di_native_inputs_v3/report.json`: whole DI image/weights and native boundary inputs.
- `upstream_model_comparison_v2.json` and `candidate_ln_model_comparison_v2.json`: serialized registration/candidate LN comparisons.
- `ln_native_inputs_v2/report.json`: full-resolution LN operator comparisons.
- `ln_reference_native_inputs_v1/report.json`: identical-input composite reference.
- `ln_reference_current_weights_v2/weight_only_effect.json`: controlled weight propagation.
- `final_impact_v2/report.json`, `support_report.json`, `largest_difference_patches.png`: literal whole-image impact and local views.

Failed diagnostic harness setup/reporting attempts remain preserved separately.
The weight-only experiment's integer-catalog formatting failure was completed
from its already captured valid small arrays, without recomputing or replacing
the failed parent report. Only successful numerical comparisons and verified
closures support the claims above.
