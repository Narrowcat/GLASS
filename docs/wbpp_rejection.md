# Small-population Light rejection on CUDA

`cpp/include/wbpp_rejection_device.cuh` provides standalone device-only
Percentile and Winsorized rejection for the independent final integration
stage. It does not read native intermediates or calculate image statistics on
the CPU. The frozen master implementation remains unchanged.

The caller compacts eligible Float32 rejection samples, preserving frame
identity, and promotes them exactly to double for the helper input. Each
helper writes flags in that compact input order: bit 1 for low rejection,
bit 2 for high rejection. It returns false for invalid capacity/settings or
nonconvergent Winsorization; the caller must propagate an execution failure.

```cpp
glass_wbpp_rejection::percentile<64>(samples, flags, n, .2f, .1f);
glass_wbpp_rejection::winsorized<64>(samples, flags, n, 4.f, 3.f, 5.f);
```

The helpers do not select an algorithm from the number of samples surviving at
one pixel. WBPP 3.1.2 `BPP-FrameGroup.js::bestRejectionMethod` selects from the
active **group** population before ImageIntegration's weight filtering: at most
six Light frames use Percentile; seven
through fourteen use Winsorized; fifteen or more use ESD. The final integration
caller handles that policy, validity, original-frame mapping, and the whole-row
negative shift required by local rejection normalization.

Percentile computes the original population median and makes one pass over
each sorted tail. It rejects low samples where `(median-x)/median > low` and
high samples where `(x-median)/median > high`. It does not discard a fraction
of sorted ranks or recompute the median after rejection. Populations smaller
than two and numerically zero medians produce no statistical rejection.
The low/high controls are stored as Float32, matching the native process.

Both helpers preserve ImageIntegration's Float32 addition for an even-population
median before promotion to double. This differs from a generic double-array
median. Winsorized uses the same independently implemented Sn estimator and
iterative rejection already verified for the full 20-frame master generation:
1.5-sigma Winsorization, 1.134 correction, cutoff on the first rejection pass,
and a relative scale convergence threshold of .0005. All statistics execute
on CUDA with implicit floating-point contraction disabled by the module build.

Scientific evidence includes the public process source in the local
`integration_source_audit/IntegrationRejectionEngine.{h,cpp}`, installed WBPP
source, the real master 3-sigma boundary and its adjacent-ULP native probe.
Additional native Light fixtures under
`C:/wbpp195_benchmark_20261008/native_probes/light_rejection_auto_v1` cover
3, 6, 7, 14 and 15 frames, zero/range-invalid samples, reduced per-pixel
populations, and percentile threshold-adjacent Float32 values. The executable
regressions are in `tests/test_wbpp_rejection.py` and use the production final
integration entry point rather than a CPU substitute.

An independent CUDA harness compiled only this header, avoiding dependencies
on unrelated modules, and ran the actual device functions for six native
fixtures: 3/6-frame Percentile, 7/14-frame Winsorized, and 3/6-frame all-rejected
edge cases. All **8,448** low/high rejection-map values matched bitwise. The
report, executable/source hashes and compile settings are recorded under
`C:/wbpp195_benchmark_20261008/evidence/light_rejection_header_probe`.
This harness validates rejection decisions; it does not stand in for final
integration acceptance.

The production shared CUDA module subsequently passed all **17** tests in
`tests/test_wbpp_rejection.py`, with no skips. Seven native fixture cases
(including the 15-frame ESD boundary) matched all **15,744** integrated-image
and low/high rejection-map values bitwise. The final API report is
`C:/wbpp195_benchmark_20261008/evidence/independent_light_rejection_comparison.json`,
which records the tested module/header hashes and every native output hash.
This acceptance covers identity normalization and unit weights; separate
final-stage tests cover local-normalization and reference-statistics plumbing.

Native all-rejected cases are retained under
`native_probes/light_percentile_fallback_v1`. They confirm that the final
combination caller must fall back to the median of all original output-normalized
samples, including range-excluded zeros: `[0,.1,.9]` yields `.1` after both
positive samples are rejected, while four zeros plus `.1/.9` yield zero.
This differs from having retained statistical samples whose normalized values
are all zero; the latter has zero integration weight and returns zero.
