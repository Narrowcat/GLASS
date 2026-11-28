# S7 selectable precision validation

Baseline: `1abcee21`. Shared precision support: root `aaef6a75` (local cherry-pick `f15287fe`). No GPU execution, native module build, installed-package changes, or default precision adoption occurs in these probes.

## Arithmetic coverage

- `integration`: generic and small rejection (percentile, sigma, Winsorized, linear fit, RCR, ESD); reference centers/deviations/BWMV row accumulation and compensated finish; reference/global affine normalization; expanded weighted/median/min/max combination; weight/metadata/diagnostic arithmetic; legacy weighted average; negative-range rescaling.
- `masters`: location median, normalization scales/preparation, local full-master Winsorized/ESD rejection, full and streamed combination arithmetic.
- `warp`: homography/map coordinate loads and domain tests; floating Lanczos LUT/tap arithmetic; direct Lanczos/filter/cubic/bilinear sampling; UInt16 tap correction and ordered accumulation; final UInt16 rounding.

Streamed masters use the shared generic rejection entry point selected by `integration`. A `masters`-only sweep therefore excludes streamed rejection; `all=df64` / `all=fp32` covers both. Public buffers, public entry signatures, launch dimensions, allocation/copy calls, rank keys/indices, original Float32 rounding boundaries, original control thresholds and iteration limits remain unchanged. Default template arguments retain Double behavior for callers outside S7. Reference sample-count outputs remain exact Double conversions of integer counts.

## Remaining Double and fixed arithmetic

- Public Double buffers and sorted rank workspaces remain Double; integer keys/ranks, input validation, masks and atomics retain their original types and rules.
- df64 `sin_`, `atan_`, `erf_`, and `pow_` use the shared Double transcendental implementations. RCR uses pow/erf in iterative rejection, atan on the final slope; direct Lanczos without a LUT uses sin per tap. This is explicit coverage, not an accuracy fallback.
- Native Float32 image/rejection-buffer boundaries and UInt16 LUT-product/quantization rules stay Float32/integer. Master calibration and parity LN/calibration/row-shift kernels are outside this change.
- Original Double `1+scale==1`, residual-sign tolerance `2.5e-16`, Winsorized relative-change `.0005`, ESD critical-table values and min-weight comparisons keep their original numerical thresholds. Nonreference computed values can still flip science decisions.

## Checks

From the worktree root on this Windows build host:

`cmd /c tools\precision_variants\s7_cpu\run.cmd` compiles and runs the CPU A/B probe. It extracts current production functions on every run and compares them with pinned baseline snapshots, using separately rounded CPU CUDA-intrinsic shims and MSVC `/fp:strict`. It is not a GPU arithmetic certificate. Coverage includes zeros/signed zeros, repeated samples, near-equal values, eligibility holes, all rejection families, four combination methods, weighted/unweighted and Float32/Double output variants, full/streamed masters, compensated finish, ten SA interpolation modes, and UInt16 sampling.

`cmd /c tools\precision_variants\s7_cpu\compile_cuda.cmd` compiles five owned TUs for CUDA 13.2, `sm_120`, C++17, `--fmad=false`, with ptxas resource reports. Outputs go to ignored `s7_build/`.

CPU result: 8,513 bitwise checks, zero mismatches; 128 rejection variant smoke cases plus floating warp variant instantiations. CUDA: all five TUs compile for all three precision types. No S7 kernel spills reported; CUB's pre-existing Double radix-sort onesweep kernel reports 8 bytes spill stores/loads. Master compilation reports the INFINITY macro conversion and CCCL deprecated `thrust::plus` warnings.

Pending root serial validation: GPU FP64 A/B, reference 16-lane GPU reduction/synchronization, R0 exact full24 comparison, R1/R2 full runs, decision/iteration/failure counts, central 90% scientific comparisons, timings and resource closure. Lower-precision numerical accuracy and real-data failures have not been accepted by this CPU probe.
