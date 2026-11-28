S1 implements `lps` and `dark`, based on `1abcee21`. Code commit: `7f0a5b85`.

Coverage:
- LPS Keys/Mitchell generic and tiled kernels; all pixel-loop arithmetic is selected, including central/lobe FMA and the existing Real fallback for an unexpectedly large Mitchell tile span. Original FP64 kernels remain unchanged launch targets.
- LPS sorted and selected median/MAD arithmetic. Double bit-rank keys, sort buffers, stable signed-zero handling, and rank passes remain unchanged. Deviations use Real before conversion to Double and bit keys.
- LPS wavelet rejection, small-scale threshold construction, detection binarization and line classification. Existing Float32 image scalar/reciprocal operations stay Float32.
- LPS serial and cooperative line median/MAD/high-bound arithmetic. Output still contains median, MAD and iteration count. Signed `former/high > 1.001`, Float32 sample bound and the 10-pass cap remain unchanged.
- Dark binning, median/MAD and threshold arithmetic; serial and parallel objectives; lane Kahan sums/errors; separate four-component paired tree; ordered host and device row combinations. Sample subtraction remains the original Float32 FMA, and only the following statistics arithmetic changes.
- Dark Float32 bracketing/golden search is unchanged: 128/256 iteration limits, `.0005F`, finite failure checks and the 1024 host scheduler guard remain unchanged. Evaluation counts stay in the existing audit result.

Remaining Double scopes:
- Original API/buffers/bit keys and df64 split/reconstruct conversions.
- LPS one-time Gaussian/MWT coefficient construction (`exp`), host downsample geometry and Mitchell tile planning.
- LPS multiway disk-median two-value average and discrete partial-segment count ratio. Nearest/bilinear kernels currently have no launch sites in this TU and remain original.
- Original FP64 functions are retained for the Double route. No lower mode routes a covered hotspot through FP64 to hide differences. Covered hot loops use no exp/log/pow; dark sqrt maps to selected `sqrt_`.
- df64 inherits the shared type's Float32 exponent range and arithmetic behavior. Extreme inputs and NaN/Inf may therefore diverge; no new guards or arithmetic fallback are added.

Validation:
- Both owned CUDA TUs compile with CUDA 13.2, sm_120, `--fmad=false`, MSVC `/O2,/Zc:preprocessor,/utf-8`.
- `s1_source_audit.py`: 47 original FP64 bodies/control helpers are byte-equivalent after whitespace normalization (original bodies or original Double branches). Cooperative line bit-rank selection remains original.
- `s1_lps_probe.cu`: small odd/even median/MAD cases with signed zeros; Keys/Mitchell up/down/degenerate/multichannel/column-first/large-radius cases; serial/cooperative line statistics below/above the 512 selection threshold; reject/small-scale/binarization.
- `s1_dark_probe.cu`: 9 cases x serial/host/device objective schedules, odd/even sizes, bins, 3 channels, explicit threshold, constant dark, disabled search and 1/65-pixel windows. Every precision gets a separate process.
- `s1_build_probes.py` only compiles. Probe execution requires the root's explicit GPU window. `s1_compare_probes.py` reports bit differences, numeric maxima, line iteration changes, dark evaluations/retained changes and failures. Full native/full35raw checks remain root-owned.

Root-granted serialized GPU correctness run completed on 2026-10-12:
- 78 LPS fields and 27 dark case/schedule combinations per precision. All 8 processes exited 0; no probe process remains. Raw output was 7,816,368 bytes. The run selected one component at a time and recorded `summary()` in every process.
- FP64: every LPS field and dark scientific result is bitwise identical to `1abcee21`.
- df64: 3 resampling pixels differ (2 Keys, 1 Mitchell), maximum absolute difference `2.2737367544323206e-13`, all close to zero. LPS median/MAD/line outputs are exact. Dark factors are exact; threshold maximum difference `2.498001805406602e-16`.
- FP32: 267,626 resampling values differ; maximum absolute difference `6.139278411865234e-6` in a Keys downsample. LPS median/MAD/line maximum difference `3.725290298461914e-9`. Dark factor maximum difference `0.0010997653007507324`; threshold maximum difference `6.8475201342454994e-9`.
- Every mode has 0 line-iteration changes (maximum 3 iterations), 0 dark evaluation-count changes (maximum 24 calls), 0 retained/disabled flips and 0 failures. No nonfinite LPS output pairs. Search cap failures are absent in these cases.
- Evidence is `s1_probe_evidence.json`; full per-field comparison and raw process logs remain private in `s1_build/`. These are small synthetic correctness cases, not whole-stage timing or full35raw evidence. Resource counters are not instrumented in these probes; process exit and owned RAII buffers provide probe closure.

Private artifacts live in `tools/precision_variants/s1_build/`, never in the main workspace or installed modules. No packaging, publishing or raw-data mutation.
