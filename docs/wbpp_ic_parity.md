# ImageCalibration detector parity

The 20-Light baseline had identical calibrated pixel planes but fewer accepted
IC PSFs in GLASS. The first frame had 2266 accepted PSFs versus 2272 in native
WBPP. A shared-candidate public PSF oracle first established identical fit
parameters and photometry; the public StarDetector cannot configure the IC
detector's noiseLayers control, so it was not used as a substitute catalog.

A diagnostic run of the original one-frame ImageCalibration process captured
the actual DLL detector and PSF-estimator return arrays. The DLL SHA256 was
b095e2fe091b184bcad297d4eab44e74d0cfc3d83364db404fd55d890230103a.
Only the newly launched hidden PixInsight process was observed. Scientific
parameters, input buffers and return values were not replaced. The resulting
calibrated plane remained bit-identical to the original official baseline.
Instrumentation timings are excluded from performance acceptance.

The first divergent boundary was local-background convergence in detection.
For nine candidates the background median was zero on two successive rings.
The installed DLL's relative-change VCOMISD/JB branch accepts the unordered 0/0
case; the ordered CUDA comparison kept expanding the ring. It then rejected
these candidates as flat or distorted. Six of the nine produced accepted PSFs
in native IC, with signal sum 17.94957395689397, explaining the whole first-frame
total-signal deficit. The fix explicitly terminates on consecutive zero medians
while preserving the existing nonzero convergence condition.

Validation after the fix:

- A 64x64 zero-background native witness previously failed against the old
  binary and now passes, including its entire 13-field detector catalog.
- All 76 detector tests pass, including recorded native numeric comparisons.
- Frame16's ordered 2669-source detector catalog matches all 13 native fields
  bit-for-bit. Its 2272 accepted PSFs match native B/A, axes, angle, beta, MAD,
  flux, signal and signalCount bit-for-bit.
- IC operator replay on all twenty previously verified calibrated planes gives
  exact native PSF counts. Nineteen frames match every compared scalar exactly;
  Frame17 still has small PSFTotalFlux/PSFTotalPowerFlux/PSFSignalWeight differences
  requiring a separate per-source investigation.

This is an IC operator correction, not a fresh-chain or 10x performance pass.
Registration, LN and final II/DI equivalence remain separate work.

Evidence is under
C:/wbpp195_benchmark_20261008/official20_algorithm_v1/operator_parity_v1/:
actual_ic_internal_comparison_fixed.json, native_background_branches.json,
zero_background_native_v1/native_report.json and
ic20_fixed_scalar_validation_v1/report.json. The original trace controller's
gate-file hash-audit failure is preserved; compare_internal_ic.py independently
verified every original input hash and identified the gate as the sole added
file reference before accepting the captured arrays.
