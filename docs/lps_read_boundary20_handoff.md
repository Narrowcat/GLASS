# LPS intermediate XISF read boundary (OFFICIAL20 investigation)

Scope: isolated `codex/lps-read-boundary20` worktree based on fc38c483. No build,
GPU execution, PixInsight execution, profiling, settings, source-data changes,
PSF threshold changes, or original-workspace edits were performed.

Installed source evidence:

- `BatchPreprocessing/BPP-Processing.js` loops correction orientations around
  2692, uses current filenames at 2725, and records each saved output around
  2766. `include/pjsr/LinearPatternSubtraction.jsh` opens each source with
  `ImageWindow.open` at 653 and saves its process result at 563.
- `src/pcl/XISFReader.cpp` 2416–2445 repairs NaN, infinities and negative zero
  to the lower range, truncates to the stored range, and only rescales if the
  range differs from [0,1]. `src/pcl/XISF.cpp` 44 sets DefaultFixNonFinite=true.
- Existing `wbpp_measurement_kernels.cu` normalization implements that default
  Float32 profile, including preservation of positive subnormals. The fix calls
  this exact existing device-pointer kernel in-place on private pingpong scratch
  after the column subtraction, before the row pass. No new storage, image
  transfers, table dependencies, accounting ownership, or read leases are added.

Entry pixels still follow the caller's explicit input read boundary. The last
orientation remains raw and untruncated; downstream consumer normalization
continues through the existing immutable global-cache read version. Single
orientation contexts receive no additional normalization. Reference detection,
protected lines, rejection controls, final-output allocation and publication are
unchanged. Legacy host sequence behavior is unchanged.

Validation: 19 opaque-device CPU interface tests passed; `git diff --check`
passed. GPU tests are prepared but were deliberately not executed. The existing
context comparison now uses separate column/read/row as the mode2 oracle. A new
empty-protected-table test distinguishes one versus two orientations using
negative, above-one, negative-zero and subnormal samples, checks immutable input
and unchanged transfer/accounting properties, and separately checks the shared
normalizer's NaN/infinity bit results. This isolates the consumer boundary from
model arithmetic. The constant reference's empty detections and exact output
expectations require root's authorized CUDA run to confirm.

Root next: build only this isolated worktree, run the GPU context tests, then
compare actual OFFICIAL20 F16 literal LPS and downstream CC against native. This
fix restores a source-proven missing boundary; it does not certify parity or
resolve independent IC PSFCount differences. Intermediate native column pixels
were not retained, so its exact contribution to the observed firstframe mismatch
still requires the controlled full-run comparison or a native column oracle.
