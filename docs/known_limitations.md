# Known Limitations

Current code is intentionally gated:

- XISF parsing is provisional and limited to the XML prefix.
- CPU registration currently estimates only simple translation from ordered
  star lists.
- Local normalization has resident CUDA global/grid mean-std support and is part
  of the default high-VRAM path. S2-Gate 612 applies the per-frame LN transform
  in place in VRAM, and S2-Gate 613 batches resident grid-LN statistics across
  all active non-reference source frames. S2-Gate 615 also batches resident
  grid-LN apply across all active non-reference source frames with one
  coefficient upload and one batch synchronization. The remaining LN throughput
  target is to move coefficient construction closer to native/CUDA code and
  reduce the Python result-row orchestration that still surrounds the in-VRAM
  stats/apply calls.
- HTML reports include required sections but many stage-specific tables remain
  pending until their gates produce artifacts.
- The portable CPU/tile integration path now streams StackEngine output tiles
  directly to FITS maps and no longer materializes the full integration result
  in the outer integration sink. CPU/tile master calibration now applies the
  same sink pattern for bias, dark, and per-flat normalized flat masters, and it
  writes explicit `dq_master_*.fits` artifacts for those masters. Direct
  `CPUStackEngine.stack(...)` API calls can still return full result arrays by
  design. S2-Gate 708 moves the public `glass.cpu.master_frames` helpers onto
  `CPUStackEngine` by default and returns StackEngine metrics/DQ provenance,
  but those helpers still return a full in-memory `MasterFrameResult.data`
  array for API compatibility. Explicit legacy calibration fallback does not
  promise master DQ artifacts, and later gates should keep moving any remaining
  large StackEngine call sites behind sink-oriented APIs before claiming
  universal out-of-core StackEngine execution.
- The public GPU master-frame helper now records accurate
  `cuda_tile_streaming_mean` or `cpu_tile_streaming_mean_fallback` metadata as
  of S2-Gate 709. S2-Gate 710 adds finite-sample DQ masks for this helper:
  non-finite source samples are excluded from the mean, and output pixels with
  no finite inputs are marked `NO_DATA`. The helper still does not consume
  source DQ sidecars. Full source-DQ-aware master-frame DQ remains owned by the
  CPU/tile StackEngine sink path and the resident master DQ sidecar path.
- The resident CUDA path keeps calibrated light frames in VRAM and is fast on
  large same-shape mono datasets. It currently performs calibration, resident
  similarity-triangle registration, Lanczos3 matrix warp, local normalization,
  and mean/sigma/winsorized integration for the default high-VRAM path.
  S2-Gate 673 writes `resident_memory_lifecycle.json`, which records the
  declared raw-staging -> calibrated-resident -> registration/LN/integration
  release chain and estimated byte counts. This artifact is not yet a live CUDA
  allocator trace, but S2-Gate 674 makes it a required mainline/regression
  contract. Raw FITS frames are still streamed through reusable buffers rather
  than preloaded all at once, while calibrated light frames are the primary
  resident stack. Current lifecycle byte counts can be inferred from output FITS
  headers and frame accounting when tiny smoke runs lack full runtime memory
  estimates. S2-Gate 675 removes one redundant resident hardened `float32`
  weight-map device output and D2H transfer for unit-positive `uint16`
  count-map audit runs, but the host result still returns a `float32`
  `weight_map` synthesized from coverage for compatibility.
  S2-Gate 616 sets the default resident matrix-warp chunk capacity to `8`
  frames after real 200-light probes showed larger chunks used much more VRAM
  and slowed the current Lanczos3 batch kernel; explicit chunk-capacity
  overrides remain available for profiling. S2-Gate 617 tested an opt-in
  pipelined/multi-stream resident matrix-warp dispatch, but the real 200-light
  audit/science route showed tiny output-map drift and no native warp speedup.
  That route is therefore guarded: default audit/science output maps remain on
  deterministic `chunked` warp, and `pipelined` requires no warp coverage
  tracking plus `resident-output-maps minimal`.
  Resident `winsorized_sigma` defaults to an `auto` resolver: supported
  stack-dispatch audit/science groups with at most 512 frames use the hardened
  median/IQR CUDA path that matches the GLASS CPU baseline. For large default
  auto groups above 64 frames, GLASS applies the Gate600/603
  coverage-preserving `rejection_max_fraction=0.015` guard unless the plan or
  CLI explicitly supplies a guard. Groups above the native 512-frame CUDA
  prototype normally use a segmented CPUStackEngine parity fallback that
  downloads resident calibrated tiles to host and records the route. S2-Gate 624
  admits a subset of over-limit groups back to native CUDA when the final finite
  positive-weight sample count is at most 512, even if total input frame count
  is higher. S2-Gate 625 adds an explicit opt-in CUDA radix-select correctness
  prototype for groups above 512 positive-weight samples, but that path is not
  yet the default because it trades the local-array limit for repeated frame-axis
  scans. Current CUDA builds use a batch tile-download surface for the remaining
  default fallback when available, with a single-frame tile loop retained as a
  compatibility escape hatch. S2-Gate 623 filters this fallback to finite
  positive integration weights before download, so zero-weight quality/mask
  rejects are not replayed on host. Minimal-output runs, unsupported dispatch,
  or builds missing the required resident tile-download support can still fall
  back to the faster mean/std approximation and record the fallback reason.
- The resident CUDA hardened winsorized path is still a one-iteration,
  512-frame native prototype with separate 256-frame and 512-frame kernel
  variants. Gate609 ensures default 200-light groups use the smaller variant,
  and Gate611 replaces the percentile full-sort prototype with quickselect
  order statistics plus input-frame-order winsorized accumulation. Gate718
  moves quartile scratch for eligible compact-active groups with at most 256
  active frames into dynamic shared memory and makes that route the default
  when the device reports enough opt-in shared memory. Other 256-frame request
  shapes and the 512-frame specialization still use bounded local arrays. The larger-frame
  segmented fallback is correctness-first, not the final high-throughput CUDA
  segmented reduction. Gate607 reduces Python/native round trips in that
  fallback, Gate608 covers 260-frame groups natively, Gate623 avoids
  downloading zero-weight inactive frames in the host fallback, and Gate624
  keeps over-512 total-frame groups native when active positive-weight count is
  at most 512. Gate625 can process groups above 512 positive-weight samples on
  the GPU when `GLASS_CUDA_RADIX_SELECT_WINSORIZED=1` is set, but this is still
  an opt-in correctness prototype pending large-active-count performance
  validation. Gate626 resolves the mixed-valid/NaN radix-select parity edge by
  making the CPU winsorized baseline deterministic instead of adding a
  rejection-threshold tolerance. Gate627 adds a reusable
  `resident-winsorized-overlimit-benchmark` command and benchmark script so
  over-512 radix-select parity/performance can be measured against tiled
  CPUStackEngine, but this is still an evidence surface rather than a
  default-path promotion. Gate629 adds an opt-in
  `GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN=1` path for the default 0/1-weight case; it
  preserves output determinism on the real 200-light A/B and improves the
  measured run, but the integration-only gain is modest in a single run. Gate630
  ran repeat evidence and rejected treating mask-scan as a large kernel
  optimization: mask-scan won total elapsed time in three paired runs, but
  hardened integration and kernel-sync timings were consistently slower, so the
  total gain was attributed to surrounding runtime variance. Gate668 later
  promotes mask-scan as a narrow default admission for unit-positive 0/1 weights
  because a current-HEAD real 200-light A/B and a post-change default run both
  passed regression with zero output drift, no total-time regression, and a
  trivial one-byte-per-frame mask. `GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN=0` remains
  the diagnostic escape hatch, and invalid values such as `auto` are still
  ignored. Gate633
  removes the unconditional fallback std pass from the bounded CUDA reducer and
  computes it lazily only for IQR-degenerate pixels; real 200-light kernel-sync
  time improved slightly in both paired runs, but total runtime did not move
  materially because the gain is smaller than surrounding I/O and registration
  variance. Richer robust rejection policies, cosmetic correction, and broader
  data-shape support remain future work.
- The default native-completion calibration schedule still uses 4 lanes. Gate631
  tested 8/12/16-lane real 200-light variants and rejected default promotion:
  8-lane preserved output but did not deliver a stable native H2D/calibration
  win, while 12/16 lanes increased native calibration time in the first matrix.
  `resident_light_pipeline_profile.native_completion` now records lane-fill,
  queue-buffer, worker, wave-fill, and slot-reuse metrics so the next
  substantive improvement can target wave-fill/overlap instead of blindly
  increasing lane count. Gate632 kept the 4-lane default and changed the then
  default wave-fill mode to `single_wait`; Gate676 changed sub-millisecond
  native-completion wave-fill waits from Windows condition-variable sleeps to a
  short `micro_poll_yield` loop for requested waits up to 500 us; Gate682 then
  promoted `single_wait_250us`. Gate705 supersedes that current default with
  `multi_wait_1000us` after real 200-light validation showed much fuller
  calibration waves and no output drift. Gate706 retested the larger
  8-lane/8-wave schedule after Gate705 and rejected it again: the run preserved
  output hashes and passed mainline contracts, but
  `light_read_upload_calibrate` regressed by about `6.4%`. The
  `phase2-mainline-ab` default budget for that component is now `1.05x` so
  similar hot-component regressions cannot pass default-promotion A/B checks
  solely because total elapsed time remains inside a looser threshold. Gate707
  also tested whether disabling native-completion H2D elapsed telemetry should
  become the default. It should not: the default-enabled run passed against
  Gate705 with elapsed ratio `0.997238093861246`, while the disabled candidate
  was slower than the same-code default at `1.0361399053534472`. The opt-out
  `GLASS_RESIDENT_NATIVE_COMPLETION_H2D_TIMING=0` remains available for
  diagnostics only. This is still a scheduling/telemetry area; the remaining
  H2D/calibration and resident integration costs require larger pipeline or
  reducer work.
- S2-Gate 672 adds resident master DQ sidecars, but their scope is intentionally
  narrower than CPU/tile StackEngine master DQ. Resident sidecars mark
  non-finite output master pixels as `NO_DATA`; they do not yet encode
  per-pixel master-construction low/high rejection touches. Those rejection
  sample counts remain in resident DQ provenance. A real 200-light high-VRAM
  deep-queue candidate also showed that simply increasing prefetch depth,
  worker count, calibration batch size, and wave-fill wait can slow the light
  pipeline, so larger queues are not a default optimization strategy.
- S2-Gate 715 overlaps resident-stack, pinned-ring, and CUDA-event preparation
  with bounded reference-scout sample loading, then launches full-frame reads
  only after the samples are resident. Two real default runs were `1.84-3.33%`
  faster than the paired same-code `off` run and all six integration outputs
  remained bitwise identical. The gain is hardware/storage-window evidence,
  not a universal throughput guarantee. The handoff still covers only the first
  eligible raw-u16 FITS group; source-DQ routes requiring engine-owned reads do
  not use it, and the default 32-slot pinned ring still consumes `3.675 GiB` of
  host RAM. `--resident-native-read-handoff off` remains the rollback.
- S2-Gate 716 reuses the first native raw-u16 full-frame read for bounded
  reference samples and removes the separate FITS crop pass on the real
  single-group path. It intentionally does not select from calibrated resident
  pixels because that changes the measured reference policy. Capture currently
  requires one complete eligible light group and deferred matrix registration;
  other formats, multiple groups, explicit reference inputs, and engine-owned
  source-DQ reads fall back to the bounded FITS scout. The measured `16.60%`
  formal same-code speedup is hardware and storage-window evidence, not a
  universal guarantee. `--resident-reference-scout-source fits_crop` remains
  the rollback.
- S2-Gate 717 confirms that Windows `condition_variable::wait_for` can
  overshoot the logical 1000 us native-completion wave-fill budget. The new
  `auto`/`micro_poll` controls remove that overshoot and improve the targeted
  light stage in the measured ABBA, but they did not improve median end-to-end
  runtime and one candidate integration stage was materially slower under
  concurrent GPU load. The formal CLI/preset default remains
  `condition_variable`; high-resolution waits are bounded profiling options,
  not a claimed general acceleration. The next optimization target is the
  resident hardened integration reducer and its runtime variance.
- S2-Gate 718 substantially reduces the current 193-active reducer cost, but
  its shared specialization is deliberately hardware- and shape-gated. The
  193-active route needs `49,408` bytes of opt-in dynamic shared memory per
  block and the 256-active boundary needs `65,536` bytes; devices below those
  limits transparently retain the slower local-array kernel. Groups with more
  than 256 active frames also retain the 512-frame local specialization or the
  existing segmented fallback. The measured `18.46%` ABBA median total gain
  and `78.86%` median kernel reduction are RTX PRO 6000 evidence, not universal
  cross-GPU guarantees. `GLASS_CUDA_HARDENED_SHARED_QUARTILE=0` remains the
  explicit rollback.
- S2-Gate 719 proves that aligned Win32 no-buffering reads are compatible with
  the resident pinned-ring/scout/H2D pipeline, but the real 200-light ABBA made
  the target stage `5.22%` slower and did not materially improve total time.
  `win32_unbuffered` is therefore explicit and Windows-only; `auto` keeps the
  buffered sequential reader. The current queue still waits for a complete
  123.3 MB frame before H2D. Overlapping row-aligned chunk completion with CUDA
  decode/calibration remains unimplemented and is the next I/O architecture
  boundary.
- No full final-master equivalence with PixInsight/WBPP is claimed yet.

These limitations are capability flags, not hidden behavior. Later gates must
replace placeholders with tested implementations and checkpoint their status.
