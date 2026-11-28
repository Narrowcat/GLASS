# Integration Model

Integration is designed as a tile-streaming accumulator. Initial CPU baseline
supports mean integration and sigma clipping on small synthetic stacks.

## Gate 11 Baseline

Gate 11 integrates registered or local-normalized frames tile by tile. It never
loads all registered lights into memory at once. For each filter group, the
engine opens the contributing FITS files with memmap, reads one tile from each
frame, integrates that small stack, and writes output tiles directly to FITS
maps.

Outputs per filter:

- master light
- weight map
- coverage map
- variance map
- low rejection map
- high rejection map

## Weighting

Supported modes:

- `none`: every valid frame contributes weight 1.
- `simple_snr`: uses the per-frame quality SNR when available, falling back to
  the frame quality weight and then to 1.
- `combined`: uses the S2-Gate 6 quality score, combining median star SNR,
  star count, FWHM penalty, eccentricity penalty, background-noise penalty, and
  saturation penalty. Tile-mode weights are normalized by their median positive
  value so the integrated master is invariant to global score scale and the
  weight map stays readable.
- `variance_aware`: uses a first-pass inverse-variance proxy from
  `noise_sigma` or `background_rms` in `frame_quality.json`, falling back to the
  frame quality weight when no noise estimate is available. Positive weights
  are median-normalized like the other non-unit modes.

In resident CUDA mode, `simple_snr` is derived from per-frame device-side
mean/std after calibration/registration and before integration. Frames excluded
or failed during registration keep weight 0.
Resident CUDA does not yet implement `combined`; it is rejected explicitly until
resident PSF-quality metrics are available.

The selected per-frame weights are recorded in `integration_results.json`.

## Rejection

Supported modes:

- `none`: weighted mean over valid coverage pixels.
- `sigma_clip`: excludes pixels outside median +/- sigma thresholds.
- `minmax`: rejects the lowest and highest valid sample per pixel when enough
  samples remain.
- `percentile`: rejects samples outside percentile bounds encoded by
  `low_sigma` and `high_sigma`.
- `mad`: uses median absolute deviation as a robust scale estimate.
- `median_sigma`: alias-style median/MAD robust sigma path.
- `winsorized_sigma`: estimates a more stable mean/std by clamping extreme
  samples for the statistics pass, then rejects original samples outside the
  derived sigma thresholds before weighted averaging.

The rejection maps count low and high outliers per output pixel.

The current CPU tile path uses median/std thresholds for rejection. The current
resident CUDA path has two high-VRAM winsorized implementations:

- `sigma_clip`: two-pass mean/std thresholds over finite, positive-weight
  resident samples.
- `winsorized_sigma` `fast_approx`: first-pass mean/std thresholds,
  winsorized mean/std re-estimation, then final rejection of original samples
  outside those thresholds.
- `winsorized_sigma` `hardened_cpu_parity`: resident CUDA median/IQR
  winsorized sigma path matching the GLASS CPU baseline for supported groups.

The resident default is `--resident-winsorized-mode auto`. Auto selects
`hardened_cpu_parity` for resident stack-dispatch groups when diagnostic
maps (`audit` or `science`) are written, the native hardened method is present,
and the group has at most 512 frames. It falls back to `fast_approx` for
`minimal` output-map runs, unsupported dispatch, missing native methods, and
larger groups. For large resident auto groups above 64 frames, GLASS applies a
coverage-preserving default `rejection_max_fraction=0.015` unless the plan or
CLI explicitly supplies a rejection guard. Explicit `hardened_cpu_parity`
remains available up to the same native prototype limit of 512 frames. The
selected mode, requested mode, rejection-guard source, resolution reason, and
runtime contract are written into integration artifacts. The fast approximation
remains available as an explicit escape hatch and is still labeled non-parity.

S2-Gate 600 adds a rejection coverage guard to the CPU baseline and resident
CUDA hardened winsorized path. `rejection_min_samples` and
`rejection_max_fraction` are part of the `IntegrationPolicy` and can be
overridden from the CLI with `--integration-rejection-min-samples` and
`--integration-rejection-max-fraction`. For each output pixel, a proposed
low/high rejection mask is applied only if the remaining valid sample count
stays at or above `rejection_min_samples` and the rejected fraction is at or
below `rejection_max_fraction`. Otherwise the pixel keeps the valid samples for
the final mean and records no low/high rejection at that pixel. This keeps
robust rejection from eroding scientifically important coverage on high-frame
resident stacks while preserving parity between CPU and CUDA hardened behavior.

S2-Gate 601 reduces resident hardened winsorized transfer and host memory
pressure by allowing native count maps to be returned as `uint16`. The master
and weight maps remain `float32`; coverage, low-rejection, and high-rejection
maps are integer sample counts and are written to FITS as signed 16-bit count
maps for 200-frame groups. The Python wrapper records
`count_map_dtype_requested` and actual `count_map_dtype` in the native timing
payload. The float32 count-map path remains available for direct API callers
and compatibility.

S2-Gate 619 adds the same output download policy to the native hardened
winsorized stack path that ordinary sigma and fused-matrix resident integration
already use. `download_mode=full` returns master, weight, coverage, and
rejection maps for audit/science output. `download_mode=master_only` returns
only the master and skips device allocation plus host download for omitted maps.
This is an output-transfer/workspace optimization only; the winsorized
percentile, guard, rejection, and accumulation formulas are unchanged.

S2-Gate 602 extends the resident DQ/count-map native consumer so it accepts
`float32`, `int16`, and `uint16` count maps without forcing compact maps back
to float32. Resident artifacts record `dq_map_count_input_dtypes`; in the
200-light hardened path this proves coverage, low-rejection, and
high-rejection maps remain `uint16` through DQ generation while geometric warp
coverage remains `float32`.

S2-Gate 603 promotes the default resident `auto` path for supported 200-frame
groups from `fast_approx` to `hardened_cpu_parity`. The same real 200-light
M38 benchmark now reaches the CPU-baseline parity winsorized implementation
without explicit `--resident-winsorized-mode` or
`--integration-rejection-max-fraction` flags. Artifacts record the implicit
base guard (`0.5`) and the effective resident auto large-stack guard (`0.015`)
so default scientific behavior remains auditable.

S2-Gate 606 adds a correctness-first fallback for resident hardened
`winsorized_sigma` groups above the native 256-frame CUDA prototype limit.
When `auto` or explicit `hardened_cpu_parity` resolves to a group too large
for the native resident kernel, GLASS records
`hardened_execution_route=cpu_stack_engine_segmented_resident_download` and
runs the CPUStackEngine median/IQR winsorized implementation on tiles
downloaded from the resident calibrated stack. This preserves CPU-baseline
parity for larger audit/science groups while leaving the high-throughput
segmented CUDA reduction as future work. The existing 200-light route remains
the native CUDA resident hardened implementation and is protected by hash
regression tests.

S2-Gate 607 improves that over-limit fallback surface by adding a native
resident batch tile download API. `ResidentCalibratedStack.download_frames_tile`
returns one `(N, tile_h, tile_w)` stack tile for a requested frame-index set, so
the segmented CPUStackEngine replay makes one resident/native call per tile
instead of one call per frame per tile when the native method is available.
Artifacts record batch availability, native availability, call counts, and
download method counts. This does not change the math or promote the fallback
to a final CUDA segmented reduction; it reduces orchestration overhead and
creates the replacement point for a future all-device segmented reducer.

S2-Gate 623 aligns that segmented CPUStackEngine replay with resident native
frame-mask semantics. Before any tile download, the fallback now filters the
resident frame list to finite positive integration weights. Zero-weight,
nonpositive, or non-finite weighted frames are not downloaded and do not enter
the CPUStackEngine rejection/combine request. Timing, DQ provenance, and metrics
record the original resident frame count, active replay frame count, skipped
inactive count, and StackEngine request frame count. A 520-frame synthetic probe
with 20 zero-weight frames verified that the fallback downloaded only the 500
active frame indices and matched the active-only CPUStackEngine result for all
output maps.

S2-Gate 624 promotes a subset of those over-limit cases back to native CUDA.
The native hardened winsorized launcher now admits by finite positive-weight
sample count: total frame groups above 512 may still use the exact CUDA path
when the final positive-weight count is between 1 and 512. Unit-positive
over-limit groups automatically use the active-index kernel for this admission
case, and non-unit groups scan the resident stack while retaining the same
positive-weight bound. The Python resident pipeline applies this as a late
promotion after registration, frame-mask, and weighting decisions are final.
Groups with more than 512 positive-weight frames still use the segmented
CPUStackEngine fallback.

S2-Gate 625 adds an opt-in native CUDA correctness prototype for groups with
more than 512 positive-weight samples. When
`GLASS_CUDA_RADIX_SELECT_WINSORIZED=1` is set, the resident hardened kernel can
select q25/median/q75 through a bitwise sortable-float radix scan instead of a
bounded thread-local sample array. The winsorized formula, rejection guard, and
final weighted mean remain the same as the GLASS CPU baseline, and artifacts
record `percentile_strategy=radix_select_order_statistics_scan`. This path is
not the default yet because it rereads the resident frame axis many times per
output pixel; it exists to validate a true over-512 device-side reduction before
later cooperative or segmented performance work.

S2-Gate 626 makes the CPU winsorized baseline deterministic for mixed-valid
tiles as well as all-valid tiles. DQ-masked or non-finite samples are filtered
before per-pixel sorting; q25/median/q75 use the same `(count - 1) * fraction`
float32 interpolation as the CUDA selectors; fallback and winsorized standard
deviation use frame-axis-valid double accumulation followed by float32 state.
The NaN-containing radix-select stress probe now matches CPU exactly for
master, weight, coverage, and low/high rejection maps without adding any
threshold tolerance.

S2-Gate 627 adds a reusable over-limit benchmark surface for that opt-in
radix-select path. `glass resident-winsorized-overlimit-benchmark` creates a
deterministic synthetic group above the 512-frame bounded kernel limit, times
the tiled CPUStackEngine `winsorized_sigma` baseline, temporarily enables
`GLASS_CUDA_RADIX_SELECT_WINSORIZED=1`, and records CUDA upload/integration
time plus five-map parity statistics. The benchmark does not change default
resident admission. Its first 545-frame validation matched CPUStackEngine
exactly for master, weight, coverage, and rejection maps and measured
`2.035x` CUDA integration speedup excluding upload on a 32 x 32 synthetic
case.

S2-Gate 608 raises the native exact hardened CUDA capacity from 256 to 512
frames. The native kernel now stores and sorts up to 512 valid samples per
pixel before applying the same median/IQR winsorized formula, so 260-frame
groups run through `native_cuda_resident_stack` instead of the segmented host
fallback. A 260-light synthetic validation produced zero pixel differences
against the Gate607 CPUStackEngine fallback while reducing hardened integration
time from `0.009082899894565344 s` to `0.00396340002771467 s`. Groups above
512 frames still use the segmented CPUStackEngine fallback until a scalable
device-side segmented/selection reducer is implemented.

S2-Gate 609 keeps that 512-frame capacity but avoids forcing smaller default
groups through the larger local-array kernel. The native launcher now selects a
`small_256` hardened kernel for frame counts at or below 256 and a `large_512`
kernel for frame counts from 257 through 512. The formula, rejection guard, and
output maps are unchanged; timing payloads record
`native_kernel_frame_capacity` and `native_kernel_capacity_selector`. The real
200-light default route uses `small_256` and preserved SHA256-identical outputs
against Gate608 while reducing native hardened integration from
`3.8001173000084236 s` to `3.7481071000220254 s`. The 260-light synthetic
validation uses `large_512` and stayed SHA256-identical to Gate608.

S2-Gate 610 adds optional native timing decomposition for the hardened resident
integration wrapper. When the native extension supports the `profile` argument,
`hardened_winsorized_timing_s.native_profile` records allocation, weight upload,
kernel+sync, D2H download, free time, downloaded array count, and downloaded
bytes. The real 200-light profiled run preserved SHA256-identical outputs
against Gate609 and measured `kernel_sync_s=3.6350664`,
`download_s=0.1124195`, and `downloaded_bytes=863116800` inside a
`3.752243599970825 s` hardened integration. This makes the next integration
optimization target explicit: the median/IQR hardened kernel itself dominates;
output-map download is not the main bottleneck on the current audit-map route.

S2-Gate 611 replaces the per-pixel full insertion sort used only for native
hardened percentiles with device-side quickselect order statistics. The CUDA
kernel still computes exact linear-interpolated median, q25, and q75 for the
bounded 256/512-frame resident groups, but it no longer relies on the local
sample array being sorted for later statistics. After the percentile pass,
winsorized mean/std are computed by rereading resident samples in input frame
axis order, matching the GLASS CPU baseline's `np.clip(data, ...).mean(axis=0)`
semantics. Timing profiles record
`percentile_strategy=quickselect_order_statistics` and
`winsorized_accumulation_order=frame_axis_input_order`. The real 200-light
default run reduced hardened native integration to `3.4022495999233797 s`
with `kernel_sync_s=3.2809923`, while passing pipeline and resident result
contracts. Compared with the Gate610 sorted-local-array profile, output
changes were limited to 41 of 61,651,200 master pixels
(`6.650316619952247e-07`, RMS `0.0006160635903431593`) and similarly sparse
integer count-map boundary changes. The 260-light synthetic validation stayed
bit-identical to Gate609.

S2-Gate 620 keeps the Gate611 formula and frame-axis accumulation order but
changes the native percentile scheduler from separate full-range q25/median/q75
quickselect calls to an ascending unique-rank quartile selector. Duplicate ranks
from small frame counts and integer percentile positions are selected once, and
each later quickselect starts after the previously selected order statistic.
Profiles record
`percentile_strategy=ascending_unique_quartile_quickselect_order_statistics`.

S2-Gate 621 adds a guarded unit/zero-weight active-index probe for the native
resident hardened winsorized kernel. When
`GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX=1` is set and all positive finite weights
are exactly `1.0`, the wrapper uploads the active frame indices and the kernel
can traverse only those frames. The path preserves the same median/IQR
winsorized formula and frame-axis accumulation semantics, but the real 200-light
benchmark showed it slower than the Gate620 default on the current GPU. It is
therefore disabled by default. Default profiles now record
`unit_positive_weights_detected`, `unit_positive_weights_fast_path`,
`unit_positive_active_frame_count`, and `sample_reuse_strategy`; normal runs
keep `unit_positive_weights_fast_path=false` unless the experiment is explicitly
enabled.

S2-Gate 622 adds a second guarded unit/zero-weight probe,
`GLASS_CUDA_UNIT_WEIGHT_LOCAL_REUSE=1`, that stores an additional frame-order
local sample copy per output pixel and reuses it for the winsorized
mean/variance, rejection-count, and final-mean passes. The route preserves the
same median/IQR formula and frame-axis accumulation order, and real 200-light
regression passed correctness contracts, but it was slower than the default:
native `kernel_sync_s` increased from `3.1234866` to `3.7804679`. This records a
negative design result: duplicating per-thread sample arrays increases local
memory pressure enough to outweigh fewer global stack rereads on the current
200-light RTX PRO 6000 benchmark. The route remains opt-in only, and future
hardened reducer work should avoid larger per-thread local arrays.

S2-Gate 629 adds a third guarded unit/zero-weight probe,
`GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN=1`. When all positive finite integration
weights are exactly `1.0`, the wrapper uploads a one-byte-per-frame positive
weight mask and the hardened kernel keeps the original frame-axis scan order
while skipping inactive frames through that mask. Unlike the active-index probe,
this keeps frame numbering and accumulation order identical to the generic
weighted scan; unlike local reuse, it does not add another per-thread sample
array. The route preserves the same median/IQR winsorized formula, count-map
semantics, and DQ inputs. On the real 200-light Gate629 A/B run, the path
recorded `sample_reuse_strategy=frame_mask_global_reread_unit_positive_weights`,
`unit_positive_weight_mask_bytes=200`, and `unit_positive_weight_frame_count=193`.
It passed resident determinism and contract checks against Gate628 default
output with zero artifact or numerical drift, reduced total run timing from
`11.385932999895886 s` to `10.765879800193943 s`, and reduced the resident
hardened integration substage from `3.386920899967663 s` to
`3.3294103000080213 s`. Because the integration-only gain is modest and a
single real run still contains I/O and warp timing variation, this path remains
explicitly opt-in pending repeated-run promotion evidence.

S2-Gate 630 repeat-tested that promotion question on the real 200-light
benchmark with three default/mask-scan pairs. Mask-scan won total elapsed time
in all three pairs, but it lost the actual hardened integration and kernel-sync
measurements in all three pairs: `hardened_total_mean_ratio=1.0079091197710124`
and `native_kernel_sync_mean_ratio=1.0063806007728684`. The total-time win was
therefore attributed to surrounding I/O/runtime variance, not to a stable
reducer improvement. Gate630 keeps mask-scan opt-in and hardens the environment
flag parser: `GLASS_CUDA_UNIT_WEIGHT_MASK_SCAN` now enables the path only for
explicit true values (`1`, `true`, `yes`, or `on`). Values such as `auto` are
recorded as `unit_positive_weight_mask_reason=ignored_unrecognized_env_value`
and use the default `global_reread_weighted_samples` strategy.

S2-Gate 668 promotes the same frame-mask scan as the default native admission
for unit-positive 0/1 resident weights after a current-HEAD real 200-light A/B
and a post-change default validation both passed resident regression gates with
zero output drift. This is not a claim that Gate630's rejected kernel-speed
hypothesis became true; rather, the branch is now admitted because it is
low-risk, auditable, uses only one byte per input frame, avoids repeated
per-pixel float-weight checks in the dominant default case, and preserved or
slightly improved current total/runtime measurements. When the environment
variable is unset, matching groups record
`unit_positive_weight_mask_reason=default_unit_positive_weight_mask_scan`,
`unit_positive_weight_mask_policy_source=default_unit_positive_weight_mask_scan`,
and `sample_reuse_strategy=frame_mask_global_reread_unit_positive_weights`.
Explicit false values still restore `global_reread_weighted_samples`, explicit
true values record `environment_enabled`, and unrecognized values such as
`auto` remain disabled.

S2-Gate 704 supersedes that default for the common unit-positive case where
only a strict subset of the resident frame axis has positive weight. When all
finite positive weights are exactly `1.0`, at least one frame is inactive, and
no explicit unit-positive reuse environment branch is requested, the native
wrapper now uploads compact active frame indices and selects
`sample_reuse_strategy=active_index_global_reread_unit_positive_weights` by
default. The active-index list is built in original frame order, so the median
and IQR winsorized formula, rejection guard, active sample ordering, DQ inputs,
and count-map semantics stay equivalent to the prior unit-positive mask scan.
Explicit `GLASS_CUDA_UNIT_WEIGHT_ACTIVE_INDEX=0` disables this default and
restores the frame-mask default; explicit mask/selected/index probe variables
keep precedence. Profiles record
`unit_positive_active_index_default_enabled`,
`unit_positive_active_index_env_present`,
`unit_positive_active_index_env_enabled`, and
`unit_positive_active_index_reason`. On the real 200-light validation this
changed the default profile from
`frame_mask_global_reread_unit_positive_weights` to
`active_index_global_reread_unit_positive_weights`, kept `193` active frames
and `7` masked frames, preserved zero deterministic output drift versus
Gate703, and reduced resident integration from `3.2807693999493495 s` to
`2.6184026999399066 s`.

S2-Gate 675 adds a unit-positive output-map optimization to the resident
hardened winsorized `uint16` count-map path. For `integration-weighting none`
groups with unit-positive `0/1` weights and full audit maps, the final
`weight_map` is mathematically identical to `coverage_map.astype(float32)`.
The native path therefore skips materializing the device `float32` weight map
and synthesizes the Python-returned host `weight_map` from the downloaded
`uint16` coverage map. Profiles record
`unit_positive_weight_map_from_coverage=true`,
`weight_map_device_materialized=false`, and
`weight_map_download_source=coverage_map_uint16_host_expand`. In this case,
`returned_arrays=5` while `downloaded_arrays=4`: returned arrays count the
Python result surface, and downloaded arrays/bytes count true D2H traffic.
Non-unit weights, `float32` count maps, and reduced download modes retain the
device weight-map route.

S2-Gate 677 removes the matching unused input-weight upload for the same
default unit-positive resident integration family. When the selected native
kernel is the unit-positive active-index or unit-positive mask-scan
specialization, it does not read the float32 `weights` array, so the wrapper now
skips allocating and uploading that device buffer. Profiles record
`native_weight_buffer_required`, `native_weight_buffer_device_materialized`,
`native_weight_buffer_upload_skipped`, and
`native_weight_buffer_uploaded_bytes`. Radix-select, local-reuse, generic
weighted scans, non-unit weights, and explicitly disabled mask-scan routes keep
the device weight buffer because those kernels do read per-frame weights.

S2-Gate 678 adds an explicitly guarded selected-buffer reuse probe,
`GLASS_CUDA_UNIT_WEIGHT_SELECTED_REUSE=1`, for the same unit-positive mask-scan
family. The kernel reuses the existing per-thread sample buffer after quartile
selection instead of duplicating a second frame-order buffer or rereading the
resident stack for every later winsorized pass. This reduces local-memory
pressure relative to the Gate622 ordered local-reuse experiment, but it also
changes the later floating-point accumulation order because the selected sample
buffer has been partitioned by quickselect. The real 200-light A/B recorded
`sample_reuse_strategy=selected_buffer_reuse_unit_positive_weights` and passed
the Phase 2 mainline audit, but it was slower than the default
`frame_mask_global_reread_unit_positive_weights` path: resident integration
`3.4472310000564903 s` versus `3.3610659999540076 s`, native kernel sync
`3.3259804 s` versus `3.2432453 s`. The default-vs-candidate regression gate
failed `resident_determinism_passed`; the coverage-masked master compare still
showed only tiny numerical drift (`rms_diff=0.000560800848695079`,
`relative_rms_diff=1.7645079997153338e-06`, p99 absolute difference
`3.814697265625e-05`). The route remains opt-in only and is not a promotion
candidate unless a future reducer redesign restores deterministic/default-order
outputs and wins real timing.

S2-Gate 679 records the resident hardened reducer launch shape as an audit
contract and closes the block-size tuning question for the current real
200-light workload. Native profiles now include
`hardened_kernel_threads_per_block=256` in both count-map branches. Real
candidate runs with 128-thread and 512-thread launch shapes produced bitwise
identical master, weight, coverage, low-rejection, high-rejection, and DQ maps
against the 256-thread default, but both were slower: 128 threads recorded
resident integration `3.5057293999707326 s` and native kernel sync
`3.3859033 s`; 512 threads recorded resident integration
`3.4998344000196084 s` and native kernel sync `3.3783218 s`. The fresh
256-thread control recorded resident integration `3.3787344000302255 s` and
native kernel sync `3.2560789 s`; the final profiled 256-thread default
recorded resident integration `3.3770098999375477 s` and native kernel sync
`3.2540928 s`. This is another negative optimization result: future work
should not spend more gates on simple block-size tuning. The next substantive
integration optimization should be a deterministic cooperative/segmented
reducer redesign or a return to H2D/read/calibration overlap.

S2-Gate 680 adds an explicit resident native-completion raw FITS pinned-host
ring control: `--resident-native-completion-queue-buffer-frames`. The default
behavior remains the established safe base,
`max(prefetch_frames, calibration_batch_frames, calibration_streams*2)`, which
is 32 frames for the current throughput-v4 native-completion preset. Explicit
requests can enlarge the planned raw-buffer ring, and resident artifacts record
the policy source, base frames, requested frames, planned frames, actual native
clamped frame count, and estimated/effective pinned raw bytes. On the real
200-light benchmark, a 64-frame raw ring passed the Phase 2 mainline audit and
regression gate with no output drift, but it was slower than the 32-frame
default: total elapsed `12.695490699843504 s` versus
`12.245715199969709 s`, and `light_read_upload_calibrate`
`4.130420900066383 s` versus `3.391568800085224 s`. The control surface remains
available for high-memory A/B runs, but 64 frames is not promoted as the
default on this workstation.

S2-Gate 681 connects `--ram-budget-gb` to the same native-completion raw-ring
policy. When no explicit queue-buffer frame count is supplied, resident CUDA
may reserve up to 25% of the RAM budget for raw pinned-host FITS completion
buffers, capped by the light-frame count and never below the existing safe
base. The policy is recorded as `ram_budget_auto` with a budget reason and the
raw frame byte model in resident artifacts and
`resident_light_pipeline_profile.native_completion`. A real 200-light
`--ram-budget-gb 24` run expanded the raw ring from 32 to 52 frames and used
about `6411724800` bytes of pinned raw staging. It passed Phase 2 mainline and
regression gates against the Gate680 32-frame default, and all six integration
FITS outputs were bitwise identical. Runtime compare still selected the
32-frame default, so this remains a budget-aware execution option rather than a
default promotion.

S2-Gate 682 promotes the resident native-completion wave-fill default for the
`throughput-v4-native-completion` preset from `single_wait_25us` to
`single_wait_250us`. The underlying scheduler and CUDA calibration kernels are
unchanged; Gate676 already made short waits use micro-poll/yield instead of a
coarse condition-variable sleep. The promoted default packs more completed raw
reads into each consumer wave on the real 200-light route: the 25us baseline
recorded `183` waves, `17` multi-frame waves, and `max_wave_frames=2`; the
250us default recorded `157` waves, `40` multi-frame waves, and
`max_wave_frames=3`. The promoted run passed mainline and regression gates,
was bitwise identical across all six integration FITS outputs, and improved
total elapsed time from `12.245715199969709 s` to `11.735124099999666 s`.

S2-Gate 705 promotes the same preset again after Gate704 made the resident
light read/upload/calibrate component the largest remaining default-stage
component. The new default is
`resident_native_completion_wave_fill_mode=multi_wait` with
`resident_native_completion_wave_fill_us=1000`. This reuses the existing native
completion queue and CUDA calibration kernels, but lets the consumer repeatedly
wait for nearby raw-read completions until a calibration wave is full or the
timeout expires. The real 200-light promoted default raised lane fill from
`0.3472222222222222` to `0.9090909090909091`, reduced consumer waves from
`144` to `55`, preserved zero deterministic output drift versus Gate704, and
reduced `light_read_upload_calibrate` from `3.101156600052491 s` to
`2.982370199984871 s`. Explicit CLI overrides can still restore
`single_wait` and the previous `250us` wait for A/B or hardware-specific
fallbacks.

S2-Gate 707 makes native-completion H2D elapsed-time collection an explicit
resident policy while keeping detailed collection enabled by default. The
environment variable `GLASS_RESIDENT_NATIVE_COMPLETION_H2D_TIMING=0` disables
only the `cudaEventElapsedTime` sampling used for telemetry; the completion
events still gate pinned-buffer reuse safety. The real 200-light default run at
`C:\glass_runs\phase2_s2_gate707_h2d_timing_policy\runs_20260626_130000\default_h2d_timing_enabled`
passed mainline and regression checks against Gate705 with elapsed ratio
`0.997238093861246` and zero tracked-map hash mismatches. The same-code
disabled candidate was slower than that default, with elapsed ratio
`1.0361399053534472` and `light_read_upload_calibrate` ratio
`1.0442728643296937`, so disabled collection remains a diagnostic opt-out
rather than a default optimization.

S2-Gate 683 changes the Windows native raw-FITS read helper used by the
resident native-completion calibration path from portable `std::ifstream` to
`CreateFileW` with `FILE_FLAG_SEQUENTIAL_SCAN`, while keeping the portable
`std::ifstream` fallback for non-Windows builds. Runtime artifacts now record
`native_path_calibration_read_backend`, and the resident light pipeline profile
records `native_completion.read_backend`. The real 200-light validation run
`C:\glass_runs\phase2_s2_gate683_win32_sequential_read\runs_20260626_193000\win32_seq_default`
reported `win32_sequential_scan`, passed mainline and regression gates against
Gate682, and produced bitwise-identical master, weight, coverage, low-rejection,
high-rejection, and DQ FITS outputs. Gate682 remains the timing baseline:
Gate683 completed in `11.860965099884197 s` versus Gate682
`11.735124099999666 s`, elapsed ratio `1.0107234485815566`.

S2-Gate 684 formalizes native raw-FITS read backend selection for resident
native calibration. `--resident-native-read-backend` accepts `auto`,
`std_ifstream`, or `win32_sequential_scan`; the default throughput-v4 preset
records `auto`, and `auto` resolves to `std_ifstream`. The Windows sequential
reader remains an explicit A/B backend. The real 200-light warm default run
`C:\glass_runs\phase2_s2_gate684_native_read_backend_policy\runs_20260626_211500\default_auto_std_warm`
reported `native_path_calibration_read_backend_policy=auto` and
`native_path_calibration_read_backend=std_ifstream`, passed mainline and
regression gates against Gate682, and produced bitwise-identical master,
weight, coverage, low-rejection, high-rejection, and DQ FITS outputs. Runtime
compare selected Gate684 at `11.66652269999031 s` versus Gate682
`11.735124099999666 s`, elapsed ratio `0.9941541819732985`.

S2-Gate 685 clarifies resident native-completion read-overlap semantics for
integration benchmarks. The default native completion path performs raw FITS
payload reads inside the native completion queue, so the legacy prefetch
`worker_*` fields remain zero even though native worker read time is present in
`native_path_calibration_total_s`. Resident artifacts now expose `read_supply_*`
fields that describe the effective light-frame supply model, including
`read_supply_model=native_completion_calibration`,
`read_supply_worker_cumulative_s`, `read_supply_file_read_cumulative_s`,
`read_supply_consumer_wait_wall_s`, `read_supply_overlap_saved_s`, and
`read_supply_worker_to_wall_ratio`. The real 200-light Gate685 run produced
byte-identical master, weight, coverage, low-rejection, high-rejection, and DQ
maps versus Gate684; this is telemetry hardening only, not a change to
calibration or integration math.

S2-Gate 686 adds an exact early-disallow optimization to the resident hardened
winsorized CUDA rejection-counting pass. The existing coverage guard allows
rejection only when remaining samples stay above `rejection_min_samples` and
the rejected fraction stays at or below `rejection_max_fraction`. The CUDA
kernel now stops counting candidate low/high rejections as soon as the partial
count has already violated one of those conditions; final accumulation then
uses the same no-rejection path that a full count would have selected. Native
profiles record `rejection_guard_early_disallow_enabled=true` and the guard
model. The real 200-light Gate686 run produced byte-identical master, weight,
coverage, low-rejection, high-rejection, and DQ maps versus Gate685 while
reducing resident integration from `3.3138477000175044 s` to
`3.2561724999686703 s` in the recorded run.

S2-Gate 687 refines the same guarded path by splitting final accumulation after
`allow_rejection` is known. When the guard disables rejection, the resident
hardened CUDA kernel now accumulates all finite valid samples without per-sample
low/high threshold checks. When rejection is allowed, the kernel runs the same
threshold tests as before without the redundant runtime `allow_rejection`
condition. Native profiles record
`rejection_guard_no_reject_accumulation_branch_enabled=true` and
`rejection_guard_no_reject_accumulation_model=
skip_threshold_checks_when_rejection_guard_disallows_or_no_candidates`. The real
200-light Gate687 run produced byte-identical master, weight, coverage,
low-rejection, high-rejection, and DQ maps versus Gate686 while reducing
resident integration from `3.2561724999686703 s` to `3.234628599951975 s` in the
recorded run.

S2-Gate 694 extends this no-reject branch by accumulating the first-pass
frame-axis sum, weight sum, and coverage while samples are initially collected.
If `allow_rejection=false`, the native hardened kernel reuses those first-pass
totals instead of rereading the resident stack for the final no-reject
accumulation. The default unit-positive mask-scan route preserves the original
frame-axis accumulation order, and selected-buffer reuse remains excluded from
the fast path. Native profiles record
`no_rejection_initial_accumulation_fast_path_enabled=true` and
`no_rejection_initial_accumulation_model=
reuse_first_frame_axis_sum_when_rejection_is_not_allowed`. The 200-light
Gate694 A/B produced byte-identical master and map outputs versus Gate693, but
resident integration stayed effectively flat (`3.2597308000549674 s` to
`3.261199799948372 s`), so this is evidence that the next large integration
win must reduce the repeated winsorized statistics/order-statistic work rather
than only the final no-reject accumulation reread.

S2-Gate 695 tests one such order-statistic reuse idea as an opt-in diagnostic
path, `GLASS_CUDA_UNIT_WEIGHT_INDEX_SELECT_REUSE=1`. In that branch, quartile
quickselect mutates an `unsigned short` index scratch array instead of the
sample `values[]` array, leaving samples in their original frame-axis order for
the later winsor mean, winsor variance, reject count, and final accumulation
passes. Profiles record
`percentile_strategy=indexed_quartile_quickselect_preserve_frame_axis_samples`
and `sample_reuse_strategy=
index_select_original_order_reuse_unit_positive_weights`. The branch is
scientifically valid on the focused CUDA/CPU parity test and produced
byte-identical 200-light output maps, but the real 200-light A/B rejected it:
resident integration regressed from `3.261199799948372 s` to
`4.369750200072303 s`, with kernel sync rising from `3.140564 s` to
`4.2502007 s`. It remains opt-in only. The default remains
`frame_mask_global_reread_unit_positive_weights` and was revalidated against
Gate694 with zero output-map hash mismatches.

S2-Gate 688 makes resident DQ/count-map sample accounting a hard integration
contract. Any resident CUDA integration output that writes DQ, coverage,
low-rejection, or high-rejection surfaces must include
`dq_provenance_summary.sample_accounting_closure` with explicit input total,
input-valid, input-invalid, rejected, and final-valid sample fields. Master-only
resident outputs that intentionally skip DQ/count-map surfaces are the only
resident integration outputs allowed to omit the closure.

S2-Gate 689 adds a resident matrix-warp identity bypass before native batch
warp dispatch. Exact identity 3x3 matrices keep their resident calibrated frame
unchanged and are reported as `identity_bypass`; non-identity transforms still
use the same native matrix warp or fallback path. The existing full-coverage
accumulator accounts for bypassed positive-weight frames as unwarped frames,
preserving DQ/coverage semantics. The first real 200-light validation did not
contain identity moving warps, so it is an output-parity and compatibility gate
rather than a measured speedup gate.

S2-Gate 669 changes the portable CPU/tile integration sink from full-result
serialization to streaming output. The stage still calls `CPUStackEngine` for
the combine/rejection math, but it now wraps each global output tile in
tile-local `ImageSource` views, runs StackEngine on that tile, writes FITS map
tiles immediately, and aggregates DQ provenance across all tiles. Integration
artifacts record `execution_path=stack_engine_streaming_tile_sink`,
`full_output_arrays_materialized=false`, per-tile contract counts, and a
`stack_engine_streaming_result_contract` that is compatible with the older
`stack_engine_result_contract`. This gate does not change resident CUDA math or
the high-VRAM 200-light default path; it closes the CPU/tile StackEngine
memory-model gap and keeps disabled optional maps such as variance from being
treated as missing requested outputs.

## Windows Auto Read Policy

S2-Gate 712 promotes the Windows resident native-read `auto` policy to
`win32_sequential_scan`; non-Windows `auto` continues to use
`std_ifstream`. Explicit backend selections remain available. The promotion is
based on repeated real 200-light cold/contended and warm probes and preserves
bitwise-identical master, weight, coverage, rejection, and DQ outputs. It does
not change H2D layout, GPU decode, calibration arithmetic, or any downstream
StackEngine policy.

## Reference-Scout Native Read Handoff

S2-Gate 714 lets the default throughput-v4 route start the first eligible
native completion read queue after bounded scout samples are loaded, then hand
the same resident stack and queue to calibration. The resident engine verifies
filter, shape, full frame-ID order, and the contiguous first master selection
before consuming it. It retains the older engine-local prestart path whenever
handoff is disabled or ineligible.

The handoff changes scheduling and ownership only. Raw-u16 decode, dark/bias
semantics, flat-floor handling, H2D/calibration kernels, frame admission,
registration, warp, LN, rejection, DQ maps, and integration accumulation are
unchanged. Real 200-light control/default outputs were SHA256-identical across
all six integration FITS surfaces. The paired default reduced
`resident_light_read_upload_calibrate` by about `5.4%`, but total elapsed time
was about `3.5%` slower because queue preparation remains serial and external
storage timings varied. The feature therefore carries an explicit `off`
rollback and does not yet establish an end-to-end acceleration claim.

S2-Gate 715 removes that serial preparation boundary. The native stack exposes
separate prepare and start calls: prepare allocates the pinned ring and CUDA
events but creates no worker and submits no raw-FITS read. GLASS runs prepare in
parallel with the bounded scout sample load, then starts the readers before the
catalog passes. The original begin API remains a compatible prepare-plus-start
operation for engine-local callers.

In the paired real 200-light validation, `off` took
`26.67929999984335 s`; two default runs took `25.791903800098225 s` and
`26.189354600152 s`. The formal repeat candidate passed mainline and regression
gates at ratio `0.9816357475760523`, reduced read/upload/calibrate from
`11.011086900020018 s` to `9.74726960004773 s`, and produced the same six FITS
hashes as the control and Gate714. This is a scheduling result only; no
calibration, registration, LN, rejection, DQ, or integration formula changed.

S2-Gate 716 removes the remaining separate scout disk pass. During native
completion calibration, requested raw reference samples are copied from the
pinned buffer before its H2D-reuse event can release that slot. The bounded
sample batch is removed from native timing before JSON serialization, passed to
the established reference scorer, and then released. Calibration continues to
populate the same resident float32 stack and integration consumes that stack
unchanged.

On the same-code real 200-light A/B, explicit FITS-crop control took
`24.81289180042222 s`. The conservative default repeat took
`20.694296399946325 s`, ratio `0.8340138894892608`, while the two native-capture
runs had a median of `19.175347000011243 s`. The formal repeat's
read/upload/calibrate component (`10.482815399998799 s`) was effectively equal
to control (`10.488057899987325 s`); the structural gain came from replacing
the `4.511748400051147 s` scout stage with `0.8833032000111416 s` of capture
preparation. All six output hashes, registration/DQ frame accounting, and
StackEngine contracts remained unchanged.

S2-Gate 717 makes the native completion wave-fill wait primitive explicit:
`condition_variable` preserves the established OS wait, `auto` selects a
bounded high-resolution yield loop for short waits, and `micro_poll` requests
that loop directly. High-resolution waits are deadline-bounded, release the
queue mutex while yielding, and reject explicit durations above 1000 us.
Artifacts record requested/effective strategy, platform auto threshold,
logical wait budget, measured wait time, and overshoot.

The real 200-light same-code ABBA showed why this remains an experiment rather
than a default. Median wave-fill wait fell from `1.2810943 s` to
`0.1971233 s`, median overshoot fell from `1.0995943 s` to zero, and median
light read/upload/calibrate improved from `10.6969691 s` to `9.5478330 s`.
Median total elapsed nevertheless changed from `19.0762239 s` to
`19.3095477 s` (`1.0122311x`), with the candidate winning one adjacent pair
and losing the reverse pair while integration timing varied. The CLI and
throughput-v4 preset therefore keep `condition_variable` as the validated
default; `auto` and `micro_poll` are explicit profiling controls.

## Shared Quartile Scratch

S2-Gate 718 removes the 256-frame active-index kernel's large per-thread local
quartile array on devices that can admit the replacement safely. A 64-thread
block allocates dynamic shared memory in sample-major order:

```text
shared[sample_index * block_threads + thread_index]
```

Each thread still owns one output pixel and performs the exact same unique-rank
quickselect and percentile interpolation as the local-array kernel. Sample
collection and every subsequent reread remain in input-frame order, so
Winsorized mean/variance, rejection thresholds, guard decisions, accepted
sample accumulation, count maps, and floating-point operation order are
unchanged. This is a storage and launch-layout change, not a new rejection
algorithm.

The shared specialization is the default only when the existing unit-positive
path has compact active indices, the active count is at most 256, radix/local
reuse experiments are inactive, and the current device reports enough opt-in
dynamic shared memory. The 193-active real path uses `49,408` bytes per block.
`GLASS_CUDA_HARDENED_SHARED_QUARTILE=0` forces the prior local-array route;
unsupported devices and request shapes fall back automatically and record the
reason in `native_profile`.

CUDA 13.2 resource inspection reports zero per-thread stack for the shared
specializations versus 1072 bytes for the local 256-frame specializations.
Real 200-light ABBA reduced median native kernel time from `3.7214026 s` to
`0.78684425 s`, while all six integration FITS outputs remained SHA256
identical. The promoted no-flag run records selector
`small_256_shared_quartile`, policy source `default_enabled`, 64 threads, and
the actual requested/device shared-memory limits.

## Win32 Unbuffered Read Probe

S2-Gate 719 adds `win32_unbuffered` as an explicit resident native-read
backend. It opens each FITS file with `FILE_FLAG_NO_BUFFERING` and
`FILE_FLAG_SEQUENTIAL_SCAN`, reads a 4096-byte-aligned storage span directly
into a CUDA-pinned ring slot, and retains the logical FITS payload offset for
reference-scout decoding and H2D. The slot is sized for the largest aligned
span in the group. The existing buffered `win32_sequential_scan` path and the
Windows `auto` mapping are unchanged.

Native telemetry distinguishes `native_path_read_bytes` from
`native_path_storage_read_bytes` and `native_path_storage_request_bytes` and
records alignment, payload-offset bounds, padding, and pinned bytes per slot.
On the real 200-light dataset, the aligned route issued only 716,800 bytes
above the 24,660,480,000-byte logical payload and produced all six integration
outputs bitwise identically. It nevertheless increased the target-stage median
from `10.96743045 s` to `11.54045255 s`; total median ratio was `0.9903558`.
The candidate therefore remains diagnostic-only. The next I/O design target is
row-aligned chunk completion with concurrent read, H2D, decode, and calibration,
not another whole-frame reader or queue-size sweep.

## CUDA Scope

CUDA currently provides `integrate_accumulate_mean_tile_f32`, resident weighted
mean integration, resident mean/std sigma clipping, resident mean/std
winsorized clipping, and a bounded native resident median/IQR hardened
winsorized path with 256-frame and 512-frame native kernel variants using
quickselect percentiles plus input-frame-order winsorized statistics. The
tile-streaming CPU path remains the portable scientific baseline, while the
resident path is the high-VRAM performance path for the 200-light comparison
dataset. Groups above 512 total frames can remain native only when their final
positive-weight sample count is at most 512; larger active groups use the
segmented CPUStackEngine resident-tile fallback, now preferably through the
batch tile-download surface, until the dedicated CUDA segmented reduction is
implemented.

## Variance Map

S2-Gate 9 makes the tile-mode variance map a formal integration artifact. The
StackEngine computes a weighted population variance for `mean` and
`weighted_mean` combines:

```text
variance = sum(w_i * (x_i - master)^2) / sum(w_i)
```

Invalid, rejected, or zero-weight samples do not contribute. Median and sum
combines continue to report an unweighted finite-sample variance diagnostic.
The CUDA streaming fast path for rejection-free tile integration writes the
same population-variance map by accumulating `sum(w*x^2)` alongside `sum(w*x)`.

## Artifact

`integration_results.json` records source stage, combine mode, weighting,
rejection mode, sigma thresholds, rejection coverage guard, per-frame weights,
variance-map enablement, and all output map paths.
