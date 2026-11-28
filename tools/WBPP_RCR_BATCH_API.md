# Opt-in native RCR multiframe batch

`context.summarize_batch(anchor, triplets, workspace_limit_bytes, diagnostics=False)`
accepts a Python list of at most 4096 C-contiguous native float64 `(3, N)`
arrays. Each N may differ and may be zero; N must fit signed int. A positive
workspace cap is mandatory. The returned `values` is float64 `(M, 3, 4)`.
The list and arrays are retained for the whole call; sources are never mutated.
No caller or pipeline default is changed.

Eligible vectors (64 <= N <= min(8192, context.max_count)) share one existing
`kernel_batch3` launch, with one block per vector (3*M when all eligible).
The complete original kernel body, FP64 arithmetic, sorted source order,
thresholds, trimming, and serial numerical guard are unchanged. Unsupported
counts use the complete old per-frame triplet route. No samples are discarded.

`workspace` reports actual job-owned device allocation peak, allocations,
live bytes after return, and classified H2D/D2H/D2D bytes, including Thrust
scratch and descriptors. Every allocation enforces the explicit cap.
`buffer_reservation_bytes` is a conservative preflight reservation, **not**
the actual opaque Thrust peak: 119*sum(N) + 48 + 3*M*(sizeof(result)+sizeof(task)).
The caller must allow opaque Thrust temporaries above this reservation.
Failure retires owned tensor scratch. The context lock spans the complete
operation, and LUT consumer leases span kernel use and completion. Closed,
cross-job and wrong-active-GPU contexts reject before device allocation/copy.

`counts` preserves frame order. `implementations` is a nested M-by-3 list
with old API route names. With diagnostics, `robust` is nested M-by-3;
`retained_mask` is a list of `(3,N)` uint8 arrays; `sorted_source_ids` is one
packed int32 array in frame/row order (offset increments by 3*N).
Empty batches/frames yield zero summaries and old empty-route metadata.

## Root validation still required

No CUDA/native build or execution was performed in the isolated worktree.
Root must build and supply the real context and anchor to
`tools.wbpp_rcr_batch_witness.witness(context, anchor, all20_triplets, cap)`.
The witness compares summary bytes, robust states, route, retained masks,
and sorted indices against the existing triplet API, checks input immutability
and workspace accounting, and adds empty, small, count-outside-LUT, capacity,
constant, and extreme-magnitude guards. It imports no native module itself.
Run the real witness separately with a context.max_count smaller than one
actual frame count to exercise the old-cooperative out-of-LUT branch.
Root should additionally test domain mismatch, closed context, cap failure,
nonfinite rejection and cleanup, and simultaneous close behavior on CUDA.

CPU validation: `pytest tests/test_wbpp_rcr_batch_witness.py -q` passes 10 tests.
These test the witness on ragged complete vectors and inject summary, dtype,
index, route, cap, transfer-accounting, unclassified-copy and leak faults;
they do not certify native numerical accuracy. Static comparison against
fc38c483 confirms the old triplet binding/functions and entire cooperative
kernel header are unchanged; `git diff --check` passes.

## Global SS integration

The global store caller now uses two phases when its native context exposes
`summarize_batch`. Standalone, host and old per-frame entry points keep their
existing defaults. `prepare_calibrated_frame_device_gpu` completes the same
statistics, inherited IC validation/recomputation, detection, PSF fitting,
GPU morphology and GPU location/SNR scalar work. It captures the real three
vectors in a read-only contiguous float64 copy, and returns an image-free,
one-shot `DeferredSSMeasurement`. Only the three RCR summaries are deferred.

After all group frames finish LPS/CC and SS preparation, `finalize_ss_batch`
uses the first normally owned read view as a temporary accounting anchor.
It retains no additional image for RCR. The normal SA/DI cache ownership is
unchanged. Summed ragged per-triplet suggested caps include opaque Thrust
headroom and are explicitly admitted by `runtime.produce(... scratch_bytes=limit)`.
One native batch precedes the existing frame-selection barrier; each complete
SS JSON checkpoint is written after finalization. Individual zero-retained
frames become scientific failures, while async/cache/native errors abort and
propagate. Outstanding drafts cancel on failure or pipeline close, releasing
their vector and metadata ownership. The LUT context retires before selection.

Progress keeps each frame running with `waiting: group_rcr_batch` after its
preparation. Runtime stages distinguish `measure_prepare:<id>` from the one
`measurement_rcr_batch`; shared batch workspace is reported once. These stage
durations must not be summed as overlapping frame wall time. Per-frame audit
reports actual native fallback implementations without duplicating the shared
workspace charge. Scientific output field ordering and assembly match the
default API, with the new scheduling audit kept separate.

CPU validation against isolated `src` explicitly prepended: 90 tests pass
across deferred SS, store assembly, RCR ownership, device dispatch and witness
suites. This includes exact default/deferred scientific assembly and GPU-call
sequence through CPU doubles, admission, malformed caps, native errors,
per-frame/all-frame scientific failures, group barrier/order/checkpoints,
single-anchor pinning and cancellation. Native actual20 end-to-end GPU
validation and performance remain root-owned and are not certified here.
