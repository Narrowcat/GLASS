# S8 registration cohort scheduling audit

Experimental branch `codex/registration-cohort-scheduling`, base `65350cd9`.
Design read in full from `573a34eb:docs/registration_cohort_scheduling_design.md`.
User quotes forwarded by the root: “你能不能负责依赖链部分的调度优化” and
“要不还是让codex那边写吧，我看你分析的很不错了”。 The direct task authorizes
native cross-frame threads, TLS workspace propagation, budget locking and
ordered exceptions in this isolated branch. Root owns integration and GPU runs.

## Execution and handoffs

- `GLASS_WBPP_REG_THREADS` defaults to 1 pending measurements. 0/1 executes the
  original serial function body. Invalid values fail explicitly. A build without
  `CUDA_API_PER_THREAD_DEFAULT_STREAM` always executes the original serial body.
- K is bounded by requested K, frame count and 188. The public cohort's existing
  1..64 frame validation is unchanged. One pool persists for the outer solve;
  frame i always belongs to worker i modulo K. No nested pool or pipeline overlap.
- Frame constructors remain serial on the coordinator. Before every worker
  phase, `cudaStreamSynchronize(nullptr)` completes coordinator allocation/fill,
  input-stream waits and previous batched spline writes. This is the main-to-worker
  GPU fence; a condition-variable rendezvous by itself would be insufficient.
- Each worker has the main device guard, workspace TLS scope, frame-local sort
  stats scope and prepared-stack scope. Vector allocators captured the same
  workspace at construction; the TLS Thrust temporary allocator/policy follows
  the worker scope. The worker checks the preconfigured device stack rather than
  changing a device-wide limit while another frame is running.
- Every worker task completes `cudaStreamPerThread` before reporting success or
  its caught exception. This covers initialize's transform, advance's compact
  field copies, apply's working-point write and prepare_final's copies. All owned
  tasks finish before the lowest frame-index exception escapes; pool destruction
  joins the workers before frame state destruction or serial budget retry.
- Jobs, active/converged decisions, iterations and finish results are collected
  on the main thread in the original frame order. Batched spline solve is still
  a coordinator operation. Numeric/control routines and kernel launches are
  unchanged. S5 owns precision launch dispatch in the same header.

## Workspace, retirement and reentrancy

- Workspace allocation map, live/retained/peak/admission/reuse/eviction counters
  and transfer counters share one mutex. Limit/device are immutable. Tensor job
  counters were already atomic; each tensor's publication/consumer event state
  was already locked. Workers never mutate the transfer context or Python state.
- `nullptr` is a symbolic PTDS handle, so a mutex alone is insufficient. Inactive
  exact-size reuse is partitioned by retiring host-thread identity. A foreign
  inactive block can be evicted only after its recorded retirement completes.
- A private friend-only tensor operation records the existing ready event on the
  current deallocation stream. The unpublished scratch destructor preserves that
  event instead of overwriting it on a foreign PTDS. Reuse resets the private
  marker. Published tensors, consumer leases and public mutation rules are not
  bypassed. Active data migration is permitted here only after the phase fences.
- Scratch release uses the original event waits and native free path. Retained
  charges fall only after actual free succeeds. Failed retirement remains
  charged and poisons later admission. A failed worker synchronization poisons
  the whole workspace and conservatively invalidates its owned scratch; native
  leaked/live-byte counters continue to expose an unproved CUDA shutdown.
- No normal device-wide fence was added. Existing unanchored routines can still
  use their original device synchronization. Pool eviction may wait for another
  worker's recorded event while holding the map lock: GPU completion requires no
  host allocator callback, workspace getter or other work under that lock.
- Tensor allocation/free/event code does not call the workspace allocator;
  anchor transfer counters are atomic and do not call back into the workspace.
  Thus allocation, deallocation and transfer accounting do not reacquire the
  workspace mutex. The copy-accounting macro is outside the tensor implementation.
- Cooperative sort telemetry is collected per frame and merged after pool join.
  The remaining TLS globals are worker-local. Homography temporary vectors,
  simplifier/normalizer/DDM scratch and CompactSpline buffers are locally owned;
  device `static` methods and CTA shared memory are not host/global scratch.
  The transport function is static linkage only. No global tensor registry or
  mutable numerical singleton is used by these worker methods.

## Bounded failure cleanup and resources

All GPU allocations still use the original workspace cap, including retained
blocks; native/pipeline caps are not enlarged (188 and 88,674,926,592 bytes remain
root limits). A simultaneous admission failure drains the pool before the
existing serial outer fallback. Main constructors fail before tasks start;
partially created pools stop/join their existing threads if thread construction
fails. Executor storage, frame telemetry and exceptions are O(frame count + K).
OS thread stacks and CUDA's implicit PTDS runtime overhead are bounded by K but
are not claimed as workspace scratch; actual process/GPU peaks require measurement.

Root binding audit must expose `outer_cohort_requested_threads`,
`outer_cohort_threads` and `outer_cohort_ptds` from the stats scope. Unanchored calls
currently need a root stats scope for top-level cohort audit. The binding cleanup
catch must tolerate a second retirement failure while preserving the initial
exception and reporting the poisoned workspace charges.

## CPU and compile evidence

- MSVC 14.44 C++17 executor test: 1/2/4/8/18 workers, 100 phases each; fixed frame
  affinity, worker bound, complete rendezvous, lowest-frame exception selection,
  reuse after failure, invalid executor sizes and strict environment parsing.
- Real `wbpp_measurement_workspace.cpp` linked to CPU mock tensor fence/free
  operations: 1,800 frame tasks; concurrent allocation/transfer counters, cap,
  same-thread reuse, foreign-thread eviction, release-before-uncharge and failed
  retirement poisoning. This tests host bookkeeping, not CUDA event semantics.
- Production workspace and tensor translation units compiled under MSVC with
  CUDA 13.2 headers and PTDS enabled. Registration CUDA TU compiled with CUDA 13.2,
  sm_120 and `--fmad=false` in PTDS and legacy modes. Existing header code-page,
  unused-function and device-shared initialization warnings remain.
- `git diff --check` passes. Build objects and test executables remain local under
  `.s8_checks`; no installed/native module was replaced or run.
- `DistortionState` methods and the extracted original serial orchestration are
  byte-equal to `65350cd9` after newline normalization. Serial body SHA-256:
  `a22cb3fb9c4819f8f96d3705bdbd81f9430729bb849cc80864d9fc762ae87507`.

## Pending GPU evidence (root window only)

3-frame serial/parallel replay must compare H/inverseH, all four spline models,
raw/n/score/limit per iteration, status/converged/pairs/tolerance and resource-zero
closure. The 18-frame stage must compare K=1/2/4/8/18, report actual peaks/limits
and inspect nsys frame overlap. Full R0/full20 must preserve science/final arrays
and report stage time. Defaults stay serial until this evidence selects K.
The design's estimated 3–5 seconds saved is not a measured result or promise.
