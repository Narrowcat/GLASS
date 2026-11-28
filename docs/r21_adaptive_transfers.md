# R21 background bounded input path

Research candidate based on e417bde0. Native remains e50f5e53. Production is
unchanged. `options.adaptive_transfers` defaults to false; it is effective only
with mover enabled, independently from `adaptive_batches`.

When an upcoming bounded-readable input fits the existing device reservation
after compute headroom, the mover reserves its full device bytes and submits
the original chunk decoder/uploader to the existing prefetch pool. A whole
host plane is not required. Small transient decode buffers and native pinned
transfer slots remain bounded and charged as before. Input publication occurs
only after all chunks have been enqueued; native consumer event dependencies
remain authoritative.

No compute-thread I/O is introduced. If device headroom is unavailable, quiet
uploads are active, or the reader requires a complete host plane, the existing
RAM path remains. Direct arena-fragmentation failure refunds/retires its bytes
and falls back to staged upload/reclaim. Cancelled, never-started workers refund
their device reservation. Running workers and consumers drain on close.

This iteration does not change RAM-retention policy, save-first ordering or
scientific math. Those require separate evidence rather than mixing changes
into an input-path A/B.

430 related CPU tests passed (including background-only I/O, headroom, quiet
uploads, capacity, cancellation, source failure, discard and fragmentation).
Pilot fixed20 A/B retained all 60 binary outputs and IC/SS/selection/reference
data. Observed wall 90.410s staged vs 88.724s direct (one pair, uncontrolled
OS cache/host variation); this is only a 1.9% reduction, not a large speedup.
80/200 tests and per-source read/upload/condition-wait traces are ongoing under
`C:/claude_fp_research/r21_streamed_20261112/`. Traces label upload publication,
not an exact CUDA-completion or compute/I/O-overlap percentage.
