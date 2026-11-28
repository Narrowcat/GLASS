# R21 resident lease follow-up

Parent: fa56e503; native module remains e50f5e53. Research only, not deployed.

The same-session 2026-11-12 causal experiment distinguishes actual operator
computation from input readiness and persistence. Private evidence is under
`C:/claude_fp_research/r21_stage_causality_20261112`; report scripts live in
the website repository's `outputs/r21_stage_causality_20261112`.

Resident Master median (excluded warmup, three repeats): R16 4.374s, R20
original 4.365s, R21/Sn mover off 2.400s, mover on 2.988s. The latter issues
24,144 ordinary input leases and wakes mover planning roughly 23,600 times.
This confirms avoidable fixed execution overhead, despite faster Sn math.

Natural Master input/persistence path (warmup + two measured repeats): R16
10.663s, R21 mover off 8.477s, on 12.544s. A final repetition's input-lease
enter intervals total 6.43s vs 9.73s for R16 vs R21 mover on. These intervals
include actual readiness/lock waits; worker read totals overlap and cannot be
summed as wall time. Mover source reads fill a whole RAM plane before upload;
the old background loader decodes/uploads bounded chunks directly. Checkpoint
copies also share the mover. This readiness/persistence path remains to improve.

Resident final-II median: R16 5.490s, R20 5.489s, R21 mover off 5.013s and on
5.218s. Thus the earlier cross-day 4.57s vs 5.67s comparison does not establish
an intrinsic R21 integration regression. Under identical inputs/conditions,
the confirmed mover overhead here is about 0.2s, rather than the whole 1.1s.

## Change

`FrameStore.try_acquire_devices` pins an entirely resident set in one condition
scope. If any frame is absent/loading/retiring it declines immediately, without
I/O, hydration, eviction, or extra allocation. Duplicate handles share one pin;
all are unpinned and waiters notified once at operator end, including errors.

Master providers use this resident set instead of borrowing each frame for
every stripe. II uses one set per pass, including resident expanded masks.
Partially resident and block-streaming paths retain their original transport.
No mathematical kernel or scientific settings change.

Resident fixed medians: Master 2.262s (4 ordinary leases, 47 mover plans in
one measured repetition); final II 4.938s. Both retain original output hashes.
The complete fixed20 pipeline also retains all 60 original binary hashes.
Relevant CPU store/mover/lifetime/integration tests: 186 passed.

This addresses repeated resident borrowing only. It does not resolve whole-
frame source-read readiness costs or certify a new large-job end-to-end release.
The 200-frame integration/streaming acceptance is still required before promotion.
