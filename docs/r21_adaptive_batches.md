# R21 execution-batch research

User authorization: 2026-11-12. Retain or improve R20 large-job behavior and
improve small/medium workloads. The user named this version R21.

Base: bb67d09e80e6e2798f568f91e72f2b6c1dbddc8e (R20 + exact Sn rank selection).
Native: e50f5e53ea96809210110718cc3e280f432b189443425479b7fc332f5fbb3428,
unchanged. This worktree is a research candidate, not a staged release.

## First candidate

Opt-in `options.adaptive_batches=true`. Mover, persistence, deferred retirement,
last-use declarations, scientific parameters and precision remain R20. The
option defaults to false; it is not added to website production requests.

The policy reads current FrameStore non-evictable headroom, image size, frame
count and CPU availability. A complete small-job measurement cohort is allowed
only when two image populations plus conservative preparation workspace fit.
Large jobs retain R20 per-frame calibration/measurement and LN windows.

Registration uses rolling windows of at most sixteen frames. Detection, PSF
and matching have separate width priors (8/16/16 at 61.65 MP), derived from
the 2026-11-12 controlled registration microbenchmarks. Actual widths are
reduced by live input/workspace admission and complete-catalog native limits.
No frame or candidate catalog is truncated to meet capacity. Every window is
warped before preparing the next, so no all-job catalog/solve barrier is added.

These priors are not universal GPU optima. This first candidate adapts resource
fit, not online throughput learning. Runtime feedback and different hardware
profiles require separate evidence; no claim of automatic GPU saturation.

## Verification

CPU policy/lease/contract tests, then graph ownership/lifetime tests. Direct
fixed-preset full-WBPP A/B: R20 Sn vs R21, same native module and input members,
20/80/200 Lights plus 20 Bias/20 Dark/20 Flat. Use the existing one-second
NVML/GPM and host observer and phase timestamps. Verify all binary artifacts,
frame outcomes, reference and measurements. Compare memory peaks, backing I/O
and full wall time, not just operator throughput.

Prior evidence is immutable. Private outputs:
`C:/claude_fp_research/r21_20261112/`. Production and final target submission
remain unchanged. No job queue, deadline, process priority or external
scheduler is introduced.
