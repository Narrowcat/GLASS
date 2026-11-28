# R21 rolling measurement / current-operator input candidate

Base: 54fe422f; native unchanged (e50f5e53). Isolated research, not installed.

Two changes are separated by execution flags for causal testing:

* `adaptive_transfers=true` now also names the actual Master group to the
  mover when its input bytes plus operator workspace/outputs fit the same
  accounting domain. The former eight-frame lookahead did not describe an
  operator consuming all twenty inputs. Recorded first-group traces showed
  frames 9..20 starting serially on demand despite available capacity. No
  whole-job preloading barrier or additional GPU allocation is introduced.
* `rolling_measurements=true` under `adaptive_batches=true` enables bounded
  IC/SS windows for nonresident large populations. Their size is capacity-
  estimated (normally eight at the current 61.65 MP / 77 GiB domain), and
  preparation/PSF retain actual per-operator workspace admission/shrinkage.

Small resident populations keep their prior complete cohorts. Capacity-one
and missing-metadata cases keep the per-frame route. Calibration-only windows
release their temporary reader versions and calibrated ownership after IC;
queued checkpoints retain their existing save pins. Other windows advance
CC/SS as dependencies become available. No global all-frame compute barrier
is added, except the existing algorithmic LPS/RCR/selection dependencies.

SS deferred scalar finalization still receives the whole ordered group once.
Selection, normalized weights and reference tie breaking retain frozen source
order, including isolated per-frame IC errors. Bias/Dark/Flat selection,
scientific parameters, pixel conversion and native math are unchanged.

CPU graph tests explicitly cover tail windows, early flushing, no-LPS progress,
one-frame IC failure isolation, calibration-only release, whole-group scalar
finalization, source order, low-capacity fallback, resident small cohorts and
complete Master-group input declarations. Real-data validation is pending.
