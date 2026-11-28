# Whole-task demand scheduling

The global profile uses one FrameStore, transfer context, reader pool and writer
pool for the task. Phase changes advance a monotonic demand ordinal; they do
not clear cached images. Scientific consumers receive versioned handles after
producer publication, before optional persistence finishes.

Speculative preparation uses actual free byte accounting after the largest
declared compute/output reservation. It does not evict useful data or wait for
compute capacity. A fitting part of a population is prepared on the device,
then additional inputs in admitted RAM, with the original disk source as the
last tier. Device promotion from prepared RAM does not reread the file.
Concurrent preparation uses the same bounded transport scratch reservations.

Immutable reader views are cached by source identity and reader profile across
SS, registration, LN and integration. Intermediate process versions are retired
after their replacement's computation dependency is published. The normalized
pre-registration version declares separate SS/SA/DI consumers, so registration
does not overwrite or release Drizzle's input. Pending output pins and native
consumer events continue to protect a retired logical version.

Output policy is separate from scientific parameters:

```json
{
  "scheduler": "global",
  "checkpoint_policy": "final",
  "checkpoint_stages": [],
  "prefetch_workers": 4,
  "writer_workers": 2
}
```

`all` retains the previous API behavior. `final` saves requested master products,
final II/DI products, terminal images in stage-only jobs and explicitly selected
intermediates. Omissions have `persistence: omitted`, `materialized: false` and
`storage: job-cache`; their paths are logical internal labels, not delivered
files. Select `cosmetic_corrected` and/or `registered` when external replay needs
those pixels. Tiny required model/metadata exports remain materialized.
Final success requires every requested artifact and background operation to
finish without error. Original inputs are never removed.

Writer copy-ahead buffers share a task-wide transfer executor. Buffer depth is
derived from the transient byte budget and writer concurrency. Each buffer
remains charged until its writer acknowledges it. Copying the next chunk can
overlap writing/hashing the previous one; errors drain only owned futures and
release all held buffers. There is no per-frame main-thread save/hash join.

Disposable workers inherit the caller's exact source root in their module search
path. Backend evidence records the actually loaded worker root, critical Python
files and native binary hash. Source snapshots coexist with installed editable
packages without silently running the older installed code.

The global profile is opt-in; the default remains the legacy profile. CPU
fault/lifecycle tests and a real CUDA 20-image dataflow microtest pass.
Independent cropped 50-Light+10-each-calibration all/final-policy runs completed
in 55.05/55.55 seconds with all six final arrays bit-identical. The verified
full-resolution 20-Light+5-each-calibration global/final run completed in 597.48
seconds, omitted 82 optional checkpoints (20.22 GB), and released all tracked
native/cache resources. These checks support moving the main effort to operator
correctness and performance; they do not establish WBPP scientific equivalence.

The original WBPP baseline took 532.95 seconds, and material II/DI pixel
differences remain. Neither native equivalence nor the overall 10x target has
passed. Raw-input hash/read duplication, constrained-tier stress and full-size
compute/background wait attribution remain scheduling follow-ups. A zero RAM
cache peak in this fitting workload does not demonstrate tier-pressure behavior.
Operator-only speed measurements and old-source runs do not satisfy whole-chain
acceptance requirements. Evidence: global_full20_v1_summary.json and
global_full20_final_comparison_v1.json under
C:/wbpp195_benchmark_20261008/official20_algorithm_v1/.
