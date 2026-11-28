# Independent FastIntegration global registration

`glass.engine.wbpp_fast_registration_gpu` implements the FastIntegration global
fallback matcher from PixInsight 1.9.5 build 1706. Catalog geometry, descriptors,
votes, random model search, scoring, final normalized DLT and matrix inversion run
on CUDA. Production does not load PixInsight or read native result files.

```python
from glass.engine.wbpp_fast_registration_gpu import (
    FastRegistrationSettings, match_fast_catalogs,
)

result = match_fast_catalogs(
    complete_reference_stars[:, :2], complete_source_stars[:, :2],
    settings=FastRegistrationSettings(worker_count=1),
    worker_seeds=[12345],  # optional: retain audit seeds to replay a run
)
```

Input catalogs are finite Float64 `[N,2]` coordinates in the detector's descending
Float32 flux order. Pass complete catalogs, not the spatial subset used for local
tracking. Each catalog receives its own prefix limit (`max_stars=100`; zero means
2000). The implementation uses native five-sided polygons, twenty descriptors per
star, descriptor tolerance 0.05, RANSAC tolerance 2 and 2000 iterations by default.
Brightness and scale constraints are disabled, as in WBPP's FI invocation.

`matrix` maps reference coordinates to source coordinates. `inverse_matrix` is
the native arithmetic inverse, without re-normalizing its bottom-right element.
`pair_indices` contains candidate catalog indices; six or seven candidates are
padded by repeating initial pairs to reach eight. `inlier_indices` indexes this
padded list; `inlier_pair_indices` gives original catalog pairs. `residuals` are
Euclidean errors after applying the final matrix. The JSON-safe `audit` retains
native RMS, error deviation, axis peaks, inlier fraction, overlap, regularity,
quality, iteration counts, chosen worker, effective settings and replay seeds.

`fit_fast_correspondences(reference_xy, source_xy, ...)` accepts at least eight
ordered point pairs and runs the same dedicated robust engine. Scientific
matching failures raise `RegistrationError` with its audit. Missing CUDA raises
`CUDAUnavailableError`; there is no CPU numerical fallback.

## Native rules preserved

FastIntegration sorts all nearest-neighbor distances with native nonstable PCL
quicksort, then uses native polygon canonicalization and mutual votes in ascending
reference-index order. Its candidate ordering differs from StarAlignment.
The longest-edge tie takes the last equal edge. Independent native atan2 and
merged-sine arithmetic preserves orientation decisions on exact star grids.

Each FI RANSAC worker uses a separate xorshift1024* stream, samples four distinct
points, refits, rescans axis residuals and requires eight inliers. It computes the
native seven metrics and four Float32 quality weights; weights default to one.
Worker iteration budgets use nearest-even rounding. Equal-quality results retain
the earlier worker. The winning inliers receive the outer matcher's final DLT.
This is distinct from StarAlignment's local growth and PROSAC/MSAC estimator.

`worker_count=1` matches usual WBPP FI execution. Native nested workers are enabled
only when `processorsUsed <= 0` and `Process/MaxProcessors` exceeds
`System/NumberOfProcessors`. Independent explicit worker counts and nonzero
uint64 seeds permit replay without reading PixInsight's dynamic thread state.
Zero worker count selects a host CPU-count-based budget and records that choice;
it does not claim to reproduce an unknown PixInsight scheduler state. Omitted
seeds use host entropy and are returned in the audit.

This global matrix is an intermediate FI result. Native FI subsequently selects
target stars, projects them to the reference, searches the reference image again,
rebuilds the local tracking catalog and fits target-to-reference DLT followed by
inversion. The FI workflow owns those steps; this matcher alone does not replace
them or constitute a complete FI image-integration acceptance.

## Recorded validation

Evidence is under
`C:/wbpp195_benchmark_20261008/expansion_v2/registration/`:

- Candidate oracle: 117 cases; 333,173 raw and 328,204 unique descriptors,
  414,785 dense vote cells, canonical vertices and final pairs all bit-exact.
- Arithmetic oracle: 200,087 native angle comparisons, all Float64 bit-exact.
- FI robust estimator: 99 direct-DLT, worker, multi-worker, boundary and real
  catalog validation records, with zero recorded differences.
- Complete production CUDA TU, private DLL: three real 36-star fallback pairs
  with one and four workers. Final matrices, candidates, inlier IDs and seven
  native metrics all bit-exact (`fi_production_comparison.json`).
- Public regression fixtures cover those six combinations, malformed settings,
  invalid seeds, shape validation, degenerate models and mandatory CUDA.

Shared build 20b public acceptance passed all 27 FI tests (107 combined SA/FI
tests). The six real catalog/worker combinations also match final and inverse
matrix bits, candidates, inlier IDs and seven metrics in
`fi_public_comparison.json`. Tested module SHA256:
`4b5d67c0eff9c9f6b05588c45a884515e52f5540b27d14339a6a777af46a8c4b`.

These finite fixtures do not certify arbitrary data or imply a speed advantage.
The public backend requires the dedicated FI registration TUs in the shared
module. FI whole-workflow recovery and integration have their own acceptance.
