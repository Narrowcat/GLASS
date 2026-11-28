# Exact sorted-distance ranks in Winsorized rejection

The FP64 final ImageIntegration path previously rebuilt all `n` absolute
distances and quickselected their upper median separately for each of `n`
sorted samples, on every rejection pass. It wrote and partitioned a complete
strided scratch column for every anchor.

For a sorted finite population `x`, the distances from `x[i]` form two sorted
sequences: `abs(x[i]-x[i]), abs(x[i]-x[i-1]), ...` and
`abs(x[i]-x[i+1]), abs(x[i]-x[i+2]), ...`. A binary partition of their conceptual
merge returns the identical member at rank `n/2`. It evaluates the same FP64
subtractions and absolute values; it does not interpolate or approximate.
The rank search costs logarithmic work per anchor and does not materialize the
distance table. The existing outer lower-median selection, finite-sample
correction, Float32 median rounding, summation order, Winsorization iterations,
thresholds and clipping flags remain unchanged. The other precision modes keep
the original path.

`tests/sn_sorted_rank_probe.cpp` compiles the actual shared header as ordinary
C++. It compares against fully sorted materialized distances for 1,360
populations and 84,000 ranks, including ties, odd/even sizes, tiny and large
values, and groups up to 4,096 samples. `test_wbpp_sorted_distance_rank.py` runs
this probe when a host compiler is configured.

The isolated GPU acceptance also compares pixels, coverage, both rejection maps
and per-frame masks against the unmodified R20 module, including 65, 193, 200
and 622-frame groups. Real-data and official PixInsight acceptance results are
recorded separately; small component timings are not whole-pipeline estimates.
