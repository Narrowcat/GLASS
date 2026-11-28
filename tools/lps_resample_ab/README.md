# LPS MWT Gaussian, Keys and Mitchell A/B

`harness.cu` includes `cpp/cuda/wbpp_linear_pattern_kernels.cu` as one
translation unit and compares, bit for bit, the reference kernels
(`gaussian_pass_kernel`, `keys_kernel`, `mitchell_kernel`) with the
dispatched exact forms (`gaussian_pass`, `keys_resample`,
`mitchell_resample`) that `median_layer()` and `wavelet()` now call. `lpsk.exe 1` adds the full-size timing cases.

Build like `tools/lps_statistics_ab` (CUDA 12.8, `--fmad=false`, the
repository `cpp/include`, Python/pybind11 includes, and
`cpp/src/wbpp_device_tensor.cpp`).

Coverage: Gaussian sizes 3 to 257 in both directions; 9600x6422 plus ten
odd shapes (widths around the 2048-pixel column strips and the 8/16-pixel
rounding thresholds, a two-channel case, and tiny images); MWT and random
weights; four input kinds (sky and stars, binary, signed beyond [0,1], wide
dynamic range). Keys covers every MWT downsample of those shapes, degenerate
1-pixel sources, equal sizes and two channels, with the same input kinds.
All 813 comparisons are identical.

RTX 4060 Ti, 9600x6422, best of 3 (ms):

| Gaussian size | rows ref | rows new | columns ref | columns new |
|---|---|---|---|---|
| 3 | 1.90 | 1.87 | 1.98 | 1.94 |
| 9 | 2.06 | 1.89 | 2.59 | 1.94 |
| 17 | 5.29 | 1.88 | 5.86 | 1.91 |
| 33 | 9.68 | 1.90 | 9.93 | 1.93 |
| 65 | 17.59 | 2.06 | 19.43 | 2.55 |
| 129 | 33.67 | 3.28 | 38.24 | 4.72 |
| 257 | 66.34 | 6.11 | 76.03 | 9.11 |

| Keys upsample to 9600x6422 | ref | new |
|---|---|---|
| from 5082x3400 (size 17) | 44.5 | 7.3 |
| from 336x225 (size 257) | 44.2 | 5.2 |
| binary input (central-only fallback) | 79.7 | 18.3 |

One nine-layer MWT (both Gaussian passes at all eight sizes plus five Keys
upsamples) drops from about 517 ms to about 77 ms of kernel time.

## Mitchell downsampling

`mitchell_resample()` tiles the row-first branch: a block of 16 output
columns and up to 32 output rows evaluates each scaled row sum
(row / inner weight) once per source row it touches and each outer weight
once per output row, then accumulates every output in its original window
order, including mirrored edge rows. The tile height is the largest whose
weights and rows fit 46 KiB of shared memory. Column-first windows, radii
reaching the image size and oversized grids use the reference kernel.

Coverage adds every MWT downsample of the shapes above with all four input
kinds, plus 1-pixel and tiny outputs, radius 42 on 43- to 90-pixel sources,
a column-first case and two channels: 213 more comparisons, all identical
(1026 in total).

| 9600x6422 downsample, RTX 4060 Ti (ms) | radius | tile rows | ref | new |
|---|---|---|---|---|
| to 5082x3400 (size 17) | 2 | 32 | 40.5 | 9.4 |
| to 2618x1751 (size 33) | 5 | 32 | 25.3 | 6.6 |
| to 1329x889 (size 65) | 10 | 32 | 16.7 | 5.1 |
| to 670x448 (size 129) | 21 | 17 | 13.9 | 5.1 |
| to 336x225 (size 257) | 42 | 6 | 13.8 | 6.6 |
