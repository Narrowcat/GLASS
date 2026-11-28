# Dark-optimization A/B harness

`harness.cu` includes one version of
`cpp/cuda/wbpp_dark_optimization_kernels.cu` as a single translation unit
and prints every field of `glass_wbpp_dark_optimization` (host-input path,
parallel objective): factors and evaluation counts per target channel, and
median, MAD, threshold and retained counts per dark channel. The
device-input path, used per light frame in production, shares the same
statistics helper and objective kernel. Build once against the previous
file and once against the current one, then compare outputs without timing.

Cases: realistic and quantized full 9600x6422 darks (negatives, zeros, hot
pixels), small odd/even sizes, bin=2, three channels (also full size), an
explicit threshold, a nearly constant dark, a disabled optimization (fewer
than 16 retained pixels), a two-pixel image, and 1- and 1024-pixel
optimization windows.

RTX 4060 Ti, CUDA 12.8: all fields bitwise identical. A full-size call took
556 -> 325 ms with exact selection (the selected statistics alone: 556 ->
484 ms).

## Search scheduling

The objective's row combination is one sequential compensated chain per
channel. On the device it ran in one thread at FP64 latency (about 0.66 to
0.85 ms per pass, 48 passes per search on the 4060 Ti), longer than the
mean-pass rows themselves. The host now combines the rows with the same IEEE
double operations and passes means and objective values back as kernel
arguments; image statistics, row sums and every search decision stay on
CUDA. The mean pass also widens Float32 to Float64 from the bits.

The host combination is used only when the calling thread's MXCSR has the
default round-to-nearest mode with flush-to-zero and denormals-are-zero off
(non-x86-64 hosts never use it). Otherwise the device thread combines the
rows as before. The result reports `row_combination` (`host`, `device`,
`device_serial` for the serial oracle, or `none` when disabled), the host row
buffer (pageable, held for the search), readback bytes, host-computed
launch-argument bytes and synchronizations. A host search synchronizes
2 x evaluations + 1 times (device: evaluations + 1); a full-size mono search
holds 102,752 bytes and reads back 5,035,048 bytes over 24 evaluations.

Each case also runs with flush-to-zero and denormals-are-zero set in the
calling thread; that run takes the device combination and must match.

| RTX 4060 Ti, best of 2, same session (ms) | original | host combination |
|---|---|---|
| 9600x6422, whole image | 552 | 266-274 |
| 9600x6422, 1024-pixel window | 191 | 115-124 |
| 9600x6422x3, bin 2 | 566 | 358-369 |

All twelve cases match the original bit for bit in both environments.
