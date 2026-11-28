# LPS statistics A/B harness

`harness.cu` includes one version of `cpp/cuda/wbpp_linear_pattern_kernels.cu`
as a single translation unit and prints the median/MAD bits of
`lps_detail::statistics()` for each case. Build it once against the previous
file and once against the current one, then compare the outputs without the
timing and CUB columns. Each run also sorts the same samples with
`cub::DeviceRadixSort::SortKeys`, as the job path does, and checks that the
median is bitwise the same (`cub_median=same`).

Link with `cpp/src/wbpp_device_tensor.cpp` and the pybind11/Python headers.
The harness stubs `glass_wbpp_measurement_normalize_xisf_device`.

Cases (27):
- wavelet-detail-like residuals with ~12% exact zeros, quantized data that
  contains -0.0, positive sky and two-level data;
- mostly-zero data, n = 2 and 3, and odd/even full 61.6M frames;
- sparse -0.0, a NaN (sorted path), and zero medians where zeros of both
  signs are mixed in input order; four of these give a -0.0 median.

RTX 4060 Ti, CUDA 12.8: every median/MAD is bitwise identical to the sorted
path and to CUB. A 61.6M-sample statistics call takes 62-64 -> 14-16 ms.
