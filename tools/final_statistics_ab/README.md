# Reference-statistics A/B harness

Checks that `glass_wbpp_final_reference_statistics_device` returns bitwise
identical statistics (or the same exception) before and after exact rank
selection replaced the whole-frame sorts. Build `harness.cu` once with the
previous `cpp/cuda/wbpp_final_integration_kernels.cu` and once with the
current file (include `cpp/include`), run both, and compare outputs without
the timing column.

Cases include:
- registered-like sky, with and without 1/65535 quantization (heavy ties),
  at full and small sizes, with odd and even counts;
- constant and two-level images (BWMV failure), values at the exclusive
  range limits, a nonfinite sample, a 2x1 image;
- 40% of samples tied at the median, which forces the MAD fallback at both
  800x600 and 9600x6422.

RTX 4060 Ti, CUDA 12.8: all 14 cases identical. A 9600x6422 frame takes
97.5 -> 23.8 ms (quantized: 95.4 -> 23.7 ms). The fallback case keeps the
sorted path and costs about 10% more.
