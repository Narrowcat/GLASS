// Unit test for wbpp_real.cuh: df64 arithmetic accuracy against FP64 on the
// GPU, rounding helpers on edge cases, and the GLASS_WBPP_PRECISION parser.
#include "wbpp_real.cuh"
#include <cstdio>
#include <vector>
#include <random>
using glass_real::df64;

__global__ void ops(const double* a, const double* b, double* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  const df64 x(a[i]), y(b[i]);
  out[i * 7 + 0] = double(x + y);
  out[i * 7 + 1] = double(x - y);
  out[i * 7 + 2] = double(x * y);
  out[i * 7 + 3] = double(x / y);
  out[i * 7 + 4] = double(glass_real::sqrt_(glass_real::abs_(x)));
  out[i * 7 + 5] = double(glass_real::fma_rn(x, y, df64(a[(i + 1) % n])));
  out[i * 7 + 6] = double(glass_real::floor_(x * df64(1000.0))) + double(glass_real::rint_(x * df64(1000.0))) * 1e-9;
}

int main() {
  int failures = 0;
  // Parser.
  {
    auto s = glass_real::parse_selection("all=df64,di=fp32,registration=fp64");
    failures += s.value[int(glass_real::Component::di)] != glass_real::Precision::fp32;
    failures += s.value[int(glass_real::Component::lps)] != glass_real::Precision::df64;
    failures += s.value[int(glass_real::Component::registration)] != glass_real::Precision::fp64;
    bool threw = false; try { glass_real::parse_selection("dii=fp32"); } catch (const std::exception&) { threw = true; }
    failures += !threw;
    threw = false; try { glass_real::parse_selection("di=fp16"); } catch (const std::exception&) { threw = true; }
    failures += !threw;
    auto d = glass_real::parse_selection(nullptr);
    for (auto v : d.value) failures += v != glass_real::Precision::fp64;
    std::printf("parser failures=%d\n", failures);
  }
  // Arithmetic.
  const int n = 1 << 20;
  std::vector<double> a(n), b(n);
  std::mt19937_64 rng(7); std::uniform_real_distribution<double> u(-1, 1); std::uniform_int_distribution<int> e(-20, 20);
  for (int i = 0; i < n; ++i) { a[i] = std::ldexp(u(rng), e(rng)); b[i] = std::ldexp(u(rng), e(rng)); if (b[i] == 0) b[i] = 1; }
  double *da, *db, *dout; cudaMalloc(&da, n * 8); cudaMalloc(&db, n * 8); cudaMalloc(&dout, n * 7 * 8);
  cudaMemcpy(da, a.data(), n * 8, cudaMemcpyHostToDevice); cudaMemcpy(db, b.data(), n * 8, cudaMemcpyHostToDevice);
  ops<<<(n + 255) / 256, 256>>>(da, db, dout, n);
  std::vector<double> out(n * 7); cudaMemcpy(out.data(), dout, n * 7 * 8, cudaMemcpyDeviceToHost);
  const char* names[] = {"add", "sub", "mul", "div", "sqrt", "fma"};
  for (int k = 0; k < 6; ++k) {
    double worst = 0, scale_worst = 0;
    for (int i = 0; i < n; ++i) {
      // Inputs are first rounded to df64 (about 2^-48); compare with the
      // FP64 operation on the same rounded inputs.
      const double x = double(df64(a[i])), y = double(df64(b[i])), z = double(df64(a[(i + 1) % n]));
      const double ref = k == 0 ? x + y : k == 1 ? x - y : k == 2 ? x * y : k == 3 ? x / y : k == 4 ? std::sqrt(std::fabs(x)) : std::fma(x, y, z);
      // Error relative to the operand magnitude for add/sub/fma (cancellation).
      const double mag = k <= 1 ? std::fabs(x) + std::fabs(y) : k == 5 ? std::fabs(x * y) + std::fabs(z) : std::fabs(ref);
      if (mag == 0) continue;
      worst = std::max(worst, std::fabs(out[i * 7 + k] - ref) / mag);
    }
    std::printf("%-5s max relative error %.3e (2^%.1f)\n", names[k], worst, std::log2(worst));
    failures += !(worst < 1e-13);
  }
  // Rounding helpers on exact values.
  int round_bad = 0;
  for (int i = 0; i < n; ++i) {
    const double x = double(df64(a[i])) , s = double(df64(x) * df64(1000.0));
    const double f = std::floor(s), r = std::nearbyint(s);
    const double got = out[i * 7 + 6];
    if (std::fabs(got - (f + r * 1e-9)) > 1e-12 * (std::fabs(f) + 1)) ++round_bad;
  }
  std::printf("floor/rint mismatches %d\n", round_bad);
  failures += round_bad != 0;
  std::printf("FAILURES=%d\n", failures);
  return failures != 0;
}
