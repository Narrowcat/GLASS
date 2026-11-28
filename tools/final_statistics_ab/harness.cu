// A/B harness for glass_wbpp_final_reference_statistics_device: build once
// against the previous wbpp_final_integration_kernels.cu and once against the
// current one, then compare the printed statistic bits for each case.
#include "wbpp_final_integration.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

// Rejection entry point defined elsewhere in the module; never called here.
void glass_wbpp_esd_launch(double*, const unsigned char*, unsigned char*, double*, int*, const double*,
                           const int*, int, std::size_t, int, bool, int) { std::abort(); }
static void ck(cudaError_t s, const char* w) { if (s != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", w, cudaGetErrorString(s)); std::exit(2); } }
__host__ __device__ inline std::uint64_t mix(std::uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
__device__ double uniform(std::uint64_t i, std::uint64_t seed) { return (mix(i * 0x9e3779b97f4a7c15ULL ^ seed) >> 11) * (1.0 / 9007199254740992.0); }
// kind 0: registered-like sky (noise, stars, zero borders, saturation),
// 1: same but quantized to 1/65535 (heavy ties), 2: constant, 3: two levels,
// 4: values at/near the exclusive range limits, 5: one nonfinite sample,
// 6: 40% tied at the median so a side median equals it (MAD fallback path).
__global__ void fill(float* image, int width, int height, int kind, std::uint64_t seed) {
  std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::size_t(width) * height) return;
  int x = int(i % width), y = int(i / width);
  double v;
  if (kind == 2) v = 0.25;
  else if (kind == 3) v = (mix(i ^ seed) & 1) ? 0.2 : 0.4;
  else if (kind == 6) { double u = uniform(i, seed); v = u < 0.1 ? 0.1 + u : u < 0.5 ? 0.3 : 0.4 + 0.2 * u; }
  else if (kind == 4) { double u = uniform(i, seed); v = u < 0.3 ? 1.0 / 65535.0 : u < 0.6 ? 1.0 - 1.0 / 65535.0 : 0.5 + 0.1 * u; }
  else {
    double noise = (uniform(i, seed) + uniform(i, seed + 1) + uniform(i, seed + 2) - 1.5) * 0.004;
    v = 0.13 + 0.01 * std::sin(x * 0.001) + noise;
    double cx = (mix(std::uint64_t(x / 64 + 7) * 31 + std::uint64_t(y / 64)) % 64) + x / 64 * 64, cy = y / 64 * 64 + 32;
    double r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
    if (((x / 64) * 17 + (y / 64)) % 11 == 0) v += 0.6 * std::exp(-r2 / 18.0);
    if (x < width / 40 || y < height / 50) v = 0;
    if (v > 1) v = 1;
    if (kind == 1) v = std::nearbyint(v * 65535.0) / 65535.0;
  }
  float f = float(v);
  if (kind == 5 && i == std::size_t(width) * height / 3) f = NAN;
  image[i] = f;
}

int main(int argc, char** argv) {
  struct Case { int width, height, kind; };
  std::vector<Case> cases = {{9600, 6422, 0}, {9600, 6422, 1}, {1201, 803, 0}, {1200, 801, 1}, {333, 211, 0},
                             {64, 33, 1}, {640, 480, 2}, {640, 481, 3}, {512, 512, 4}, {101, 7, 0}, {2, 1, 0},
                             {300, 200, 5}, {800, 600, 6}, {9600, 6422, 6}};
  int repeats = argc > 1 ? std::atoi(argv[1]) : 3;
  for (std::size_t c = 0; c < cases.size(); ++c) {
    const Case k = cases[c];
    std::size_t n = std::size_t(k.width) * k.height;
    float* image; ck(cudaMalloc(&image, n * 4), "image");
    fill<<<unsigned((n + 255) / 256), 256>>>(image, k.width, k.height, k.kind, 1000 + c);
    ck(cudaDeviceSynchronize(), "fill");
    double stats[6] = {}; std::string outcome = "ok"; double best_ms = 1e30;
    for (int r = 0; r < repeats; ++r) {
      auto t0 = std::chrono::steady_clock::now();
      try { glass_wbpp_final_reference_statistics_device(image, k.width, k.height, stats, true); }
      catch (const std::exception& e) { outcome = std::string("throw:") + e.what(); }
      ck(cudaDeviceSynchronize(), "stats");
      best_ms = std::min(best_ms, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::printf("case=%zu %dx%d kind=%d %s", c, k.width, k.height, k.kind, outcome.c_str());
    if (outcome == "ok") for (double s : stats) { std::uint64_t b; std::memcpy(&b, &s, 8); std::printf(" %016llx", (unsigned long long)b); }
    std::printf(" best_ms=%.2f\n", best_ms);
    cudaFree(image);
  }
  return 0;
}
