// A/B harness for LPS statistics(): includes one version of
// cpp/cuda/wbpp_linear_pattern_kernels.cu (previous or current) as a single
// translation unit and prints the median/MAD bits for each case.
#include "wbpp_linear_pattern_kernels.cu"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>

// Defined in the measurement kernels; never called by this harness.
void glass_wbpp_measurement_normalize_xisf_device(const float*, std::size_t, float*) { std::abort(); }
static void ck(cudaError_t s, const char* w) { if (s != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", w, cudaGetErrorString(s)); std::exit(2); } }
__host__ __device__ inline unsigned long long hmix(unsigned long long x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
__device__ double hu(unsigned long long i, unsigned long long seed) { return (hmix(i * 0x9e3779b97f4a7c15ULL ^ seed) >> 11) * (1.0 / 9007199254740992.0); }
// kind 0: wavelet-detail-like residual (symmetric noise, ~12% exact +0, stars);
// 1: same quantized to 1/65535; 2: positive sky; 3: all +0 except a few;
// 4: sparse -0.0; 5: contains NaN (fallback); 6: two levels;
// 7: 30% negative, 40% zeros of random sign, 30% positive (zero median);
// 8: as 7 but every zero is -0.0; 9: as 7 with zero sign by index block.
__global__ void fill(float* v, std::size_t n, int kind, unsigned long long seed) {
  std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= n) return;
  double u = hu(i, seed), x;
  if (kind == 2) x = 0.13 + (hu(i, seed + 1) + hu(i, seed + 2) - 1) * 0.004 + (u < 0.01 ? 0.5 * u * 100 : 0);
  else if (kind == 3) x = u < 0.001 ? u * 1e3 - 0.5 : 0.0;
  else if (kind == 6) x = u < 0.5 ? -0.25 : 0.375;
  else if (kind == 7) x = u < 0.3 ? -0.1 - u : u < 0.7 ? ((hmix(i + seed) & 1) ? -0.0 : 0.0) : 0.1 + u;
  else if (kind == 8) x = u < 0.3 ? -0.1 - u : u < 0.7 ? -0.0 : 0.1 + u;
  else if (kind == 9) x = u < 0.3 ? -0.1 - u : u < 0.7 ? ((i / 1000) % 2 ? -0.0 : 0.0) : 0.1 + u;
  else {
    x = u < 0.12 ? 0.0 : (hu(i, seed + 1) + hu(i, seed + 2) + hu(i, seed + 3) - 1.5) * 0.003;
    if (u > 0.999) x += 0.2 * hu(i, seed + 4);
    if (kind == 1) x = std::nearbyint(x * 65535.0) / 65535.0;
  }
  float f = float(x);
  if (kind == 4 && i % 997 == 3) f = -0.0f;
  if (kind >= 7 && x == 0.0) f = std::signbit(x) ? -0.0f : 0.0f;
  if (kind == 5 && i == n / 2) f = NAN;
  v[i] = f;
}

int main() {
  struct Case { std::size_t n; int kind; };
  const Case cases[] = {{61651200, 0}, {61651200, 1}, {61651200, 2}, {61651199, 0}, {1000001, 1}, {1000000, 0},
                        {4096, 3}, {4097, 3}, {2, 0}, {3, 1}, {777, 6}, {778, 6}, {1000000, 4}, {1000000, 5},
                        {1000000, 7}, {1000001, 7}, {61651200, 7}, {99999, 1}, {1000001, 8}, {1000000, 8},
                        {100001, 9}, {100003, 9}, {100005, 9}, {100007, 9}, {100009, 9}, {100010, 9}, {61651201, 9}};
  double* result; ck(cudaMalloc(&result, 2 * sizeof(double)), "result");
  for (std::size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
    float* v; ck(cudaMalloc(&v, cases[c].n * sizeof(float)), "v");
    fill<<<unsigned((cases[c].n + 255) / 256), 256>>>(v, cases[c].n, cases[c].kind, 77 + c);
    ck(cudaDeviceSynchronize(), "fill");
    glass_wbpp::lps_detail::StatisticsWorkspace workspace;
    double best = 1e30, s[2] = {};
    for (int r = 0; r < 3; ++r) {
      ck(cudaMemset(result, 0xff, 2 * sizeof(double)), "reset");
      auto t0 = std::chrono::steady_clock::now();
      glass_wbpp::lps_detail::statistics(v, cases[c].n, result, &workspace);
      ck(cudaDeviceSynchronize(), "statistics");
      best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      ck(cudaMemcpy(s, result, sizeof(s), cudaMemcpyDeviceToHost), "d2h");
    }
    unsigned long long a, b; std::memcpy(&a, &s[0], 8); std::memcpy(&b, &s[1], 8);
    // Job-path reference: CUB radix sort of the same samples, median as sorted_mid().
    double cub_median = 0; bool finite = true;
    { std::vector<float> host(cases[c].n); ck(cudaMemcpy(host.data(), v, host.size() * 4, cudaMemcpyDeviceToHost), "copy");
      for (float x : host) finite &= std::isfinite(x); }
    if (finite) {
      float *k0, *k1; ck(cudaMalloc(&k0, cases[c].n * 4), "k0"); ck(cudaMalloc(&k1, cases[c].n * 4), "k1");
      ck(cudaMemcpy(k0, v, cases[c].n * 4, cudaMemcpyDeviceToDevice), "k0");
      cub::DoubleBuffer<float> keys(k0, k1); std::size_t bytes = 0;
      cub::DeviceRadixSort::SortKeys(nullptr, bytes, keys, std::int64_t(cases[c].n), 0, 32, nullptr);
      void* temp; ck(cudaMalloc(&temp, bytes), "temp");
      cub::DeviceRadixSort::SortKeys(temp, bytes, keys, std::int64_t(cases[c].n), 0, 32, nullptr);
      std::size_t n = cases[c].n; float mid[2];
      ck(cudaMemcpy(mid, keys.Current() + (n % 2 ? n / 2 : n / 2 - 1), (n % 2 ? 1 : 2) * 4, cudaMemcpyDeviceToHost), "mid");
      cub_median = n % 2 ? double(mid[0]) : (double(mid[0]) + double(mid[1])) * .5;
      cudaFree(temp); cudaFree(k0); cudaFree(k1);
    }
    unsigned long long cm; std::memcpy(&cm, &cub_median, 8);
    std::printf("case=%zu n=%zu kind=%d median=%016llx mad=%016llx cub_median=%s best_ms=%.2f\n", c, cases[c].n, cases[c].kind, a, b,
                finite ? (cm == a ? "same" : "DIFFERENT") : "n/a", best);
    cudaFree(v);
  }
  return 0;
}
