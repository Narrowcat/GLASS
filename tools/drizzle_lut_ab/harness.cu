// Standalone A/B harness for the drizzle accumulate kernel.
// Build once against the original kernels and once against the overlap-table
// kernels (-DNEW_LUT); identical arguments must produce identical bytes.
#include "wbpp_drizzle_integration.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

static void ck(cudaError_t s, const char* what) {
  if (s != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(s)); std::exit(2); }
}
__host__ __device__ inline std::uint64_t mix(std::uint64_t x) {
  x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x;
}
__global__ void fill_source(float* s, std::size_t n, std::uint64_t seed) {
  std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= n) return;
  s[i] = float((mix(i ^ seed) >> 40) * (1.0 / 16777216.0)) * 0.8f + 0.05f;
}
__global__ void fill_mask(std::uint8_t* m, std::size_t n, std::uint64_t seed) {
  std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= n) return;
  m[i] = (mix(i * 7 + seed) % 100) == 0;
}
struct Map { double theta, tx, ty, cx, cy, amp, scale; };
__device__ void map_point(const Map& m, double x, double y, double& sx, double& sy) {
  double c = cos(m.theta), s = sin(m.theta), dx = x - m.cx, dy = y - m.cy;
  sx = c * dx - s * dy + m.cx + m.tx + m.amp * sin(y * 0.0021) ;
  sy = s * dx + c * dy + m.cy + m.ty + m.amp * cos(x * 0.0017);
}
// Center and right-edge midpoint of each output pixel in source coordinates.
__global__ void fill_geometry(double* centers, double* edges, int width, int origin, int rows, Map m) {
  std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= std::size_t(width) * rows) return;
  int ox = int(i % width), oy = origin + int(i / width);
  double pixel = 1 / m.scale, x0 = ox * pixel, y0 = oy * pixel;
  map_point(m, x0 + 0.5 * pixel, y0 + 0.5 * pixel, centers[i * 2], centers[i * 2 + 1]);
  map_point(m, x0 + pixel, y0 + 0.5 * pixel, edges[i * 2], edges[i * 2 + 1]);
}

int main(int argc, char** argv) {
  if (argc < 13) {
    std::fprintf(stderr, "usage: W H scale shrink kernel theta_deg amp has_ln has_rejection fast_mapping rows out.bin\n");
    return 1;
  }
  int W = std::atoi(argv[1]), H = std::atoi(argv[2]);
  double scale = std::atof(argv[3]), shrink = double(float(std::atof(argv[4])));
  int kernel = std::atoi(argv[5]);
  double theta = std::atof(argv[6]) * 3.14159265358979323846 / 180, amp = std::atof(argv[7]);
  bool has_ln = std::atoi(argv[8]) != 0, has_rej = std::atoi(argv[9]) != 0, fast_mapping = std::atoi(argv[10]) != 0;
  int chunk = std::atoi(argv[11]);
  const char* out_path = argv[12];

  bool cfa_mode = std::getenv("CFA") && std::strcmp(std::getenv("CFA"), "1") == 0;
  int channels = cfa_mode ? 3 : 1;
  WbppDrizzleConfig c{};
  c.source_width = W; c.source_height = H; c.channels = channels;
  c.reference_width = W; c.reference_height = H;
  c.output_width = int(std::floor(W * scale + .5)); c.output_height = int(std::floor(H * scale + .5));
  c.kernel = kernel; c.grid_size = 16; c.cfa_size = cfa_mode ? 2 : 0; c.cfa_channel = -1;
  c.scale = scale; c.shrink = shrink; c.origin_x = 0.5; c.origin_y = 0.5;
  c.use_lut = true; c.has_rejection = has_rej; c.has_ln = has_ln; c.has_vertices = false;
  c.has_fast_mapping = fast_mapping; c.has_quads = false;
  int lnw = 64, lnh = 43;
  if (has_ln) { c.ln_width = lnw; c.ln_height = lnh; }

  std::size_t src_n = std::size_t(W) * H, out_n = std::size_t(c.output_width) * c.output_height * channels;
  float *src, *sums, *weights; std::uint8_t* rej = nullptr; double *h, *norm, *la = nullptr, *lb = nullptr;
  ck(cudaMalloc(&src, src_n * 4), "src"); ck(cudaMalloc(&sums, out_n * 4), "sums"); ck(cudaMalloc(&weights, out_n * 4), "weights");
  ck(cudaMemset(sums, 0, out_n * 4), "z"); ck(cudaMemset(weights, 0, out_n * 4), "z");
  fill_source<<<unsigned((src_n + 255) / 256), 256>>>(src, src_n, 1234);
  if (has_rej) { ck(cudaMalloc(&rej, src_n * channels), "rej"); fill_mask<<<unsigned((src_n * channels + 255) / 256), 256>>>(rej, src_n * channels, 99); }
  int* cfa = nullptr;
  if (cfa_mode) { int map[4] = {0, 1, 1, 2}; ck(cudaMalloc(&cfa, sizeof map), "cfa"); ck(cudaMemcpy(cfa, map, sizeof map, cudaMemcpyHostToDevice), "cfa"); }
  Map m{theta, 3.25, -2.75, W / 2.0, H / 2.0, amp, scale};
  // Homography used only when fast_mapping is false: same rotation, no ripple.
  double ct = std::cos(theta), st = std::sin(theta);
  double hm[9] = {ct, -st, -ct * m.cx + st * m.cy + m.cx + m.tx, st, ct, -st * m.cx - ct * m.cy + m.cy + m.ty, 0, 0, 1};
  ck(cudaMalloc(&h, sizeof hm), "h"); ck(cudaMemcpy(h, hm, sizeof hm, cudaMemcpyHostToDevice), "h");
  std::vector<double> nm;
  for (int k = 0; k < channels; ++k) { double v[9] = {0.875 + 0.01 * k, 0.0123, 1.0625 - 0.002 * k, 0.004, 0.0123, 0.0071, 1.03125, 0.002, 0.0123}; nm.insert(nm.end(), v, v + 9); }
  ck(cudaMalloc(&norm, nm.size() * 8), "norm"); ck(cudaMemcpy(norm, nm.data(), nm.size() * 8, cudaMemcpyHostToDevice), "norm");
  if (has_ln) {
    std::vector<double> a(lnw * lnh * channels), b(lnw * lnh * channels);
    for (int i = 0; i < lnw * lnh * channels; ++i) { a[i] = 1 + 0.01 * std::sin(i * 0.37); b[i] = 0.002 * std::cos(i * 0.11); }
    ck(cudaMalloc(&la, a.size() * 8), "la"); ck(cudaMalloc(&lb, b.size() * 8), "lb");
    ck(cudaMemcpy(la, a.data(), a.size() * 8, cudaMemcpyHostToDevice), "la"); ck(cudaMemcpy(lb, b.data(), b.size() * 8, cudaMemcpyHostToDevice), "lb");
  }
  double *centers, *edges;
  ck(cudaMalloc(&centers, std::size_t(c.output_width) * chunk * 16), "centers");
  ck(cudaMalloc(&edges, std::size_t(c.output_width) * chunk * 16), "edges");
  const double* lut = nullptr;
  cudaEvent_t e0, e1, e2; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
  ck(cudaDeviceSynchronize(), "setup");
  cudaEventRecord(e0);
#ifdef NEW_LUT
  double* table;
  std::size_t elements = glass_wbpp_drizzle_overlap_lut_elements();
  ck(cudaMalloc(&table, elements * 8), "lut");
  glass_wbpp_drizzle_build_overlap_lut(table, c.scale, c.shrink, c.kernel);
  lut = table;
  WbppDrizzleConfig sizing = c; sizing.output_rows = chunk;
  std::size_t ln_elements = glass_wbpp_drizzle_ln_rows_elements(sizing);
  double* ln_rows = nullptr;
  if (ln_elements) ck(cudaMalloc(&ln_rows, ln_elements * 8), "ln_rows");
  WbppDrizzleAcceleration accel{lut, ln_rows, ln_elements};
  const char* mode = std::getenv("ACCEL");
  if (mode && std::strcmp(mode, "none") == 0) accel = WbppDrizzleAcceleration{};
  if (mode && std::strcmp(mode, "lut") == 0) accel = WbppDrizzleAcceleration{lut, nullptr, 0};
  if (mode && std::strcmp(mode, "ln") == 0) accel = WbppDrizzleAcceleration{nullptr, ln_rows, ln_elements};
#endif
  cudaEventRecord(e1);
  float accumulate_ms = 0;
  for (int origin = 0; origin < c.output_height; origin += chunk) {
    int rows = std::min(chunk, c.output_height - origin);
    if (fast_mapping) fill_geometry<<<unsigned((std::size_t(c.output_width) * rows + 255) / 256), 256>>>(centers, edges, c.output_width, origin, rows, m);
    WbppDrizzleConfig r = c; r.output_origin_y = origin; r.output_rows = rows;
    cudaEvent_t a0, a1; cudaEventCreate(&a0); cudaEventCreate(&a1);
    cudaEventRecord(a0);
#ifdef NEW_LUT
    glass_wbpp_drizzle_accumulate(src, h, nullptr, fast_mapping ? centers : nullptr, fast_mapping ? edges : nullptr, rej, cfa, norm, la, lb, sums, weights, r, accel);
#else
    glass_wbpp_drizzle_accumulate(src, h, nullptr, fast_mapping ? centers : nullptr, fast_mapping ? edges : nullptr, rej, cfa, norm, la, lb, sums, weights, r);
#endif
    cudaEventRecord(a1); ck(cudaEventSynchronize(a1), "accumulate");
    float ms; cudaEventElapsedTime(&ms, a0, a1); accumulate_ms += ms;
    cudaEventDestroy(a0); cudaEventDestroy(a1);
  }
  cudaEventRecord(e2); ck(cudaEventSynchronize(e2), "end");
  float build_ms, total_ms; cudaEventElapsedTime(&build_ms, e0, e1); cudaEventElapsedTime(&total_ms, e0, e2);
  std::vector<float> hs(out_n), hw(out_n);
  ck(cudaMemcpy(hs.data(), sums, out_n * 4, cudaMemcpyDeviceToHost), "d2h");
  ck(cudaMemcpy(hw.data(), weights, out_n * 4, cudaMemcpyDeviceToHost), "d2h");
  std::uint64_t digest = 1469598103934665603ULL; std::size_t nonzero = 0;
  for (std::size_t i = 0; i < out_n; ++i) {
    std::uint32_t a, b; std::memcpy(&a, &hs[i], 4); std::memcpy(&b, &hw[i], 4);
    digest = mix(digest ^ a) ^ b; nonzero += hw[i] != 0;
  }
  if (std::strcmp(out_path, "-") != 0) {
    FILE* f = std::fopen(out_path, "wb");
    std::fwrite(hs.data(), 4, out_n, f); std::fwrite(hw.data(), 4, out_n, f); std::fclose(f);
  }
  std::printf("%s out=%dx%d kernel=%d scale=%g shrink=%g theta=%s ln=%d rej=%d fast=%d digest=%016llx nonzero=%zu build_ms=%.2f accumulate_ms=%.2f total_ms=%.2f\n",
#ifdef NEW_LUT
              "NEW",
#else
              "OLD",
#endif
              c.output_width, c.output_height, kernel, scale, shrink, argv[6], has_ln, has_rej, fast_mapping,
              (unsigned long long)digest, nonzero, build_ms, accumulate_ms, total_ms);
  return 0;
}
