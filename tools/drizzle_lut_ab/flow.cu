// Replays DrizzleWorkspace::accumulate_distortion_rows for full frames with the
// production kernels, to compare chunk lifecycles on identical inputs.
//   mode 0: previous lifecycle - per chunk: host wait, reserve (cudaMemGetInfo),
//           query/centers/edges/LN-row allocation, three-pass geometry that
//           re-pads the grid, validity read-back, accumulate; every buffer is
//           retired like WbppDeviceTensorStorage (event sync, short-lived
//           nonblocking stream, cudaFreeAsync, stream sync, destroy).
//   mode 1: current lifecycle - frame-lifetime buffers reused per chunk, grid
//           padded once, fused fast geometry, no per-chunk host wait; the
//           validity read-back still precedes each accumulate.
// Usage: flow.exe rows frames mode theta_deg
#include "wbpp_drizzle_integration.hpp"
#include "wbpp_warp_grid.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>

static void ck(cudaError_t s, const char* w) { if (s != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", w, cudaGetErrorString(s)); std::exit(2); } }
__host__ __device__ inline std::uint64_t mix(std::uint64_t x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
__global__ void fill_source(float* s, std::size_t n, std::uint64_t seed) { std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i < n) s[i] = float((mix(i ^ seed) >> 40) * (1.0 / 16777216.0)) * 0.8f + 0.05f; }
__global__ void fill_mask(std::uint8_t* m, std::size_t n) { std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i < n) m[i] = (mix(i * 7 + 99) % 100) == 0; }
__global__ void fill_nodes(double* nodes, int columns, int rows, double theta, double shift) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= columns * rows) return;
  double x = (i % columns) * 8.0, y = (i / columns) * 8.0, c = cos(theta), s = sin(theta);
  nodes[2 * i] = c * (x - 4800) - s * (y - 3211) + 4800 + 3.25 + shift + 1.7 * sin(y * 0.0021);
  nodes[2 * i + 1] = s * (x - 4800) + c * (y - 3211) + 3211 - 2.75 - shift + 1.7 * cos(x * 0.0017);
}
struct Tensor { void* p = nullptr; cudaEvent_t ready = nullptr; std::size_t bytes = 0; };
static int allocations = 0;
static Tensor alloc(std::size_t bytes) {
  Tensor t; t.bytes = bytes; ++allocations;
  ck(cudaMallocAsync(&t.p, bytes, 0), "malloc"); ck(cudaEventCreateWithFlags(&t.ready, cudaEventDisableTiming), "event");
  ck(cudaEventRecord(t.ready, 0), "ready"); return t;
}
static void retire(Tensor& t) {
  if (!t.p) return;
  ck(cudaEventRecord(t.ready, 0), "final"); ck(cudaEventSynchronize(t.ready), "ready sync"); cudaEventDestroy(t.ready);
  cudaStream_t retirement; ck(cudaStreamCreateWithFlags(&retirement, cudaStreamNonBlocking), "stream");
  ck(cudaFreeAsync(t.p, retirement), "free"); ck(cudaStreamSynchronize(retirement), "retire"); cudaStreamDestroy(retirement);
  t = Tensor{};
}
static void reserve() { std::size_t f, t; ck(cudaMemGetInfo(&f, &t), "meminfo"); }

int main(int argc, char** argv) {
  int rows_per_chunk = argc > 1 ? std::atoi(argv[1]) : 54, frames = argc > 2 ? std::atoi(argv[2]) : 1;
  int mode = argc > 3 ? std::atoi(argv[3]) : 0; double theta_deg = argc > 4 ? std::atof(argv[4]) : 0.37;
  const int W = 9600, H = 6422;
  WbppDrizzleConfig c{};
  c.source_width = W; c.source_height = H; c.channels = 1; c.reference_width = W; c.reference_height = H;
  c.output_width = 19200; c.output_height = 12844; c.kernel = 0; c.grid_size = 16; c.cfa_size = 0; c.cfa_channel = -1;
  c.scale = 2; c.shrink = double(0.9f); c.origin_x = 0.5; c.origin_y = 0.5; c.use_lut = true;
  c.has_rejection = true; c.has_ln = true; c.ln_width = 64; c.ln_height = 43; c.has_fast_mapping = true;
  std::size_t src_n = std::size_t(W) * H, out_n = std::size_t(c.output_width) * c.output_height;
  float *src, *sums, *weights; std::uint8_t* rej; double *h, *norm, *la, *lb, *nodes;
  ck(cudaMalloc(&src, src_n * 4), "src"); ck(cudaMalloc(&sums, out_n * 4), "s"); ck(cudaMalloc(&weights, out_n * 4), "w");
  ck(cudaMalloc(&rej, src_n), "rej"); cudaMemset(sums, 0, out_n * 4); cudaMemset(weights, 0, out_n * 4);
  fill_mask<<<unsigned((src_n + 255) / 256), 256>>>(rej, src_n);
  double hm[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, nm[9] = {0.875, 0.0123, 1.0625, 0.004, 0.0123, 0.0071, 1.03125, 0.002, 0.0123};
  ck(cudaMalloc(&h, 72), "h"); ck(cudaMalloc(&norm, 72), "n"); cudaMemcpy(h, hm, 72, cudaMemcpyHostToDevice); cudaMemcpy(norm, nm, 72, cudaMemcpyHostToDevice);
  std::vector<double> a(64 * 43), b(64 * 43); for (int i = 0; i < 64 * 43; ++i) { a[i] = 1 + 0.01 * std::sin(i * 0.37); b[i] = 0.002 * std::cos(i * 0.11); }
  ck(cudaMalloc(&la, a.size() * 8), "la"); ck(cudaMalloc(&lb, b.size() * 8), "lb"); cudaMemcpy(la, a.data(), a.size() * 8, cudaMemcpyHostToDevice); cudaMemcpy(lb, b.data(), b.size() * 8, cudaMemcpyHostToDevice);
  WbppCoordinateGrid g{1 + (W + 7) / 8, 1 + (H + 7) / 8, 0, 0, 0, 0, 0, 0, 8};
  ck(cudaMalloc(&nodes, std::size_t(g.columns) * g.rows * 16), "nodes");
  double* padded; std::uint32_t* invalid;
  ck(cudaMalloc(&padded, std::size_t(g.columns + 4) * (g.rows + 4) * 16), "pad"); ck(cudaMalloc(&invalid, 4), "inv");
  double* table; ck(cudaMalloc(&table, glass_wbpp_drizzle_overlap_lut_elements() * 8), "lut");
  glass_wbpp_drizzle_build_overlap_lut(table, c.scale, c.shrink, c.kernel);
  ck(cudaDeviceSynchronize(), "setup");
  cudaEvent_t completed; cudaEventCreateWithFlags(&completed, cudaEventDisableTiming); bool recorded = false;
  auto wait = [&] { if (recorded) ck(cudaEventSynchronize(completed), "wait"); recorded = false; };
  int chunks = 0, syncs = 0;
  auto start = std::chrono::steady_clock::now();
  for (int frame = 0; frame < frames; ++frame) {
    // Each frame has its own source samples and distortion nodes.
    fill_source<<<unsigned((src_n + 255) / 256), 256>>>(src, src_n, 1234 + frame);
    fill_nodes<<<(g.columns * g.rows + 255) / 256, 256>>>(nodes, g.columns, g.rows, theta_deg * 3.14159265358979 / 180, 0.37 * frame);
    Tensor query, centers, edges, ln_rows; int capacity_rows = 0; bool padded_once = false;
    for (int origin = 0; origin < c.output_height; origin += rows_per_chunk) {
      int rows = std::min(rows_per_chunk, c.output_height - origin);
      WbppDrizzleConfig r = c; r.output_origin_y = origin; r.output_rows = rows;
      std::size_t points = std::size_t(c.output_width) * rows;
      std::size_t ln_elements = glass_wbpp_drizzle_ln_rows_elements(r);
      if (mode == 0) {
        wait(); ++syncs;
        retire(query); retire(centers); retire(edges); retire(ln_rows);
        reserve(); query = alloc(points * 16); centers = alloc(points * 16); edges = alloc(points * 16);
        ck(cudaMemset(invalid, 0, 4), "memset");
        for (int kind = 1; kind <= 2; ++kind) {
          Tensor& target = kind == 1 ? centers : edges;
          glass_wbpp_drizzle_reference_coordinates(static_cast<double*>(query.p), c.output_width, origin, rows, c.scale, c.origin_x, c.origin_y, kind);
          glass_wbpp_coordinate_grid_points_launch(nodes, padded, static_cast<double*>(query.p), static_cast<double*>(target.p), points, invalid, g);
          glass_wbpp_drizzle_offset_coordinates(static_cast<double*>(target.p), points, c.origin_x, c.origin_y);
        }
      } else {
        if (rows > capacity_rows) {
          wait(); ++syncs; retire(centers); retire(edges);
          reserve(); centers = alloc(points * 16); edges = alloc(points * 16); capacity_rows = rows;
        }
        ck(cudaMemset(invalid, 0, 4), "memset");
        if (!padded_once) { glass_wbpp_coordinate_grid_pad(nodes, padded, invalid, g); padded_once = true; }
        glass_wbpp_drizzle_fast_geometry(padded, static_cast<double*>(centers.p), static_cast<double*>(edges.p), c.output_width, origin, rows, c.scale, c.origin_x, c.origin_y, invalid, g);
      }
      std::uint32_t failed = 0; ck(cudaMemcpy(&failed, invalid, 4, cudaMemcpyDeviceToHost), "flag"); ++syncs;
      if (failed) { std::fprintf(stderr, "invalid geometry %u\n", failed); return 3; }
      if (mode == 0 || !ln_rows.p || ln_rows.bytes < ln_elements * 8) {
        if (mode == 1) { wait(); retire(ln_rows); }
        reserve(); ln_rows = alloc(ln_elements * 8);
      }
      WbppDrizzleAcceleration accel{table, static_cast<double*>(ln_rows.p), ln_rows.bytes / 8};
      glass_wbpp_drizzle_accumulate(src, h, nullptr, static_cast<double*>(centers.p), static_cast<double*>(edges.p), rej, nullptr, norm, la, lb, sums, weights, r, accel);
      ck(cudaEventRecord(completed, 0), "rec"); recorded = true; ++chunks;
    }
    wait(); ++syncs;
    retire(query); retire(centers); retire(edges); retire(ln_rows);
  }
  double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::vector<float> hs(out_n), hw(out_n); cudaMemcpy(hs.data(), sums, out_n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(hw.data(), weights, out_n * 4, cudaMemcpyDeviceToHost);
  std::uint64_t d = 1469598103934665603ULL; for (std::size_t i = 0; i < out_n; ++i) { std::uint32_t x, y; std::memcpy(&x, &hs[i], 4); std::memcpy(&y, &hw[i], 4); d = mix(d ^ x) ^ y; }
  std::printf("FLOW mode=%d theta=%g rows=%d frames=%d chunks=%d allocations=%d host_syncs=%d wall_ms=%.1f per_frame_ms=%.1f digest=%016llx\n",
              mode, theta_deg, rows_per_chunk, frames, chunks, allocations, syncs, wall_ms, wall_ms / frames, (unsigned long long)d);
  return 0;
}
