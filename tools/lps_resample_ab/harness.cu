// A/B harness for the LPS MWT Gaussian passes and Keys upsampling: includes
// cpp/cuda/wbpp_linear_pattern_kernels.cu as one translation unit and compares
// the reference kernels (gaussian_pass_kernel, keys_kernel, mitchell_kernel)
// with the dispatched fast forms (gaussian_pass, keys_resample,
// mitchell_resample) bit for bit.
#include "wbpp_linear_pattern_kernels.cu"
#include <cstdio>
#include <cstdlib>

// Defined in the measurement kernels; never called by this harness.
void glass_wbpp_measurement_normalize_xisf_device(const float*, std::size_t, float*) { std::abort(); }

using namespace glass_wbpp::lps_detail;
static void ck(cudaError_t s, const char* w) { if (s != cudaSuccess) { std::fprintf(stderr, "CUDA %s: %s\n", w, cudaGetErrorString(s)); std::exit(2); } }
__host__ __device__ inline unsigned long long hmix(unsigned long long x) { x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33; return x; }
__device__ double hu(unsigned long long i, unsigned long long seed) { return (hmix(i * 0x9e3779b97f4a7c15ULL ^ seed) >> 11) * (1.0 / 9007199254740992.0); }
// kind 0: sky + noise + stars in [0,1]; 1: binary 0/1 (Keys clamping and the
// central-only fallback); 2: signed values beyond [0,1]; 3: wide dynamic range.
__global__ void fill(float* v, std::size_t n, int kind, unsigned long long seed) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; if (i >= n) return;
  const double u = hu(i, seed);
  double x;
  if (kind == 1) x = u < .5 ? 0 : 1;
  else if (kind == 2) x = (u - .4) * 3;
  else if (kind == 3) x = std::exp((u - .5) * 40) * (hu(i, seed + 1) < .5 ? -1 : 1);
  else x = .12 + (hu(i, seed + 1) - .5) * .01 + (u > .999 ? .8 * hu(i, seed + 2) : 0);
  v[i] = float(x);
}
// Random positive weights expose every fused/unfused rounding choice.
__global__ void random_weights(float* w, int n, unsigned long long seed) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) w[i] = float(.01 + .2 * hu(i, seed));
}
__global__ void mismatches(const float* a, const float* b, std::size_t n, unsigned long long* count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && __float_as_uint(a[i]) != __float_as_uint(b[i])) atomicAdd(count, 1ULL);
}

struct Buffers { float *in = nullptr, *ref = nullptr, *out = nullptr; unsigned long long* count = nullptr; std::size_t cap = 0;
  void ensure(std::size_t n) { if (n <= cap) return; cudaFree(in); cudaFree(ref); cudaFree(out);
    ck(cudaMalloc(&in, n * 4), "in"); ck(cudaMalloc(&ref, n * 4), "ref"); ck(cudaMalloc(&out, n * 4), "out"); cap = n;
    if (!count) ck(cudaMalloc(&count, 8), "count"); } };
static Buffers B;
static int failures = 0;

static unsigned long long compare(std::size_t n) {
  ck(cudaMemset(B.count, 0, 8), "reset");
  mismatches<<<unsigned((n + 255) / 256), 256>>>(B.ref, B.out, n, B.count);
  unsigned long long c; ck(cudaMemcpy(&c, B.count, 8, cudaMemcpyDeviceToHost), "count");
  return c;
}
template<class F> static float timed(F f, int reps) {
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float best = 1e30f;
  for (int r = 0; r < reps; ++r) { cudaEventRecord(a); f(); cudaEventRecord(b); ck(cudaEventSynchronize(b), "run");
    float ms; cudaEventElapsedTime(&ms, a, b); best = std::min(best, ms); }
  cudaEventDestroy(a); cudaEventDestroy(b); return best;
}

static void gaussian_case(int w, int h, int channels, int size, int kind, bool real_weights, int reps) {
  const std::size_t n = std::size_t(w) * h * channels;
  B.ensure(n);
  fill<<<unsigned((n + 255) / 256), 256>>>(B.in, n, kind, 1000 + size * 7 + w);
  float* weights; ck(cudaMalloc(&weights, 2 * size * 4), "weights");
  if (real_weights) mwt_weights<<<1, 1>>>(weights, weights + size, size);
  else random_weights<<<(2 * size + 127) / 128, 128>>>(weights, 2 * size, 99 + size);
  for (int vertical = 0; vertical < 2; ++vertical) {
    const float* wv = weights + (vertical ? size : 0);
    const float ref_ms = timed([&] { gaussian_pass_kernel<<<blocks(n), 128>>>(B.in, B.ref, w, h, channels, wv, size, vertical); }, reps);
    const float new_ms = timed([&] { gaussian_pass(B.in, B.out, w, h, channels, wv, size, vertical); }, reps);
    ck(cudaGetLastError(), "gaussian");
    const unsigned long long bad = compare(n);
    failures += bad != 0;
    std::printf("gauss %dx%dx%d size=%d kind=%d %s %s mismatches=%llu ref_ms=%.2f new_ms=%.2f\n", w, h, channels, size, kind,
                real_weights ? "mwt" : "random", vertical ? "columns" : "rows", bad, ref_ms, new_ms);
  }
  cudaFree(weights);
}

static void keys_case(int sw, int sh, int tw, int th, int channels, int kind, int reps) {
  const std::size_t ns = std::size_t(sw) * sh * channels, nt = std::size_t(tw) * th * channels;
  B.ensure(std::max(ns, nt));
  fill<<<unsigned((ns + 255) / 256), 256>>>(B.in, ns, kind, 2000 + sw + sh);
  const float ref_ms = timed([&] { keys_kernel<<<blocks(nt), 128>>>(B.in, B.ref, sw, sh, tw, th, channels); }, reps);
  const float new_ms = timed([&] { keys_resample(B.in, B.out, sw, sh, tw, th, channels); }, reps);
  ck(cudaGetLastError(), "keys");
  const unsigned long long bad = compare(nt);
  failures += bad != 0;
  std::printf("keys %dx%d->%dx%dx%d kind=%d mismatches=%llu ref_ms=%.2f new_ms=%.2f\n", sw, sh, tw, th, channels, kind, bad, ref_ms, new_ms);
}

static void mitchell_case(int sw, int sh, int tw, int th, int channels, int radius, int kind, int reps) {
  const std::size_t ns = std::size_t(sw) * sh * channels, nt = std::size_t(tw) * th * channels;
  B.ensure(std::max(ns, nt));
  fill<<<unsigned((ns + 255) / 256), 256>>>(B.in, ns, kind, 3000 + sw + sh + radius);
  const float ref_ms = timed([&] { mitchell_kernel<<<blocks(nt), 128>>>(B.in, B.ref, sw, sh, tw, th, channels, radius); }, reps);
  const float new_ms = timed([&] { mitchell_resample(B.in, B.out, sw, sh, tw, th, channels, radius); }, reps);
  ck(cudaGetLastError(), "mitchell");
  const unsigned long long bad = compare(nt);
  failures += bad != 0;
  const MitchellPlan plan = mitchell_plan(sw, sh, tw, th, radius);
  std::printf("mitchell %dx%d->%dx%dx%d radius=%d tile_rows=%d kind=%d mismatches=%llu ref_ms=%.2f new_ms=%.2f\n", sw, sh, tw, th,
              channels, radius, plan.tile_rows, kind, bad, ref_ms, new_ms);
}

int main(int argc, char** argv) {
  const bool full = argc < 2 || std::atoi(argv[1]) != 0;
  const int sizes[] = {3, 5, 9, 17, 33, 65, 129, 257};
  if (full) {
    for (int size : sizes) {
      if (size < 17) continue;
      const double ratio = 9.0 / size;
      mitchell_case(9600, 6422, int(std::nearbyint(9600 * ratio)), int(std::nearbyint(6422 * ratio)), 1,
                    int(1.5 * (double(size) / 9)), 0, 3);
    }
    for (int size : sizes) gaussian_case(9600, 6422, 1, size, 0, true, 3);
    for (int size : sizes) {
      if (size < 17) continue;
      const double ratio = 9.0 / size;
      keys_case(int(std::nearbyint(9600 * ratio)), int(std::nearbyint(6422 * ratio)), 9600, 6422, 1, 0, 3);
    }
  }
  struct G { int w, h, c; } dims[] = {{2047, 300, 1}, {2049, 301, 1}, {2048, 263, 1}, {4100, 517, 1}, {300, 2049, 1},
                                      {1031, 1029, 1}, {4111, 333, 2}, {20, 30, 1}, {1024, 18, 1}, {6151, 290, 1}};
  for (const G& d : dims)
    for (int size : sizes) {
      if (size >= d.w || size >= d.h) continue;
      for (int kind = 0; kind < 4; ++kind) gaussian_case(d.w, d.h, d.c, size, kind, kind != 2, 1);
    }
  struct K { int sw, sh, tw, th, c; } resamples[] = {{5059, 3384, 9600, 6422, 1}, {1, 1, 5, 7, 1}, {3, 2, 3, 2, 1},
      {100, 1, 333, 3, 1}, {1, 100, 7, 1000, 1}, {2, 2, 2049, 33, 1}, {137, 91, 1031, 1029, 2}, {1029, 1031, 1031, 1031, 1},
      {33, 64, 33, 1000, 1}, {517, 300, 4100, 517, 1}, {64, 32, 64, 32, 1}, {31, 17, 4111, 2049, 1}};
  for (const K& k : resamples)
    for (int kind = 0; kind < 4; ++kind) keys_case(k.sw, k.sh, k.tw, k.th, k.c, kind, 1);
  for (int size : sizes) {
    if (size < 17) continue;
    const double ratio = 9.0 / size;
    for (const G& d : dims)
      if (size < d.w && size < d.h) {
        const int dw = int(std::nearbyint(d.w * ratio)), dh = int(std::nearbyint(d.h * ratio));
        if (dw >= 1 && dh >= 1) for (int kind = 0; kind < 4; ++kind) keys_case(dw, dh, d.w, d.h, d.c, kind, 1);
      }
  }
  // Mitchell: every MWT downsample of the shapes above, then edge cases
  // (radius near the image size, 1-pixel outputs, two channels, column-first).
  for (int size : sizes) {
    if (size < 17) continue;
    const double ratio = 9.0 / size;
    const int radius = int(1.5 * (double(size) / 9));
    for (const G& d : dims)
      if (size < d.w && size < d.h) {
        const int dw = int(std::nearbyint(d.w * ratio)), dh = int(std::nearbyint(d.h * ratio));
        if (dw >= 1 && dh >= 1) for (int kind = 0; kind < 4; ++kind) mitchell_case(d.w, d.h, dw, dh, d.c, radius, kind, 1);
      }
  }
  struct M { int sw, sh, tw, th, c, radius; } mitchells[] = {{300, 200, 1, 1, 1, 42}, {300, 200, 7, 5, 1, 42},
      {90, 87, 30, 29, 1, 42}, {86, 400, 9, 40, 1, 42}, {43, 43, 4, 4, 1, 42}, {400, 30, 40, 3, 1, 42},
      {1000, 700, 999, 699, 1, 2}, {1000, 700, 1000, 700, 2, 5}, {5, 3, 2, 1, 1, 2}, {2049, 1031, 77, 33, 1, 21}};
  for (const M& m : mitchells)
    for (int kind = 0; kind < 4; ++kind) mitchell_case(m.sw, m.sh, m.tw, m.th, m.c, m.radius, kind, 1);
  std::printf("FAILURES=%d\n", failures);
  return failures != 0;
}
