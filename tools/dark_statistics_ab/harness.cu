// A/B harness for dark optimization: includes one version of
// cpp/cuda/wbpp_dark_optimization_kernels.cu as a single translation unit and
// prints every result field of glass_wbpp_dark_optimization (host-input path,
// parallel objective) for synthetic lights/darks. The device-input path uses
// the same per-channel statistics helper. Each case also runs with
// flush-to-zero and denormals-are-zero set in the calling thread.
#include "wbpp_dark_optimization_kernels.cu"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>
#include <xmmintrin.h>

// Calibration workspace members used only by the device-input path.
std::unique_lock<std::mutex> WbppCalibrationWorkspace::acquire() { std::abort(); }
char* WbppCalibrationWorkspace::allocate(std::size_t) { std::abort(); }
void WbppCalibrationWorkspace::deallocate(char*, std::size_t) noexcept { std::abort(); }
int WbppCalibrationWorkspace::device_id() const { std::abort(); }
void WbppCalibrationWorkspace::record_transfer(std::size_t, std::size_t, std::size_t) const { std::abort(); }

static unsigned long long bits(double v) { unsigned long long b; std::memcpy(&b, &v, 8); return b; }
// Scheduling fields exist only in the current version; print them to stderr
// so stdout stays comparable between builds.
template<class T, class = void> struct Scheduling { static void print(const T&) {} };
template<class T> struct Scheduling<T, std::void_t<decltype(std::declval<T>().row_combination)>> {
  static void print(const T& r) {
    std::fprintf(stderr, " %s buffer=%llu readback=%llu arguments=%llu syncs=%d", r.row_combination.c_str(),
                 (unsigned long long)r.host_row_buffer_bytes, (unsigned long long)r.readback_bytes,
                 (unsigned long long)r.host_value_argument_bytes, r.synchronizations);
  }
};
static bool same(const WbppDarkOptimizationResult& a, const WbppDarkOptimizationResult& b) {
  return a.factors == b.factors && a.evaluations == b.evaluations && a.retained == b.retained &&
         std::memcmp(a.medians.data(), b.medians.data(), a.medians.size() * 8) == 0 &&
         std::memcmp(a.mads.data(), b.mads.data(), a.mads.size() * 8) == 0 &&
         std::memcmp(a.thresholds.data(), b.thresholds.data(), a.thresholds.size() * 8) == 0 && a.disabled == b.disabled;
}
static unsigned bitsf(float v) { unsigned b; std::memcpy(&b, &v, 4); return b; }

int main() {
  struct Case { int w, h, channels, bin; float threshold; int kind, window = 0; };
  // kind 0: realistic dark (bias-subtracted noise, hot pixels, negatives, zeros);
  // 1: quantized to 1/65535 with many exact zeros; 2: mostly constant dark.
  // Case 7 disables optimization (fewer than 16 retained pixels); case 8 has
  // fewer than two objective samples. Cases 10 and 11 use 1-pixel and
  // 1024-pixel optimization windows.
  const Case cases[] = {{9600, 6422, 1, 1, 0.f, 0}, {9600, 6422, 1, 1, 0.f, 1}, {1201, 801, 1, 1, 0.f, 0},
                        {1200, 800, 1, 2, 0.f, 1}, {640, 480, 3, 1, 0.f, 0}, {640, 481, 1, 1, 0.002f, 0},
                        {333, 222, 1, 1, 0.f, 2}, {64, 48, 1, 1, 0.5f, 0}, {2, 1, 1, 1, 0.f, 0},
                        {9600, 6422, 3, 2, 0.f, 0}, {1201, 801, 1, 1, 0.f, 0, 1}, {9600, 6422, 1, 1, 0.f, 0, 1024}};
  for (std::size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
    const Case k = cases[c];
    const std::size_t n = std::size_t(k.w) * k.h;
    std::vector<float> target(n * k.channels), dark(n * k.channels);
    std::mt19937_64 rng(1234 + c);
    std::normal_distribution<double> noise(0, 1);
    std::uniform_real_distribution<double> u(0, 1);
    for (std::size_t i = 0; i < n * k.channels; ++i) {
      double d = 0.0004 * noise(rng);
      if (u(rng) < 0.002) d += 0.02 + 0.2 * u(rng);
      if (k.kind == 1) d = std::nearbyint(d * 65535.0) / 65535.0 + 0.0;
      if (k.kind == 2) d = u(rng) < 0.995 ? 0.001 : 0.003;
      const double sky = 0.12 + 0.003 * noise(rng);
      dark[i] = float(d);
      target[i] = float(sky + 0.97 * d);
    }
    double best = 1e30; WbppDarkOptimizationResult r;
    for (int rep = 0; rep < 2; ++rep) {
      auto t0 = std::chrono::steady_clock::now();
      r = glass_wbpp_dark_optimization(target.data(), dark.data(), k.w, k.h, k.channels, k.channels, 3.f, k.threshold, k.window, k.bin, true);
      cudaDeviceSynchronize();
      best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    std::printf("case=%zu %dx%dx%d bin=%d thr=%g window=%d disabled=%d", c, k.w, k.h, k.channels, k.bin, k.threshold, k.window, int(r.disabled));
    for (std::size_t i = 0; i < r.factors.size(); ++i) std::printf(" f%zu=%08x e%zu=%d", i, bitsf(r.factors[i]), i, r.evaluations[i]);
    for (std::size_t i = 0; i < r.medians.size(); ++i)
      std::printf(" m%zu=%016llx mad%zu=%016llx t%zu=%016llx kept%zu=%llu", i, bits(r.medians[i]), i, bits(r.mads[i]), i,
                  bits(r.thresholds[i]), i, (unsigned long long)r.retained[i]);
    // Flush-to-zero and denormals-are-zero in the calling thread: the host
    // combination must step aside and the result must not change.
    const unsigned csr = _mm_getcsr();
    _mm_setcsr(csr | 0x8040u);
    const WbppDarkOptimizationResult flushed = glass_wbpp_dark_optimization(target.data(), dark.data(), k.w, k.h,
        k.channels, k.channels, 3.f, k.threshold, k.window, k.bin, true);
    _mm_setcsr(csr);
    std::printf(" ftz_daz=%s best_ms=%.1f\n", same(r, flushed) ? "same" : "DIFFERENT", best);
    std::fprintf(stderr, "case=%zu", c);
    Scheduling<WbppDarkOptimizationResult>::print(r);
    std::fprintf(stderr, " | ftz_daz");
    Scheduling<WbppDarkOptimizationResult>::print(flushed);
    std::fprintf(stderr, "\n");
  }
  return 0;
}
