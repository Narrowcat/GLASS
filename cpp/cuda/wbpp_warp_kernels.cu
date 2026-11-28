#include "wbpp_warp.hpp"
#include "wbpp_real.cuh"

#include <cuda_runtime.h>
#include <cmath>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

__device__ void increment(std::uint64_t* value) {
  atomicAdd(reinterpret_cast<unsigned long long*>(value), 1ULL);
}

template <class T>
__global__ void validate_source(const T* source, std::size_t n, WbppWarpStatistics* stats) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && !isfinite(source[i])) increment(&stats->invalid_source);
}

__device__ int reflected(int index, int extent) {
  const int position = index < 0 ? -index : index >= extent ? 2 * extent - 2 - index : index;
  return max(0, min(extent - 1, position));
}

template<class Real>
__device__ bool coordinates(Real x, Real y, const WbppWarpOptions& options, Real& u, Real& v,
                            const double* coordinate_map = nullptr) {
  using namespace glass_real;
  if (coordinate_map) {
    const std::size_t index = (static_cast<std::size_t>(to_int(y) - options.origin_y) *
        options.reference_width + to_int(x)) * 2;
    u = Real(coordinate_map[index]);
    v = Real(coordinate_map[index + 1]);
    return isfinite_(u) && isfinite_(v) && u >= Real(0.0) && v >= Real(0.0) &&
           u < options.source_width && v < options.source_height;
  }
  const double* h = options.matrix;
  const Real denominator = fma_rn(Real(h[6]), x, fma_rn(Real(h[7]), y, Real(h[8])));
  const Real reciprocal = Real(1.0) / denominator;
  u = fma_rn(Real(h[0]), x, fma_rn(Real(h[1]), y, Real(h[2]))) * reciprocal;
  v = fma_rn(Real(h[3]), x, fma_rn(Real(h[4]), y, Real(h[5]))) * reciprocal;
  return isfinite_(u) && isfinite_(v) && u >= Real(0.0) && v >= Real(0.0) &&
         u < options.source_width && v < options.source_height;
}

template<class Real>
__global__ void reference_row_domains(std::uint8_t* flags, const double* coordinate_map, WbppWarpOptions options) {
  using namespace glass_real;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = static_cast<std::size_t>(options.reference_width) * options.output_height;
  if (i >= n) return;
  const int x = static_cast<int>(i % options.reference_width);
  const int y = static_cast<int>(i / options.reference_width) + options.origin_y;
  Real u, v;
  const bool valid = coordinates<Real>(x, y, options, u, v, coordinate_map);
  bool interior = false;
  if (valid) {
    const int ix = to_int(u), iy = to_int(v);
    const int order = options.interpolation - 1;
    interior = ix >= order - 1 && ix + order < options.source_width &&
               iy >= order - 1 && iy + order < options.source_height;
  }
  flags[i] = static_cast<std::uint8_t>((valid ? 1 : 0) | (interior ? 2 : 0));
}

__global__ void pair_valid_row_points(std::uint8_t* flags, int width, int height) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= height) return;
  auto* current = flags + static_cast<std::size_t>(row) * width;
  int previous = -1;
  // The packed valid-point ordinal, not absolute x parity, chooses the native
  // two-point arithmetic path. Complete rows preserve this under cropping.
  for (int x = 0; x < width; ++x) {
    if (!(current[x] & 1)) continue;
    if (previous < 0) previous = x;
    else {
      if ((current[x] & 2) && (current[previous] & 2)) {
        current[x] |= 4;
        current[previous] |= 4;
      }
      previous = -1;
    }
  }
}

template<class Real>
__device__ Real sinc(Real value) {
  using namespace glass_real;
  const Real angle = value * Real(kPi);
  return angle > Real(1.0e-7) ? sin_(angle) / angle : Real(1.0);
}

template<class Real>
__device__ void direct_weights(Real phase, Real* weights, int order) {
  using namespace glass_real;
  Real mass = Real(0.0), first_moment = Real(0.0), first = Real(0.0), second = Real(0.0);
  for (int tap = 0; tap < 2 * order; ++tap) {
    const Real displacement = (tap - order + 1) - phase;
    const Real distance = abs_(displacement);
    weights[tap] = distance < order ? sinc<Real>(distance) * sinc<Real>(distance / order) : Real(0.0);
    mass += weights[tap];
    first_moment += weights[tap] * displacement;
    first += displacement;
    second += displacement * displacement;
  }
  const Real determinant = Real(2.0) * order * second - first * first;
  const Real missing_mass = Real(1.0) - mass;
  const Real constant = (missing_mass * second + first_moment * first) / determinant;
  const Real slope = (-Real(2.0) * order * first_moment - missing_mass * first) / determinant;
  for (int tap = 0; tap < 2 * order; ++tap)
    weights[tap] = weights[tap] + constant + slope * ((tap - order + 1) - phase);
}

template<class Real>
__device__ void weights(Real phase, Real* values, const double* lut, bool fused, int order) {
  using namespace glass_real;
  if (!lut) {
    direct_weights<Real>(phase, values, order);
    return;
  }
  const Real location = Real(4096.0) * phase;
  const int node = min(to_int(location), 4095);
  const Real fraction = location - node;
  for (int tap = 0; tap < 2 * order; ++tap) {
    const Real lower = Real(lut[tap * 4097 + node]);
    const Real upper = Real(lut[tap * 4097 + node + 1]);
    values[tap] = fused ? fma_rn(fraction, upper - lower, lower)
                        : lower + fraction * (upper - lower);
  }
}

template <class Real, class T>
__device__ Real sample_lanczos(
    const T* source, int width, int height, Real x, Real y,
    Real threshold, const double* lut, bool paired_interior, int order) {
  using namespace glass_real;
  const int cx = to_int(x), cy = to_int(y);
  Real wx[10], wy[10];
  weights<Real>(x - cx, wx, lut, true, order);
  weights<Real>(y - cy, wy, lut, !paired_interior, order);
  Real positive = Real(0.0), negative = Real(0.0), positive_weight = Real(0.0), negative_weight = Real(0.0);
  for (int row = 0; row < 2 * order; ++row) {
    const int sy = reflected(cy + row - order + 1, height);
    for (int column = 0; column < 2 * order; ++column) {
      const int sx = reflected(cx + column - order + 1, width);
      const Real weight = wx[column] * wy[row];
      const Real product = static_cast<Real>(Real(source[static_cast<std::size_t>(sy) * width + sx])) * weight;
      if (product < Real(0.0)) {
        negative -= product;
        negative_weight -= weight;
      } else {
        positive += product;
        positive_weight += weight;
      }
    }
  }
  if (threshold >= Real(0.0)) {
    if (positive == Real(0.0)) return Real(0.0);
    const Real ratio = negative / positive;
    if (ratio >= Real(1.0)) return positive / positive_weight;
    if (ratio > threshold) {
      const Real transition = (ratio - threshold) / (Real(1.0) - threshold);
      const Real factor = fma_rn(-transition, transition, Real(1.0));
      negative *= factor;
      negative_weight *= factor;
    }
  }
  return (positive - negative) / (positive_weight - negative_weight);
}

__device__ int clamped(int index, int extent) { return max(0, min(index, extent - 1)); }

__device__ int half_reflected(int index, int extent) {
  return index < 0 ? -index - 1 : index >= extent ? 2 * extent - 1 - index : index;
}

template<class Real>
__device__ Real filter_value(Real t, const double* c, bool fused) {
  using namespace glass_real;
  t = abs_(t);
  if (t < Real(1.0))
    return fused ? fma_rn(t * t, fma_rn(t, Real(c[0]), Real(c[1])), Real(c[2]))
                 : Real(c[2]) + t * t * (Real(c[1]) + t * Real(c[0]));
  return fused ? fma_rn(t, fma_rn(t, fma_rn(t, Real(c[3]), Real(c[4])), Real(c[5])), Real(c[6]))
               : Real(c[6]) + t * (Real(c[5]) + t * (Real(c[4]) + t * Real(c[3])));
}

template <class Real, class T>
__device__ Real sample_filter(const T* source, Real x, Real y, const WbppWarpOptions& o) {
  using namespace glass_real;
  const int rx = min(o.filter_radius, o.source_width), ry = min(o.filter_radius, o.source_height);
  const bool horizontal = rx >= ry;
  const int inner_radius = horizontal ? rx : ry, outer_radius = horizontal ? ry : rx;
  const int inner_extent = horizontal ? o.source_width : o.source_height;
  const int outer_extent = horizontal ? o.source_height : o.source_width;
  const Real inner_coordinate = horizontal ? x : y, outer_coordinate = horizontal ? y : x;
  const int ci = clamped(to_int(rint_(inner_coordinate)), inner_extent);
  const int co = clamped(to_int(rint_(outer_coordinate)), outer_extent);
  const Real di = inner_coordinate - ci, d_o = outer_coordinate - co;
  const Real si = Real(2.0) / (inner_radius + Real(.5)), so = Real(2.0) / (outer_radius + Real(.5));
  Real inner_weight_sum = Real(0.0);
  for (int tap = -inner_radius; tap <= inner_radius; ++tap)
    inner_weight_sum += filter_value<Real>(si * (tap - di), o.filter_coefficients, false);
  Real outer_sum = Real(0.0), outer_weight_sum = Real(0.0);
  for (int outer = -outer_radius; outer <= outer_radius; ++outer) {
    const Real wo = filter_value<Real>(so * (outer - d_o), o.filter_coefficients, true);
    outer_weight_sum += wo;
    const int po = half_reflected(co + outer, outer_extent);
    Real sum = Real(0.0);
    int inner = -inner_radius;
    const int central_end = min(inner_radius, inner_extent - ci - 1);
    for (; ci + inner < 0; ++inner) {
      const int pi = half_reflected(ci + inner, inner_extent);
      const std::size_t index = horizontal ? static_cast<std::size_t>(po) * o.source_width + pi
                                           : static_cast<std::size_t>(pi) * o.source_width + po;
      const Real wi = filter_value<Real>(si * (inner - di), o.filter_coefficients, false);
      sum += static_cast<Real>(Real(source[index])) * wi;
    }
    // The installed AVX2 evaluator fuses the first central tap, then accumulates
    // complete eight-sample blocks in two sets of four independent lanes.
    {
      const int pi = ci + inner;
      const std::size_t index = horizontal ? static_cast<std::size_t>(po) * o.source_width + pi
                                           : static_cast<std::size_t>(pi) * o.source_width + po;
      sum = fma_rn(static_cast<Real>(Real(source[index])),
                filter_value<Real>(si * (inner - di), o.filter_coefficients, false), sum);
      ++inner;
    }
    if (horizontal && inner + 7 <= central_end) {
      Real lanes[8] = {};
      for (; inner + 7 <= central_end; inner += 8)
        for (int lane = 0; lane < 8; ++lane) {
          const int pi = ci + inner + lane;
          const std::size_t index = horizontal ? static_cast<std::size_t>(po) * o.source_width + pi
                                               : static_cast<std::size_t>(pi) * o.source_width + po;
          lanes[lane] = fma_rn(static_cast<Real>(Real(source[index])),
              filter_value<Real>(si * (inner + lane - di), o.filter_coefficients, false), lanes[lane]);
        }
      sum += ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5])) +
             ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
    }
    for (; inner <= inner_radius; ++inner) {
      const int pi = half_reflected(ci + inner, inner_extent);
      const std::size_t index = horizontal ? static_cast<std::size_t>(po) * o.source_width + pi
                                           : static_cast<std::size_t>(pi) * o.source_width + po;
      sum += static_cast<Real>(Real(source[index])) *
             filter_value<Real>(si * (inner - di), o.filter_coefficients, false);
    }
    outer_sum = fma_rn(sum / inner_weight_sum, wo, outer_sum);
  }
  return outer_sum / outer_weight_sum;
}

template<class Real>
__device__ void cubic_weights(Real t, Real* c, bool bspline) {
  using namespace glass_real;
  const Real t2 = t * t, t3 = t2 * t;
  if (bspline) {
    const Real a = Real(1.0) - t, a2 = fma_rn(-t, a, a), sixth = Real(1.0) / Real(6.0);
    c[0] = fma_rn(-t, a2, a2) * sixth;
    c[1] = fma_rn(sixth, fma_rn(Real(3.0), t3, -(Real(6.0) * t2)), Real(2.0) / Real(3.0));
    c[2] = fma_rn(Real(.5), t, fma_rn(Real(.5), t2, -(Real(.5) * t3))) + sixth;
    c[3] = t3 * sixth;
  } else {
    c[0] = fma_rn(-t, Real(.5), t2 - Real(.5) * t3);
    c[1] = (t3 + Real(.5) * t3) - (t2 + t2) - Real(.5) * t2 + Real(1.0);
    c[2] = fma_rn(t, Real(.5), (t2 + t2) - (t3 + Real(.5) * t3));
    c[3] = Real(.5) * t3 - Real(.5) * t2;
  }
}

template<class Real>
__device__ Real cubic_dot(const Real* p, const Real* c, bool bspline, Real clamp, int row) {
  using namespace glass_real;
  if (bspline) {
    const Real first = fma_rn(c[0], p[0], c[1] * p[1]);
    const Real second = row == 0 || row == 3 ? fma_rn(c[3], p[3], c[2] * p[2])
                                             : fma_rn(c[2], p[2], c[3] * p[3]);
    return first + second;
  }
  const Real middle = row == 2 || row < 0 ? fma_rn(p[1], c[1], p[2] * c[2])
                                           : fma_rn(p[2], c[2], p[1] * c[1]);
  const Real ends = fma_rn(p[0], c[0], p[3] * c[3]);
  return -ends < middle * clamp ? middle + ends : middle / (c[1] + c[2]);
}

template <class Real, class T>
__device__ Real sample_other(const T* source, Real x, Real y, const WbppWarpOptions& o) {
  using namespace glass_real;
  const int w = o.source_width, h = o.source_height;
  if (o.interpolation == 0) {
    const int ix = clamped(to_int(floor_(x + Real(.5))), w);
    const int iy = clamped(to_int(floor_(y + Real(.5))), h);
    return static_cast<Real>(Real(source[static_cast<std::size_t>(iy) * w + ix]));
  }
  if (o.interpolation >= 7) return sample_filter<Real>(source, x, y, o);
  const int ix = to_int(x), iy = to_int(y);
  const Real dx = x - ix, dy = y - iy;
  if (o.interpolation == 1) {
    const Real a = Real(source[static_cast<std::size_t>(iy) * w + ix]);
    const Real b = Real(source[static_cast<std::size_t>(iy) * w + clamped(ix + 1, w)]);
    const Real c = Real(source[static_cast<std::size_t>(clamped(iy + 1, h)) * w + ix]);
    const Real d = Real(source[static_cast<std::size_t>(clamped(iy + 1, h)) * w + clamped(ix + 1, w)]);
    const Real top = fma_rn(Real(1.0) - dx, a, dx * b);
    const Real bottom = fma_rn(Real(1.0) - dx, c, dx * d);
    return fma_rn(dy, bottom, fma_rn(-dy, top, top));
  }
  const bool bspline = o.interpolation == 3;
  Real wx[4], wy[4], rows[4];
  cubic_weights<Real>(dx, wx, bspline);
  cubic_weights<Real>(dy, wy, bspline);
  for (int row = 0; row < 4; ++row) {
    Real p[4];
    const int sy = clamped(iy + row - 1, h);
    for (int col = 0; col < 4; ++col) {
      const int sx = col == 3 && ix == w - 1 ? max(0, w - 2) : clamped(ix + col - 1, w);
      p[col] = Real(source[static_cast<std::size_t>(sy) * w + sx]);
    }
    rows[row] = cubic_dot<Real>(p, wx, bspline, o.clamping_threshold, row);
  }
  if (bspline) {
    const Real u = Real(1.0) - dy, u2 = fma_rn(-dy, u, u), u3 = fma_rn(-dy, u2, u2);
    Real result = fma_rn(u3, rows[0], (dy * dy) * dy * rows[3]) * (Real(1.0) / Real(6.0));
    result = fma_rn(wy[1], rows[1], result);
    return fma_rn(wy[2], rows[2], result);
  }
  return cubic_dot<Real>(rows, wy, false, o.clamping_threshold, -1);
}

template <class Real, class Source, class Output>
__global__ void warp(
    const Source* source, Output* output, std::uint8_t* valid, const std::uint8_t* row_pairs,
    const double* coordinate_map, const double* lut,
    WbppWarpOptions options, WbppWarpStatistics* stats) {
  using namespace glass_real;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = static_cast<std::size_t>(options.output_width) * options.output_height;
  if (i >= n) return;
  const Real x = static_cast<Real>(i % options.output_width) + options.origin_x;
  const Real y = static_cast<Real>(i / options.output_width) + options.origin_y;
  Real u, v;
  const bool inside = coordinates<Real>(x, y, options, u, v, coordinate_map);
  valid[i] = static_cast<std::uint8_t>(inside);
  if (!inside) {
    output[i] = static_cast<Output>(options.fill_value);
    increment(&stats->outside);
    return;
  }
  increment(&stats->inside);
  const bool lanczos = options.interpolation >= 4 && options.interpolation <= 6;
  const bool paired = lanczos && options.use_lut && (row_pairs[
      (i / options.output_width) * options.reference_width + to_int(x)] & 4);
  Real sample;
  if (lanczos)
    sample = sample_lanczos<Real>(source, options.source_width, options.source_height,
                           u, v, options.clamping_threshold, options.use_lut ? lut : nullptr,
                           paired, options.interpolation - 1);
  else
    sample = sample_other<Real>(source, u, v, options);
  if (!isfinite_(sample)) increment(&stats->invalid_output);
  if (options.clip_output) {
    if (sample < Real(0.0)) increment(&stats->clipped_low);
    if (sample > Real(1.0)) increment(&stats->clipped_high);
    sample = min_(Real(1.0), max_(Real(0.0), sample));
  }
  const Output stored = static_cast<Output>(sample);
  if (isfinite_(sample) && !isfinite_(stored)) increment(&stats->invalid_output);
  output[i] = stored;
}

// UInt16 interpolation uses a separate 65535-phase Float32 LUT and quantizes
// the interpolated DN before conversion to a Float32 output image. Arithmetic
// follows the installed PCL integer operator and moments helper (0xd6420).
template<class Real>
__device__ void integer_weights(Real phase, float* values, const float* lut, int order) {
  using namespace glass_real;
  const int node = to_int(rint_(phase * Real(65535.0)));
  const Real d = node * (Real(1.0) / Real(65535.0));
  Real s1 = Real(0.0), s2 = Real(0.0), m0 = Real(0.0), m1 = Real(0.0);
  for (int tap = 0; tap < 2 * order; ++tap) {
    const int j = tap - order + 1;
    values[tap] = lut[abs(j * 65535 - node)];
    const Real t = j - d;
    s1 += t;
    s2 += t * t;
    m0 += static_cast<Real>(values[tap]);
    m1 += static_cast<Real>(values[tap]) * t;
  }
  const Real inverse = Real(1.0) / fma_rn(Real(2.0) * order, s2, -(s1 * s1));
  const Real numerator = fma_rn(Real(1.0) - m0, s2, m1 * s1);
  const Real slope = fma_rn(-m1, Real(2.0) * order, -((Real(1.0) - m0) * s1)) * inverse;
  const int fused_end = (2 * order / 4) * 4;
  for (int tap = 0; tap < 2 * order; ++tap) {
    const Real first = fma_rn(inverse, numerator, static_cast<Real>(values[tap]));
    const Real t = (tap - order + 1) - d;
    values[tap] = static_cast<float>(tap < fused_end ? fma_rn(slope, t, first)
                                                     : first + slope * t);
  }
}

template<class Real>
__device__ Real sample_lanczos_uint16(
    const std::uint16_t* source, int width, int height, Real x, Real y,
    Real threshold, const float* lut, int order) {
  using namespace glass_real;
  const int cx = to_int(x), cy = to_int(y);
  float wx[10], wy[10];
  integer_weights<Real>(x - cx, wx, lut, order);
  integer_weights<Real>(y - cy, wy, lut, order);
  Real positive = Real(0.0), negative = Real(0.0), positive_weight = Real(0.0), negative_weight = Real(0.0);
  for (int row = 0; row < 2 * order; ++row) {
    const int sy = reflected(cy + row - order + 1, height);
    for (int column = 0; column < 2 * order; ++column) {
      const int raw_x = cx + column - order + 1;
      const int sx = reflected(raw_x, width);
      // Multiplication must take place in Float32 before promotion to Double.
      const Real weight = static_cast<Real>(wx[column] * wy[row]);
      const Real value = Real(source[static_cast<std::size_t>(sy) * width + sx]);
      const Real product = value * weight;
      if (product < Real(0.0)) {
        negative = raw_x >= 0 && raw_x < width ? fma_rn(-value, weight, negative) : negative - product;
        negative_weight -= weight;
      } else {
        positive = raw_x >= 0 && raw_x < width ? fma_rn(value, weight, positive) : positive + product;
        positive_weight += weight;
      }
    }
  }
  if (threshold >= Real(0.0)) {
    if (positive == Real(0.0)) return Real(0.0);
    const Real ratio = negative / positive;
    if (ratio >= Real(1.0)) return positive / positive_weight;
    if (ratio > threshold) {
      const Real transition = (ratio - threshold) / (Real(1.0) - threshold);
      const Real factor = fma_rn(-transition, transition, Real(1.0));
      negative *= factor;
      negative_weight *= factor;
    }
  }
  return (positive - negative) / (positive_weight - negative_weight);
}

template<class Real>
__global__ void warp_uint16(
    const std::uint16_t* source, float* output, std::uint8_t* valid,
    const double* coordinate_map, const float* lut,
    WbppWarpOptions options, WbppWarpStatistics* stats) {
  using namespace glass_real;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t n = static_cast<std::size_t>(options.output_width) * options.output_height;
  if (i >= n) return;
  const Real x = static_cast<Real>(i % options.output_width) + options.origin_x;
  const Real y = static_cast<Real>(i / options.output_width) + options.origin_y;
  Real u, v;
  const bool inside = coordinates<Real>(x, y, options, u, v, coordinate_map);
  valid[i] = static_cast<std::uint8_t>(inside);
  if (!inside) {
    output[i] = static_cast<float>(options.fill_value);
    increment(&stats->outside);
    return;
  }
  increment(&stats->inside);
  const bool lanczos = options.interpolation >= 4 && options.interpolation <= 6;
  Real sample = lanczos
      ? sample_lanczos_uint16<Real>(source, options.source_width, options.source_height,
                             u, v, options.clamping_threshold, lut, options.interpolation - 1)
      : sample_other<Real>(source, u, v, options);
  if (!isfinite_(sample)) {
    increment(&stats->invalid_output);
    output[i] = 0.0f;
    return;
  }
  if (sample < Real(0.0)) increment(&stats->clipped_low);
  if (sample > Real(65535.0)) increment(&stats->clipped_high);
  sample = min_(Real(65535.0), max_(Real(0.0), sample));
  const int code = to_int(rint_(sample));
  // PixelInterpolation<UInt16PixelTraits> rounds in source units first.
  output[i] = static_cast<float>(code) * (1.0f / 65535.0f);
}

}  // namespace

void glass_wbpp_warp_validate(
    const void* source, bool source_double, std::size_t count, WbppWarpStatistics* statistics) {
  const auto blocks = static_cast<unsigned int>((count + 255) / 256);
  if (source_double)
    validate_source<<<blocks, 256>>>(static_cast<const double*>(source), count, statistics);
  else
    validate_source<<<blocks, 256>>>(static_cast<const float*>(source), count, statistics);
}

void glass_wbpp_warp_launch(
    const void* source, bool source_double, void* output, bool output_double,
    std::uint8_t* valid, std::uint8_t* row_pairs, const double* coordinate_map,
    const double* constant_lut, const WbppWarpOptions& options,
    WbppWarpStatistics* statistics) {
  const auto count = static_cast<std::size_t>(options.output_width) * options.output_height;
  const auto blocks = static_cast<unsigned int>((count + 127) / 128);
  if (options.use_lut && options.interpolation >= 4 && options.interpolation <= 6) {
    const auto domain_count = static_cast<std::size_t>(options.reference_width) * options.output_height;
    glass_real::dispatch(glass_real::Component::warp, [&](auto tag) {
    using Real = decltype(tag);
    reference_row_domains<Real><<<static_cast<unsigned int>((domain_count + 255) / 256), 256>>>(row_pairs, coordinate_map, options);
  });
    pair_valid_row_points<<<(options.output_height + 127) / 128, 128>>>(
        row_pairs, options.reference_width, options.output_height);
  }
  if (source_double && output_double)
    glass_real::dispatch(glass_real::Component::warp, [&](auto tag) {
    using Real = decltype(tag);
    warp<Real><<<blocks, 128>>>(static_cast<const double*>(source), static_cast<double*>(output), valid, row_pairs, coordinate_map, constant_lut, options, statistics);
  });
  else if (source_double)
    glass_real::dispatch(glass_real::Component::warp, [&](auto tag) {
    using Real = decltype(tag);
    warp<Real><<<blocks, 128>>>(static_cast<const double*>(source), static_cast<float*>(output), valid, row_pairs, coordinate_map, constant_lut, options, statistics);
  });
  else if (output_double)
    glass_real::dispatch(glass_real::Component::warp, [&](auto tag) {
    using Real = decltype(tag);
    warp<Real><<<blocks, 128>>>(static_cast<const float*>(source), static_cast<double*>(output), valid, row_pairs, coordinate_map, constant_lut, options, statistics);
  });
  else
    glass_real::dispatch(glass_real::Component::warp, [&](auto tag) {
    using Real = decltype(tag);
    warp<Real><<<blocks, 128>>>(static_cast<const float*>(source), static_cast<float*>(output), valid, row_pairs, coordinate_map, constant_lut, options, statistics);
  });
}

void glass_wbpp_warp_uint16_launch(
    const std::uint16_t* source, float* output, std::uint8_t* valid,
    const double* coordinate_map, const float* constant_lut,
    const WbppWarpOptions& options, WbppWarpStatistics* statistics) {
  const auto count = static_cast<std::size_t>(options.output_width) * options.output_height;
  glass_real::dispatch(glass_real::Component::warp, [&](auto tag) {
    using Real = decltype(tag);
    warp_uint16<Real><<<static_cast<unsigned int>((count + 127) / 128), 128>>>(
      source, output, valid, coordinate_map, constant_lut, options, statistics);
  });
}
