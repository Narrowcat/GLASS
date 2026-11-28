#pragma once
#include "wbpp_warp.hpp"
#include "wbpp_final_integration.hpp"
#include "wbpp_masters.hpp"
#include "wbpp_real.cuh"
namespace s7_baseline_warp {
constexpr double kPi=3.141592653589793238462643383279502884;
__device__ int reflected(int index, int extent) {
  const int position = index < 0 ? -index : index >= extent ? 2 * extent - 2 - index : index;
  return max(0, min(extent - 1, position));
}
__device__ bool coordinates(double x, double y, const WbppWarpOptions& options, double& u, double& v,
                            const double* coordinate_map = nullptr) {
  if (coordinate_map) {
    const std::size_t index = (static_cast<std::size_t>(static_cast<int>(y) - options.origin_y) *
        options.reference_width + static_cast<int>(x)) * 2;
    u = coordinate_map[index];
    v = coordinate_map[index + 1];
    return isfinite(u) && isfinite(v) && u >= 0.0 && v >= 0.0 &&
           u < options.source_width && v < options.source_height;
  }
  const double* h = options.matrix;
  const double denominator = fma(h[6], x, fma(h[7], y, h[8]));
  const double reciprocal = 1.0 / denominator;
  u = fma(h[0], x, fma(h[1], y, h[2])) * reciprocal;
  v = fma(h[3], x, fma(h[4], y, h[5])) * reciprocal;
  return isfinite(u) && isfinite(v) && u >= 0.0 && v >= 0.0 &&
         u < options.source_width && v < options.source_height;
}
__device__ double sinc(double value) {
  const double angle = value * kPi;
  return angle > 1.0e-7 ? sin(angle) / angle : 1.0;
}
__device__ void direct_weights(double phase, double* weights, int order) {
  double mass = 0.0, first_moment = 0.0, first = 0.0, second = 0.0;
  for (int tap = 0; tap < 2 * order; ++tap) {
    const double displacement = (tap - order + 1) - phase;
    const double distance = fabs(displacement);
    weights[tap] = distance < order ? sinc(distance) * sinc(distance / order) : 0.0;
    mass += weights[tap];
    first_moment += weights[tap] * displacement;
    first += displacement;
    second += displacement * displacement;
  }
  const double determinant = 2.0 * order * second - first * first;
  const double missing_mass = 1.0 - mass;
  const double constant = (missing_mass * second + first_moment * first) / determinant;
  const double slope = (-2.0 * order * first_moment - missing_mass * first) / determinant;
  for (int tap = 0; tap < 2 * order; ++tap)
    weights[tap] = weights[tap] + constant + slope * ((tap - order + 1) - phase);
}
__device__ void weights(double phase, double* values, const double* lut, bool fused, int order) {
  if (!lut) {
    direct_weights(phase, values, order);
    return;
  }
  const double location = 4096.0 * phase;
  const int node = min(static_cast<int>(location), 4095);
  const double fraction = location - node;
  for (int tap = 0; tap < 2 * order; ++tap) {
    const double lower = lut[tap * 4097 + node];
    const double upper = lut[tap * 4097 + node + 1];
    values[tap] = fused ? fma(fraction, upper - lower, lower)
                        : lower + fraction * (upper - lower);
  }
}
template <class T>
__device__ double sample_lanczos(
    const T* source, int width, int height, double x, double y,
    double threshold, const double* lut, bool paired_interior, int order) {
  const int cx = static_cast<int>(x), cy = static_cast<int>(y);
  double wx[10], wy[10];
  weights(x - cx, wx, lut, true, order);
  weights(y - cy, wy, lut, !paired_interior, order);
  double positive = 0.0, negative = 0.0, positive_weight = 0.0, negative_weight = 0.0;
  for (int row = 0; row < 2 * order; ++row) {
    const int sy = reflected(cy + row - order + 1, height);
    for (int column = 0; column < 2 * order; ++column) {
      const int sx = reflected(cx + column - order + 1, width);
      const double weight = wx[column] * wy[row];
      const double product = static_cast<double>(source[static_cast<std::size_t>(sy) * width + sx]) * weight;
      if (product < 0.0) {
        negative -= product;
        negative_weight -= weight;
      } else {
        positive += product;
        positive_weight += weight;
      }
    }
  }
  if (threshold >= 0.0) {
    if (positive == 0.0) return 0.0;
    const double ratio = negative / positive;
    if (ratio >= 1.0) return positive / positive_weight;
    if (ratio > threshold) {
      const double transition = (ratio - threshold) / (1.0 - threshold);
      const double factor = fma(-transition, transition, 1.0);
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
__device__ double filter_value(double t, const double* c, bool fused) {
  t = fabs(t);
  if (t < 1.0)
    return fused ? fma(t * t, fma(t, c[0], c[1]), c[2])
                 : c[2] + t * t * (c[1] + t * c[0]);
  return fused ? fma(t, fma(t, fma(t, c[3], c[4]), c[5]), c[6])
               : c[6] + t * (c[5] + t * (c[4] + t * c[3]));
}
template <class T>
__device__ double sample_filter(const T* source, double x, double y, const WbppWarpOptions& o) {
  const int rx = min(o.filter_radius, o.source_width), ry = min(o.filter_radius, o.source_height);
  const bool horizontal = rx >= ry;
  const int inner_radius = horizontal ? rx : ry, outer_radius = horizontal ? ry : rx;
  const int inner_extent = horizontal ? o.source_width : o.source_height;
  const int outer_extent = horizontal ? o.source_height : o.source_width;
  const double inner_coordinate = horizontal ? x : y, outer_coordinate = horizontal ? y : x;
  const int ci = clamped(__double2int_rn(inner_coordinate), inner_extent);
  const int co = clamped(__double2int_rn(outer_coordinate), outer_extent);
  const double di = inner_coordinate - ci, d_o = outer_coordinate - co;
  const double si = 2.0 / (inner_radius + .5), so = 2.0 / (outer_radius + .5);
  double inner_weight_sum = 0.0;
  for (int tap = -inner_radius; tap <= inner_radius; ++tap)
    inner_weight_sum += filter_value(si * (tap - di), o.filter_coefficients, false);
  double outer_sum = 0.0, outer_weight_sum = 0.0;
  for (int outer = -outer_radius; outer <= outer_radius; ++outer) {
    const double wo = filter_value(so * (outer - d_o), o.filter_coefficients, true);
    outer_weight_sum += wo;
    const int po = half_reflected(co + outer, outer_extent);
    double sum = 0.0;
    int inner = -inner_radius;
    const int central_end = min(inner_radius, inner_extent - ci - 1);
    for (; ci + inner < 0; ++inner) {
      const int pi = half_reflected(ci + inner, inner_extent);
      const std::size_t index = horizontal ? static_cast<std::size_t>(po) * o.source_width + pi
                                           : static_cast<std::size_t>(pi) * o.source_width + po;
      const double wi = filter_value(si * (inner - di), o.filter_coefficients, false);
      sum += static_cast<double>(source[index]) * wi;
    }
    // The installed AVX2 evaluator fuses the first central tap, then accumulates
    // complete eight-sample blocks in two sets of four independent lanes.
    {
      const int pi = ci + inner;
      const std::size_t index = horizontal ? static_cast<std::size_t>(po) * o.source_width + pi
                                           : static_cast<std::size_t>(pi) * o.source_width + po;
      sum = fma(static_cast<double>(source[index]),
                filter_value(si * (inner - di), o.filter_coefficients, false), sum);
      ++inner;
    }
    if (horizontal && inner + 7 <= central_end) {
      double lanes[8] = {};
      for (; inner + 7 <= central_end; inner += 8)
        for (int lane = 0; lane < 8; ++lane) {
          const int pi = ci + inner + lane;
          const std::size_t index = horizontal ? static_cast<std::size_t>(po) * o.source_width + pi
                                               : static_cast<std::size_t>(pi) * o.source_width + po;
          lanes[lane] = fma(static_cast<double>(source[index]),
              filter_value(si * (inner + lane - di), o.filter_coefficients, false), lanes[lane]);
        }
      sum += ((lanes[0] + lanes[4]) + (lanes[1] + lanes[5])) +
             ((lanes[2] + lanes[6]) + (lanes[3] + lanes[7]));
    }
    for (; inner <= inner_radius; ++inner) {
      const int pi = half_reflected(ci + inner, inner_extent);
      const std::size_t index = horizontal ? static_cast<std::size_t>(po) * o.source_width + pi
                                           : static_cast<std::size_t>(pi) * o.source_width + po;
      sum += static_cast<double>(source[index]) *
             filter_value(si * (inner - di), o.filter_coefficients, false);
    }
    outer_sum = fma(sum / inner_weight_sum, wo, outer_sum);
  }
  return outer_sum / outer_weight_sum;
}
__device__ void cubic_weights(double t, double* c, bool bspline) {
  const double t2 = t * t, t3 = t2 * t;
  if (bspline) {
    const double a = 1.0 - t, a2 = fma(-t, a, a), sixth = 1.0 / 6.0;
    c[0] = fma(-t, a2, a2) * sixth;
    c[1] = fma(sixth, fma(3.0, t3, -(6.0 * t2)), 2.0 / 3.0);
    c[2] = fma(.5, t, fma(.5, t2, -(.5 * t3))) + sixth;
    c[3] = t3 * sixth;
  } else {
    c[0] = fma(-t, .5, t2 - .5 * t3);
    c[1] = (t3 + .5 * t3) - (t2 + t2) - .5 * t2 + 1.0;
    c[2] = fma(t, .5, (t2 + t2) - (t3 + .5 * t3));
    c[3] = .5 * t3 - .5 * t2;
  }
}
__device__ double cubic_dot(const double* p, const double* c, bool bspline, double clamp, int row) {
  if (bspline) {
    const double first = fma(c[0], p[0], c[1] * p[1]);
    const double second = row == 0 || row == 3 ? fma(c[3], p[3], c[2] * p[2])
                                             : fma(c[2], p[2], c[3] * p[3]);
    return first + second;
  }
  const double middle = row == 2 || row < 0 ? fma(p[1], c[1], p[2] * c[2])
                                           : fma(p[2], c[2], p[1] * c[1]);
  const double ends = fma(p[0], c[0], p[3] * c[3]);
  return -ends < middle * clamp ? middle + ends : middle / (c[1] + c[2]);
}
template <class T>
__device__ double sample_other(const T* source, double x, double y, const WbppWarpOptions& o) {
  const int w = o.source_width, h = o.source_height;
  if (o.interpolation == 0) {
    const int ix = clamped(static_cast<int>(floor(x + .5)), w);
    const int iy = clamped(static_cast<int>(floor(y + .5)), h);
    return static_cast<double>(source[static_cast<std::size_t>(iy) * w + ix]);
  }
  if (o.interpolation >= 7) return sample_filter(source, x, y, o);
  const int ix = static_cast<int>(x), iy = static_cast<int>(y);
  const double dx = x - ix, dy = y - iy;
  if (o.interpolation == 1) {
    const double a = source[static_cast<std::size_t>(iy) * w + ix];
    const double b = source[static_cast<std::size_t>(iy) * w + clamped(ix + 1, w)];
    const double c = source[static_cast<std::size_t>(clamped(iy + 1, h)) * w + ix];
    const double d = source[static_cast<std::size_t>(clamped(iy + 1, h)) * w + clamped(ix + 1, w)];
    const double top = fma(1.0 - dx, a, dx * b);
    const double bottom = fma(1.0 - dx, c, dx * d);
    return fma(dy, bottom, fma(-dy, top, top));
  }
  const bool bspline = o.interpolation == 3;
  double wx[4], wy[4], rows[4];
  cubic_weights(dx, wx, bspline);
  cubic_weights(dy, wy, bspline);
  for (int row = 0; row < 4; ++row) {
    double p[4];
    const int sy = clamped(iy + row - 1, h);
    for (int col = 0; col < 4; ++col) {
      const int sx = col == 3 && ix == w - 1 ? max(0, w - 2) : clamped(ix + col - 1, w);
      p[col] = source[static_cast<std::size_t>(sy) * w + sx];
    }
    rows[row] = cubic_dot(p, wx, bspline, o.clamping_threshold, row);
  }
  if (bspline) {
    const double u = 1.0 - dy, u2 = fma(-dy, u, u), u3 = fma(-dy, u2, u2);
    double result = fma(u3, rows[0], (dy * dy) * dy * rows[3]) * (1.0 / 6.0);
    result = fma(wy[1], rows[1], result);
    return fma(wy[2], rows[2], result);
  }
  return cubic_dot(rows, wy, false, o.clamping_threshold, -1);
}
__device__ void integer_weights(double phase, float* values, const float* lut, int order) {
  const int node = __double2int_rn(phase * 65535.0);
  const double d = node * (1.0 / 65535.0);
  double s1 = 0.0, s2 = 0.0, m0 = 0.0, m1 = 0.0;
  for (int tap = 0; tap < 2 * order; ++tap) {
    const int j = tap - order + 1;
    values[tap] = lut[abs(j * 65535 - node)];
    const double t = j - d;
    s1 += t;
    s2 += t * t;
    m0 += static_cast<double>(values[tap]);
    m1 += static_cast<double>(values[tap]) * t;
  }
  const double inverse = 1.0 / fma(2.0 * order, s2, -(s1 * s1));
  const double numerator = fma(1.0 - m0, s2, m1 * s1);
  const double slope = fma(-m1, 2.0 * order, -((1.0 - m0) * s1)) * inverse;
  const int fused_end = (2 * order / 4) * 4;
  for (int tap = 0; tap < 2 * order; ++tap) {
    const double first = fma(inverse, numerator, static_cast<double>(values[tap]));
    const double t = (tap - order + 1) - d;
    values[tap] = static_cast<float>(tap < fused_end ? fma(slope, t, first)
                                                     : first + slope * t);
  }
}
__device__ double sample_lanczos_uint16(
    const std::uint16_t* source, int width, int height, double x, double y,
    double threshold, const float* lut, int order) {
  const int cx = static_cast<int>(x), cy = static_cast<int>(y);
  float wx[10], wy[10];
  integer_weights(x - cx, wx, lut, order);
  integer_weights(y - cy, wy, lut, order);
  double positive = 0.0, negative = 0.0, positive_weight = 0.0, negative_weight = 0.0;
  for (int row = 0; row < 2 * order; ++row) {
    const int sy = reflected(cy + row - order + 1, height);
    for (int column = 0; column < 2 * order; ++column) {
      const int raw_x = cx + column - order + 1;
      const int sx = reflected(raw_x, width);
      // Multiplication must take place in Float32 before promotion to Double.
      const double weight = static_cast<double>(wx[column] * wy[row]);
      const double value = source[static_cast<std::size_t>(sy) * width + sx];
      const double product = value * weight;
      if (product < 0.0) {
        negative = raw_x >= 0 && raw_x < width ? fma(-value, weight, negative) : negative - product;
        negative_weight -= weight;
      } else {
        positive = raw_x >= 0 && raw_x < width ? fma(value, weight, positive) : positive + product;
        positive_weight += weight;
      }
    }
  }
  if (threshold >= 0.0) {
    if (positive == 0.0) return 0.0;
    const double ratio = negative / positive;
    if (ratio >= 1.0) return positive / positive_weight;
    if (ratio > threshold) {
      const double transition = (ratio - threshold) / (1.0 - threshold);
      const double factor = fma(-transition, transition, 1.0);
      negative *= factor;
      negative_weight *= factor;
    }
  }
  return (positive - negative) / (positive_weight - negative_weight);
}
}
