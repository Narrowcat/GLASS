#pragma once
// Cubic B-spline sampling of a padded coordinate grid, shared by the warp grid
// launches and drizzle's fused fast geometry so both execute the same F64
// sequence. Compile with --fmad=false.
#include "wbpp_warp_grid.hpp"
#include "wbpp_real.cuh"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace glass_warp_grid {
__device__ __forceinline__ void coefficients(double t, double* c, double& unscaled0, double& unscaled3) {
  const double square = t * t, cube = square * t, u = 1.0 - t, u2 = fma(-t, u, u);
  unscaled0 = fma(-t, u2, u2);
  unscaled3 = cube;
  c[0] = unscaled0 * (1.0 / 6.0);
  c[1] = fma(1.0 / 6.0, fma(3.0, cube, -(6.0 * square)), 2.0 / 3.0);
  c[2] = fma(.5, t, fma(.5, square, -(.5 * cube))) + 1.0 / 6.0;
  c[3] = cube * (1.0 / 6.0);
}

__device__ __forceinline__ double sample_plane(const double* plane, int width, int ix, int iy,
    const double* cx, const double* cy, double y0, double y3) {
  double rows[4];
  for (int r = 0; r < 4; ++r) {
    const double* p = plane + static_cast<std::size_t>(iy + r - 1) * width + ix - 1;
    const double first = fma(cx[0], p[0], cx[1] * p[1]);
    const double last = r == 0 || r == 3 ? fma(cx[3], p[3], cx[2] * p[2])
                                        : fma(cx[2], p[2], cx[3] * p[3]);
    rows[r] = first + last;
  }
  const double ends = fma(y0, rows[0], y3 * rows[3]) * (1.0 / 6.0);
  return fma(cy[2], rows[2], fma(cy[1], rows[1], ends));
}

__device__ __forceinline__ double grid_sample(const double* padded, double x, double y, int channel,
                                             std::uint32_t* invalid, const WbppCoordinateGrid& o) {
  const int width = o.columns + 4, height = o.rows + 4;
  const double reciprocal = 1.0 / o.delta;
  const double gx = fma(x - o.grid_x, reciprocal, 2.0), gy = fma(y - o.grid_y, reciprocal, 2.0);
  // Include one extra cell outside the actual node rectangle for drizzle's
  // fractional edge vertices, while retaining the complete four-tap support.
  if (!isfinite(gx) || !isfinite(gy) || gx < 1.0 || gy < 1.0 ||
      gx >= o.columns + 2.0 || gy >= o.rows + 2.0) {
    atomicOr(invalid, 4U);
    return 0.0;
  }
  const int ix = static_cast<int>(gx), iy = static_cast<int>(gy);
  double cx[4], cy[4], unused0, unused3, y0, y3;
  coefficients(gx - ix, cx, unused0, unused3);
  coefficients(gy - iy, cy, y0, y3);
  const double* plane = padded + static_cast<std::size_t>(channel) * width * height;
  const double value = sample_plane(plane, width, ix, iy, cx, cy, y0, y3);
  if (!isfinite(value)) atomicOr(invalid, 2U);
  return value;
}

// Both channels of one point: identical values and flags to two grid_sample
// calls, evaluating the shared support and coefficients once.
__device__ __forceinline__ void grid_sample_xy(const double* padded, double x, double y,
    std::uint32_t* invalid, const WbppCoordinateGrid& o, double& vx, double& vy) {
  const int width = o.columns + 4, height = o.rows + 4;
  const double reciprocal = 1.0 / o.delta;
  const double gx = fma(x - o.grid_x, reciprocal, 2.0), gy = fma(y - o.grid_y, reciprocal, 2.0);
  if (!isfinite(gx) || !isfinite(gy) || gx < 1.0 || gy < 1.0 ||
      gx >= o.columns + 2.0 || gy >= o.rows + 2.0) {
    atomicOr(invalid, 4U);
    vx = vy = 0.0;
    return;
  }
  const int ix = static_cast<int>(gx), iy = static_cast<int>(gy);
  double cx[4], cy[4], unused0, unused3, y0, y3;
  coefficients(gx - ix, cx, unused0, unused3);
  coefficients(gy - iy, cy, y0, y3);
  vx = sample_plane(padded, width, ix, iy, cx, cy, y0, y3);
  vy = sample_plane(padded + static_cast<std::size_t>(width) * height, width, ix, iy, cx, cy, y0, y3);
  if (!isfinite(vx) || !isfinite(vy)) atomicOr(invalid, 2U);
}
// Real-typed forms for selectable precision (glass_real). With Real=double
// they perform the same operations as the functions above.
template<class Real>
__device__ __forceinline__ void coefficients_r(Real t, Real* c, Real& unscaled0, Real& unscaled3) {
  using namespace glass_real;
  const Real one(1.0), sixth(1.0 / 6.0), half(.5);
  const Real square = t * t, cube = square * t, u = one - t, u2 = fma_rn(-t, u, u);
  unscaled0 = fma_rn(-t, u2, u2);
  unscaled3 = cube;
  c[0] = unscaled0 * sixth;
  c[1] = fma_rn(sixth, fma_rn(Real(3.0), cube, -(Real(6.0) * square)), Real(2.0 / 3.0));
  c[2] = fma_rn(half, t, fma_rn(half, square, -(half * cube))) + sixth;
  c[3] = cube * sixth;
}
template<class Real>
__device__ __forceinline__ Real sample_plane_r(const double* plane, int width, int ix, int iy,
    const Real* cx, const Real* cy, Real y0, Real y3) {
  using namespace glass_real;
  Real rows[4];
  for (int r = 0; r < 4; ++r) {
    const double* p = plane + static_cast<std::size_t>(iy + r - 1) * width + ix - 1;
    const Real first = fma_rn(cx[0], Real(p[0]), cx[1] * Real(p[1]));
    const Real last = r == 0 || r == 3 ? fma_rn(cx[3], Real(p[3]), cx[2] * Real(p[2]))
                                      : fma_rn(cx[2], Real(p[2]), cx[3] * Real(p[3]));
    rows[r] = first + last;
  }
  const Real ends = fma_rn(y0, rows[0], y3 * rows[3]) * Real(1.0 / 6.0);
  return fma_rn(cy[2], rows[2], fma_rn(cy[1], rows[1], ends));
}
template<class Real>
__device__ __forceinline__ void grid_sample_xy_r(const double* padded, Real x, Real y,
    std::uint32_t* invalid, const WbppCoordinateGrid& o, Real& vx, Real& vy) {
  using namespace glass_real;
  const int width = o.columns + 4, height = o.rows + 4;
  const Real reciprocal = Real(1.0) / Real(o.delta);
  const Real gx = fma_rn(x - Real(o.grid_x), reciprocal, Real(2.0)), gy = fma_rn(y - Real(o.grid_y), reciprocal, Real(2.0));
  if (!isfinite_(gx) || !isfinite_(gy) || gx < Real(1.0) || gy < Real(1.0) ||
      gx >= Real(o.columns + 2.0) || gy >= Real(o.rows + 2.0)) {
    atomicOr(invalid, 4U);
    vx = vy = Real(0.0);
    return;
  }
  const int ix = to_int(gx), iy = to_int(gy);
  Real cx[4], cy[4], unused0, unused3, y0, y3;
  coefficients_r(gx - Real(ix), cx, unused0, unused3);
  coefficients_r(gy - Real(iy), cy, y0, y3);
  vx = sample_plane_r(padded, width, ix, iy, cx, cy, y0, y3);
  vy = sample_plane_r(padded + static_cast<std::size_t>(width) * height, width, ix, iy, cx, cy, y0, y3);
  if (!isfinite_(vx) || !isfinite_(vy)) atomicOr(invalid, 2U);
}
}  // namespace glass_warp_grid
