#include "wbpp_warp_grid.hpp"
#include "wbpp_warp_grid_sample.cuh"
#include <cuda_runtime.h>
#include <cmath>

namespace {
using glass_warp_grid::grid_sample;
__device__ double extrapolate(double a, double b, double c, int count, int distance) {
  if (count == 1) return a;
  const double difference = a - b;
  if (count == 2) return distance == 1 ? a + difference : (difference + difference) + a;
  const double curvature = difference - (b - c);
  return distance == 1 ? curvature + (difference + a)
                       : fma(3.0, curvature, (difference + difference) + a);
}

__global__ void pad_rows(const double* nodes, double* padded, std::uint32_t* invalid,
                         WbppCoordinateGrid o) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int width = o.columns + 4, height = o.rows + 4;
  const std::size_t count = static_cast<std::size_t>(o.rows) * width * 2;
  if (i >= count) return;
  const int channel = static_cast<int>(i % 2), x = static_cast<int>((i / 2) % width);
  const int y = static_cast<int>(i / (2 * width));
  const auto* row = nodes + static_cast<std::size_t>(y) * o.columns * 2 + channel;
  double value;
  if (x >= 2 && x < o.columns + 2) value = row[2 * (x - 2)];
  else {
    const bool left = x < 2;
    const int first = left ? 0 : o.columns - 1, step = left ? 1 : -1;
    const double a = row[2 * first];
    const double b = o.columns > 1 ? row[2 * (first + step)] : a;
    const double c = o.columns > 2 ? row[2 * (first + 2 * step)] : a;
    value = extrapolate(a, b, c, o.columns, left ? 2 - x : x - o.columns - 1);
  }
  if (!isfinite(value)) atomicOr(invalid, 1U);
  padded[(static_cast<std::size_t>(channel) * height + y + 2) * width + x] = value;
}

__global__ void pad_columns(double* padded, std::uint32_t* invalid, WbppCoordinateGrid o) {
  const int width = o.columns + 4, height = o.rows + 4;
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(width) * 2 * 4) return;
  const int x = static_cast<int>(i % width), edge = static_cast<int>((i / width) % 4);
  const int channel = static_cast<int>(i / (width * 4));
  const bool top = edge < 2;
  const int target_y = top ? edge : o.rows + edge;
  const int first = top ? 2 : o.rows + 1, step = top ? 1 : -1;
  double* plane = padded + static_cast<std::size_t>(channel) * width * height;
  const double a = plane[static_cast<std::size_t>(first) * width + x];
  const double b = o.rows > 1 ? plane[static_cast<std::size_t>(first + step) * width + x] : a;
  const double c = o.rows > 2 ? plane[static_cast<std::size_t>(first + 2 * step) * width + x] : a;
  const double value = extrapolate(a, b, c, o.rows, top ? 2 - edge : edge - 1);
  if (!isfinite(value)) atomicOr(invalid, 1U);
  plane[static_cast<std::size_t>(target_y) * width + x] = value;
}

__global__ void evaluate_grid(const double* padded, double* result, std::uint32_t* invalid,
                              WbppCoordinateGrid o) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(o.output_width) * o.output_height * 2) return;
  const double x = static_cast<double>((i / 2) % o.output_width) + o.output_x;
  const double y = static_cast<double>((i / 2) / o.output_width) + o.output_y;
  result[i] = grid_sample(padded, x, y, static_cast<int>(i % 2), invalid, o);
}

__global__ void evaluate_points(const double* padded, const double* points, double* result,
                               std::size_t count, std::uint32_t* invalid, WbppCoordinateGrid o) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count * 2) return;
  result[i] = grid_sample(padded, points[2 * (i / 2)], points[2 * (i / 2) + 1],
                          static_cast<int>(i % 2), invalid, o);
}
}  // namespace

void glass_wbpp_coordinate_grid_launch(const double* nodes, double* padded, double* output,
                                      std::uint32_t* invalid, const WbppCoordinateGrid& o) {
  const auto row_count = static_cast<std::size_t>(o.rows) * (o.columns + 4) * 2;
  const auto edge_count = static_cast<std::size_t>(o.columns + 4) * 8;
  const auto result_count = static_cast<std::size_t>(o.output_width) * o.output_height * 2;
  pad_rows<<<static_cast<unsigned int>((row_count + 255) / 256), 256>>>(nodes, padded, invalid, o);
  pad_columns<<<static_cast<unsigned int>((edge_count + 255) / 256), 256>>>(padded, invalid, o);
  evaluate_grid<<<static_cast<unsigned int>((result_count + 127) / 128), 128>>>(padded, output, invalid, o);
}

void glass_wbpp_coordinate_grid_pad(const double* nodes, double* padded, std::uint32_t* invalid,
                                   const WbppCoordinateGrid& o) {
  const auto row_count = static_cast<std::size_t>(o.rows) * (o.columns + 4) * 2;
  const auto edge_count = static_cast<std::size_t>(o.columns + 4) * 8;
  pad_rows<<<static_cast<unsigned int>((row_count + 255) / 256), 256>>>(nodes, padded, invalid, o);
  pad_columns<<<static_cast<unsigned int>((edge_count + 255) / 256), 256>>>(padded, invalid, o);
}

void glass_wbpp_coordinate_grid_points_launch(const double* nodes, double* padded,
    const double* points, double* output, std::size_t point_count, std::uint32_t* invalid,
    const WbppCoordinateGrid& o) {
  const auto row_count = static_cast<std::size_t>(o.rows) * (o.columns + 4) * 2;
  const auto edge_count = static_cast<std::size_t>(o.columns + 4) * 8;
  pad_rows<<<static_cast<unsigned int>((row_count + 255) / 256), 256>>>(nodes, padded, invalid, o);
  pad_columns<<<static_cast<unsigned int>((edge_count + 255) / 256), 256>>>(padded, invalid, o);
  if (point_count)
    evaluate_points<<<static_cast<unsigned int>((point_count * 2 + 127) / 128), 128>>>(
      padded, points, output, point_count, invalid, o);
}
