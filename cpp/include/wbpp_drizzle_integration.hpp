#pragma once
#include <cstddef>
#include <cstdint>
#include "wbpp_warp_grid.hpp"

// An output pixel is projected to a source quadrilateral. The kernels integrate
// source-pixel drops over this footprint; no interpolation of source samples.
struct WbppDrizzleConfig {
  int source_width, source_height, channels;
  int reference_width, reference_height, output_width, output_height;
  int kernel, grid_size, cfa_size, cfa_channel, ln_width, ln_height;
  double scale, shrink, origin_x, origin_y;
  bool use_lut, has_rejection, has_ln, has_vertices, has_fast_mapping, has_quads;
  // Zero rows means the legacy full-image launch. Geometry buffers for a
  // nonzero row range contain only that range; output planes remain full size.
  int output_origin_y = 0, output_rows = 0;
};
// Optional caches; results are bitwise identical with or without them.
// overlap_lut (fast mode only) must come from build_overlap_lut with the same
// scale, drop shrink and kernel. ln_rows is scratch of ln_rows_elements(config)
// doubles for monochrome LN surfaces of the launched reference rows; each
// launch rewrites it, so reuse it only for launches ordered on one stream.
struct WbppDrizzleAcceleration {
  const double* overlap_lut = nullptr;
  double* ln_rows = nullptr;
  std::size_t ln_rows_elements = 0;
};
void glass_wbpp_drizzle_accumulate(
    const float* source, const double* matrix, const double* vertices,
    const double* centers, const double* edges,
    const std::uint8_t* rejection, const int* cfa, const double* normalization,
    const double* local_a, const double* local_b, float* output, float* weights,
    WbppDrizzleConfig config, WbppDrizzleAcceleration acceleration = {});
std::size_t glass_wbpp_drizzle_ln_rows_elements(const WbppDrizzleConfig& config);
// Fast-drizzle overlap areas for every quantized drop and 3x3 candidate,
// computed by the same F64 geometry as the per-pixel path (bitwise equal).
std::size_t glass_wbpp_drizzle_overlap_lut_elements();
void glass_wbpp_drizzle_build_overlap_lut(double* lut, double scale, double shrink, int kernel);
// Fast-mode centers/edges for output rows [origin, origin+rows) from an
// already padded grid; bitwise equal to reference_coordinates kinds 1/2,
// coordinate_grid_points_launch and offset_coordinates, with the same flags.
void glass_wbpp_drizzle_fast_geometry(const double* padded, double* centers, double* edges,
    int width, int origin, int rows, double scale, double origin_x, double origin_y,
    std::uint32_t* invalid, const WbppCoordinateGrid& grid);
void glass_wbpp_drizzle_finalize(float* output, float* weights, std::size_t count,
                                double shrink, bool truncate);
void glass_wbpp_drizzle_offset_coordinates(double* coordinates, std::size_t count,
                                           double offset_x, double offset_y);
void glass_wbpp_drizzle_reference_coordinates(double* coordinates, int width,
    int origin_y, int rows, double scale, double origin_x, double origin_y_alignment,
    int kind);
void glass_wbpp_drizzle_validate_device(const void* samples, std::size_t count,
                                       bool fp64, std::uint32_t* invalid);
void glass_wbpp_drizzle_promote_f32(const float* source, double* destination,
                                  std::size_t count);
