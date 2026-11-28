#pragma once
#include <cstdint>
#include <cstddef>
namespace pybind11 { class module_; }
struct WbppCoordinateGrid {
  int columns, rows, output_width, output_height;
  int grid_x, grid_y, output_x, output_y;
  double delta;
};
void glass_wbpp_coordinate_grid_launch(const double* nodes, double* padded, double* output,
                                      std::uint32_t* invalid, const WbppCoordinateGrid& options);
// Pads nodes into the extrapolated sampling grid only; points_launch pads too.
void glass_wbpp_coordinate_grid_pad(const double* nodes, double* padded, std::uint32_t* invalid,
                                   const WbppCoordinateGrid& options);
void glass_wbpp_coordinate_grid_points_launch(const double* nodes, double* padded,
    const double* points, double* output, std::size_t point_count, std::uint32_t* invalid,
    const WbppCoordinateGrid& options);
void glass_wbpp_register_warp_grid(pybind11::module_& module);
