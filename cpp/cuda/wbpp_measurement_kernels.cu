#include "wbpp_real.cuh"
#include <type_traits>
#include "wbpp_measurement_rcr_context.hpp"
// Independent GPU expression of the background estimator's zero-pixel repair.
// Device-only zero-border correction used by the background estimator below.
// Node order reproduces adaptive quadrant traversal through GPU-generated keys.
#include <cuda_runtime.h>
#include <math_constants.h>
#include "wbpp_measurement_copy_accounting.cuh"
#include <thrust/device_vector.h>
#include "wbpp_measurement_workspace.cuh"
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/sequence.h>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace wbpp_measurement_detail {
// Nonowning immutable input for the same numerical kernels used by host APIs.
struct FloatView {
    const float* pointer;
    std::size_t count;
    std::size_t size() const { return count; }
    bool empty() const { return count == 0; }
    const float* data() const { return pointer; }
    thrust::device_ptr<const float> begin() const { return thrust::device_pointer_cast(pointer); }
    thrust::device_ptr<const float> end() const { return begin() + count; }
};
namespace fixzero_impl {

inline void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("FixZero CUDA ") + operation + ": " + cudaGetErrorString(result));
}
inline unsigned blocks_for(std::size_t count) {
    const std::size_t count_blocks = (count + 127) / 128;
    return static_cast<unsigned>(count_blocks < 65535 ? count_blocks : 65535);
}
inline void launched(const char* operation) { check(cudaGetLastError(), operation); }
__device__ __forceinline__ double add(double x, double y) { return __dadd_rn(x, y); }
__device__ __forceinline__ double mul(double x, double y) { return __dmul_rn(x, y); }
__device__ __forceinline__ double div(double x, double y) { return __ddiv_rn(x, y); }

struct Node { double x, y, z; };
struct Geometry {
    int count;
    double center_x, center_y, reciprocal_radius;
    double min_x, max_x, min_y, max_y;
};
struct Bounds { double min_x, max_x, min_y, max_y; };

__device__ float rank_value(float* values, int count, int rank) {
    int lower = 0, upper = count - 1;
    while (lower < upper) {
        const float pivot = values[rank];
        int left = lower, right = upper;
        do {
            while (values[left] < pivot) ++left;
            while (values[right] > pivot) --right;
            if (left <= right) {
                const float temporary = values[left];
                values[left++] = values[right];
                values[right--] = temporary;
            }
        } while (left <= right);
        if (rank <= right) upper = right;
        else if (rank >= left) lower = left;
        else break;
    }
    return values[rank];
}

// Node storage initially follows lexicographic x/y order, which later becomes
// each leaf's stable order. Prefix counts use ordinary row-major coordinates.
template<class Real> __global__ void sample_nodes(const float* image, int width, int height,
                              int first_x, int first_y, int columns, int rows,
                              Node* nodes, int* prefix) {
    const int total = columns * rows;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
         index += gridDim.x * blockDim.x) {
        const int column = index / rows, row = index % rows;
        const int x = first_x + 32 * column, y = first_y + 32 * row;
        double value = 0;
        Real arithmetic_value(0.0);
        if (image[static_cast<std::size_t>(y) * width + x] != 0) {
            float window[1089];
            int used = 0;
            const int left = x > 16 ? x - 16 : 0;
            const int right = x + 16 < width ? x + 16 : width - 1;
            const int top = y > 16 ? y - 16 : 0;
            const int bottom = y + 16 < height ? y + 16 : height - 1;
            for (int iy = top; iy <= bottom; ++iy)
                for (int ix = left; ix <= right; ++ix) {
                    const float sample = image[static_cast<std::size_t>(iy) * width + ix];
                    if (sample > 0 && sample < 1) window[used++] = sample;
                }
            if (used) {
                value = rank_value(window, used, used / 2);
                arithmetic_value = Real(value);
                if ((used & 1) == 0) {
                    const double lower = rank_value(window, used, used / 2 - 1);
                    arithmetic_value = glass_real::mul_rn(
                        glass_real::add_rn(arithmetic_value, Real(lower)), Real(0.5));
                    value = mul(add(value, lower), 0.5);
                }
            }
        }
        const bool valid = add(1.0, value) != 1.0;
        nodes[index] = Node{static_cast<double>(x), static_cast<double>(y),
            valid ? glass_real::to_double(arithmetic_value) : 0.0};
        prefix[(row + 1) * (columns + 1) + column + 1] = valid ? 1 : 0;
    }
}


// Exact k-th smallest of n positive finite floats held in shared memory, 4 bits per pass.
__device__ float warp_select(const float* values, int n, int k, unsigned* histogram) {
    const int lane = threadIdx.x & 31;
    unsigned prefix = 0, mask = 0;
    for (int shift = 28; shift >= 0; shift -= 4) {
        if (lane < 16) histogram[lane] = 0;
        __syncwarp();
        for (int i = lane; i < n; i += 32) {
            const unsigned bits = __float_as_uint(values[i]);
            if ((bits & mask) == prefix) atomicAdd(&histogram[(bits >> shift) & 15u], 1u);
        }
        __syncwarp();
        unsigned below = 0; int digit = 0;
        for (; digit < 15; ++digit) {
            const unsigned c = histogram[digit];
            if (unsigned(k) < below + c) break;
            below += c;
        }
        k -= int(below);
        prefix |= unsigned(digit) << shift; mask |= 15u << shift;
        __syncwarp();
    }
    return __uint_as_float(prefix);
}
template<class Real> __global__ void sample_nodes_warp(const float* image, int width, int height,
                              int first_x, int first_y, int columns, int rows,
                              Node* nodes, int* prefix) {
    constexpr int WARPS = 4;
    __shared__ float windows[WARPS][1089];
    __shared__ unsigned histograms[WARPS][16];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float* window = windows[warp]; unsigned* histogram = histograms[warp];
    const int total = columns * rows;
    for (int index = blockIdx.x * WARPS + warp; index < total; index += gridDim.x * WARPS) {
        const int column = index / rows, row = index % rows;
        const int x = first_x + 32 * column, y = first_y + 32 * row;
        double value = 0;
        Real arithmetic_value(0.0);
        if (image[static_cast<std::size_t>(y) * width + x] != 0) {
            const int left = x > 16 ? x - 16 : 0;
            const int right = x + 16 < width ? x + 16 : width - 1;
            const int top = y > 16 ? y - 16 : 0;
            const int bottom = y + 16 < height ? y + 16 : height - 1;
            const int span = right - left + 1, cells = span * (bottom - top + 1);
            int used = 0;
            for (int base = 0; base < cells; base += 32) {
                const int t = base + lane;
                float sample = 0;
                if (t < cells) sample = image[static_cast<std::size_t>(top + t / span) * width + left + t % span];
                const bool keep = t < cells && sample > 0 && sample < 1;
                const unsigned ballot = __ballot_sync(0xffffffffu, keep);
                if (keep) window[used + __popc(ballot & ((1u << lane) - 1u))] = sample;
                used += __popc(ballot);
            }
            __syncwarp();
            if (used) {
                value = warp_select(window, used, used / 2, histogram);
                arithmetic_value = Real(value);
                if ((used & 1) == 0) {
                    const double lower = warp_select(window, used, used / 2 - 1, histogram);
                    arithmetic_value = glass_real::mul_rn(
                        glass_real::add_rn(arithmetic_value, Real(lower)), Real(0.5));
                    value = mul(add(value, lower), 0.5);
                }
            }
        }
        if (lane == 0) {
            const bool valid = add(1.0, value) != 1.0;
            nodes[index] = Node{static_cast<double>(x), static_cast<double>(y),
                valid ? glass_real::to_double(arithmetic_value) : 0.0};
            prefix[(row + 1) * (columns + 1) + column + 1] = valid ? 1 : 0;
        }
        __syncwarp();
    }
}

// Coordinate sums contain integers and are exact in double for practical image
// dimensions. A single device thread preserves the audited summation order.
__global__ void node_geometry(const Node* nodes, int columns, int rows, Geometry* geometry) {
    if (threadIdx.x || blockIdx.x) return;
    Geometry g{};
    g.min_x = g.min_y = CUDART_INF;
    g.max_x = g.max_y = -CUDART_INF;
    double sx = 0, sy = 0;
    for (int row = 0; row < rows; ++row)
        for (int column = 0; column < columns; ++column) {
            const Node n = nodes[column * rows + row];
            if (n.z == 0) continue;
            ++g.count;
            sx = add(sx, n.x); sy = add(sy, n.y);
            if (n.x < g.min_x) g.min_x = n.x;
            if (n.x > g.max_x) g.max_x = n.x;
            if (n.y < g.min_y) g.min_y = n.y;
            if (n.y > g.max_y) g.max_y = n.y;
        }
    if (g.count >= 16) {
        g.center_x = div(sx, g.count); g.center_y = div(sy, g.count);
        double radius = 0;
        for (int row = 0; row < rows; ++row)
            for (int column = 0; column < columns; ++column) {
                const Node n = nodes[column * rows + row];
                if (n.z == 0) continue;
                const double dx = n.x - g.center_x, dy = n.y - g.center_y;
                const double r = __dsqrt_rn(add(mul(dx, dx), mul(dy, dy)));
                if (r > radius) radius = r;
            }
        g.reciprocal_radius = div(1.0, radius);
        g.min_x = mul(g.reciprocal_radius, g.min_x - g.center_x);
        g.max_x = mul(g.reciprocal_radius, g.max_x - g.center_x);
        g.min_y = mul(g.reciprocal_radius, g.min_y - g.center_y);
        g.max_y = mul(g.reciprocal_radius, g.max_y - g.center_y);
    }
    *geometry = g;
}

// Sampler coordinates are nonnegative integers. The host dispatch below
// proves the complete coordinate sums fit in53bits before using this tree.
// Radius/min/max selection does not reassociate floating arithmetic.
struct GeometryStats { int count; double sx,sy,min_x,max_x,min_y,max_y; };
__device__ GeometryStats empty_geometry_stats() {
    return GeometryStats{0,0,0,CUDART_INF,-CUDART_INF,CUDART_INF,-CUDART_INF};
}
__device__ void merge_geometry_stats(GeometryStats& a,const GeometryStats& b) {
    a.count+=b.count;a.sx=add(a.sx,b.sx);a.sy=add(a.sy,b.sy);
    a.min_x=fmin(a.min_x,b.min_x);a.max_x=fmax(a.max_x,b.max_x);
    a.min_y=fmin(a.min_y,b.min_y);a.max_y=fmax(a.max_y,b.max_y);
}
__global__ void geometry_stats_parts(const Node* nodes,int count,GeometryStats* parts) {
    __shared__ GeometryStats work[128];GeometryStats g=empty_geometry_stats();
    for(int i=blockIdx.x*128+threadIdx.x;i<count;i+=gridDim.x*128) {
        const Node n=nodes[i];if(n.z==0)continue;
        ++g.count;g.sx=add(g.sx,n.x);g.sy=add(g.sy,n.y);
        g.min_x=fmin(g.min_x,n.x);g.max_x=fmax(g.max_x,n.x);
        g.min_y=fmin(g.min_y,n.y);g.max_y=fmax(g.max_y,n.y);
    }
    work[threadIdx.x]=g;__syncthreads();
    for(int stride=64;stride;stride/=2) {
        if(threadIdx.x<stride)merge_geometry_stats(work[threadIdx.x],work[threadIdx.x+stride]);
        __syncthreads();
    }
    if(threadIdx.x==0)parts[blockIdx.x]=work[0];
}
__global__ void geometry_stats_finish(const GeometryStats* parts,int count,Geometry* out) {
    __shared__ GeometryStats work[128];GeometryStats p=empty_geometry_stats();
    for(int i=threadIdx.x;i<count;i+=128)merge_geometry_stats(p,parts[i]);
    work[threadIdx.x]=p;__syncthreads();
    for(int stride=64;stride;stride/=2) {
        if(threadIdx.x<stride)merge_geometry_stats(work[threadIdx.x],work[threadIdx.x+stride]);
        __syncthreads();
    }
    if(threadIdx.x==0) {
        const GeometryStats p=work[0];Geometry g{};g.count=p.count;
        g.min_x=p.min_x;g.max_x=p.max_x;g.min_y=p.min_y;g.max_y=p.max_y;
        if(g.count>=16){g.center_x=div(p.sx,g.count);g.center_y=div(p.sy,g.count);}
        *out=g;
    }
}
__global__ void geometry_radius_parts(const Node* nodes,int count,const Geometry* geometry,double* parts) {
    __shared__ double work[128];const Geometry g=*geometry;double radius=0;
    if(g.count>=16)for(int i=blockIdx.x*128+threadIdx.x;i<count;i+=gridDim.x*128) {
        const Node n=nodes[i];if(n.z==0)continue;
        const double dx=n.x-g.center_x,dy=n.y-g.center_y;
        const double r=__dsqrt_rn(add(mul(dx,dx),mul(dy,dy)));
        if(r>radius)radius=r;
    }
    work[threadIdx.x]=radius;__syncthreads();
    for(int stride=64;stride;stride/=2) {
        if(threadIdx.x<stride)work[threadIdx.x]=fmax(work[threadIdx.x],work[threadIdx.x+stride]);
        __syncthreads();
    }
    if(threadIdx.x==0)parts[blockIdx.x]=work[0];
}
__global__ void geometry_radius_finish(const double* parts,int count,Geometry* geometry) {
    __shared__ double work[128];double radius=0;
    for(int i=threadIdx.x;i<count;i+=128)if(parts[i]>radius)radius=parts[i];
    work[threadIdx.x]=radius;__syncthreads();
    for(int stride=64;stride;stride/=2) {
        if(threadIdx.x<stride)work[threadIdx.x]=fmax(work[threadIdx.x],work[threadIdx.x+stride]);
        __syncthreads();
    }
    if(threadIdx.x==0) {
        Geometry g=*geometry;
        if(g.count>=16) {
            g.reciprocal_radius=div(1.0,work[0]);
            g.min_x=mul(g.reciprocal_radius,g.min_x-g.center_x);
            g.max_x=mul(g.reciprocal_radius,g.max_x-g.center_x);
            g.min_y=mul(g.reciprocal_radius,g.min_y-g.center_y);
            g.max_y=mul(g.reciprocal_radius,g.max_y-g.center_y);
        }
        *geometry=g;
    }
}

__global__ void prefix_rows(int* prefix, int columns, int rows) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x + 1; row <= rows;
         row += gridDim.x * blockDim.x) {
        int sum = 0;
        for (int column = 1; column <= columns; ++column) {
            const int index = row * (columns + 1) + column;
            sum += prefix[index]; prefix[index] = sum;
        }
    }
}
__global__ void prefix_columns(int* prefix, int columns, int rows) {
    for (int column = blockIdx.x * blockDim.x + threadIdx.x + 1; column <= columns;
         column += gridDim.x * blockDim.x) {
        int sum = 0;
        for (int row = 1; row <= rows; ++row) {
            const int index = row * (columns + 1) + column;
            sum += prefix[index]; prefix[index] = sum;
        }
    }
}

__device__ int rectangle_count(const int* prefix, int stride,
                                int left, int right, int top, int bottom) {
    return prefix[bottom * stride + right] - prefix[top * stride + right]
        - prefix[bottom * stride + left] + prefix[top * stride + left];
}

// First index with normalized coordinate strictly greater than the split.
__device__ int upper_bound_coordinate(int first, int count, double mean,
                                       double reciprocal_radius, double split) {
    int low = 0, high = count;
    while (low < high) {
        const int middle = low + (high - low) / 2;
        const double coordinate = mul(reciprocal_radius, first + 32.0 * middle - mean);
        if (coordinate <= split) low = middle + 1;
        else high = middle;
    }
    return low;
}

__global__ void traversal_keys(Node* nodes, unsigned long long* keys,
                                const int* prefix, const Geometry* geometry,
                                int columns, int rows, int first_x, int first_y) {
    const int total = columns * rows;
    const Geometry g = *geometry;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total;
         index += gridDim.x * blockDim.x) {
        Node n = nodes[index];
        if (n.z == 0 || g.count < 16) { keys[index] = ~0ULL; continue; }
        n.x = mul(g.reciprocal_radius, n.x - g.center_x);
        n.y = mul(g.reciprocal_radius, n.y - g.center_y);
        nodes[index] = n;
        double min_x = g.min_x, max_x = g.max_x, min_y = g.min_y, max_y = g.max_y;
        int left = 0, right = columns, top = 0, bottom = rows, count = g.count;
        unsigned long long key = 0;
        for (int depth = 0; count > 16 && depth < 31; ++depth) {
            const double x_split = mul(add(min_x, max_x), 0.5);
            const double y_split = mul(add(min_y, max_y), 0.5);
            if (x_split - min_x < 1e-8 || max_x - x_split < 1e-8 ||
                y_split - min_y < 1e-8 || max_y - y_split < 1e-8) break;
            const bool east = n.x > x_split, south = n.y > y_split;
            const int x_cut = upper_bound_coordinate(first_x, columns, g.center_x,
                                                      g.reciprocal_radius, x_split);
            const int y_cut = upper_bound_coordinate(first_y, rows, g.center_y,
                                                      g.reciprocal_radius, y_split);
            if (east) { left = x_cut; min_x = x_split; }
            else { right = x_cut; max_x = x_split; }
            if (south) { top = y_cut; min_y = y_split; }
            else { bottom = y_cut; max_y = y_split; }
            key |= static_cast<unsigned long long>((south ? 2 : 0) + (east ? 1 : 0)) << (62 - 2 * depth);
            count = rectangle_count(prefix, columns + 1, left, right, top, bottom);
        }
        keys[index] = key;
    }
}

// Contiguous blocks accelerate rejection while retaining exact leaf/node sum
// order. The boxes need not coincide with quadrant cells.
__global__ void node_bounds(const Node* nodes, const Geometry* geometry,
                             Bounds* bounds, int blocks) {
    for (int group = blockIdx.x * blockDim.x + threadIdx.x; group < blocks;
         group += gridDim.x * blockDim.x) {
        Bounds b{CUDART_INF, -CUDART_INF, CUDART_INF, -CUDART_INF};
        int end = (group + 1) * 128;
        if (end > geometry->count) end = geometry->count;
        for (int i = group * 128; i < end; ++i) {
            const Node n = nodes[i];
            if (n.x < b.min_x) b.min_x = n.x;
            if (n.x > b.max_x) b.max_x = n.x;
            if (n.y < b.min_y) b.min_y = n.y;
            if (n.y > b.max_y) b.max_y = n.y;
        }
        bounds[group] = b;
    }
}

template<class Real> __global__ void shepard_grid(const Node* nodes, const Bounds* bounds,
                              const Geometry* geometry, double* padded_grid,
                              int columns, int rows, int bound_count) {
    const int count = columns * rows;
    const Geometry g = *geometry;
    if (g.count < 16) return;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
         index += gridDim.x * blockDim.x) {
        const int column = index % columns, row = index / columns;
        const double x = mul(g.reciprocal_radius, 16.0 * column - g.center_x);
        const double y = mul(g.reciprocal_radius, 16.0 * row - g.center_y);
        Real estimate(0.0);
        for (double radius = 0.1;; radius = add(radius, 0.1)) {
            const double radius2 = mul(radius, radius);
            const double left = x - radius, right = add(x, radius);
            const double top = y - radius, bottom = add(y, radius);
            // Search geometry, radius progression and support predicates stay
            // FP64. Only the weighted interpolation uses selected arithmetic.
            double support_weight_sum = 0;
            Real weight_sum(0.0), value_sum(0.0);
            int found = 0;
            for (int group = 0; group < bound_count; ++group) {
                const Bounds b = bounds[group];
                if (b.max_x < left || b.min_x > right || b.max_y < top || b.min_y > bottom) continue;
                int end = (group + 1) * 128;
                if (end > g.count) end = g.count;
                for (int i = group * 128; i < end; ++i) {
                    const Node n = nodes[i];
                    if (n.x < left || n.x > right || n.y < top || n.y > bottom) continue;
                    const double dx = x - n.x, dy = y - n.y;
                    const double distance2 = add(mul(dx, dx), mul(dy, dy));
                    if (!(distance2 < radius2)) continue;
                    ++found;
                    const double support_taper = 1.0 - div(__dsqrt_rn(distance2), radius);
                    const double support_square = mul(support_taper, support_taper);
                    const double support_weight = mul(support_square, support_square);
                    support_weight_sum = add(support_weight_sum, support_weight);
                    Real weight;
                    if constexpr (std::is_same<Real,double>::value) weight = support_weight;
                    else {
                        const Real taper = Real(1.0) - glass_real::div_rn(
                            glass_real::sqrt_(Real(distance2)), Real(radius));
                        const Real square = glass_real::mul_rn(taper, taper);
                        weight = glass_real::mul_rn(square, square);
                    }
                    weight_sum = glass_real::add_rn(weight_sum, weight);
                    value_sum = glass_real::add_rn(value_sum, glass_real::mul_rn(weight, Real(n.z)));
                }
            }
            if (found >= 3) {
                if (add(1.0, support_weight_sum) != 1.0) {
                    estimate = glass_real::div_rn(value_sum, weight_sum); break;
                }
                if (radius >= 1.0) break;
            }
        }
        padded_grid[(row + 2) * (columns + 4) + column + 2] = glass_real::to_double(estimate);
    }
}

template<class Real> __device__ __forceinline__ Real extrapolate(Real outer, Real inner, Real next,
                                              int count, int distance) {
    const Real slope = outer - inner;
    const Real linear = glass_real::add_rn(outer, glass_real::mul_rn(Real(distance), slope));
    if (count >= 3)
        return glass_real::add_rn(linear, glass_real::mul_rn(
            Real(distance * (distance + 1) / 2), slope - (inner - next)));
    return count == 2 ? linear : outer;
}
template<class Real> __global__ void pad_horizontal(double* grid, int columns, int rows) {
    for (int row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += gridDim.x * blockDim.x) {
        double* values = grid + (row + 2) * (columns + 4) + 2;
        for (int distance = 1; distance <= 2; ++distance) {
            values[-distance] = glass_real::to_double(extrapolate(Real(values[0]),
                Real(columns > 1 ? values[1] : 0), Real(columns > 2 ? values[2] : 0), columns, distance));
            values[columns - 1 + distance] = glass_real::to_double(extrapolate(Real(values[columns - 1]),
                Real(columns > 1 ? values[columns - 2] : 0), Real(columns > 2 ? values[columns - 3] : 0),
                columns, distance));
        }
    }
}
template<class Real> __global__ void pad_vertical(double* grid, int columns, int rows) {
    const int stride = columns + 4;
    for (int column = blockIdx.x * blockDim.x + threadIdx.x; column < stride;
         column += gridDim.x * blockDim.x) {
        for (int distance = 1; distance <= 2; ++distance) {
            grid[(2 - distance) * stride + column] = glass_real::to_double(extrapolate(Real(grid[2 * stride + column]),
                Real(rows > 1 ? grid[3 * stride + column] : 0), Real(rows > 2 ? grid[4 * stride + column] : 0),
                rows, distance));
            grid[(rows + 1 + distance) * stride + column] = glass_real::to_double(extrapolate(Real(grid[(rows + 1) * stride + column]),
                Real(rows > 1 ? grid[rows * stride + column] : 0),
                Real(rows > 2 ? grid[(rows - 1) * stride + column] : 0), rows, distance));
        }
    }
}

template<class Real> __device__ __forceinline__ void bspline_weights(Real t, Real* c) {
    using namespace glass_real;
    const Real square = mul_rn(t, t), cube = mul_rn(square, t), complement = Real(1.0) - t;
    c[0] = div_rn(mul_rn(mul_rn(complement, complement), complement), Real(6.0));
    c[1] = div_rn(add_rn(add_rn(mul_rn(Real(3.0), cube), -mul_rn(Real(6.0), square)), Real(4.0)), Real(6.0));
    c[2] = div_rn(add_rn(add_rn(add_rn(-mul_rn(Real(3.0), cube), mul_rn(Real(3.0), square)), mul_rn(Real(3.0), t)), Real(1.0)), Real(6.0));
    c[3] = div_rn(cube, Real(6.0));
}
template<class Real> __global__ void apply_repair(float* output, int width, int height,
                              const double* padded_grid, int grid_columns,
                              const Geometry* geometry) {
    if (geometry->count < 16) return;
    const std::size_t count = static_cast<std::size_t>(width) * height;
    const int stride = grid_columns + 4;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        if (output[index] != 0) continue;
        const double gx = add(static_cast<double>(index % width) / 16.0, 2.0);
        const double gy = add(static_cast<double>(index / width) / 16.0, 2.0);
        const int cx = static_cast<int>(gx), cy = static_cast<int>(gy);
        Real wx[4], wy[4];
        bspline_weights(Real(gx - cx), wx); bspline_weights(Real(gy - cy), wy);
        Real result(0.0);
        for (int row = 0; row < 4; ++row) {
            const double* samples = padded_grid + (cy + row - 1) * stride + cx - 1;
            Real value = glass_real::mul_rn(Real(samples[0]), wx[0]);
            for (int column = 1; column < 4; ++column)
                value = glass_real::add_rn(value, glass_real::mul_rn(Real(samples[column]), wx[column]));
            const Real term = glass_real::mul_rn(wy[row], value);
            result = row == 0 ? term : glass_real::add_rn(result, term);
        }
        output[index] = glass_real::to_float(result); // No range clipping in FixZero.
    }
}

} // namespace fixzero_impl

template<class Input> WbppMeasurementVector<float> fix_zero_gpu(const Input& input,
                                         int width, int height) {
    using namespace fixzero_impl;
    if (width <= 0 || height <= 0 || input.size() != static_cast<std::size_t>(width) * height)
        throw std::invalid_argument("FixZero input shape mismatch");
    const int first_x = (width % 32) / 2, first_y = (height % 32) / 2;
    const int columns = (width - first_x + 31) / 32;
    const int rows = (height - first_y + 31) / 32;
    const std::size_t count = static_cast<std::size_t>(columns) * rows;
    if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()) / 2)
        throw std::invalid_argument("FixZero sampling grid is too large");
    WbppMeasurementVector<float> output(input.begin(), input.end());
    WbppMeasurementVector<Node> nodes(count);
    WbppMeasurementVector<int> prefix(static_cast<std::size_t>(columns + 1) * (rows + 1), 0);
    WbppMeasurementVector<Geometry> geometry(1);
    WbppMeasurementVector<unsigned long long> keys(count);
    glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
      using Real=decltype(arithmetic);
      sample_nodes_warp<Real><<<static_cast<unsigned>((count + 3) / 4 < 65535 ? (count + 3) / 4 : 65535), 128>>>(
        thrust::raw_pointer_cast(input.data()), width, height,
        first_x, first_y, columns, rows, thrust::raw_pointer_cast(nodes.data()),
        thrust::raw_pointer_cast(prefix.data()));
    });
    launched("sample medians");
    // Every intermediate sum is exact when the full nonnegative-coordinate
    // upper bound fits binary64. Retain the audited serial path otherwise.
    const bool exact_integer_sums=std::uint64_t(count)*std::uint64_t(width>height?width:height)
        <=(std::uint64_t(1)<<53);
    if(count>=128 && exact_integer_sums) {
        const unsigned blocks=blocks_for(count);
        WbppMeasurementVector<GeometryStats> parts(blocks);
        WbppMeasurementVector<double> radii(blocks);
        geometry_stats_parts<<<blocks,128>>>(thrust::raw_pointer_cast(nodes.data()),int(count),thrust::raw_pointer_cast(parts.data()));
        geometry_stats_finish<<<1,128>>>(thrust::raw_pointer_cast(parts.data()),int(blocks),thrust::raw_pointer_cast(geometry.data()));
        geometry_radius_parts<<<blocks,128>>>(thrust::raw_pointer_cast(nodes.data()),int(count),thrust::raw_pointer_cast(geometry.data()),thrust::raw_pointer_cast(radii.data()));
        geometry_radius_finish<<<1,128>>>(thrust::raw_pointer_cast(radii.data()),int(blocks),thrust::raw_pointer_cast(geometry.data()));
    } else node_geometry<<<1, 1>>>(thrust::raw_pointer_cast(nodes.data()),columns,rows,thrust::raw_pointer_cast(geometry.data()));
    launched("normalization geometry");
    prefix_rows<<<blocks_for(rows), 128>>>(thrust::raw_pointer_cast(prefix.data()), columns, rows);
    launched("row counts");
    prefix_columns<<<blocks_for(columns), 128>>>(thrust::raw_pointer_cast(prefix.data()), columns, rows);
    launched("column counts");
    traversal_keys<<<blocks_for(count), 128>>>(thrust::raw_pointer_cast(nodes.data()),
        thrust::raw_pointer_cast(keys.data()), thrust::raw_pointer_cast(prefix.data()),
        thrust::raw_pointer_cast(geometry.data()), columns, rows, first_x, first_y);
    launched("adaptive traversal order");
    thrust::stable_sort_by_key(wbpp_measurement_policy(),keys.begin(), keys.end(), nodes.begin());
    const int bound_count = static_cast<int>((count + 127) / 128);
    WbppMeasurementVector<Bounds> bounds(bound_count);
    node_bounds<<<blocks_for(bound_count), 128>>>(thrust::raw_pointer_cast(nodes.data()),
        thrust::raw_pointer_cast(geometry.data()), thrust::raw_pointer_cast(bounds.data()), bound_count);
    launched("node search bounds");
    const int grid_columns = 1 + (width + 15) / 16, grid_rows = 1 + (height + 15) / 16;
    WbppMeasurementVector<double> grid(static_cast<std::size_t>(grid_columns + 4) * (grid_rows + 4), 0.0);
    glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
      using Real=decltype(arithmetic);
      shepard_grid<Real><<<blocks_for(static_cast<std::size_t>(grid_columns) * grid_rows), 128>>>(
        thrust::raw_pointer_cast(nodes.data()), thrust::raw_pointer_cast(bounds.data()),
        thrust::raw_pointer_cast(geometry.data()), thrust::raw_pointer_cast(grid.data()),
        grid_columns, grid_rows, bound_count);
    });
    launched("Shepard grid");
    glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
      using Real=decltype(arithmetic);
      pad_horizontal<Real><<<blocks_for(grid_rows), 128>>>(thrust::raw_pointer_cast(grid.data()), grid_columns, grid_rows);
    });
    launched("horizontal grid extrapolation");
    glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
      using Real=decltype(arithmetic);
      pad_vertical<Real><<<blocks_for(grid_columns + 4), 128>>>(thrust::raw_pointer_cast(grid.data()), grid_columns, grid_rows);
    });
    launched("vertical grid extrapolation");
    glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
      using Real=decltype(arithmetic);
      apply_repair<Real><<<blocks_for(output.size()), 128>>>(thrust::raw_pointer_cast(output.data()), width, height,
        thrust::raw_pointer_cast(grid.data()), grid_columns, thrust::raw_pointer_cast(geometry.data()));
    });
    launched("B-spline zero repair");
    check(cudaStreamSynchronize(nullptr), "repair completion");
    return output;
}

} // namespace wbpp_measurement_detail

// Independent expression of the audited PCL background-model mathematics.
// Independently expressed multiscale background-model mathematics. Samples
// stay on CUDA; one zero-border status flag schedules optional repair.
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/device_ptr.h>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace wbpp_measurement_detail {

struct BackgroundModel {
    WbppMeasurementVector<float> pixels;
    int width;
    int height;
};

namespace mmt_impl {

inline void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("MMT CUDA ") + operation + ": " +
                                 cudaGetErrorString(result));
}

inline void launched(const char* operation) {
    check(cudaGetLastError(), operation);
}

inline unsigned blocks_for(std::size_t count) {
    const std::size_t n = (count + 127) / 128;
    return static_cast<unsigned>(n < 65535 ? n : 65535);
}

// Dimensions use nearest-even rounding. NN sample coordinates use half-away.
inline int dimension(int previous, double factor) {
    const double value = static_cast<double>(previous) * factor;
    if (!(value >= 1 && value <= std::numeric_limits<int>::max()))
        throw std::invalid_argument("MMT resampled dimension is out of range");
    const double lower = std::floor(value);
    const double fraction = value - lower;
    const int integer = static_cast<int>(lower);
    return integer + ((fraction > 0.5 ||
                       (fraction == 0.5 && (integer & 1))) ? 1 : 0);
}

__device__ __forceinline__ double add(double a, double b) {
    return __dadd_rn(a, b);
}
__device__ __forceinline__ double mul(double a, double b) {
    return __dmul_rn(a, b);
}
__device__ __forceinline__ double divide(double a, double b) {
    return __ddiv_rn(a, b);
}
__device__ __forceinline__ int clamp_index(int value, int length) {
    return value < 0 ? 0 : (value >= length ? length - 1 : value);
}
__device__ __forceinline__ int symmetric_index(int value, int length) {
    return value < 0 ? -value - 1 :
        (value >= length ? 2 * length - 1 - value : value);
}
__device__ __forceinline__ int nearest_arithmetic(double value, int length) {
    int integer = static_cast<int>(value);
    if (value - integer >= 0.5) ++integer;
    return clamp_index(integer, length);
}
template<class Real> __device__ __forceinline__ float normalized_float(Real value) {
    return value <= Real(0) ? 0.0f : (value >= Real(1) ? 1.0f : glass_real::to_float(value));
}

__global__ void zero_border_flag(const float* image, int width, int height,
                                 int* result) {
    __shared__ int count;
    if (threadIdx.x == 0) count = 0;
    __syncthreads();
    const int edge = blockIdx.x;
    const int extent = edge < 2 ? width : height;
    int local = 0;
    for (int i = threadIdx.x; i < extent; i += blockDim.x) {
        std::size_t offset;
        if (edge == 0) offset = i;
        else if (edge == 1) offset = static_cast<std::size_t>(height - 1) * width + i;
        else offset = static_cast<std::size_t>(i) * width + (edge == 3 ? width - 1 : 0);
        local += image[offset] == 0.0f;
    }
    atomicAdd(&count, local);
    __syncthreads();
    if (threadIdx.x == 0 && count > 3) atomicExch(result, 1);
}

__global__ void nearest_resize(const float* source, int source_width,
                                int source_height, float* output,
                                int output_width, int output_height,
                                double x_ratio, double y_ratio) {
    const std::size_t count = static_cast<std::size_t>(output_width) * output_height;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const int x = static_cast<int>(index % output_width);
        const int y = static_cast<int>(index / output_width);
        const int sx = nearest_arithmetic(mul(x, x_ratio), source_width);
        const int sy = nearest_arithmetic(mul(y, y_ratio), source_height);
        output[index] = normalized_float(source[static_cast<std::size_t>(sy) * source_width + sx]);
    }
}

// Row half-widths describe centered geometric footprints, not vendor bitmaps.
__device__ __forceinline__ int footprint_half_width(int size, int way, int dy) {
    const int a = dy < 0 ? -dy : dy;
    switch (size) {
        case 3: return way == 0 ? 1 : (a == 0 ? 1 : 0);
        case 5: return way == 0 ? (a == 2 ? 1 : 2) : 2 - a;
        case 7: return way == 0 ? (a == 3 ? 1 : (a == 2 ? 2 : 3)) :
            (a == 3 ? 0 : (a == 0 ? 3 : 2));
        case 9: return way == 0 ? (a == 4 ? 2 : (a == 3 ? 3 : 4)) :
            (a == 4 ? 0 : (a == 3 ? 2 : (a == 0 ? 4 : 3)));
        default: return way == 0 ? (a == 5 ? 2 : (a == 4 ? 3 : (a == 3 ? 4 : 5))) :
            (a == 5 ? 0 : (a == 4 ? 2 : (a == 3 ? 3 : (a == 0 ? 5 : 4))));
    }
}

__device__ float odd_median(float* values, int count) {
    const int middle = count / 2;
    int lower = 0, upper = count - 1;
    while (lower < upper) {
        const float pivot = values[middle];
        int left = lower, right = upper;
        do {
            while (values[left] < pivot) ++left;
            while (values[right] > pivot) --right;
            if (left <= right) {
                const float temporary = values[left];
                values[left++] = values[right];
                values[right--] = temporary;
            }
        } while (left <= right);
        if (middle <= right) upper = right;
        else if (middle >= left) lower = left;
        else break;
    }
    return values[middle];
}

template<class Real> __global__ void median_two_ways(const float* source, float* output,
                                 int width, int height, int size) {
    const std::size_t count = static_cast<std::size_t>(width) * height;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const int x = static_cast<int>(index % width);
        const int y = static_cast<int>(index / width);
        float values[121];
        float medians[2];
        for (int way = 0; way != 2; ++way) {
            int used = 0;
            for (int dy = -size / 2; dy <= size / 2; ++dy) {
                const int sy = symmetric_index(y + dy, height);
                const int radius = footprint_half_width(size, way, dy);
                for (int dx = -radius; dx <= radius; ++dx) {
                    const int sx = symmetric_index(x + dx, width);
                    values[used++] = source[static_cast<std::size_t>(sy) * width + sx];
                }
            }
            medians[way] = odd_median(values, used);
        }
        output[index] = glass_real::to_float(glass_real::mul_rn(
            glass_real::add_rn(Real(medians[0]), Real(medians[1])), Real(0.5)));
    }
}

struct MitchellCoefficients { double a3, a2, a0, b3, b2, b1, b0; };

inline MitchellCoefficients mitchell_coefficients() {
    const double b = 1.0 / 3.0, c = 1.0 / 3.0;
    return {(12 - 9*b - 6*c)/6, (-18 + 12*b + 6*c)/6, (6 - 2*b)/6,
            (-b - 6*c)/6, (6*b + 30*c)/6, (-12*b - 48*c)/6, (8*b + 24*c)/6};
}

template<class Real> __device__ __forceinline__ Real mitchell(Real argument, MitchellCoefficients k) {
    using namespace glass_real;
    const Real u = argument < Real(0) ? -argument : argument;
    if (u < Real(1))
        return add_rn(Real(k.a0), mul_rn(mul_rn(u, u), add_rn(Real(k.a2), mul_rn(u, Real(k.a3)))));
    return add_rn(Real(k.b0), mul_rn(u, add_rn(Real(k.b1), mul_rn(u, add_rn(Real(k.b2), mul_rn(u, Real(k.b3)))))));
}

template<class Real> __global__ void mitchell_resize(const float* source, int source_width,
                                 int source_height, float* output,
                                 int output_width, int output_height,
                                 int radius, double x_ratio, double y_ratio,
                                 MitchellCoefficients coefficients) {
    const std::size_t count = static_cast<std::size_t>(output_width) * output_height;
    using namespace glass_real;
    const Real kernel_scale = div_rn(Real(2.0), Real(radius + 0.5));
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const int x = static_cast<int>(index % output_width);
        const int y = static_cast<int>(index / output_width);
        const double px = mul(x, x_ratio), py = mul(y, y_ratio);
        const int cx = clamp_index(__double2int_rn(px), source_width);
        const int cy = clamp_index(__double2int_rn(py), source_height);
        // FP64 source coordinates keep nearest-even anchor selection fixed.
        const Real dx(px - cx), dy(py - cy);
        Real horizontal_weights[43]; // Maximum radius 21 at scale 1024.
        Real horizontal_weight(0.0);
        for (int offset = -radius; offset <= radius; ++offset) {
            const Real weight = mitchell(mul_rn(kernel_scale, Real(offset) - dx), coefficients);
            horizontal_weights[offset + radius] = weight;
            horizontal_weight = add_rn(horizontal_weight, weight);
        }
        Real value(0.0), vertical_weight(0.0);
        for (int oy = -radius; oy <= radius; ++oy) {
            const int sy = symmetric_index(cy + oy, source_height);
            const Real weight = mitchell(mul_rn(kernel_scale, Real(oy) - dy), coefficients);
            vertical_weight = add_rn(vertical_weight, weight);
            Real row(0.0);
            for (int ox = -radius; ox <= radius; ++ox) {
                const int sx = symmetric_index(cx + ox, source_width);
                const Real pixel(source[static_cast<std::size_t>(sy) * source_width + sx]);
                row = add_rn(row, mul_rn(pixel, horizontal_weights[ox + radius]));
            }
            value = add_rn(value, mul_rn(div_rn(row, horizontal_weight), weight));
        }
        output[index] = normalized_float(div_rn(value, vertical_weight));
    }
}

template<class Real> __device__ __forceinline__ void spline_weights(Real t, Real* weights) {
    using namespace glass_real;
    const Real square = mul_rn(t, t), cube = mul_rn(square, t);
    const Real half = mul_rn(t, Real(0.5)), half_square = mul_rn(square, Real(0.5));
    const Real half_cube = mul_rn(cube, Real(0.5));
    const Real twice_square = add_rn(square, square), one_half_cube = add_rn(cube, half_cube);
    weights[0] = add_rn(add_rn(square, -half_cube), -half);
    weights[1] = add_rn(add_rn(add_rn(one_half_cube, -twice_square), -half_square), Real(1.0));
    weights[2] = add_rn(add_rn(twice_square, -one_half_cube), half);
    weights[3] = add_rn(half_cube, -half_square);
}

template<class Real> __device__ __forceinline__ Real spline_value(const Real* pixels, const Real* weights) {
    using namespace glass_real;
    const Real center = add_rn(mul_rn(pixels[1], weights[1]), mul_rn(pixels[2], weights[2]));
    const Real outside = add_rn(mul_rn(pixels[0], weights[0]), mul_rn(pixels[3], weights[3]));
    return -outside < mul_rn(center, Real(static_cast<double>(0.3f))) ? add_rn(center, outside) :
        div_rn(center, add_rn(weights[1], weights[2]));
}

template<class Real> __global__ void spline_resize(const float* source, int source_width,
                               int source_height, float* output,
                               int output_width, int output_height,
                               double x_ratio, double y_ratio) {
    const std::size_t count = static_cast<std::size_t>(output_width) * output_height;
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < count; index += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const double px = mul(static_cast<int>(index % output_width), x_ratio);
        const double py = mul(static_cast<int>(index / output_width), y_ratio);
        const int cx = clamp_index(static_cast<int>(px), source_width);
        const int cy = clamp_index(static_cast<int>(py), source_height);
        Real weights[4], rows[4];
        spline_weights(Real(px - cx), weights);
        for (int iy = 0; iy < 4; ++iy) {
            // The audited InitXY path clamps row coordinates; GetRow reflects
            // the second out-of-bounds column at the right edge.
            const int sy = clamp_index(cy + iy - 1, source_height);
            Real samples[4];
            for (int ix = 0; ix < 4; ++ix) {
                const int sx = symmetric_index(cx + ix - 1, source_width);
                samples[ix] = Real(source[static_cast<std::size_t>(sy) * source_width + sx]);
            }
            rows[iy] = spline_value(samples, weights);
        }
        spline_weights(Real(py - cy), weights);
        output[index] = normalized_float(spline_value(rows, weights));
    }
}

inline void median_layer(const WbppMeasurementVector<float>& source,
                         WbppMeasurementVector<float>& output,
                         int width, int height, int size) {
    output.resize(source.size());
    if (width < size || height < size) {
        check(cudaMemset(thrust::raw_pointer_cast(output.data()), 0, output.size()*sizeof(float)), "small-image zero model");
        return;
    }
    glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
      using Real=decltype(arithmetic);
      median_two_ways<Real><<<blocks_for(source.size()), 128>>>(
        thrust::raw_pointer_cast(source.data()), thrust::raw_pointer_cast(output.data()),
        width, height, size);
    });
    launched("two-way median");
}

} // namespace mmt_impl

template<class Input> BackgroundModel background_model_gpu(const Input& input,
                                      int width, int height, int scale) {
    using namespace mmt_impl;
    if (width <= 0 || height <= 0 ||
        input.size() != static_cast<std::size_t>(width) * height)
        throw std::invalid_argument("MMT input shape mismatch");
    int layers = 6, factor = 4;
    switch (scale) {
        case 1024: layers = 7; factor = 8; break;
        case 768: layers = 7; factor = 6; break;
        case 512: layers = 6; factor = 8; break;
        case 384: layers = 6; factor = 6; break;
        case 192: layers = 6; factor = 3; break;
        case 128: layers = 6; factor = 2; break;
        case 64: layers = 5; factor = 2; break;
        case 32: layers = 4; factor = 2; break;
        default: break; // The audited estimator uses its 256 path for other values.
    }
    const int model_width = dimension(width, 1.0 / factor);
    const int model_height = dimension(height, 1.0 / factor);
    // Validate every scratch geometry before allocating or launching kernels.
    for (int layer = 0; layer < layers; ++layer) {
        const int size = 1 + (2 << layer);
        const int reduced_width = size <= 11 ? model_width : dimension(model_width, 1.0 / (size / 9.0));
        const int reduced_height = size <= 11 ? model_height : dimension(model_height, 1.0 / (size / 9.0));
        const int needed = size <= 11 ? size : 9;
        (void)reduced_width; (void)reduced_height; (void)needed;
    }

    WbppMeasurementVector<int> border_flag(1, 0);
    zero_border_flag<<<4, 256>>>(thrust::raw_pointer_cast(input.data()), width, height,
                               thrust::raw_pointer_cast(border_flag.data()));
    launched("zero-border detection");
    int requires_fix_zero = 0;
    check(cudaMemcpy(&requires_fix_zero, thrust::raw_pointer_cast(border_flag.data()),
                     sizeof(requires_fix_zero), cudaMemcpyDeviceToHost), "zero-border status");
    WbppMeasurementVector<float> repaired;
    const float* working = thrust::raw_pointer_cast(input.data());
    if (requires_fix_zero) {
        repaired = fix_zero_gpu(input, width, height);
        working = thrust::raw_pointer_cast(repaired.data());
    }

    BackgroundModel result{WbppMeasurementVector<float>(
        static_cast<std::size_t>(model_width) * model_height), model_width, model_height};
    nearest_resize<<<blocks_for(result.pixels.size()), 128>>>(
        working, width, height,
        thrust::raw_pointer_cast(result.pixels.data()), model_width, model_height,
        static_cast<double>(width) / model_width, static_cast<double>(height) / model_height);
    launched("initial nearest-neighbor decimation");

    WbppMeasurementVector<float> full_scratch;
    const MitchellCoefficients coefficients = mitchell_coefficients();
    for (int layer = 0; layer < layers; ++layer) {
        const int size = 1 + (2 << layer);
        if (size <= 11) {
            median_layer(result.pixels, full_scratch, model_width, model_height, size);
            result.pixels.swap(full_scratch);
        } else {
            const double ratio = static_cast<double>(size) / 9.0;
            const int radius = static_cast<int>(1.5 * ratio);
            const int small_width = dimension(model_width, 1.0 / ratio);
            const int small_height = dimension(model_height, 1.0 / ratio);
            WbppMeasurementVector<float> reduced(static_cast<std::size_t>(small_width) * small_height);
            WbppMeasurementVector<float> filtered;
            glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
              using Real=decltype(arithmetic);
              mitchell_resize<Real><<<blocks_for(reduced.size()), 128>>>(
                thrust::raw_pointer_cast(result.pixels.data()), model_width, model_height,
                thrust::raw_pointer_cast(reduced.data()), small_width, small_height, radius,
                static_cast<double>(model_width) / small_width,
                static_cast<double>(model_height) / small_height, coefficients);
            });
            launched("Mitchell decimation");
            median_layer(reduced, filtered, small_width, small_height, 9);
            glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
              using Real=decltype(arithmetic);
              spline_resize<Real><<<blocks_for(result.pixels.size()), 128>>>(
                thrust::raw_pointer_cast(filtered.data()), small_width, small_height,
                thrust::raw_pointer_cast(result.pixels.data()), model_width, model_height,
                static_cast<double>(small_width) / model_width,
                static_cast<double>(small_height) / model_height);
            });
            launched("clamped bicubic spline restoration");
        }
    }
    check(cudaStreamSynchronize(nullptr), "background completion");
    return result;
}

} // namespace wbpp_measurement_detail

#include "wbpp_measurement.hpp"
#include "wbpp_ln_estimator.hpp"
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/extrema.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <algorithm>
#include <array>

namespace measurement {
template<class T> using Vec=WbppMeasurementVector<T>;
template<class T> T* ptr(Vec<T>& x){return thrust::raw_pointer_cast(x.data());}
template<class T> const T* ptr(const Vec<T>& x){return thrust::raw_pointer_cast(x.data());}
const float* ptr(const wbpp_measurement_detail::FloatView& x){return x.data();}
void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int blocks(std::size_t n){return int(std::min<std::size_t>(65535,(n+255)/256));}
struct Bad {__host__ __device__ bool operator()(float x)const{return !isfinite(x)||x<0||x>1;}};
struct Nonfinite {__host__ __device__ bool operator()(double x)const{return !isfinite(x);}};
struct Convert {template<class T> __host__ __device__ double operator()(T x)const{return double(x);}};
struct Square {template<class T> __host__ __device__ double operator()(T x)const{return double(x)*double(x);}};
struct Offset {double m;template<class T> __host__ __device__ double operator()(T x)const{return double(x)-m;}};
struct SquareOffset {double m;template<class T> __host__ __device__ double operator()(T x)const{double d=double(x)-m;return d*d;}};
template<class Real> struct AbsOffset {double m;template<class T> __host__ __device__ double operator()(T x)const{
  return glass_real::to_double(glass_real::abs_(Real(x)-Real(m)));}};
struct Range {double lo,hi;__host__ __device__ bool operator()(float x)const{return x>float(lo)&&x<float(hi);}};
struct SigmaClip {double limit;__host__ __device__ bool operator()(float x)const{return fabs(double(x))<limit;}};
struct Positive {__host__ __device__ bool operator()(float x)const{return x>0;}};

// Host orchestration may inspect a convergence flag, but every sample-derived
// scalar expression is evaluated on device with the original rounding order.
enum ScalarOperation {DIVIDE,VARIANCE,ADD,PAIR_MEAN,SN_CORRECTION,NOISE_CORRECTION,
  KSIGMA_DELTA,SUBTRACT,MULTIPLY,RELATIVE_DELTA,LOW_CLIP,HIGH_CLIP,RANGE_LOW,RANGE_HIGH,
  TRIM_LOW,TRIM_HIGH,INSIGNIFICANT,ROUND_FLOAT32,MRS_ACCEPT,AVG_RATIO};
__device__ double scalar_value(int operation,double a,double b,double c,double d){
  double value=0;
  switch(operation){
  case DIVIDE:value=__ddiv_rn(a,b);break;
  case VARIANCE:value=c>1?sqrt(fmax(0.,__ddiv_rn(__dsub_rn(a,__ddiv_rn(__dmul_rn(b,b),c)),__dsub_rn(c,1.)))):0;break;
  case ADD:value=__dadd_rn(a,b);break;
  case PAIR_MEAN:value=__dmul_rn(.5,__dadd_rn(a,b));break;
  case SN_CORRECTION:{int n=int(b);const double k[]={0,0,.743,1.851,.954,1.351,.993,1.198,1.005,1.131};
    double factor=n<10?k[n]:(n&1?__ddiv_rn(b,__dsub_rn(b,.9)):1.);value=__dmul_rn(factor,a);break;}
  case NOISE_CORRECTION:{double denominator=c?double(.8907F):.974;
    value=b?__dmul_rn(a,__ddiv_rn(1.,denominator)):__ddiv_rn(a,denominator);break;}
  case KSIGMA_DELTA:value=__ddiv_rn(__dsub_rn(a,b),a);break;
  case SUBTRACT:value=__dsub_rn(a,b);break;
  case MULTIPLY:value=__dmul_rn(a,b);break;
  case RELATIVE_DELTA:value=__ddiv_rn(fabs(__dsub_rn(a,b)),a);break;
  case LOW_CLIP:value=fmax(a,__dsub_rn(b,__dmul_rn(4.,c)));break;
  case HIGH_CLIP:value=fmin(a,__dadd_rn(b,__dmul_rn(4.,c)));break;
  case RANGE_LOW:value=__dadd_rn(a,1./65535.);break;
  case RANGE_HIGH:value=__dsub_rn(a,1./65535.);break;
  case TRIM_LOW:value=__dsub_rn(a,__dmul_rn(__dsub_rn(1.,b),__dsub_rn(a,c)));break;
  case TRIM_HIGH:value=__dadd_rn(a,__dmul_rn(__dsub_rn(1.,b),__dsub_rn(c,a)));break;
  case INSIGNIFICANT:value=__dadd_rn(1.,a)==1.;break;
  case ROUND_FLOAT32:value=double(__double2float_rn(a));break;
  // II's current binary converts W*H to Float32, multiplies its Float32
  // fraction, truncates to size_type, then compares the integer sample count.
  case MRS_ACCEPT:value=c?a>=double(__float2ll_rz(__fmul_rn(.01F,__double2float_rn(b)))):
    __ddiv_rn(a,b)>=.01;break;
  case AVG_RATIO:value=b>1?__ddiv_rn(a,b):0;break;
  }
  return value;
}
__global__ void scalar_evaluation(int operation,double a,double b,double c,double d,double* out){
  if(threadIdx.x||blockIdx.x)return;*out=scalar_value(operation,a,b,c,d);
}
double scalar(int op,double a,double b=0,double c=0,double d=0){
  Vec<double> result(1);scalar_evaluation<<<1,1>>>(op,a,b,c,d,ptr(result));check(cudaGetLastError());return wbpp_measurement_read(ptr(result));
}

template<class Real,class T> __global__ void precise_moments(const T* values,int n,double center,double* parts){
  const Real arithmetic_center=glass_real::from_double<Real>(center);
  __shared__ Real totals[2][16],errors[2][16];
  int lane=threadIdx.x,start=blockIdx.x*65536,end=min(n,start+65536);
  Real s[2]={0,0},e[2]={0,0};
  for(int i=start+lane;i<end;i+=16){Real d=glass_real::sub_rn(Real(values[i]),arithmetic_center),v[2]={d,glass_real::mul_rn(d,d)};
    for(int k=0;k<2;++k){Real y=glass_real::sub_rn(v[k],e[k]),t=glass_real::add_rn(s[k],y);
      e[k]=glass_real::sub_rn(glass_real::sub_rn(t,s[k]),y);s[k]=t;}}
  for(int k=0;k<2;++k){totals[k][lane]=s[k];errors[k][lane]=e[k];}__syncthreads();
  for(int span=1;span<16;span*=2){if(lane%(2*span)==0)for(int k=0;k<2;++k){
    totals[k][lane]=glass_real::add_rn(totals[k][lane],totals[k][lane+span]);
    errors[k][lane]=glass_real::add_rn(errors[k][lane],errors[k][lane+span]);}__syncthreads();}
  if(lane==0)for(int k=0;k<2;++k)parts[2*blockIdx.x+k]=glass_real::to_double(glass_real::sub_rn(totals[k][0],errors[k][0]));
}
template<class Real> __global__ void precise_finish(const double* parts,int n,double* result){
  if(threadIdx.x||blockIdx.x)return;
  for(int k=0;k<2;++k){Real sum=0,error=0;for(int i=0;i<n;++i){
    Real y=glass_real::sub_rn(glass_real::from_double<Real>(parts[2*i+k]),error),t=glass_real::add_rn(sum,y);
    error=glass_real::sub_rn(glass_real::sub_rn(t,sum),y);sum=t;}result[k]=glass_real::to_double(glass_real::sub_rn(sum,error));}
}
template<class Input> std::array<double,2> moments(const Input& v,double center=0){
  if(v.empty())return {0,0};int count=int((v.size()+65535)/65536);
  Vec<double> partial(std::size_t(count)*2),out(2);
  glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    using Real=decltype(arithmetic);
    precise_moments<Real><<<count,16>>>(ptr(v),int(v.size()),center,ptr(partial));
    precise_finish<Real><<<1,1>>>(ptr(partial),count,ptr(out));
  });check(cudaGetLastError());
  return {wbpp_measurement_read(ptr(out)),wbpp_measurement_read(ptr(out)+1)};
}
template<class Input> double sum(const Input& v){return moments(v)[0];}
template<class Input> double stddev(const Input& v){
  if(v.size()<2)return 0.;
  const double n=double(v.size()),mean=scalar(DIVIDE,sum(v),n);
  const auto m=moments(v,mean);const double e=m[0],s=m[1];
  return scalar(VARIANCE,s,e,n);
}
template<class Real> __global__ void image_moment_rows(const float* image,int width,float lo,float hi,double center,
    bool absolute,double* parts){
  const Real arithmetic_center=glass_real::from_double<Real>(center);
  __shared__ Real totals[2][16],errors[2][16];__shared__ int counts[16];
  int lane=threadIdx.x,start=blockIdx.x*width;Real sums[2]={0,0},eps[2]={0,0};int count=0;
  for(int x=lane;x<width;x+=16){float pixel=image[start+x];bool take=pixel>lo&&pixel<hi;
    Real d=glass_real::sub_rn(Real(pixel),arithmetic_center);Real terms[2]={take?(absolute?glass_real::abs_(d):d):Real(0.),take?glass_real::mul_rn(d,d):Real(0.)};
    count+=take;for(int k=0;k<2;++k){Real y=glass_real::sub_rn(terms[k],eps[k]),t=glass_real::add_rn(sums[k],y);
      eps[k]=glass_real::sub_rn(glass_real::sub_rn(t,sums[k]),y);sums[k]=t;}}
  for(int k=0;k<2;++k){totals[k][lane]=sums[k];errors[k][lane]=eps[k];}counts[lane]=count;__syncthreads();
  for(int span=1;span<16;span*=2){if(lane%(2*span)==0){for(int k=0;k<2;++k){
    totals[k][lane]=glass_real::add_rn(totals[k][lane],totals[k][lane+span]);
    errors[k][lane]=glass_real::add_rn(errors[k][lane],errors[k][lane+span]);}counts[lane]+=counts[lane+span];}__syncthreads();}
  if(lane==0){for(int k=0;k<2;++k)parts[3*blockIdx.x+k]=glass_real::to_double(glass_real::sub_rn(totals[k][0],errors[k][0]));parts[3*blockIdx.x+2]=counts[0];}
}
template<class Real> __global__ void image_moment_finish(const double* parts,int count,double* result){
  // Independent components retain their original ascending-row compensated
  // sums. Three lanes avoid serializing unrelated component calculations; the
  // whole block stages row parts in shared memory so the serial lanes do not
  // wait on a global load per row.
  constexpr int TILE=2048;__shared__ double tile[3*TILE];
  const int k=threadIdx.x<2?int(threadIdx.x):threadIdx.x==32?2:3;if(blockIdx.x)return;
  Real sum=0,error=0;double dsum=0,derror=0;
  for(int base=0;base<count;base+=TILE){const int n=min(TILE,count-base);
    for(int j=threadIdx.x;j<3*n;j+=blockDim.x)tile[j]=parts[3*base+j];__syncthreads();
    if(k==2)for(int row=0;row<n;++row){
      double y=__dsub_rn(tile[3*row+2],derror),t=__dadd_rn(dsum,y);
      derror=__dsub_rn(__dsub_rn(t,dsum),y);dsum=t;}
    else if(k<2)for(int row=0;row<n;++row){
      Real y=glass_real::sub_rn(glass_real::from_double<Real>(tile[3*row+k]),error),t=glass_real::add_rn(sum,y);
      error=glass_real::sub_rn(glass_real::sub_rn(t,sum),y);sum=t;}
    __syncthreads();}
  if(k==2)result[2]=__dsub_rn(dsum,derror);
  else if(k<2)result[k]=glass_real::to_double(glass_real::sub_rn(sum,error));
}
template<class Input> std::array<double,3> image_moments(const Input& image,int width,double lo,double hi,
    double center=0,bool absolute=false){
  int height=int(image.size()/width);Vec<double> parts(std::size_t(height)*3),out(3);
  glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    using Real=decltype(arithmetic);
    image_moment_rows<Real><<<height,16>>>(ptr(image),width,float(lo),float(hi),center,absolute,ptr(parts));
    image_moment_finish<Real><<<1,256>>>(ptr(parts),height,ptr(out));
  });check(cudaGetLastError());
  return {wbpp_measurement_read(ptr(out)),wbpp_measurement_read(ptr(out)+1),wbpp_measurement_read(ptr(out)+2)};
}
template<class Input> double image_stddev(const Input& image,int width,double lo,double hi){
  auto mean=image_moments(image,width,lo,hi);if(mean[2]<2)return 0;
  auto v=image_moments(image,width,lo,hi,scalar(DIVIDE,mean[0],mean[2]));
  return scalar(VARIANCE,v[1],v[0],v[2]);
}
template<class Input> double image_avgdev(const Input& image,int width,double lo,double hi,double center){
  auto v=image_moments(image,width,lo,hi,center,true);return v[2]>1?scalar(DIVIDE,v[0],v[2]):0;
}
template<class T> double median_sorted(const Vec<T>& v){
  if(v.empty())return 0.;
  const std::size_t h=v.size()/2;
  return v.size()&1?double(wbpp_measurement_read(ptr(v)+h)):scalar(PAIR_MEAN,double(wbpp_measurement_read(ptr(v)+h-1)),double(wbpp_measurement_read(ptr(v)+h)));
}
template<class T> double median(const Vec<T>& values){
  Vec<T> v=values;
  thrust::sort(wbpp_measurement_policy(),v.begin(),v.end());return median_sorted(v);
}
template<class T> double median(Vec<T>&& v){thrust::sort(wbpp_measurement_policy(),v.begin(),v.end());return median_sorted(v);}
template<class T> double mad(const Vec<T>& v,double center){
  Vec<double> d(v.size());glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    thrust::transform(wbpp_measurement_policy(),v.begin(),v.end(),d.begin(),AbsOffset<decltype(arithmetic)>{center});
  });return median(std::move(d));
}
template<class Real,class T> __global__ void sn_distances(const T* x,int n,double* distances){
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
    const int h=n/2;
    int lo=max(0,i-h),hi=min(i,n-h-1);
    // The optimal h+1 sample window is monotonic in its starting index.
    while(lo<hi){int mid=lo+(hi-lo)/2;
      if(double(x[mid+h+1])-double(x[i])<=double(x[i])-double(x[mid]))lo=mid+1;else hi=mid;}
    distances[i]=glass_real::to_double(glass_real::max_(Real(x[i])-Real(x[lo]),Real(x[lo+h])-Real(x[i])));
  }
}
template<class T> double sn(Vec<T> values){
  int n=int(values.size());if(n<2)return 0.;
  thrust::sort(wbpp_measurement_policy(),values.begin(),values.end());Vec<double> distances(n);
  glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    sn_distances<decltype(arithmetic)><<<blocks(n),256>>>(ptr(values),n,ptr(distances));
  });check(cudaGetLastError());
  thrust::sort(wbpp_measurement_policy(),distances.begin(),distances.end());
  return scalar(SN_CORRECTION,wbpp_measurement_read(ptr(distances)+((n+1)/2)-1),double(n));
}
template<class Real> __global__ void stable_sum(const double* v,int n,double* result){
  if(blockIdx.x||threadIdx.x)return;
  Real total[2]={0,0},error[2]={0,0};
  for(int start=0;start<n;start+=65536){Real s[2][16]={},e[2][16]={};
    int end=min(n,start+65536);
    for(int i=start;i<end;++i){int lane=(i-start)%16;Real term[2]={Real(v[i]),glass_real::mul_rn(Real(v[i]),Real(v[i]))};
      for(int k=0;k<2;++k){Real y=glass_real::sub_rn(term[k],e[k][lane]),t=glass_real::add_rn(s[k][lane],y);
        e[k][lane]=glass_real::sub_rn(glass_real::sub_rn(t,s[k][lane]),y);s[k][lane]=t;}}
    for(int span=1;span<16;span*=2)for(int lane=0;lane<16;lane+=2*span)for(int k=0;k<2;++k){
      s[k][lane]=glass_real::add_rn(s[k][lane],s[k][lane+span]);e[k][lane]=glass_real::add_rn(e[k][lane],e[k][lane+span]);}
    for(int k=0;k<2;++k){Real block=glass_real::sub_rn(s[k][0],e[k][0]);
      Real y=glass_real::sub_rn(block,error[k]),t=glass_real::add_rn(total[k],y);
      error[k]=glass_real::sub_rn(glass_real::sub_rn(t,total[k]),y);total[k]=t;}}
  result[0]=glass_real::to_double(glass_real::sub_rn(total[0],error[0]));result[1]=glass_real::to_double(glass_real::sub_rn(total[1],error[1]));
}
template<class Input> Vec<float> range(const Input& v,double lo,double hi){
  Vec<float> output(v.size());auto end=thrust::copy_if(wbpp_measurement_policy(),v.begin(),v.end(),output.begin(),Range{lo,hi});
  output.resize(end-output.begin());return output;
}
__device__ int reflect(int x,int n){while(x<0||x>=n)x=x<0?-x-1:2*n-x-1;return x;}
__global__ void b3_axis(const float* in,float* out,int w,int h,int step,bool vertical,bool fma){
  constexpr float c[5]={.0625F,.25F,.375F,.25F,.0625F};
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<w*h;i+=blockDim.x*gridDim.x){
    int x=i%w,y=i/w;float s=0;
    for(int k=-2;k<=2;++k){int xx=vertical?x:reflect(x+k*step,w),yy=vertical?reflect(y+k*step,h):y;
      s=fma?__fmaf_rn(in[yy*w+xx],c[k+2],s):__fadd_rn(s,__fmul_rn(in[yy*w+xx],c[k+2]));}
    out[i]=s;
  }
}
__global__ void b3_2d(const float* in,float* out,int w,int h,int step,bool fma,bool exact){
  constexpr float rounded[25]={.003906F,.015625F,.023438F,.015625F,.003906F,
    .015625F,.0625F,.09375F,.0625F,.015625F,.023438F,.09375F,.140625F,.09375F,.023438F,
    .015625F,.0625F,.09375F,.0625F,.015625F,.003906F,.015625F,.023438F,.015625F,.003906F};
  constexpr float coeff[5]={.0625F,.25F,.375F,.25F,.0625F};
  // The 25 tap weights depend only on `exact`: evaluate them once per block with the original
  // expressions and summation order instead of with an FP64 division per tap and pixel.
  __shared__ float weights[25];
  if(threadIdx.x<25){double sum=0;for(int k=0;k<25;++k)sum+=rounded[k];const int k=threadIdx.x;
    weights[k]=exact?coeff[k/5]*coeff[k%5]:float(double(rounded[k])/sum);}
  __syncthreads();
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<w*h;i+=blockDim.x*gridDim.x){
    int x=i%w,y=i/w;float s=0;int k=0;
    const int groups[5]={3,8,8,4,2};
    for(int group=0;group<5;++group){float part=0;
      for(int t=0;t<groups[group];++t,++k){float c=weights[k];
        float v=in[reflect(y+(k/5-2)*step,h)*w+reflect(x+(k%5-2)*step,w)];
        part=(fma&&t==1)?__fmaf_rn(c,v,part):__fadd_rn(part,__fmul_rn(c,v));}
      s=__fadd_rn(s,part);}
    out[i]=s;
  }
}
__global__ void subtract(const float* a,const float* b,float* out,int n){
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)out[i]=__fsub_rn(a[i],b[i]);
}
struct Wavelets {std::array<Vec<float>,4> layers,smooth;};
template<class Input> Wavelets wavelets(const Input& image,int w,int h,int convolution){
  Wavelets out;Vec<float> temporary(image.size());const float* previous=ptr(image);
  for(int j=0;j<4;++j){out.smooth[j].resize(image.size());out.layers[j].resize(image.size());
    if(convolution<2){
      b3_axis<<<blocks(image.size()),256>>>(previous,ptr(temporary),w,h,1<<j,false,convolution&1);
      b3_axis<<<blocks(image.size()),256>>>(ptr(temporary),ptr(out.smooth[j]),w,h,1<<j,true,convolution&1);
    } else b3_2d<<<blocks(image.size()),256>>>(previous,ptr(out.smooth[j]),w,h,1<<j,convolution&1,convolution>=4);
    subtract<<<blocks(image.size()),256>>>(previous,ptr(out.smooth[j]),ptr(out.layers[j]),int(image.size()));
    check(cudaGetLastError());previous=ptr(out.smooth[j]);}
  return out;
}

// ---- Device-resident scalar chain (Claude IC sync reduction) ----
// Same expressions, operand order and rounding as the host-returning helpers above; operands stay
// in device memory so a statistic costs one host read instead of one per intermediate scalar.
struct Operand{const double* p;double v;__device__ double get()const{return p?*p:v;}};
inline Operand imm(double v){return Operand{nullptr,v};}
inline Operand dev(const double* p){return Operand{p,0.};}
__global__ void scalar_chain(int op,Operand a,Operand b,Operand c,Operand d,double* out){
  if(threadIdx.x||blockIdx.x)return;*out=scalar_value(op,a.get(),b.get(),c.get(),d.get());}
void scalar_d(int op,double* out,Operand a,Operand b=imm(0),Operand c=imm(0),Operand d=imm(0)){
  scalar_chain<<<1,1>>>(op,a,b,c,d,out);check(cudaGetLastError());}
struct Slots{Vec<double> buffer;std::size_t used=0;explicit Slots(std::size_t n):buffer(n){}
  double* take(std::size_t k){if(used+k>buffer.size())throw std::runtime_error("measurement scalar arena exhausted");
    double* p=ptr(buffer)+used;used+=k;return p;}};
// Stream-ordered Thrust: identical algorithms, no host barrier after sort/transform.
inline auto nosync_policy(){return thrust::cuda::par_nosync(wbpp_measurement_temporary_allocator).on(nullptr);}
inline void read_doubles(const double* d,double* h,std::size_t n){
  check(cudaMemcpyAsync(h,d,n*sizeof(double),cudaMemcpyDeviceToHost,nullptr));check(cudaStreamSynchronize(nullptr));}

constexpr int MOMENT_ROWS=8,MOMENT_CHUNKS=8;
template<class Real> __global__ void image_moment_rows_d(const float* image,int width,int height,Operand lo_o,Operand hi_o,
    Operand center_o,bool absolute,double* parts){
  const float lo=float(lo_o.get()),hi=float(hi_o.get());
  const Real arithmetic_center=glass_real::from_double<Real>(center_o.get());
  __shared__ Real totals[MOMENT_ROWS][2][16],errors[MOMENT_ROWS][2][16];__shared__ int counts[MOMENT_ROWS][16];
  const int lane=threadIdx.x,r=threadIdx.y,row=blockIdx.x*MOMENT_ROWS+r;const bool active=row<height;
  Real sums[2]={0,0},eps[2]={0,0};int count=0;
  if(active){const int start=row*width;
    for(int x=lane;x<width;x+=16){float pixel=image[start+x];bool take=pixel>lo&&pixel<hi;
      Real d=glass_real::sub_rn(Real(pixel),arithmetic_center);Real terms[2]={take?(absolute?glass_real::abs_(d):d):Real(0.),take?glass_real::mul_rn(d,d):Real(0.)};
      count+=take;for(int k=0;k<2;++k){Real y=glass_real::sub_rn(terms[k],eps[k]),t=glass_real::add_rn(sums[k],y);
        eps[k]=glass_real::sub_rn(glass_real::sub_rn(t,sums[k]),y);sums[k]=t;}}}
  for(int k=0;k<2;++k){totals[r][k][lane]=sums[k];errors[r][k][lane]=eps[k];}counts[r][lane]=count;__syncthreads();
  for(int span=1;span<16;span*=2){if(lane%(2*span)==0){for(int k=0;k<2;++k){
    totals[r][k][lane]=glass_real::add_rn(totals[r][k][lane],totals[r][k][lane+span]);
    errors[r][k][lane]=glass_real::add_rn(errors[r][k][lane],errors[r][k][lane+span]);}counts[r][lane]+=counts[r][lane+span];}__syncthreads();}
  if(active&&lane==0){for(int k=0;k<2;++k)parts[3*row+k]=glass_real::to_double(glass_real::sub_rn(totals[r][k][0],errors[r][k][0]));parts[3*row+2]=counts[r][0];}
}
template<class Input> void image_moments_d(const Input& image,int width,Operand lo,Operand hi,Operand center,bool absolute,
    double* out3,Vec<double>& parts){
  const int height=int(image.size()/width);
  glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    using Real=decltype(arithmetic);
    image_moment_rows_d<Real><<<(height+MOMENT_ROWS-1)/MOMENT_ROWS,dim3(16,MOMENT_ROWS)>>>(ptr(image),width,height,lo,hi,center,absolute,ptr(parts));
    image_moment_finish<Real><<<1,256>>>(ptr(parts),height,out3);
  });check(cudaGetLastError());
}
template<class Input> void image_stddev_d(const Input& image,int width,Operand lo,Operand hi,double* out,Slots& s,Vec<double>& parts){
  double* m1=s.take(3);double* mean=s.take(1);double* m2=s.take(3);
  image_moments_d(image,width,lo,hi,imm(0.),false,m1,parts);
  scalar_d(DIVIDE,mean,dev(m1),dev(m1+2));
  image_moments_d(image,width,lo,hi,dev(mean),false,m2,parts);
  // Counts below two give 0 exactly as the early return of image_stddev.
  scalar_d(VARIANCE,out,dev(m2+1),dev(m2),dev(m2+2));
}
template<class Input> void image_avgdev_d(const Input& image,int width,Operand lo,Operand hi,Operand center,double* out,
    Slots& s,Vec<double>& parts){
  double* v=s.take(3);image_moments_d(image,width,lo,hi,center,true,v,parts);scalar_d(AVG_RATIO,out,dev(v),dev(v+2));
}
template<class T> __global__ void median_sorted_kernel(const T* v,std::size_t n,double* out){
  if(threadIdx.x||blockIdx.x)return;if(!n){*out=0.;return;}const std::size_t h=n/2;
  *out=(n&1)?double(v[h]):scalar_value(PAIR_MEAN,double(v[h-1]),double(v[h]),0,0);
}
template<class Real> struct AbsOffsetD {const double* m;template<class T> __host__ __device__ double operator()(T x)const{
  return glass_real::to_double(glass_real::abs_(Real(x)-Real(*m)));}};
struct SigmaClipD {const double* limit;__host__ __device__ bool operator()(float x)const{return fabs(double(x))<*limit;}};

template<class Real,class T> __global__ void precise_moments_d(const T* values,int n,Operand center_o,double* parts){
  const Real arithmetic_center=glass_real::from_double<Real>(center_o.get());
  __shared__ Real totals[MOMENT_CHUNKS][2][16],errors[MOMENT_CHUNKS][2][16];
  const int lane=threadIdx.x,r=threadIdx.y,chunk=blockIdx.x*MOMENT_CHUNKS+r;
  const int start=chunk*65536,end=min(n,start+65536);const bool active=start<n;
  Real s[2]={0,0},e[2]={0,0};
  if(active)for(int i=start+lane;i<end;i+=16){Real d=glass_real::sub_rn(Real(values[i]),arithmetic_center),v[2]={d,glass_real::mul_rn(d,d)};
    for(int k=0;k<2;++k){Real y=glass_real::sub_rn(v[k],e[k]),t=glass_real::add_rn(s[k],y);
      e[k]=glass_real::sub_rn(glass_real::sub_rn(t,s[k]),y);s[k]=t;}}
  for(int k=0;k<2;++k){totals[r][k][lane]=s[k];errors[r][k][lane]=e[k];}__syncthreads();
  for(int span=1;span<16;span*=2){if(lane%(2*span)==0)for(int k=0;k<2;++k){
    totals[r][k][lane]=glass_real::add_rn(totals[r][k][lane],totals[r][k][lane+span]);
    errors[r][k][lane]=glass_real::add_rn(errors[r][k][lane],errors[r][k][lane+span]);}__syncthreads();}
  if(active&&lane==0)for(int k=0;k<2;++k)parts[2*chunk+k]=glass_real::to_double(glass_real::sub_rn(totals[r][k][0],errors[r][k][0]));
}
template<class Input> void moments_d(const Input& v,Operand center,double* out2,Vec<double>& partial){
  const int count=int((v.size()+65535)/65536);
  glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    using Real=decltype(arithmetic);
    precise_moments_d<Real><<<(count+MOMENT_CHUNKS-1)/MOMENT_CHUNKS,dim3(16,MOMENT_CHUNKS)>>>(ptr(v),int(v.size()),center,ptr(partial));
    precise_finish<Real><<<1,1>>>(ptr(partial),count,out2);
  });check(cudaGetLastError());
}
// stddev(v) with the mean and variance kept on device; v.size()<2 gives +0 like stddev.
template<class Input> void stddev_d(const Input& v,double* out,Slots& s,Vec<double>& partial){
  if(v.size()<2){check(cudaMemsetAsync(out,0,sizeof(double),nullptr));return;}
  const double n=double(v.size());double* m1=s.take(2);double* mean=s.take(1);double* m2=s.take(2);
  moments_d(v,imm(0.),m1,partial);scalar_d(DIVIDE,mean,dev(m1),imm(n));
  moments_d(v,dev(mean),m2,partial);scalar_d(VARIANCE,out,dev(m2+1),dev(m2),imm(n));
}
// out = {s, INSIGNIFICANT(s), KSIGMA_DELTA(previous,s)} or {s, INSIGNIFICANT(s), RELATIVE_DELTA(s,sigma)}.
__global__ void loop_flags(const double* sd,int delta_op,double reference,double* out){
  if(threadIdx.x||blockIdx.x)return;const double s=*sd;out[0]=s;out[1]=scalar_value(INSIGNIFICANT,s,0,0,0);
  out[2]=delta_op==KSIGMA_DELTA?scalar_value(KSIGMA_DELTA,reference,s,0,0):scalar_value(RELATIVE_DELTA,s,reference,0,0);
}
double ksigma(Vec<float> samples,std::size_t& count){
  double previous=0;Slots slots(16);Vec<double> partial(((samples.size()+65535)/65536)*2+2);
  for(int iteration=1;iteration<=10;++iteration){count=samples.size();slots.used=0;
    double* sd=slots.take(1);double* flags=slots.take(3);double host[3];
    stddev_d(samples,sd,slots,partial);loop_flags<<<1,1>>>(sd,KSIGMA_DELTA,previous,flags);check(cudaGetLastError());
    read_doubles(flags,host,3);const double s=host[0];
    if(host[1])return 0.;
    if(iteration==10||(iteration>1&&host[2]<double(float(.01))))return s;
    previous=s;Vec<float> clipped(samples.size());double* limit=slots.take(1);scalar_d(MULTIPLY,limit,imm(3.),dev(sd));
    auto end=thrust::copy_if(wbpp_measurement_policy(),samples.begin(),samples.end(),clipped.begin(),SigmaClipD{limit});
    clipped.resize(end-clipped.begin());samples.swap(clipped);}
  return 0.;
}
template<class Real> __global__ void mrs_samples(const float* image,const float* c0,const float* c1,const float* c2,
    const float* c3,const float* smooth,int n,int layers,double sigma,float* values){
  constexpr float kj[4]={.8907F,.2007F,.0856F,.0413F};const float* cs[4]={c0,c1,c2,c3};
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
    float v=image[i];bool accept=v>.00002F&&v<.99998F;
    for(int j=0;j<layers&&accept;++j)accept=glass_real::abs_(Real(cs[j][i]))<=
        Real(3)*Real(sigma)*Real(double(kj[j]));
    values[i]=accept?__fsub_rn(v,smooth[i]):CUDART_NAN_F;
  }
}
struct Finite {__host__ __device__ bool operator()(float x)const{return isfinite(x);}};
template<class Input> double mrs(const Input& image,const Wavelets& w,int layers,double sigma,std::size_t& count,bool ic_arithmetic){
  count=0;if(image.size()<9)return 0.;if(scalar(INSIGNIFICANT,sigma))sigma=stddev(image);if(scalar(INSIGNIFICANT,sigma))return 0.;
  Vec<float> raw(image.size()),selected(image.size());Slots slots(16);Vec<double> partial(((image.size()+65535)/65536)*2+2);
  for(int iteration=0;;++iteration){
    glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
      using Real=decltype(arithmetic);
      mrs_samples<Real><<<blocks(image.size()),256>>>(ptr(image),ptr(w.layers[0]),ptr(w.layers[1]),ptr(w.layers[2]),
      ptr(w.layers[3]),ptr(w.smooth[layers-1]),int(image.size()),layers,sigma,ptr(raw));
    });
    auto end=thrust::copy_if(wbpp_measurement_policy(),raw.begin(),raw.end(),selected.begin(),Finite{});
    count=end-selected.begin();selected.resize(count);
    slots.used=0;double* sd=slots.take(1);double* flags=slots.take(3);double host[3];
    stddev_d(selected,sd,slots,partial);loop_flags<<<1,1>>>(sd,RELATIVE_DELTA,sigma,flags);check(cudaGetLastError());
    read_doubles(flags,host,3);const double next=host[0];
    if(count<2||host[1]){count=0;return 0.;}
    double error=host[2];sigma=next;
    // Current IC DLL uses vmulsd with the stored reciprocal; the Image API
    // uses division. Keeping this explicit removes its last one-ULP mismatch.
    if(error<1e-4)return scalar(NOISE_CORRECTION,sigma,ic_arithmetic);
    if(iteration>16){count=0;return 0.;}selected.resize(image.size());
  }
}
__global__ void background_residual(const float* image,int w,int h,const float* model,int mw,int mh,float* out){
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<w*h;i+=blockDim.x*gridDim.x){
    int x=i%w,y=i/w;int mx=min(mw-1,int(floor(double(x)*mw/w+.5))),my=min(mh-1,int(floor(double(y)*mh/h+.5)));
    float v=image[i],m=model[my*mw+mx];out[i]=(v!=0&&v<m)?__fsub_rn(m,v):0.F;
  }
}
} // namespace measurement

namespace measurement {
// Native SS 1706 RVA 0x16254..0x16267: reciprocal multiplication with a
// fused final subtraction, distinct from squaring the axis ratio.
template<class Real> __global__ void morphology_kernel(const double* axes,int count,double factor,double* result){
  using namespace glass_real;
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x){
    Real sx(axes[2*i]),sy(axes[2*i+1]);
    Real reciprocal=div_rn(Real(1.),sx);
    Real term=mul_rn(mul_rn(sy,sy),reciprocal);
    result[2*i]=to_double(mul_rn(Real(factor),sqrt_(mul_rn(sx,sy))));
    Real radicand=fma_rn(-term,reciprocal,Real(1.));
    // Reduced precision can round 1-(sy/sx)^2 below zero for near-circular stars (sx~sy), which
    // made the eccentricity NaN and failed RCR. FP64 keeps the original expression bit for bit.
    if constexpr(!std::is_same<Real,double>::value) radicand=max_(Real(0.),radicand);
    result[2*i+1]=to_double(sqrt_(radicand));
  }
}
}
void glass_wbpp_measurement_morphology(const double* axes,std::size_t count,double factor,double* out,WbppMeasurementWorkspace* workspace){
  WbppMeasurementWorkspaceScope scope(workspace);
  using namespace measurement;
  if(!count)return;Vec<double> input(2*count),result(2*count);
  check(cudaMemcpy(ptr(input),axes,2*count*sizeof(double),cudaMemcpyHostToDevice));
  if(thrust::count_if(wbpp_measurement_policy(),input.begin(),input.end(),Nonfinite{}))throw std::invalid_argument("PSF axes must be finite");
  glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    morphology_kernel<decltype(arithmetic)><<<blocks(count),256>>>(ptr(input),int(count),factor,ptr(result));
  });
  check(cudaGetLastError());check(cudaMemcpy(out,ptr(result),2*count*sizeof(double),cudaMemcpyDeviceToHost));
}
namespace measurement {
struct ValidPSF {
  const double* rows;
  __device__ bool operator()(int i)const{return rows[6*i]!=0;}
};
template<class Real> __global__ void gather_signal(const double* rows,const int* ids,int n,float growth,double factor,double* signal,double* means){
  using namespace glass_real;
  Real k=mul_rn(mul_rn(Real(.5),Real(double(growth))),Real(factor));
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
    const double* row=rows+6*ids[i];
    signal[i]=row[1];
    Real area=mul_rn(mul_rn(mul_rn(k,k),Real(3.14159265358979323846)),Real(row[2]));
    area=mul_rn(area,Real(row[3]));means[i]=to_double(div_rn(Real(row[1]),area));
  }
}
template<class Real> __global__ void gather_signal_auto(const double* rows,const int* ids,int n,float growth,double* signal,double* means){
  using namespace glass_real;
  Real k=mul_rn(Real(.5),Real(double(growth)));
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
    const double* row=rows+6*ids[i];signal[i]=row[1];
    Real area=mul_rn(mul_rn(mul_rn(k,k),Real(3.14159265358979323846)),Real(row[4]));
    means[i]=to_double(div_rn(Real(row[1]),mul_rn(area,Real(row[5]))));
  }
}
__global__ void winsorize_means(double* means,int n,int begin,int end){
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x){
    if(i<begin)means[i]=means[begin];else if(i>=end)means[i]=means[end-1];
  }
}
__global__ void signal_weights(const double* flux,const double* means,int n,int begin,int end,
    double noise,double mstar,double nstar,double* out){
  if(threadIdx.x||blockIdx.x)return;
  out[0]=flux[0];out[1]=flux[1];out[2]=means[0];out[3]=means[1];out[4]=n;
  double sigma=noise>0?noise:nstar;
  double numerator=__dmul_rn(__dmul_rn(5.326e-6,flux[0]),means[0]);
  double denominator=__dmul_rn(__dmul_rn(9e6,sigma),mstar);
  out[5]=denominator>0?__ddiv_rn(numerator,denominator):CUDART_NAN;
  numerator=__dmul_rn(__dmul_rn(1.316e-7,flux[0]),flux[0]);
  denominator=__dmul_rn(__dmul_rn(4.987e6,sigma),sigma);
  out[6]=sigma>0?__ddiv_rn(numerator,denominator):CUDART_NAN;
  out[7]=begin;out[8]=end;
}
template<class Real> __global__ void absolute_deviations(const double* values,int n,double center,double* out){
  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
    out[i]=glass_real::to_double(glass_real::abs_(glass_real::sub_rn(Real(values[i]),Real(center))));
}
template<class Real> __global__ void summary_result(const double* sum,int count,double mean,double sigma,double* out){
  if(threadIdx.x||blockIdx.x)return;
  // The retained count is an exact integer and remains a Double denominator.
  out[0]=mean;out[1]=count?__ddiv_rn(glass_real::to_double(Real(sum[0])),double(count)):0;out[2]=count;out[3]=sigma;
}
__global__ void scalar_location_snr(double median,double pedestal,double low,double high,double noise,bool inherited,double* out){
  if(threadIdx.x||blockIdx.x)return;
  out[0]=fma(-pedestal,1./65535.,median);
  double scale=__dmul_rn(inherited?.5:1.,__dadd_rn(low,high));
  double ratio=noise>0?__ddiv_rn(scale,noise):0;
  out[1]=__dmul_rn(ratio,ratio);
}
__global__ void normalize_xisf_kernel(const float* source,float* pixels,int count){
  // blocks() caps the launch at 65535 blocks. A fresh device output must
  // initialize every sample, including images larger than 16776960 pixels.
  for(std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
      i<std::size_t(count);i+=std::size_t(gridDim.x)*blockDim.x){
    const float value=source[i];
    // XISFReader's default NormalizeImage/NormalizeSamples first repair NaN,
    // both infinities and negative zero to +0, then clamp the declared [0,1].
    pixels[i]=!isfinite(value)||value<=0.F?0.F:(value>1.F?1.F:value);
  }
}
__global__ void integration_weight_kernel(double flux,double mean_flux,double noise,double mstar,double nstar,
    double low,double high,double relative_scale,double* out){
  if(threadIdx.x||blockIdx.x)return;
  double sigma=noise>0?noise:nstar;
  double denominator=__dmul_rn(__dmul_rn(9e6,sigma),mstar);
  out[0]=denominator>0?__ddiv_rn(__dmul_rn(__dmul_rn(5.326e-6,flux),mean_flux),denominator):CUDART_NAN;
  denominator=__dmul_rn(__dmul_rn(4.987e6,sigma),sigma);
  out[1]=sigma>0?__ddiv_rn(__dmul_rn(__dmul_rn(1.316e-7,flux),flux),denominator):CUDART_NAN;
  // Current II TwoSidedEstimate conversion and scale-SNR association recovered
  // from module RVAs 0x6e8369/0x6e836d and 0x6e82aa..0x6e82d1.
  double noise_scale=low!=0?(high!=0?fma(high,.5,__dmul_rn(low,.5)):low):high;
  double ratio=__ddiv_rn(noise_scale,noise);
  out[2]=noise>0?__dmul_rn(ratio,ratio):CUDART_NAN;
  double inverse_scale=__ddiv_rn(1.,relative_scale),inverse_noise=__ddiv_rn(1.,noise);
  out[3]=noise>0&&relative_scale>0?__dmul_rn(__dmul_rn(inverse_scale,inverse_scale),
    __dmul_rn(inverse_noise,inverse_noise)):CUDART_NAN;

}
}
void glass_wbpp_measurement_normalize_xisf(const float* image,std::size_t count,float* out){
  using namespace measurement;Vec<float> data(count);
  check(cudaMemcpy(ptr(data),image,count*sizeof(float),cudaMemcpyHostToDevice));
  normalize_xisf_kernel<<<blocks(count),256>>>(ptr(data),ptr(data),int(count));
  check(cudaGetLastError());check(cudaMemcpy(out,ptr(data),count*sizeof(float),cudaMemcpyDeviceToHost));
}
void glass_wbpp_measurement_normalize_xisf_device(const float* image,std::size_t count,float* out){
  using namespace measurement;
  normalize_xisf_kernel<<<blocks(count),256>>>(image,out,int(count));
  check(cudaGetLastError());
}
void glass_wbpp_measurement_signal(const double* rows,std::size_t count,float growth,double factor,
    double noise,double mstar,double nstar,double* out,WbppMeasurementWorkspace* workspace){
  WbppMeasurementWorkspaceScope scope(workspace);
  using namespace measurement;std::fill(out,out+9,0.);out[5]=out[6]=std::numeric_limits<double>::quiet_NaN();
  if(!count)return;Vec<double> input(6*count);Vec<int> ids(count);
  check(cudaMemcpy(ptr(input),rows,6*count*sizeof(double),cudaMemcpyHostToDevice));
  auto begin=thrust::counting_iterator<int>(0);
  auto end=thrust::copy_if(wbpp_measurement_policy(),begin,begin+int(count),ids.begin(),ValidPSF{ptr(input)});
  int n=int(end-ids.begin());if(!n)return;
  Vec<double> signal(n),means(n),scratch(3*std::size_t(n)),totals(2),mean_totals(2),result(9);Vec<int> order(n);
  glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    using Real=decltype(arithmetic);
    if(factor>0)gather_signal<Real><<<blocks(n),256>>>(ptr(input),ptr(ids),n,growth,factor,ptr(signal),ptr(means));
    else gather_signal_auto<Real><<<blocks(n),256>>>(ptr(input),ptr(ids),n,growth,ptr(signal),ptr(means));
  });
  thrust::stable_sort_by_key(wbpp_measurement_policy(),signal.begin(),signal.end(),means.begin());
  if(thrust::count_if(wbpp_measurement_policy(),signal.begin(),signal.end(),Nonfinite{})||thrust::count_if(wbpp_measurement_policy(),means.begin(),means.end(),Nonfinite{}))
    throw std::invalid_argument("PSF signal or mean flux is not finite");
  // Preserve the signal profile's large-sample setting (1), not SS's 20000.
  // The cooperative implementation retains its complete scalar numeric guard
  // and capacity fallback; no samples or rejection parameters are changed.
  bool cooperative_used=false;
  auto r=glass_wbpp_measurement_robust_cooperative(ptr(means),ptr(order),n,.5,1,ptr(scratch),cooperative_used);
  if(r.status||r.end<=r.begin){out[4]=n;return;}
  winsorize_means<<<blocks(n),256>>>(ptr(means),n,r.begin,r.end);
  glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    stable_sum<decltype(arithmetic)><<<1,1>>>(ptr(signal),n,ptr(totals));
  });glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    stable_sum<decltype(arithmetic)><<<1,1>>>(ptr(means),n,ptr(mean_totals));
  });
  signal_weights<<<1,1>>>(ptr(totals),ptr(mean_totals),n,r.begin,r.end,noise,mstar,nstar,ptr(result));
  check(cudaGetLastError());check(cudaMemcpy(out,ptr(result),9*sizeof(double),cudaMemcpyDeviceToHost));
}
__global__ void measurement_retained_mask(const int* indices,int count,int begin,int end,std::uint8_t* mask){
  int k=blockIdx.x*blockDim.x+threadIdx.x;
  if(k<count&&k>=begin&&k<end)mask[indices[k]]=1;
}
void glass_wbpp_measurement_rcr_summary(const double* values,std::size_t count,double* out,WbppMeasurementWorkspace* workspace,
                                      bool cooperative,GlassMeasurementRcrDiagnostics* diagnostics){
  WbppMeasurementWorkspaceScope scope(workspace);
  using namespace measurement;std::fill(out,out+4,0.);if(!count)return;
  Vec<double> data(count),scratch(3*count),deviation(count),totals(2),result(4);Vec<int> ids(count);
  check(cudaMemcpy(ptr(data),values,count*sizeof(double),cudaMemcpyHostToDevice));
  if(thrust::count_if(wbpp_measurement_policy(),data.begin(),data.end(),Nonfinite{}))throw std::invalid_argument("RCR samples must be finite");
  if(diagnostics)thrust::sequence(wbpp_measurement_policy(),ids.begin(),ids.end());
  bool used=false;
  auto r=cooperative?glass_wbpp_measurement_robust_cooperative(ptr(data),ptr(ids),int(count),.5,20000,ptr(scratch),used):
                     glass_wbpp_ln_robust(ptr(data),ptr(ids),int(count),.5,20000,ptr(scratch));
  if(diagnostics){diagnostics->location=r.location;diagnostics->scale=r.scale;diagnostics->begin=r.begin;
    diagnostics->end=r.end;diagnostics->iterations=r.iterations;diagnostics->status=r.status;diagnostics->cooperative_used=used;
    if(diagnostics->retained_mask){Vec<std::uint8_t> mask(count,0);
      if(!r.status&&r.end>r.begin)measurement_retained_mask<<<blocks(count),256>>>(ptr(ids),int(count),r.begin,r.end,ptr(mask));
      check(cudaGetLastError());check(cudaMemcpy(diagnostics->retained_mask,ptr(mask),count,cudaMemcpyDeviceToHost));}}
  if(r.status||r.end<=r.begin)return;int n=r.end-r.begin;
  glass_real::dispatch(glass_real::Component::rcr,[&](auto arithmetic){
    absolute_deviations<decltype(arithmetic)><<<blocks(n),256>>>(ptr(data)+r.begin,n,r.location,ptr(deviation));
  });
  glass_real::dispatch(glass_real::Component::rcr,[&](auto arithmetic){
    stable_sum<decltype(arithmetic)><<<1,1>>>(ptr(deviation),n,ptr(totals));
  });
  glass_real::dispatch(glass_real::Component::rcr,[&](auto arithmetic){
    summary_result<decltype(arithmetic)><<<1,1>>>(ptr(totals),n,r.location,r.scale,ptr(result));
  });
  check(cudaGetLastError());check(cudaMemcpy(out,ptr(result),4*sizeof(double),cudaMemcpyDeviceToHost));
}
void glass_wbpp_measurement_location_snr(double median,double pedestal,double low,double high,double noise,bool inherited,double* out,WbppMeasurementWorkspace* workspace){
  WbppMeasurementWorkspaceScope scope(workspace);
  using namespace measurement;Vec<double> result(2);
  scalar_location_snr<<<1,1>>>(median,pedestal,low,high,noise,inherited,ptr(result));
  check(cudaGetLastError());check(cudaMemcpy(out,ptr(result),2*sizeof(double),cudaMemcpyDeviceToHost));
}
void glass_wbpp_measurement_integration_weights(double flux,double mean_flux,double noise,double mstar,double nstar,
    double low,double high,double relative_scale,double* out,WbppMeasurementWorkspace* workspace){
  WbppMeasurementWorkspaceScope scope(workspace);
  using namespace measurement;Vec<double> result(4);
  integration_weight_kernel<<<1,1>>>(flux,mean_flux,noise,mstar,nstar,low,high,relative_scale,ptr(result));
  check(cudaGetLastError());check(cudaMemcpy(out,ptr(result),4*sizeof(double),cudaMemcpyDeviceToHost));
}
void glass_wbpp_measurement_vector_statistics(const double* values,std::size_t count,double* out){
  using namespace measurement;std::fill(out,out+GLASS_VECTOR_STATS,0.);
  if(!count)return;Vec<double> v(count);check(cudaMemcpy(ptr(v),values,count*sizeof(double),cudaMemcpyHostToDevice));
  if(thrust::count_if(wbpp_measurement_policy(),v.begin(),v.end(),Nonfinite{}))throw std::invalid_argument("measurement samples must be finite");
  Vec<double> stable(2);glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    stable_sum<decltype(arithmetic)><<<1,1>>>(ptr(v),int(count),ptr(stable));
  });
  out[0]=double(count);out[1]=median(v);out[2]=mad(v,out[1]);out[3]=scalar(DIVIDE,sum(v),double(count));out[4]=stddev(v);
  out[5]=wbpp_measurement_read(ptr(stable));out[6]=wbpp_measurement_read(ptr(stable)+1);
  glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
    out[7]=scalar(DIVIDE,thrust::transform_reduce(wbpp_measurement_policy(),v.begin(),v.end(),AbsOffset<decltype(arithmetic)>{out[1]},0.,thrust::plus<double>()),double(count));
  });
  thrust::sort(wbpp_measurement_policy(),v.begin(),v.end());out[8]=double(wbpp_measurement_read(ptr(v)));out[9]=double(wbpp_measurement_read(ptr(v)+count-1));out[10]=sn(std::move(v));
  check(cudaGetLastError());
}
bool glass_wbpp_measurement_mrs_accept(std::size_t count,std::size_t pixels,bool integration_mrs){
  return measurement::scalar(measurement::MRS_ACCEPT,double(count),double(pixels),integration_mrs)!=0.;
}
namespace measurement {
void subframe_statistics(const wbpp_measurement_detail::FloatView& data,
                         int width,double trimming,double* out){
  if(thrust::count_if(wbpp_measurement_policy(),data.begin(),data.end(),Bad{}))throw std::invalid_argument("measurement input pixels must be finite and normalized to [0,1]");
  auto extrema=thrust::minmax_element(wbpp_measurement_policy(),data.begin(),data.end());
  out[0]=double(wbpp_measurement_read(thrust::raw_pointer_cast(&*extrema.first)));out[1]=double(wbpp_measurement_read(thrust::raw_pointer_cast(&*extrema.second)));
  out[2]=median(range(data,scalar(RANGE_LOW,out[0]),scalar(RANGE_HIGH,out[1])));
  out[3]=image_avgdev(data,width,scalar(TRIM_LOW,out[2],trimming,out[0]),scalar(TRIM_HIGH,out[2],trimming,out[1]),out[2]);
}
}
void glass_wbpp_measurement_subframe_statistics_device(const float* image,int width,
    int height,double trimming,double* out,WbppMeasurementWorkspace* workspace){
  WbppMeasurementWorkspaceScope scope(workspace);
  const wbpp_measurement_detail::FloatView data{image,std::size_t(width)*height};
  measurement::subframe_statistics(data,width,trimming,out);
  measurement::check(cudaStreamSynchronize(nullptr));
}
void glass_wbpp_measurement_statistics_device(const float* image,int width,int height,int scale,int algorithm,bool background,double trimming,int convolution,bool ic_arithmetic,bool integration_mrs,double* out,WbppMeasurementWorkspace* workspace){
  WbppMeasurementWorkspaceScope scope(workspace);
  using namespace measurement;std::fill(out,out+GLASS_MEASUREMENT_STATS,0.);
  const std::size_t n=std::size_t(width)*height;
  const wbpp_measurement_detail::FloatView data{image,n};
  subframe_statistics(data,width,trimming,out+19);
  {Slots slots(256);Vec<double> parts(std::size_t(height)*3);double* d_out=slots.take(7);
   {Vec<float> sorted(data.begin(),data.end());thrust::sort(nosync_policy(),sorted.begin(),sorted.end());
    median_sorted_kernel<<<1,1>>>(ptr(sorted),n,d_out);check(cudaGetLastError());
    Vec<double> distance(n);glass_real::dispatch(glass_real::Component::ic_moments,[&](auto arithmetic){
      thrust::transform(nosync_policy(),sorted.begin(),sorted.end(),distance.begin(),AbsOffsetD<decltype(arithmetic)>{d_out});});
    thrust::sort(nosync_policy(),distance.begin(),distance.end());median_sorted_kernel<<<1,1>>>(ptr(distance),n,d_out+1);
    check(cudaGetLastError());}
   const double inf=std::numeric_limits<double>::infinity();
   image_stddev_d(data,width,imm(-inf),imm(inf),d_out+2,slots,parts);
   {double* m=slots.take(3);image_moments_d(data,width,imm(-inf),imm(inf),imm(0.),false,m,parts);scalar_d(DIVIDE,d_out+3,dev(m),imm(double(n)));}
   image_avgdev_d(data,width,imm(-inf),imm(inf),dev(d_out),d_out+4,slots,parts);
   const double cliplo=2./65535,cliphi=1.-cliplo;double* center=slots.take(1);
   {Vec<float> r=range(data,cliplo,cliphi);thrust::sort(nosync_policy(),r.begin(),r.end());
    median_sorted_kernel<<<1,1>>>(ptr(r),r.size(),center);check(cudaGetLastError());}
   Operand lo=imm(cliplo),hi=imm(cliphi);
   for(int i=0;i<2;++i){double* sd=slots.take(1);image_stddev_d(data,width,lo,dev(center),sd,slots,parts);
     double* next=slots.take(1);scalar_d(LOW_CLIP,next,imm(cliplo),dev(center),dev(sd));lo=dev(next);}
   for(int i=0;i<2;++i){double* sd=slots.take(1);image_stddev_d(data,width,dev(center),hi,sd,slots,parts);
     double* next=slots.take(1);scalar_d(HIGH_CLIP,next,imm(cliphi),dev(center),dev(sd));hi=dev(next);}
   image_stddev_d(data,width,lo,dev(center),d_out+5,slots,parts);image_stddev_d(data,width,dev(center),hi,d_out+6,slots,parts);
   read_doubles(d_out,out,7);}
  auto waves=wavelets(data,width,height,convolution);std::size_t count=0;
  double raw_ksigma=ksigma(waves.layers[0],count);
  out[7]=scalar(NOISE_CORRECTION,raw_ksigma,ic_arithmetic,1.);out[8]=scalar(DIVIDE,double(count),double(n));
  out[9]=out[7];out[10]=out[8];out[11]=0;
  if(algorithm==0)out[10]=scalar(ROUND_FLOAT32,out[8]);
  if(algorithm==1)for(int layers=4;layers>=2;--layers){double noise=mrs(data,waves,layers,out[7],count,ic_arithmetic);
    if(noise>0&&glass_wbpp_measurement_mrs_accept(count,n,integration_mrs)){out[9]=noise;out[10]=scalar(DIVIDE,double(count),double(n));out[11]=layers;break;}}
  if(background){auto model=wbpp_measurement_detail::background_model_gpu(data,width,height,scale);
    Vec<float> raw(n),residual(n);background_residual<<<blocks(n),256>>>(ptr(data),width,height,ptr(model.pixels),model.width,model.height,ptr(raw));
    auto end=thrust::copy_if(wbpp_measurement_policy(),raw.begin(),raw.end(),residual.begin(),Positive{});residual.resize(end-residual.begin());
    out[12]=median(residual);out[13]=sn(residual);
    out[14]=scalar(MULTIPLY,2.03636,out[13]);out[15]=double(residual.size());
    out[16]=model.width;out[17]=model.height;
    if(algorithm==2){out[9]=out[14];out[10]=1;out[11]=-1;}}
  else if(algorithm==2)throw std::invalid_argument("NStar noise requires background evaluation");
  out[18]=double(n);check(cudaStreamSynchronize(nullptr));
}

void glass_wbpp_measurement_statistics(const float* image,int width,int height,int scale,int algorithm,bool background,double trimming,int convolution,bool ic_arithmetic,bool integration_mrs,double* out){
  using namespace measurement;Vec<float> data(std::size_t(width)*height);
  check(cudaMemcpy(ptr(data),image,data.size()*sizeof(float),cudaMemcpyHostToDevice));
  glass_wbpp_measurement_statistics_device(ptr(data),width,height,scale,algorithm,background,trimming,convolution,ic_arithmetic,integration_mrs,out);
}


void glass_wbpp_measurement_rcr_summary_triplet(const double* values,std::size_t count,double* out,
    const WbppMeasurementRcrLutView& table,WbppMeasurementWorkspace* workspace,
    GlassMeasurementRcrDiagnostics* diagnostics,int* sorted_source_ids){
  WbppMeasurementWorkspaceScope scope(workspace);
  using namespace measurement;std::fill(out,out+12,0.);if(!count)return;
  Vec<double> data(3*count),scratch(9*count),deviation(count),totals(2),result(4);Vec<int> ids(3*count);
  check(cudaMemcpyAsync(ptr(data),values,3*count*sizeof(double),cudaMemcpyHostToDevice,nullptr));
  if(thrust::count_if(wbpp_measurement_policy(),data.begin(),data.end(),Nonfinite{}))
    throw std::invalid_argument("RCR samples must be finite");
  for(int j=0;j<3;++j)thrust::sequence(wbpp_measurement_policy(),ids.begin()+j*count,ids.begin()+(j+1)*count);
  GlassLNRobustResult states[3];bool used[3];
  glass_wbpp_measurement_robust_triplet(ptr(data),ptr(ids),int(count),ptr(scratch),table,states,used);
  for(int j=0;j<3;++j){const auto r=states[j];
    if(diagnostics){auto& d=diagnostics[j];d.location=r.location;d.scale=r.scale;
      d.begin=r.begin;d.end=r.end;d.iterations=r.iterations;d.status=r.status;d.cooperative_used=used[j];
      if(d.retained_mask){Vec<std::uint8_t> mask(count,0);
        if(!r.status&&r.end>r.begin)measurement_retained_mask<<<blocks(count),256>>>(ptr(ids)+j*count,int(count),r.begin,r.end,ptr(mask));
        check(cudaGetLastError());check(cudaMemcpyAsync(d.retained_mask,ptr(mask),count,cudaMemcpyDeviceToHost,nullptr));
        check(cudaStreamSynchronize(nullptr));}}
    if(sorted_source_ids){check(cudaMemcpyAsync(sorted_source_ids+j*count,ptr(ids)+j*count,
        count*sizeof(int),cudaMemcpyDeviceToHost,nullptr));check(cudaStreamSynchronize(nullptr));}
    if(r.status||r.end<=r.begin)continue;const int n=r.end-r.begin;
    glass_real::dispatch(glass_real::Component::rcr,[&](auto arithmetic){
    absolute_deviations<decltype(arithmetic)><<<blocks(n),256>>>(ptr(data)+j*count+r.begin,n,r.location,ptr(deviation));
  });
    glass_real::dispatch(glass_real::Component::rcr,[&](auto arithmetic){
    stable_sum<decltype(arithmetic)><<<1,1>>>(ptr(deviation),n,ptr(totals));
  });
    glass_real::dispatch(glass_real::Component::rcr,[&](auto arithmetic){
    summary_result<decltype(arithmetic)><<<1,1>>>(ptr(totals),n,r.location,r.scale,ptr(result));
  });
    check(cudaGetLastError());check(cudaMemcpyAsync(out+4*j,ptr(result),4*sizeof(double),cudaMemcpyDeviceToHost,nullptr));
    check(cudaStreamSynchronize(nullptr));
  }
}

void glass_wbpp_measurement_rcr_summary_batch(const std::vector<const double*>& values,
    const std::vector<int>& counts,double* out,const WbppMeasurementRcrLutView& table,
    WbppMeasurementWorkspace* workspace,GlassMeasurementRcrDiagnostics* diagnostics,int* sorted_source_ids){
  WbppMeasurementWorkspaceScope scope(workspace);
  using namespace measurement;const auto rows=3*counts.size();if(!rows)return;std::fill(out,out+4*rows,0.);
  std::vector<std::size_t> starts(rows);std::size_t total=0,max_count=0;
  for(std::size_t j=0;j<rows;++j){starts[j]=total;total+=counts[j/3];max_count=std::max(max_count,std::size_t(counts[j/3]));}
  if(!total)return;
  Vec<double> data(total),scratch(3*total),deviation(max_count),totals(2),result(4);Vec<int> ids(total);
  for(std::size_t f=0;f<counts.size();++f)if(counts[f])
    check(cudaMemcpyAsync(ptr(data)+starts[3*f],values[f],3*std::size_t(counts[f])*sizeof(double),cudaMemcpyHostToDevice,nullptr));
  if(thrust::count_if(wbpp_measurement_policy(),data.begin(),data.end(),Nonfinite{}))throw std::invalid_argument("RCR samples must be finite");
  for(std::size_t j=0;j<rows;++j)thrust::sequence(wbpp_measurement_policy(),ids.begin()+starts[j],ids.begin()+starts[j]+counts[j/3]);
  std::vector<GlassLNRobustResult> states(rows);std::vector<unsigned char> used(rows);
  glass_wbpp_measurement_robust_batch(ptr(data),ptr(ids),counts,ptr(scratch),table,states.data(),used.data());
  for(std::size_t j=0;j<rows;++j){const auto r=states[j];const auto count=std::size_t(counts[j/3]);const auto start=starts[j];
    if(!count)continue;
    if(diagnostics){auto& d=diagnostics[j];d.location=r.location;d.scale=r.scale;
      d.begin=r.begin;d.end=r.end;d.iterations=r.iterations;d.status=r.status;d.cooperative_used=used[j];
      if(d.retained_mask){Vec<std::uint8_t> mask(count,0);
        if(!r.status&&r.end>r.begin)measurement_retained_mask<<<blocks(count),256>>>(ptr(ids)+start,int(count),r.begin,r.end,ptr(mask));
        check(cudaGetLastError());check(cudaMemcpyAsync(d.retained_mask,ptr(mask),count,cudaMemcpyDeviceToHost,nullptr));
        check(cudaStreamSynchronize(nullptr));}}
    if(sorted_source_ids){check(cudaMemcpyAsync(sorted_source_ids+start,ptr(ids)+start,
        count*sizeof(int),cudaMemcpyDeviceToHost,nullptr));check(cudaStreamSynchronize(nullptr));}
    if(r.status||r.end<=r.begin)continue;const int n=r.end-r.begin;
    glass_real::dispatch(glass_real::Component::rcr,[&](auto arithmetic){
    absolute_deviations<decltype(arithmetic)><<<blocks(n),256>>>(ptr(data)+start+r.begin,n,r.location,ptr(deviation));
  });
    glass_real::dispatch(glass_real::Component::rcr,[&](auto arithmetic){
    stable_sum<decltype(arithmetic)><<<1,1>>>(ptr(deviation),n,ptr(totals));
  });
    glass_real::dispatch(glass_real::Component::rcr,[&](auto arithmetic){
    summary_result<decltype(arithmetic)><<<1,1>>>(ptr(totals),n,r.location,r.scale,ptr(result));
  });
    check(cudaGetLastError());check(cudaMemcpyAsync(out+4*j,ptr(result),4*sizeof(double),cudaMemcpyDeviceToHost,nullptr));
    check(cudaStreamSynchronize(nullptr));
  }
}
