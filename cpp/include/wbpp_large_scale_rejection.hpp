#pragma once
#include <cstdint>
#include <cstddef>
class WbppDeviceTensor;

// Device pointers, one complete image plane. Input nonzero samples are
// statistical rejects for ONE side; range rejects must not be included.
// Output contains the new multiscale rejection support, not its union with
// the input. Uses the default CUDA stream and bounded per-plane workspace.
void glass_wbpp_large_scale_rejection(const std::uint8_t* initial,
                                     std::uint8_t* expansion,
                                     int width, int height,
                                     int protected_layers, int growth);
std::size_t glass_wbpp_large_scale_workspace_bytes(int width, int height, int protected_layers);
void glass_wbpp_large_scale_rejection_device_workspace(const std::uint8_t* initial,
    std::uint8_t* expansion, int width, int height, int protected_layers, int growth,
    const WbppDeviceTensor& prototype);
// device_counts points to two zero-initialized uint64 counters. Accumulates
// [original nonzero population, union nonzero population]; added is their
// difference. It can accumulate multiple calls without resetting counters.
void glass_wbpp_large_scale_union(const std::uint8_t* initial,
                                 const std::uint8_t* expansion,
                                 std::uint8_t* combined,std::size_t size,
                                 std::uint64_t* device_counts);
