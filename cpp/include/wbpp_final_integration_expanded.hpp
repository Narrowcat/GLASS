#pragma once

#include "wbpp_final_integration.hpp"

// The original a3 composite path stays frozen. These helpers cover additional
// ordinary ImageIntegration branches and consume the same device matrices.
void glass_wbpp_final_prepare_expanded(const float* raw, double* values, std::uint8_t* valid,
    const double* pedestals, int frames, std::size_t pixels, WbppFinalCounts* counts, bool pedestal_dn16);
void glass_wbpp_final_shift_rows(double* samples, const std::uint8_t* valid,
    int frames, int width, std::size_t pixels);
void glass_wbpp_final_global_normalize(const double* raw, double* output, const double* statistics,
    int frames, std::size_t pixels, bool rejection, bool double_output = false);
void glass_wbpp_final_normalization_finish(const double* raw, double* normalized, std::size_t count,
    bool double_output, WbppFinalCounts* counts);
void glass_wbpp_final_combine_expanded(const double* normalized, const double* weights,
    const std::uint8_t* valid, const std::uint8_t* rejected, double* scratch,
    float* output, std::uint32_t* coverage, float* low, float* high,
    int frames, std::size_t pixels, int combination, bool weighted, bool double_output, WbppFinalCounts* counts);
void glass_wbpp_final_mask_export(const std::uint8_t* valid, const std::uint8_t* rejected,
    std::uint8_t* flags, std::size_t count);
void glass_wbpp_final_mask_import(const std::uint8_t* flags, std::uint8_t* rejected, std::size_t count);
void glass_wbpp_final_mask_side(const std::uint8_t* flags, std::uint8_t* side,
    std::size_t count, unsigned bit);
void glass_wbpp_final_mask_union(std::uint8_t* flags, const std::uint8_t* support,
    std::size_t count, unsigned bit);
// Device tables. Metadata columns are location, reference_location, scale,
// pedestal, and reference-relative weight, in the selected input order.
void glass_wbpp_final_metadata(double* statistics, const double* weights,
    const double* pedestals, double* metadata, int frames, bool pedestal_dn16);
void glass_wbpp_final_diagnostic_scalars(const double* statistics,
    double noise_scale_low, double noise_scale_high, double* result);
void glass_wbpp_final_weights(const double* raw_weights, double* normalized_weights,
    std::uint8_t* selected, const double* pedestals, double* normalized_pedestals,
    int frames, double min_weight, bool pedestal_dn16);
