#pragma once

#include <cstddef>
#include <cstdint>

namespace cpu_linear_lab {

// Quantize each contiguous row with its own positive FP32 scale.
// scale = max(abs(row)) / 127; all-zero and empty rows use scale = 1.
// Tiny scales are clamped to the smallest positive FP32 value.
// Round half away from zero and clamp to [-127, 127].
// The caller supplies rows * features values and rows scales, with no overlap.
// NaN/Inf inputs throw std::invalid_argument before changing the outputs.
void quantize_rows(const float* input, std::int8_t* values, float* scales,
                   std::size_t rows, std::size_t features);

// Compute FP32 output from row-major INT8 input [rows, K] and weight [N, K].
// Input uses one scale per input row; weight uses one scale per output channel.
// Each dot product accumulates into INT32, then rescales and adds FP32 bias.
// The caller supplies valid, non-overlapping buffers and finite positive scales.
// K > 131071 or invalid scales throw std::invalid_argument before output writes.
// A zero-sized output accesses no buffers. K = 0 uses only bias and output.
// Passing nullptr for bias means zero bias.
void linear_int8_forward(const std::int8_t* input, const std::int8_t* weight,
                         const float* input_scales, const float* weight_scales,
                         const float* bias, float* output, std::size_t rows,
                         std::size_t in_features, std::size_t out_features);

}  // namespace cpu_linear_lab
