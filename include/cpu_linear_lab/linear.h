#pragma once

#include <cstddef>

namespace cpu_linear_lab {

// Computes output = input * weight^T + bias for contiguous row-major arrays.
// input: [rows, in_features], weight: [out_features, in_features],
// output: [rows, out_features]. Pass nullptr for bias to omit it, or pass
// out_features values. Output must not overlap any of the inputs.
void linear_forward(const float* input, const float* weight, const float* bias,
                    float* output, std::size_t rows, std::size_t in_features,
                    std::size_t out_features);

}  // namespace cpu_linear_lab
