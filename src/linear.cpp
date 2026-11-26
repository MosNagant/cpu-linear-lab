#include "cpu_linear_lab/linear.h"

namespace cpu_linear_lab {

void linear_forward(const float* input, const float* weight, const float* bias,
                    float* output, std::size_t rows, std::size_t in_features,
                    std::size_t out_features) {
    if (rows == 0 || out_features == 0) {
        return;
    }

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t out = 0; out < out_features; ++out) {
            float sum = 0.0f;
            for (std::size_t in = 0; in < in_features; ++in) {
                sum += input[row * in_features + in] * weight[out * in_features + in];
            }
            output[row * out_features + out] = sum + (bias ? bias[out] : 0.0f);
        }
    }
}

}  // namespace cpu_linear_lab
