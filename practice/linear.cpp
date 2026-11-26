#include "cpu_linear_lab/linear.h"

namespace cpu_linear_lab {

void linear_forward(const float* input, const float* weight, const float* bias,
                    float* output, std::size_t rows, std::size_t in_features,
                    std::size_t out_features) {
    if (rows == 0 || out_features == 0) {
        return;
    }

    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t input_start = row * in_features;
        const std::size_t output_start = row * out_features;

        for (std::size_t out = 0; out < out_features; ++out) {
            const std::size_t weight_start = out * in_features;
            float sum = 0.0f;

            for (std::size_t i = 0; i < in_features; ++i) {
                sum += input[input_start + i] * weight[weight_start + i];
            }

            if (bias != nullptr) {
                sum += bias[out];
            }
            output[output_start + out] = sum;
        }
    }
}

}  // namespace cpu_linear_lab
