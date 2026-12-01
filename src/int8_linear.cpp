#include "cpu_linear_lab/int8_linear.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace cpu_linear_lab {

void quantize_rows(const float* input, std::int8_t* values, float* scales,
                   std::size_t rows, std::size_t features) {
    // Validate the complete input before writing any quantized rows.
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t i = 0; i < features; ++i) {
            if (!std::isfinite(input[row * features + i])) {
                throw std::invalid_argument("quantize_rows requires finite input");
            }
        }
    }

    for (std::size_t row = 0; row < rows; ++row) {
        const std::size_t start = row * features;
        float max_abs = 0.0f;
        for (std::size_t i = 0; i < features; ++i) {
            max_abs = std::max(max_abs, std::abs(input[start + i]));
        }

        float scale = 1.0f;
        if (max_abs > 0.0f) {
            scale = std::max(max_abs / 127.0f, std::numeric_limits<float>::denorm_min());
        }
        scales[row] = scale;

        for (std::size_t i = 0; i < features; ++i) {
            const float rounded = std::round(input[start + i] / scale);
            values[start + i] = static_cast<std::int8_t>(std::clamp(rounded, -127.0f, 127.0f));
        }
    }
}

void linear_int8_forward(const std::int8_t* input, const std::int8_t* weight,
                         const float* input_scales, const float* weight_scales,
                         const float* bias, float* output, std::size_t rows,
                         std::size_t in_features, std::size_t out_features) {
    if (rows == 0 || out_features == 0) {
        return;
    }
    // Even (-128) * (-128) must fit throughout the entire accumulation.
    constexpr std::size_t max_features = std::numeric_limits<std::int32_t>::max() / 16384;
    if (in_features > max_features) {
        throw std::invalid_argument("INT32 accumulation supports at most 131071 features");
    }
    if (in_features == 0) {
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t out = 0; out < out_features; ++out) {
                output[row * out_features + out] = bias ? bias[out] : 0.0f;
            }
        }
        return;
    }
    for (std::size_t row = 0; row < rows; ++row) {
        if (!std::isfinite(input_scales[row]) || input_scales[row] <= 0.0f) {
            throw std::invalid_argument("input scales must be finite and positive");
        }
    }
    for (std::size_t out = 0; out < out_features; ++out) {
        if (!std::isfinite(weight_scales[out]) || weight_scales[out] <= 0.0f) {
            throw std::invalid_argument("weight scales must be finite and positive");
        }
    }

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t out = 0; out < out_features; ++out) {
            std::int32_t sum = 0;
            for (std::size_t i = 0; i < in_features; ++i) {
                sum += static_cast<std::int32_t>(input[row * in_features + i]) *
                       static_cast<std::int32_t>(weight[out * in_features + i]);
            }
            // Multiply in double so two tiny or huge scales do not lose the
            // result prematurely. The public output remains FP32.
            double value = static_cast<double>(sum) * input_scales[row] * weight_scales[out];
            if (bias != nullptr) {
                value += bias[out];
            }
            output[row * out_features + out] = static_cast<float>(value);
        }
    }
}

}  // namespace cpu_linear_lab
