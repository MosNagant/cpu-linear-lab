#include "cpu_linear_lab/int8_linear.h"
#include "cpu_linear_lab/linear.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>

int main() {
    const float input[] = {1, 2, -1,
                           0, -2, 3};
    const float weight[] = {2, -1, 3,
                            1, 0, -2};
    const float bias[] = {0.5f, -1};
    std::int8_t input_values[6] = {};
    std::int8_t weight_values[6] = {};
    float input_scales[2] = {};
    float weight_scales[2] = {};
    float reference[4] = {};
    float output[4] = {};

    // Quantize weights once; this representation can serve many inputs.
    cpu_linear_lab::quantize_rows(weight, weight_values, weight_scales, 2, 3);
    cpu_linear_lab::quantize_rows(input, input_values, input_scales, 2, 3);
    cpu_linear_lab::linear_int8_forward(input_values, weight_values,
                                       input_scales, weight_scales,
                                       bias, output, 2, 3, 2);
    cpu_linear_lab::linear_forward(input, weight, bias, reference, 2, 3, 2);

    std::cout << std::fixed << std::setprecision(6);
    for (std::size_t row = 0; row < 2; ++row) {
        std::cout << "input row " << row << " scale = " << input_scales[row]
                  << ", INT8 = [";
        for (std::size_t i = 0; i < 3; ++i) {
            std::cout << (i == 0 ? "" : ", ")
                      << static_cast<int>(input_values[row * 3 + i]);
        }
        std::cout << "]\n";
    }
    for (std::size_t out = 0; out < 2; ++out) {
        std::cout << "weight row " << out << " scale = " << weight_scales[out]
                  << ", INT8 = [";
        for (std::size_t i = 0; i < 3; ++i) {
            std::cout << (i == 0 ? "" : ", ")
                      << static_cast<int>(weight_values[out * 3 + i]);
        }
        std::cout << "]\n";
    }

    double max_abs_error = 0.0;
    double error_squared = 0.0;
    double reference_squared = 0.0;
    for (std::size_t index = 0; index < 4; ++index) {
        const double difference = static_cast<double>(output[index]) - reference[index];
        max_abs_error = std::max(max_abs_error, std::abs(difference));
        error_squared += difference * difference;
        reference_squared += static_cast<double>(reference[index]) * reference[index];
        std::cout << "output[" << index << "] FP32 = " << reference[index]
                  << ", INT8 restored = " << output[index] << '\n';
    }
    double relative_l2_error = 0.0;
    if (reference_squared > 0.0) {
        relative_l2_error = std::sqrt(error_squared / reference_squared);
    } else if (error_squared > 0.0) {
        relative_l2_error = std::numeric_limits<double>::infinity();
    }
    std::cout << "Max absolute error = " << max_abs_error << '\n'
              << "Relative L2 error = " << relative_l2_error << '\n';
}
