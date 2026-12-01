#include "cpu_linear_lab/int8_linear.h"
#include "cpu_linear_lab/linear.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Function>
void expect_invalid_argument(Function operation, const char* message) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void test_quantization() {
    const float input[] = {127, -127, 0.5f, -0.5f, 0,
                          -254, 0, 127, 1, -1,
                          0, 0, 0, 0, 0};
    std::array<std::int8_t, 15> values{};
    std::array<float, 3> scales{};
    cpu_linear_lab::quantize_rows(input, values.data(), scales.data(), 3, 5);
    check(scales == std::array<float, 3>{1, 2, 1}, "Each row needs its own scale");
    check(values == std::array<std::int8_t, 15>{127, -127, 1, -1, 0,
                                               -127, 0, 64, 1, -1,
                                               0, 0, 0, 0, 0},
          "Quantization must round half away from zero, including negative halves");

    const float tiny = std::numeric_limits<float>::denorm_min();
    const float largest = std::numeric_limits<float>::max();
    const float extremes[] = {tiny, -tiny, 0, largest, -largest, 0};
    std::array<std::int8_t, 6> extreme_values{};
    std::array<float, 2> extreme_scales{};
    cpu_linear_lab::quantize_rows(extremes, extreme_values.data(), extreme_scales.data(), 2, 3);
    check(extreme_scales[0] == tiny, "A subnormal row must keep a nonzero scale");
    check(extreme_scales[1] > 0 && std::isfinite(extreme_scales[1]),
          "Maximum finite input needs a finite positive scale");
    check(extreme_values == std::array<std::int8_t, 6>{1, -1, 0, 127, -127, 0},
          "Quantization failed for extreme finite values");

    cpu_linear_lab::quantize_rows(nullptr, nullptr, nullptr, 0, 3);
    cpu_linear_lab::quantize_rows(nullptr, nullptr, extreme_scales.data(), 2, 0);
    check(extreme_scales == std::array<float, 2>{1, 1}, "Empty rows must use unit scales");

    for (float invalid : {std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity(),
                          -std::numeric_limits<float>::infinity()}) {
        const float invalid_input[] = {1, 2, invalid, 4};
        std::array<std::int8_t, 4> untouched_values{42, 42, 42, 42};
        std::array<float, 2> untouched_scales{42, 42};
        expect_invalid_argument([&] {
            cpu_linear_lab::quantize_rows(invalid_input, untouched_values.data(),
                                         untouched_scales.data(), 2, 2);
        }, "NaN or Inf must be rejected");
        check(untouched_values == std::array<std::int8_t, 4>{42, 42, 42, 42} &&
                  untouched_scales == std::array<float, 2>{42, 42},
              "Rejected input must leave every output row and scale untouched");
    }
}

void test_integer_arithmetic() {
    const std::int8_t input[] = {1, 2, -1, 0, -2, 3};
    const std::int8_t weight[] = {2, -1, 3, 1, 0, -2};
    const float scales[] = {1, 1};
    const float bias[] = {0.5f, -1};
    std::array<float, 4> output{};
    cpu_linear_lab::linear_int8_forward(input, weight, scales, scales, bias, output.data(), 2, 3, 2);
    check(output == std::array<float, 4>{-2.5f, 2, 11.5f, -7}, "Wrong hand-calculated INT8 result");
    cpu_linear_lab::linear_int8_forward(input, weight, scales, scales, nullptr, output.data(), 2, 3, 2);
    check(output == std::array<float, 4>{-3, 3, 11, -6}, "Wrong INT8 result without bias");

    const std::int8_t odd_input[] = {1, 2, -1, 0, 3, 0, 0, 0, 0, 0};
    const std::int8_t odd_weight[] = {2, -1, 3, 0, 2, 1, 0, -2, 4, 1, 0, 0, 0, 0, 0};
    const float input_scales[] = {0.5f, 0.25f};
    const float weight_scales[] = {0.25f, 2, 1};
    const float odd_bias[] = {0.5f, -1, 3};
    std::array<float, 6> odd_output{};
    cpu_linear_lab::linear_int8_forward(odd_input, odd_weight, input_scales, weight_scales,
                                       odd_bias, odd_output.data(), 2, 5, 3);
    check(odd_output == std::array<float, 6>{0.875f, 5, 3, 0.5f, -1, 3},
          "Odd non-square shapes must handle independent scales and zero rows/channels");

    const std::int8_t zero[] = {0};
    const float huge_scale[] = {std::numeric_limits<float>::max()};
    cpu_linear_lab::linear_int8_forward(zero, zero, huge_scale, huge_scale, nullptr,
                                       output.data(), 1, 1, 1);
    check(output[0] == 0.0f, "A zero dot product must stay zero even with huge scales");
}

void test_quantization_error() {
    const float input[] = {1, 2, -1, 0, -2, 3};
    const float weight[] = {2, -1, 3, 1, 0, -2};
    const float bias[] = {0.5f, -1};
    std::array<std::int8_t, 6> quantized_input{};
    std::array<std::int8_t, 6> quantized_weight{};
    std::array<float, 2> input_scales{};
    std::array<float, 2> weight_scales{};
    std::array<float, 4> actual{};
    std::array<float, 4> reference{};
    cpu_linear_lab::quantize_rows(input, quantized_input.data(), input_scales.data(), 2, 3);
    cpu_linear_lab::quantize_rows(weight, quantized_weight.data(), weight_scales.data(), 2, 3);
    cpu_linear_lab::linear_int8_forward(quantized_input.data(), quantized_weight.data(),
                                       input_scales.data(), weight_scales.data(), bias,
                                       actual.data(), 2, 3, 2);
    cpu_linear_lab::linear_forward(input, weight, bias, reference.data(), 2, 3, 2);

    double max_error = 0;
    double error_squared = 0;
    double reference_squared = 0;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        const double error = static_cast<double>(actual[index]) - reference[index];
        max_error = std::max(max_error, std::abs(error));
        error_squared += error * error;
        reference_squared += static_cast<double>(reference[index]) * reference[index];
    }
    const double relative_l2 = std::sqrt(error_squared / reference_squared);
    check(max_error < 0.05 && relative_l2 < 0.01, "The fixed FP32 example exceeded its error budget");
    std::cout << "FP32 example max_abs_error = " << max_error
              << ", relative_l2_error = " << relative_l2 << '\n';
}

void test_empty_shapes_and_invalid_scales() {
    cpu_linear_lab::linear_int8_forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 3, 2);
    cpu_linear_lab::linear_int8_forward(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 2, 3, 0);
    const float bias[] = {0.5f, -1};
    std::array<float, 4> output{};
    cpu_linear_lab::linear_int8_forward(nullptr, nullptr, nullptr, nullptr, bias, output.data(), 2, 0, 2);
    check(output == std::array<float, 4>{0.5f, -1, 0.5f, -1}, "K=0 must return bias without reading scales");
    cpu_linear_lab::linear_int8_forward(nullptr, nullptr, nullptr, nullptr, nullptr, output.data(), 2, 0, 2);
    check(output == std::array<float, 4>{0, 0, 0, 0}, "K=0 without bias must return zero");

    const std::int8_t input[] = {1, 2};
    const std::int8_t weight[] = {3, 4};
    const float valid_scales[] = {1, 1};
    for (float invalid : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
        const float invalid_scales[] = {1, invalid};
        output.fill(42);
        expect_invalid_argument([&] {
            cpu_linear_lab::linear_int8_forward(input, weight, invalid_scales, valid_scales,
                                               nullptr, output.data(), 2, 1, 2);
        }, "Invalid input scale must be rejected");
        check(output == std::array<float, 4>{42, 42, 42, 42}, "Invalid input scale changed the output");
        expect_invalid_argument([&] {
            cpu_linear_lab::linear_int8_forward(input, weight, valid_scales, invalid_scales,
                                               nullptr, output.data(), 2, 1, 2);
        }, "Invalid weight scale must be rejected");
        check(output == std::array<float, 4>{42, 42, 42, 42}, "Invalid weight scale changed the output");
    }
}

void test_accumulator_limit() {
    constexpr std::size_t max_features = 131071;
    const std::vector<std::int8_t> input(max_features, -128);
    const std::vector<std::int8_t> weight(max_features, -128);
    const float scale = 1;
    float output = 0;
    cpu_linear_lab::linear_int8_forward(input.data(), weight.data(), &scale, &scale,
                                       nullptr, &output, 1, max_features, 1);
    const std::int64_t expected = static_cast<std::int64_t>(max_features) * 128 * 128;
    check(output == static_cast<float>(expected), "Maximum supported INT32 accumulation is wrong");
    const float tiny_scale = 1e-25f;
    cpu_linear_lab::linear_int8_forward(input.data(), weight.data(), &tiny_scale, &tiny_scale,
                                       nullptr, &output, 1, max_features, 1);
    const float tiny_expected = static_cast<float>(static_cast<double>(expected) * tiny_scale * tiny_scale);
    check(tiny_expected > 0.0f && output == tiny_expected,
          "Tiny scales must preserve a representable subnormal output");
    output = 42;
    expect_invalid_argument([&] {
        cpu_linear_lab::linear_int8_forward(nullptr, nullptr, nullptr, nullptr, nullptr,
                                           &output, 1, max_features + 1, 1);
    }, "Oversized dot product must fail before reading any data");
    check(output == 42, "Oversized dot product changed the output");
}

}  // namespace

int main() {
    try {
        test_quantization();
        test_integer_arithmetic();
        test_quantization_error();
        test_empty_shapes_and_invalid_scales();
        test_accumulator_limit();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "All INT8 linear tests passed\n";
}
