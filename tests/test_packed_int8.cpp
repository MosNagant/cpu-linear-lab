#include "cpu_linear_lab/packed_int8.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

void check(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template <typename Exception, typename Function>
void expect_throw(Function operation, const char* message) {
    try {
        operation();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

void test_layout() {
    constexpr std::size_t features = 19;
    constexpr std::size_t channels = 6;
    std::vector<std::int8_t> weights(channels * features);
    for (std::size_t index = 0; index < weights.size(); ++index) {
        weights[index] = static_cast<std::int8_t>(index + 1);
    }
    const auto bytes = cpu_linear_lab::packed_weight_size(features, channels);
    check(bytes == 256, "N=6,K=19 should occupy four 64-byte tiles");
    std::vector<std::int8_t> packed(bytes, -1);
    cpu_linear_lab::pack_int8_weight(weights.data(), packed.data(), features, channels);
    std::size_t cursor = 0;
    for (std::size_t output_block = 0; output_block < 2; ++output_block) {
        for (std::size_t feature_block = 0; feature_block < 2; ++feature_block) {
            for (std::size_t channel = 0; channel < 4; ++channel) {
                for (std::size_t feature = 0; feature < 16; ++feature) {
                    const std::size_t out = output_block * 4 + channel;
                    const std::size_t in = feature_block * 16 + feature;
                    const auto expected = out < channels && in < features
                        ? weights[out * features + in] : std::int8_t{0};
                    check(packed[cursor++] == expected, "Packed ordering or tail padding is wrong");
                }
            }
        }
    }
    cpu_linear_lab::pack_int8_weight(nullptr, nullptr, 0, 5);
    cpu_linear_lab::pack_int8_weight(nullptr, nullptr, 5, 0);
    expect_throw<std::invalid_argument>([] {
        cpu_linear_lab::packed_weight_size(131072, 1);
    }, "Oversized K must be rejected");
    expect_throw<std::length_error>([] {
        cpu_linear_lab::packed_weight_size(16, std::numeric_limits<std::size_t>::max());
    }, "Packed size overflow must be rejected");
}

void test_accumulation() {
    std::mt19937 generator(42);
    std::uniform_int_distribution<int> values(-128, 127);
    const std::array<std::array<std::size_t, 3>, 11> shapes{{
        {0, 0, 0}, {0, 3, 2}, {2, 0, 3}, {2, 3, 0}, {1, 1, 1},
        {1, 16, 4}, {3, 17, 5}, {2, 31, 7}, {1, 33, 9},
        {2, 4096, 5}, {1, 131071, 1}
    }};
    for (const auto& shape : shapes) {
        const auto rows = shape[0];
        const auto features = shape[1];
        const auto channels = shape[2];
        std::vector<std::int8_t> input(rows * features);
        std::vector<std::int8_t> weight(channels * features);
        for (auto& value : input) {
            value = static_cast<std::int8_t>(values(generator));
        }
        for (auto& value : weight) {
            value = static_cast<std::int8_t>(values(generator));
        }
        if (features == 131071) {
            std::fill(input.begin(), input.end(), -128);
            std::fill(weight.begin(), weight.end(), -128);
        }
        std::vector<std::int8_t> packed(cpu_linear_lab::packed_weight_size(features, channels));
        cpu_linear_lab::pack_int8_weight(weight.data(), packed.data(), features, channels);
        const auto packed_before = packed;
        std::vector<std::int32_t> expected(rows * channels);
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t out = 0; out < channels; ++out) {
                std::int64_t sum = 0;
                for (std::size_t i = 0; i < features; ++i) {
                    sum += static_cast<std::int64_t>(input[row * features + i]) *
                           weight[out * features + i];
                }
                expected[row * channels + out] = static_cast<std::int32_t>(sum);
            }
        }
        std::vector<std::int32_t> scalar(expected.size(), 42);
        cpu_linear_lab::packed_int8_accumulate(input.data(), packed.data(), scalar.data(),
                                              rows, features, channels, false);
        check(scalar == expected, "Packed scalar accumulation differs from the INT64 oracle");
        if (cpu_linear_lab::neon_available()) {
            std::vector<std::int32_t> neon(expected.size(), 42);
            cpu_linear_lab::packed_int8_accumulate(input.data(), packed.data(), neon.data(),
                                                  rows, features, channels, true);
            check(neon == expected, "NEON accumulation differs from the INT64 oracle");
        }
        check(packed == packed_before, "An inference modified the shared packed weights");
    }
    std::int32_t untouched = 42;
    expect_throw<std::invalid_argument>([&] {
        cpu_linear_lab::packed_int8_accumulate(nullptr, nullptr, &untouched, 1, 131072, 1, false);
    }, "Oversized accumulation must fail before input reads");
    check(untouched == 42, "Failed accumulation changed output");
    expect_throw<std::length_error>([] {
        cpu_linear_lab::packed_int8_accumulate(nullptr, nullptr, nullptr,
            std::numeric_limits<std::size_t>::max(), 2, 1, false);
    }, "Input indexing overflow must be rejected");
    if (!cpu_linear_lab::neon_available()) {
        expect_throw<std::invalid_argument>([] {
            cpu_linear_lab::packed_int8_accumulate(nullptr, nullptr, nullptr, 0, 0, 0, true);
        }, "Explicit NEON selection must fail on an unsupported build");
    }
}

void test_ownership_and_restore() {
    const auto owned = [] {
        const float original[] = {127, 1, -1, 3, 0, -254, 2, 4, 0, 0};
        return cpu_linear_lab::PackedInt8Weight(original, 2, 5);
    }();
    check(owned.in_features() == 5 && owned.out_features() == 2, "Stored shape is wrong");
    check(owned.scales() == std::vector<float>{1, 2}, "Owned per-channel scales are wrong");
    const auto copied = owned;
    const std::int8_t input[] = {1, 2, 3, 4, 5};
    const float input_scale[] = {0.5f};
    const float bias[] = {0.5f, -1};
    std::array<std::int32_t, 2> accum{};
    std::array<float, 2> output{};
    for (int repeat = 0; repeat < 3; ++repeat) {
        cpu_linear_lab::packed_int8_accumulate(input, copied.values().data(), accum.data(),
                                              1, 5, 2, cpu_linear_lab::neon_available());
        check(accum == std::array<std::int32_t, 2>{138, -119}, "Copied weights lost their data");
        cpu_linear_lab::restore_int8_output(accum.data(), input_scale, copied.scales().data(),
                                           bias, output.data(), 1, 2);
        check(output == std::array<float, 2>{69.5f, -120}, "Restored output with bias is wrong");
    }
    cpu_linear_lab::restore_int8_output(accum.data(), input_scale, copied.scales().data(),
                                       nullptr, output.data(), 1, 2);
    check(output == std::array<float, 2>{69, -119}, "Restored output without bias is wrong");
    for (float invalid : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::infinity()}) {
        const float bad_scales[] = {1, invalid};
        output.fill(42);
        expect_throw<std::invalid_argument>([&] {
            cpu_linear_lab::restore_int8_output(accum.data(), input_scale, bad_scales,
                                               nullptr, output.data(), 1, 2);
        }, "Invalid channel scale must fail");
        check(output == std::array<float, 2>{42, 42}, "Invalid scales changed the output");
    }
    cpu_linear_lab::restore_int8_output(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 2);
    cpu_linear_lab::restore_int8_output(nullptr, nullptr, nullptr, nullptr, nullptr, 2, 0);
}

}  // namespace

int main() {
    try {
        test_layout();
        test_accumulation();
        test_ownership_and_restore();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "Packed layout, ownership and scalar tests passed\n";
    std::cout << (cpu_linear_lab::neon_available()
        ? "NEON INT32 results match the INT64 oracle, including tails and -128\n"
        : "Portable scalar build passed; NEON requires AArch64\n");
}
