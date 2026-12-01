#include "cpu_linear_lab/packed_int8.h"
#include "cpu_linear_lab/int8_linear.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

constexpr int warmups = 3;
constexpr int repeats = 15;
volatile std::int64_t observed_checksum = 0;

struct Timing {
    double median;
    double p25;
    double p75;
};

double percentile(const std::vector<double>& sorted, double fraction) {
    const double position = fraction * static_cast<double>(sorted.size() - 1);
    const auto lower = static_cast<std::size_t>(position);
    const auto upper = std::min(lower + 1, sorted.size() - 1);
    return sorted[lower] + (position - lower) * (sorted[upper] - sorted[lower]);
}

Timing summarize(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return {percentile(samples, 0.5), percentile(samples, 0.25), percentile(samples, 0.75)};
}

template <typename Value>
void consume(const std::vector<Value>& values) {
    // Observe every result outside the measured interval.
    observed_checksum = std::accumulate(values.begin(), values.end(), std::int64_t{0});
}

template <typename Operation, typename Value>
Timing measure(Operation operation, const std::vector<Value>& values) {
    std::vector<double> samples;
    samples.reserve(repeats);
    for (int run = 0; run < warmups + repeats; ++run) {
        const auto start = std::chrono::steady_clock::now();
        operation();
        const auto end = std::chrono::steady_clock::now();
        consume(values);
        if (run >= warmups) {
            samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }
    }
    return summarize(samples);
}

Timing measure_setup(const std::vector<float>& weight, std::size_t channels, std::size_t features) {
    std::vector<double> samples;
    samples.reserve(repeats);
    for (int run = 0; run < warmups + repeats; ++run) {
        const auto start = std::chrono::steady_clock::now();
        const cpu_linear_lab::PackedInt8Weight prepared(weight.data(), channels, features);
        const auto end = std::chrono::steady_clock::now();
        consume(prepared.values());
        if (run >= warmups) {
            samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
        }
    }
    return summarize(samples);
}

void row_major_accumulate(const std::int8_t* input, const std::int8_t* weight,
                          std::int32_t* output, std::size_t rows,
                          std::size_t features, std::size_t channels) {
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t out = 0; out < channels; ++out) {
            std::int32_t sum = 0;
            for (std::size_t i = 0; i < features; ++i) {
                sum += static_cast<std::int32_t>(input[row * features + i]) *
                       static_cast<std::int32_t>(weight[out * features + i]);
            }
            output[row * channels + out] = sum;
        }
    }
}

void print_timing(const char* name, std::size_t rows, const Timing& timing) {
    std::cout << std::left << std::setw(21) << name << std::right << std::setw(5) << rows
              << std::setw(12) << timing.median << std::setw(12) << timing.p25
              << std::setw(12) << timing.p75 << '\n';
}

void run_shape(std::size_t features, std::size_t channels) {
    std::mt19937 generator(42);
    const float bound = 1.0f / std::sqrt(static_cast<float>(features));
    std::uniform_real_distribution<float> weight_values(-bound, bound);
    std::uniform_real_distribution<float> input_values(-1.0f, 1.0f);
    std::vector<float> weight(channels * features);
    std::vector<float> input(8 * features);
    for (float& value : weight) {
        value = weight_values(generator);
    }
    for (float& value : input) {
        value = input_values(generator);
    }
    std::vector<std::int8_t> qweight(weight.size());
    std::vector<std::int8_t> qinput(input.size());
    std::vector<float> weight_scales(channels);
    std::vector<float> input_scales(8);
    cpu_linear_lab::quantize_rows(weight.data(), qweight.data(), weight_scales.data(), channels, features);
    cpu_linear_lab::quantize_rows(input.data(), qinput.data(), input_scales.data(), 8, features);
    std::vector<std::int8_t> packed(cpu_linear_lab::packed_weight_size(features, channels));
    const Timing pack_time = measure([&] {
        cpu_linear_lab::pack_int8_weight(qweight.data(), packed.data(), features, channels);
    }, packed);
    const Timing setup_time = measure_setup(weight, channels, features);
    std::cout << "\nK=" << features << " N=" << channels
              << " | packed bytes=" << packed.size()
              << " | scales bytes=" << channels * sizeof(float)
              << " | row-major INT8 bytes=" << qweight.size() << '\n';
    std::cout << "operation                rows   median ms      P25 ms      P75 ms\n";
    print_timing("pack INT8 weights", 0, pack_time);
    print_timing("FP32 quantize+pack", 0, setup_time);

    for (std::size_t rows : {1, 8}) {
        std::vector<std::int32_t> expected(rows * channels);
        std::vector<std::int32_t> output(rows * channels);
        const Timing row_major = measure([&] {
            row_major_accumulate(qinput.data(), qweight.data(), expected.data(), rows, features, channels);
        }, expected);
        const Timing scalar = measure([&] {
            cpu_linear_lab::packed_int8_accumulate(qinput.data(), packed.data(), output.data(),
                                                  rows, features, channels, false);
        }, output);
        if (output != expected) {
            throw std::runtime_error("Packed scalar benchmark differs from row-major INT32 results");
        }
        print_timing("row-major C++ INT8", rows, row_major);
        print_timing("packed C++ INT8", rows, scalar);
        if (cpu_linear_lab::neon_available()) {
            const Timing neon = measure([&] {
                cpu_linear_lab::packed_int8_accumulate(qinput.data(), packed.data(), output.data(),
                                                      rows, features, channels, true);
            }, output);
            if (output != expected) {
                throw std::runtime_error("NEON benchmark differs from row-major INT32 results");
            }
            print_timing("packed NEON INT8", rows, neon);
            const double saving = row_major.median - neon.median;
            if (saving > 0) {
                std::cout << "  pack-only break-even versus row-major INT8 = "
                          << std::ceil(pack_time.median / saving) << " calls\n";
            } else {
                std::cout << "  measured NEON latency >= row-major; packing has no break-even here\n";
            }
        }
    }
}

}  // namespace

int main() {
    try {
        std::cout << std::fixed << std::setprecision(6)
                  << "Compiler = " << __VERSION__ << '\n'
                  << "INT32 kernel timing | one thread | warmups=" << warmups
                  << " samples=" << repeats << " | seed=42 | NEON="
                  << (cpu_linear_lab::neon_available() ? "yes" : "no")
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
                  << " | dotprod=enabled\n";
#else
                  << " | dotprod=disabled\n";
#endif
        run_shape(4096, 4096);
        run_shape(17, 1025);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
