#include "cpu_linear_lab/linear.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

// Interpolate between adjacent samples after sorting them.
double percentile(const std::vector<double>& sorted, double fraction) {
    const double position = fraction * static_cast<double>(sorted.size() - 1);
    const auto lower = static_cast<std::size_t>(position);
    const auto upper = std::min(lower + 1, sorted.size() - 1);
    return sorted[lower] + (position - lower) * (sorted[upper] - sorted[lower]);
}

int main() {
    const std::size_t in_features = 4096;
    const std::size_t out_features = 4096;
    const std::size_t max_rows = 8;
    const int warmups = 3;
    const int repeats = 20;

    std::vector<float> input(max_rows * in_features);
    std::vector<float> weight(out_features * in_features);
    std::vector<float> bias(out_features, 0.0f);
    std::mt19937 generator(42);
    std::uniform_real_distribution<float> input_values(-1.0f, 1.0f);
    const float bound = 1.0f / std::sqrt(static_cast<float>(in_features));
    std::uniform_real_distribution<float> weight_values(-bound, bound);
    for (float& value : input) {
        value = input_values(generator);
    }
    for (float& value : weight) {
        value = weight_values(generator);
    }

    std::cout << "Compiler = " << __VERSION__ << '\n'
              << "FP32 C++ single-thread kernel | K=" << in_features
              << " N=" << out_features << " | warmups=" << warmups
              << " samples=" << repeats << '\n'
              << "Weights = " << weight.size() * sizeof(float) / (1024 * 1024)
              << " MiB | mt19937 seed=42 | input uniform[-1,1]"
              << " | weight uniform[-1/sqrt(K),1/sqrt(K)] | bias=0\n"
              << " rows  median ms     P25 ms     P75 ms     ms/row      checksum\n";

    for (std::size_t rows : {1, 8}) {
        std::vector<float> output(rows * out_features);
        std::vector<double> samples;
        samples.reserve(repeats);

        for (int run = 0; run < warmups; ++run) {
            cpu_linear_lab::linear_forward(input.data(), weight.data(), bias.data(),
                                          output.data(), rows, in_features, out_features);
        }

        for (int run = 0; run < repeats; ++run) {
            const auto start = std::chrono::steady_clock::now();
            cpu_linear_lab::linear_forward(input.data(), weight.data(), bias.data(),
                                          output.data(), rows, in_features, out_features);
            const auto end = std::chrono::steady_clock::now();
            const std::chrono::duration<double, std::milli> elapsed = end - start;
            samples.push_back(elapsed.count());
        }

        // Read every output after timing, so the computed values are used.
        const double checksum = std::accumulate(output.begin(), output.end(), 0.0);
        std::sort(samples.begin(), samples.end());
        const double median = percentile(samples, 0.5);
        std::cout << std::fixed << std::setprecision(3)
                  << std::setw(5) << rows
                  << std::setw(11) << median
                  << std::setw(11) << percentile(samples, 0.25)
                  << std::setw(11) << percentile(samples, 0.75)
                  << std::setw(11) << median / rows
                  << std::setw(14) << checksum << '\n';
    }
}
