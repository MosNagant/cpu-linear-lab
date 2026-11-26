#include "cpu_linear_lab/linear.h"

#include <array>
#include <iostream>

int main() {
    const std::array<float, 6> input = {1, 2, -1, 0, -2, 3};
    const std::array<float, 6> weight = {2, -1, 3, 1, 0, -2};
    const std::array<float, 2> bias = {0.5f, -1};
    std::array<float, 4> output{};

    cpu_linear_lab::linear_forward(input.data(), weight.data(), bias.data(), output.data(), 2, 3, 2);
    if (output != std::array<float, 4>{-2.5f, 2, 11.5f, -7}) {
        std::cerr << "Wrong output with bias\n";
        return 1;
    }

    cpu_linear_lab::linear_forward(input.data(), weight.data(), nullptr, output.data(), 2, 3, 2);
    if (output != std::array<float, 4>{-3, 3, 11, -6}) {
        std::cerr << "Wrong output without bias\n";
        return 1;
    }

    cpu_linear_lab::linear_forward(nullptr, nullptr, bias.data(), output.data(), 2, 0, 2);
    if (output != std::array<float, 4>{0.5f, -1, 0.5f, -1}) {
        std::cerr << "Empty input features should leave only the bias\n";
        return 1;
    }

    cpu_linear_lab::linear_forward(nullptr, nullptr, nullptr, output.data(), 2, 0, 2);
    if (output != std::array<float, 4>{0, 0, 0, 0}) {
        std::cerr << "Empty input features without bias should give zeros\n";
        return 1;
    }

    cpu_linear_lab::linear_forward(nullptr, nullptr, nullptr, nullptr, 0, 3, 2);
    cpu_linear_lab::linear_forward(nullptr, nullptr, nullptr, nullptr, 2, 3, 0);
    std::cout << "All C++ linear tests passed\n";
}
