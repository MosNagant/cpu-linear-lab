#include "cpu_linear_lab/linear.h"

#include <chrono>
#include <iostream>

int main() {
    const float input[] = {1, 2, -1,
                           0, -2, 3};
    const float weight[] = {2, -1, 3,
                            1, 0, -2};
    const float bias[] = {0.5f, -1};
    float output[4] = {};

    auto start = std::chrono::steady_clock::now();
    cpu_linear_lab::linear_forward(input, weight, bias, output, 2, 3, 2);
    auto end = std::chrono::steady_clock::now();

    std::chrono::duration<double, std::milli> elapsed = end - start;
    std::cout << "Elapsed time = " << elapsed.count() << " ms\n";

    for (std::size_t index = 0; index < 4; ++index) {
        std::cout << "output[" << index << "] = " << output[index] << '\n';
    }
}
