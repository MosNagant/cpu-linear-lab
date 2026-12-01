"""Time a complete FP32 CPU linear call with one row and eight rows."""

from statistics import median, quantiles
from time import perf_counter_ns

import torch
import torch.nn.functional as F

from check_linear import load_operator


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    features = 4096
    repeats = 20
    cpp_linear = load_operator()
    implementations = [("C++", cpp_linear), ("F.linear", F.linear)]

    with torch.inference_mode():
        bound = features ** -0.5
        weight = torch.empty(features, features).uniform_(-bound, bound)
        bias = torch.zeros(features)
        inputs = torch.randn(8, features)
        print(f"torch {torch.__version__} | FP32 CPU | threads={torch.get_num_threads()}"
              f" | K=N={features} | 3 warmups, {repeats} samples per case")
        print(" rows  implementation  median ms    P25 ms    P75 ms    ms/row")
        for rows in (1, 8):
            x = inputs[:rows]
            actual = cpp_linear(x, weight, bias)
            torch.testing.assert_close(actual, F.linear(x, weight, bias), rtol=1e-4, atol=1e-5)

            samples = {name: [] for name, _ in implementations}
            for _, linear in implementations:
                for _ in range(3):
                    linear(x, weight, bias)

            for trial in range(repeats):
                order = implementations if trial % 2 == 0 else reversed(implementations)
                for name, linear in order:
                    start = perf_counter_ns()
                    linear(x, weight, bias)
                    elapsed_ms = (perf_counter_ns() - start) / 1_000_000
                    samples[name].append(elapsed_ms)

            for name, times in samples.items():
                p25, _, p75 = quantiles(times, n=4, method="inclusive")
                middle = median(times)
                print(f"{rows:5}  {name:<14}  {middle:9.3f}  {p25:8.3f}  {p75:8.3f}  {middle / rows:8.3f}")


if __name__ == "__main__":
    main()
