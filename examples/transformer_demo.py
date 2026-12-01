"""Replace one projection in a Transformer feed-forward block and measure it."""

import argparse
import copy
from pathlib import Path
from statistics import median, quantiles
import sys
from time import perf_counter_ns

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pytorch"))
from check_linear import load_operator
from cpu_int8_linear import CpuInt8Linear


class FeedForward(nn.Module):
    def __init__(self, features=512, hidden=2048):
        super().__init__()
        self.norm = nn.LayerNorm(features)
        self.fc1 = nn.Linear(features, hidden)
        self.activation = nn.GELU()
        self.fc2 = nn.Linear(hidden, features)

    def forward(self, x):
        return x + self.fc2(self.activation(self.fc1(self.norm(x))))


def errors(actual, expected):
    difference = (actual - expected).double()
    denominator = torch.linalg.vector_norm(expected.double()).item()
    numerator = torch.linalg.vector_norm(difference).item()
    relative = numerator / denominator if denominator else (0.0 if numerator == 0 else float("inf"))
    return difference.abs().max().item(), relative


def compare_latency(functions, x):
    samples = {name: [] for name, _ in functions}
    for _, function in functions:
        for _ in range(3):
            function(x)
    for trial in range(20):
        order = functions if trial % 2 == 0 else reversed(functions)
        for name, function in order:
            start = perf_counter_ns()
            function(x)
            samples[name].append((perf_counter_ns() - start) / 1_000_000)
    for name, values in samples.items():
        p25, _, p75 = quantiles(values, n=4, method="inclusive")
        print(f"  {name:<20} median={median(values):.4f} ms  P25={p25:.4f}  P75={p75:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Run numerical verification only.")
    parser.add_argument("--features", type=int, default=512, help="Input and residual feature count.")
    parser.add_argument("--hidden", type=int, default=2048, help="Intermediate projection feature count.")
    args = parser.parse_args()
    if not 1 <= args.features <= 131071 or args.hidden < 1:
        parser.error("features must be between 1 and 131071, and hidden must be positive")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    load_operator()

    with torch.inference_mode():
        reference = FeedForward(args.features, args.hidden).eval()
        converted = copy.deepcopy(reference)
        start = perf_counter_ns()
        converted.fc1 = CpuInt8Linear.from_float(reference.fc1, backend="auto")
        setup_ms = (perf_counter_ns() - start) / 1_000_000
        fp32_bytes = sum(t.numel() * t.element_size() for t in reference.fc1.parameters())
        int8_bytes = sum(t.numel() * t.element_size() for t in converted.fc1.buffers())
        print(f"PyTorch {torch.__version__} | CPU | threads={torch.get_num_threads()}"
              f" | features={args.features} hidden={args.hidden} | seed=42")
        print(f"fc1 conversion = {setup_ms:.3f} ms | FP32 tensors = {fp32_bytes} bytes"
              f" | INT8 buffers = {int8_bytes} bytes")
        inputs = torch.randn(1, 8, args.features)
        for rows in (1, 8):
            x = inputs[:, :rows]
            normalized = reference.norm(x)
            layer_expected = reference.fc1(normalized)
            layer_actual = converted.fc1(normalized)
            expected = reference(x)
            actual = converted(x)
            layer_max, layer_relative = errors(layer_actual, layer_expected)
            block_max, block_relative = errors(actual, expected)
            assert layer_relative < 0.03, f"Projection error too large: {layer_relative}"
            assert block_relative < 0.01, f"Block error too large: {block_relative}"
            print(f"rows={rows} | fc1 max_abs={layer_max:.6f} rel_L2={layer_relative:.6f}"
                  f" | block max_abs={block_max:.6f} rel_L2={block_relative:.6f}")
            if not args.check:
                compare_latency([("FP32 fc1", reference.fc1), ("INT8 fc1", converted.fc1)], normalized)
                compare_latency([("FP32 block", reference), ("INT8 block", converted)], x)
        print("Transformer feed-forward checks passed.")


if __name__ == "__main__":
    main()
