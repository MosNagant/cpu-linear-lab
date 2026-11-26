"""Build the C++ operator and compare it with PyTorch's CPU linear layer."""

from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load


def load_operator():
    root = Path(__file__).resolve().parents[1]
    load(
        name="cpu_linear_lab_ops",
        sources=[str(root / "pytorch/linear_op.cpp"), str(root / "src/linear.cpp")],
        extra_include_paths=[str(root / "include")],
        extra_cflags=["-O2"],
        with_cuda=False,
        is_python_module=False,
    )
    return torch.ops.cpu_linear_lab.linear


def main():
    linear = load_operator()
    torch.manual_seed(42)
    with torch.inference_mode():
        for rows, in_features, out_features in [
            (1, 16, 8), (7, 13, 5), (0, 3, 5), (4, 0, 5), (4, 3, 0)
        ]:
            inputs = torch.randn(rows, in_features)
            weight = torch.randn(out_features, in_features)
            torch.testing.assert_close(linear(inputs, weight), F.linear(inputs, weight))
            bias = torch.randn(out_features)
            torch.testing.assert_close(linear(inputs, weight, bias), F.linear(inputs, weight, bias))

        # Transposed matrices and a sliced bias exercise the strided tensor adapter.
        inputs = torch.randn(11, 3).T
        weight = torch.randn(11, 7).T
        bias = torch.randn(14)[::2]
        torch.testing.assert_close(linear(inputs, weight, bias), F.linear(inputs, weight, bias))
    print("CPU linear matches torch.nn.functional.linear on all test cases.")


if __name__ == "__main__":
    main()
