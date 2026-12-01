"""Compile and register the project's CPU operators once per Python process."""

from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def load_extension():
    root = Path(__file__).resolve().parents[1]
    load(
        name="cpu_linear_lab_ops",
        sources=[
            str(root / "pytorch/linear_op.cpp"),
            str(root / "pytorch/int8_op.cpp"),
            str(root / "src/linear.cpp"),
            str(root / "src/int8_linear.cpp"),
            str(root / "src/packed_int8.cpp"),
        ],
        extra_include_paths=[str(root / "include")],
        extra_cflags=["-O2"],
        with_cuda=False,
        is_python_module=False,
    )
    return torch.ops.cpu_linear_lab
