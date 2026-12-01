"""Check the INT8 module, exact integer arithmetic, and checkpoint loading."""

import copy
import io
import math

import torch
import torch.nn.functional as F
from torch import nn

from cpu_int8_linear import CpuInt8Linear
from extension import load_extension


def quantize_reference(matrix):
    if matrix.shape[1] == 0:
        return matrix.to(torch.int8), torch.ones(matrix.shape[0])
    maxima = matrix.abs().amax(dim=1)
    smallest = torch.nextafter(torch.tensor(0.0), torch.tensor(1.0))
    scales = torch.where(maxima == 0, torch.ones_like(maxima), (maxima / 127).clamp_min(smallest))
    scaled = matrix / scales[:, None]
    magnitude = scaled.abs()
    whole = magnitude.floor()
    rounded = scaled.sign() * (whole + ((magnitude - whole) >= 0.5).to(scaled.dtype))
    return rounded.clamp(-127, 127).to(torch.int8), scales


def expect_error(operation, text):
    try:
        operation()
    except (RuntimeError, ValueError, TypeError) as error:
        assert text in str(error), str(error)
    else:
        raise AssertionError(f"Expected an error containing {text!r}")


def check_shapes_and_arithmetic():
    operators = load_extension()
    cases = [((13,), 5), ((3, 13), 5), ((2, 3, 17), 7), ((2, 0, 13), 5),
             ((2, 0), 3), ((0,), 3), ((2, 3), 0), ((2, 1), 1)]
    for shape, out_features in cases:
        for has_bias in (False, True):
            layer = nn.Linear(shape[-1], out_features, bias=has_bias).eval()
            input = torch.randn(shape)
            module = CpuInt8Linear.from_float(layer)
            q_input, input_scales = quantize_reference(input.reshape(math.prod(shape[:-1]), shape[-1]))
            q_weight, weight_scales = quantize_reference(layer.weight)
            expected_accum = q_input.to(torch.int64) @ q_weight.to(torch.int64).T
            scalar = operators.packed_accumulate(q_input, module.packed_weight, out_features, "scalar")
            assert torch.equal(scalar.to(torch.int64), expected_accum)
            if operators.neon_available():
                neon = operators.packed_accumulate(q_input, module.packed_weight, out_features, "neon")
                assert torch.equal(neon, scalar)
            expected = expected_accum.double() * input_scales.double()[:, None] * weight_scales.double()
            if layer.bias is not None:
                expected += layer.bias.double()
            expected = expected.float().reshape(*shape[:-1], out_features)
            torch.testing.assert_close(module(input), expected, rtol=0, atol=1e-6)
            torch.testing.assert_close(module.weight_scales, weight_scales, rtol=0, atol=0)

    # Unit scales expose exact halves and their immediately adjacent FP32 values.
    below_half = torch.nextafter(torch.tensor(0.5), torch.tensor(0.0)).item()
    above_half = torch.nextafter(torch.tensor(0.5), torch.tensor(1.0)).item()
    layer = nn.Linear(9, 2, bias=False)
    layer.weight.copy_(torch.tensor([
        [127, -127, 0.5, -0.5, below_half, -below_half, above_half, -above_half, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]))
    expected_weight = torch.tensor([[127, -127, 1, -1, 0, 0, 1, -1, 0],
                                    [0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.int8)
    quantized, scales = quantize_reference(layer.weight)
    assert torch.equal(quantized, expected_weight)
    assert torch.equal(scales, torch.ones(2))
    module = CpuInt8Linear.from_float(layer)
    inputs = torch.eye(9)
    torch.testing.assert_close(module(inputs), expected_weight.T.float(), rtol=0, atol=0)


def check_views_and_state():
    layer = nn.Linear(13, 7)
    layer.weight = nn.Parameter(torch.randn(13, 7).T * 0.1)
    layer.bias = nn.Parameter(torch.randn(14)[::2])
    module = CpuInt8Linear.from_float(layer)
    input = torch.randn(2, 13, 3).transpose(1, 2)
    output = module(input)
    torch.testing.assert_close(output, module(input.contiguous()), rtol=0, atol=0)
    address = module.packed_weight.data_ptr()
    for _ in range(3):
        module(input + 0.1)
        assert module.packed_weight.data_ptr() == address
    layer.weight.zero_()
    torch.testing.assert_close(module(input), output, rtol=0, atol=0)

    buffer = io.BytesIO()
    torch.save(module.state_dict(), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)
    restored = CpuInt8Linear(13, 7)
    restored.load_state_dict(saved)
    torch.testing.assert_close(restored(input), output, rtol=0, atol=0)
    bad = copy.deepcopy(saved)
    bad["_extra_state"]["format_version"] = 99
    expect_error(lambda: restored.load_state_dict(bad), "format")
    torch.testing.assert_close(restored(input), output, rtol=0, atol=0)
    bad = copy.deepcopy(saved)
    bad["packed_weight"] = bad["packed_weight"].float()
    expect_error(lambda: restored.load_state_dict(bad), "Invalid checkpoint buffer")
    torch.testing.assert_close(restored(input), output, rtol=0, atol=0)


def check_errors_and_accuracy():
    layer = nn.Linear(63, 31)
    module = CpuInt8Linear.from_float(layer)
    input = torch.randn(4, 63)
    reference = F.linear(input, layer.weight, layer.bias)
    difference = module(input) - reference
    relative_l2 = difference.norm() / reference.norm()
    max_abs = difference.abs().max()
    assert relative_l2 < 0.02 and max_abs < 0.05
    print(f"INT8 fixture max_abs={max_abs.item():.6f}, relative_L2={relative_l2.item():.6f}")
    expect_error(lambda: module(input.double()), "dtype")
    expect_error(lambda: module(input[:, :-1]), "in_features")
    expect_error(lambda: module(torch.tensor(1.0)), "in_features")
    expect_error(lambda: module(torch.full_like(input, float("nan"))), "finite")
    expect_error(lambda: CpuInt8Linear(63, 31, backend="missing"), "backend")
    if not load_extension().neon_available():
        expect_error(lambda: CpuInt8Linear(63, 31, backend="neon"), "NEON")
    with torch.enable_grad():
        expect_error(lambda: module(input.requires_grad_()), "inference")
    broken = CpuInt8Linear.from_float(layer)
    broken.weight_scales.zero_()
    expect_error(lambda: broken(input), "scale")


def main():
    torch.manual_seed(42)
    with torch.no_grad():
        check_shapes_and_arithmetic()
        check_views_and_state()
        check_errors_and_accuracy()
    print("All PyTorch INT8 module tests passed")


if __name__ == "__main__":
    main()
