"""An inference-only CPU Linear module backed by prepacked INT8 weights."""

import torch
from torch import nn

if __package__:
    from .extension import load_extension
else:
    from extension import load_extension


class CpuInt8Linear(nn.Module):
    """Use from_float(layer), or construct matching dimensions before load_state_dict."""

    def __init__(self, in_features, out_features, bias=True, backend="auto"):
        super().__init__()
        if not isinstance(in_features, int) or not 0 <= in_features <= 131071:
            raise ValueError("in_features must be an integer between 0 and 131071")
        if not isinstance(out_features, int) or out_features < 0:
            raise ValueError("out_features must be a nonnegative integer")
        if backend not in ("auto", "scalar", "neon"):
            raise ValueError("backend must be auto, scalar, or neon")
        operators = load_extension()
        if backend == "neon" and not operators.neon_available():
            raise ValueError("NEON is unavailable in this build")
        self.in_features = in_features
        self.out_features = out_features
        self.backend = backend
        packed_size = ((out_features + 3) // 4) * ((in_features + 15) // 16) * 64
        self.register_buffer("packed_weight", torch.zeros(packed_size, dtype=torch.int8))
        self.register_buffer("weight_scales", torch.ones(out_features, dtype=torch.float32))
        self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32) if bias else None)
        self.eval()

    @classmethod
    @torch.no_grad()
    def from_float(cls, layer, backend="auto"):
        if not isinstance(layer, nn.Linear):
            raise TypeError("from_float expects torch.nn.Linear")
        if layer.weight.device.type != "cpu" or layer.weight.dtype != torch.float32:
            raise ValueError("from_float expects CPU float32 weights")
        if layer.bias is not None and (
            layer.bias.device.type != "cpu" or layer.bias.dtype != torch.float32
        ):
            raise ValueError("from_float expects CPU float32 bias")
        result = cls(layer.in_features, layer.out_features, layer.bias is not None, backend)
        result.packed_weight, result.weight_scales = load_extension().quantize_pack(layer.weight)
        if layer.bias is not None:
            result.bias = layer.bias.detach().clone()
        return result

    def forward(self, input):
        return load_extension().packed_linear(
            input, self.packed_weight, self.weight_scales, self.bias,
            self.in_features, self.out_features, self.backend,
        )

    def get_extra_state(self):
        return {
            "format_version": 1,
            "in_features": self.in_features,
            "out_features": self.out_features,
            "has_bias": self.bias is not None,
        }

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("INT8 checkpoint format or layer dimensions do not match this module")

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        # Check metadata and dtypes before PyTorch copies checkpoint buffers.
        try:
            self.set_extra_state(state_dict.get(prefix + "_extra_state"))
            for name, buffer in self.named_buffers(recurse=False):
                saved = state_dict.get(prefix + name)
                if saved is not None and (
                    not isinstance(saved, torch.Tensor) or saved.dtype != buffer.dtype or
                    saved.layout != torch.strided or tuple(saved.shape) != tuple(buffer.shape)
                ):
                    raise ValueError(f"Invalid checkpoint buffer {prefix + name}")
        except (ValueError, TypeError) as error:
            error_msgs.append(str(error))
            return
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def extra_repr(self):
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, backend={self.backend!r}")
