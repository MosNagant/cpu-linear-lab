#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <torch/library.h>

#include <limits>
#include <optional>
#include <string>
#include <tuple>

#include "cpu_linear_lab/int8_linear.h"
#include "cpu_linear_lab/packed_int8.h"

namespace {

void check_tensor(const at::Tensor& tensor, at::ScalarType type, const char* name) {
    TORCH_CHECK(tensor.device().is_cpu() && tensor.layout() == at::kStrided &&
                    tensor.scalar_type() == type,
                name, " has an unsupported device, layout, or dtype");
}

std::tuple<at::Tensor, at::Tensor> quantize_pack(const at::Tensor& weight) {
    check_tensor(weight, at::kFloat, "weight");
    TORCH_CHECK(weight.dim() == 2, "weight must have shape [out_features, in_features]");
    TORCH_CHECK(!at::GradMode::is_enabled() || !weight.requires_grad(),
                "quantize_pack supports inference only; use torch.no_grad()");
    const auto count = cpu_linear_lab::packed_weight_size(weight.size(1), weight.size(0));
    TORCH_CHECK(count <= static_cast<std::size_t>(std::numeric_limits<int64_t>::max()),
                "packed weight is too large");
    const auto source = weight.resolve_neg().contiguous();
    auto values = at::empty(weight.sizes(), weight.options().dtype(at::kChar));
    auto scales = at::empty({weight.size(0)}, weight.options());
    auto packed = at::empty({static_cast<int64_t>(count)}, weight.options().dtype(at::kChar));
    cpu_linear_lab::quantize_rows(source.const_data_ptr<float>(), values.mutable_data_ptr<int8_t>(),
                                 scales.mutable_data_ptr<float>(), weight.size(0), weight.size(1));
    cpu_linear_lab::pack_int8_weight(values.const_data_ptr<int8_t>(), packed.mutable_data_ptr<int8_t>(),
                                    weight.size(1), weight.size(0));
    return {packed, scales};
}

at::Tensor packed_accumulate(const at::Tensor& input, const at::Tensor& packed_weight,
                             int64_t out_features, const std::string& backend) {
    check_tensor(input, at::kChar, "input");
    check_tensor(packed_weight, at::kChar, "packed_weight");
    TORCH_CHECK(input.dim() == 2 && out_features >= 0,
                "expected INT8 input [rows, in_features] and nonnegative out_features");
    TORCH_CHECK(packed_weight.dim() == 1 && packed_weight.is_contiguous() && !packed_weight.is_neg(),
                "packed_weight must be a contiguous 1D tensor without a negative view bit");
    TORCH_CHECK(static_cast<std::size_t>(packed_weight.numel()) ==
                    cpu_linear_lab::packed_weight_size(input.size(1), out_features),
                "packed weight size does not match the feature counts");
    TORCH_CHECK(backend == "auto" || backend == "scalar" || backend == "neon",
                "backend must be auto, scalar, or neon");
    TORCH_CHECK(backend != "neon" || cpu_linear_lab::neon_available(),
                "NEON is unavailable in this build");
    const auto source = input.resolve_neg().contiguous();
    auto output = at::empty({input.size(0), out_features}, input.options().dtype(at::kInt));
    cpu_linear_lab::packed_int8_accumulate(source.const_data_ptr<int8_t>(),
                                          packed_weight.const_data_ptr<int8_t>(),
                                          output.mutable_data_ptr<int32_t>(), input.size(0),
                                          input.size(1), out_features,
                                          backend != "scalar" && cpu_linear_lab::neon_available());
    return output;
}

at::Tensor packed_linear(const at::Tensor& input, const at::Tensor& packed_weight,
                         const at::Tensor& weight_scales, const std::optional<at::Tensor>& bias,
                         int64_t in_features, int64_t out_features, const std::string& backend) {
    check_tensor(input, at::kFloat, "input");
    check_tensor(packed_weight, at::kChar, "packed_weight");
    check_tensor(weight_scales, at::kFloat, "weight_scales");
    TORCH_CHECK(in_features >= 0 && out_features >= 0, "feature counts must be nonnegative");
    TORCH_CHECK(input.dim() >= 1 && input.size(-1) == in_features,
                "input must have shape [..., in_features]");
    TORCH_CHECK(packed_weight.dim() == 1 && packed_weight.is_contiguous() && !packed_weight.is_neg(),
                "packed_weight must be a contiguous 1D tensor without a negative view bit");
    TORCH_CHECK(static_cast<std::size_t>(packed_weight.numel()) ==
                    cpu_linear_lab::packed_weight_size(in_features, out_features),
                "packed weight size does not match the feature counts");
    TORCH_CHECK(weight_scales.dim() == 1 && weight_scales.size(0) == out_features,
                "weight_scales must have shape [out_features]");
    if (bias) {
        check_tensor(*bias, at::kFloat, "bias");
        TORCH_CHECK(bias->dim() == 1 && bias->size(0) == out_features,
                    "bias must have shape [out_features]");
    }
    TORCH_CHECK(!at::GradMode::is_enabled() ||
                    !(input.requires_grad() || weight_scales.requires_grad() ||
                      (bias && bias->requires_grad())),
                "packed_linear supports inference only; use torch.no_grad() or torch.inference_mode()");
    TORCH_CHECK(backend == "auto" || backend == "scalar" || backend == "neon",
                "backend must be auto, scalar, or neon");
    TORCH_CHECK(backend != "neon" || cpu_linear_lab::neon_available(),
                "NEON is unavailable in this build");
    const bool use_neon = backend != "scalar" && cpu_linear_lab::neon_available();
    int64_t rows = 1;
    for (int64_t dim = 0; dim < input.dim() - 1; ++dim) {
        TORCH_CHECK(input.size(dim) == 0 ||
                        rows <= std::numeric_limits<int64_t>::max() / input.size(dim),
                    "input row count overflow");
        rows *= input.size(dim);
    }
    auto output_shape = input.sizes().vec();
    output_shape.back() = out_features;
    auto output = at::empty(output_shape, input.options());
    if (rows == 0 || out_features == 0) {
        return output;
    }
    const auto source = input.resolve_neg().contiguous();
    const auto scales = weight_scales.resolve_neg().contiguous();
    const auto bias_values = bias ? bias->resolve_neg().contiguous() : at::Tensor{};
    auto input_values = at::empty({rows, in_features}, input.options().dtype(at::kChar));
    auto input_scales = at::empty({rows}, input.options());
    auto accum = at::empty({rows, out_features}, input.options().dtype(at::kInt));
    cpu_linear_lab::quantize_rows(source.const_data_ptr<float>(), input_values.mutable_data_ptr<int8_t>(),
                                 input_scales.mutable_data_ptr<float>(), rows, in_features);
    cpu_linear_lab::packed_int8_accumulate(input_values.const_data_ptr<int8_t>(),
                                          packed_weight.const_data_ptr<int8_t>(),
                                          accum.mutable_data_ptr<int32_t>(), rows,
                                          in_features, out_features, use_neon);
    cpu_linear_lab::restore_int8_output(accum.const_data_ptr<int32_t>(),
                                       input_scales.const_data_ptr<float>(), scales.const_data_ptr<float>(),
                                       bias ? bias_values.const_data_ptr<float>() : nullptr,
                                       output.mutable_data_ptr<float>(), rows, out_features);
    return output;
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(cpu_linear_lab, library) {
    library.def("quantize_pack(Tensor weight) -> (Tensor, Tensor)");
    library.def("packed_accumulate(Tensor input, Tensor packed_weight, int out_features, "
                "str backend='auto') -> Tensor");
    library.def("packed_linear(Tensor input, Tensor packed_weight, Tensor weight_scales, "
                "Tensor? bias, int in_features, int out_features, str backend='auto') -> Tensor");
    library.def("neon_available() -> bool", []() { return cpu_linear_lab::neon_available(); });
}

TORCH_LIBRARY_IMPL(cpu_linear_lab, CPU, library) {
    library.impl("quantize_pack", &quantize_pack);
    library.impl("packed_accumulate", &packed_accumulate);
    library.impl("packed_linear", &packed_linear);
}
