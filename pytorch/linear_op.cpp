#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <torch/library.h>

#include <optional>

#include "cpu_linear_lab/linear.h"

namespace {

void check_cpu_float(const at::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device().is_cpu() && tensor.layout() == at::kStrided &&
                    tensor.scalar_type() == at::kFloat,
                name, " must be a strided CPU float32 tensor");
}

at::Tensor linear_cpu(const at::Tensor& input, const at::Tensor& weight,
                      const std::optional<at::Tensor>& bias) {
    check_cpu_float(input, "input");
    check_cpu_float(weight, "weight");
    TORCH_CHECK(input.dim() == 2 && weight.dim() == 2,
                "expected input [rows, in_features] and weight [out_features, in_features]");
    TORCH_CHECK(input.size(1) == weight.size(1), "input and weight must have equal in_features");
    if (bias) {
        check_cpu_float(*bias, "bias");
        TORCH_CHECK(bias->dim() == 1 && bias->size(0) == weight.size(0),
                    "expected bias [out_features]");
    }
    TORCH_CHECK(!at::GradMode::is_enabled() ||
                    !(input.requires_grad() || weight.requires_grad() || (bias && bias->requires_grad())),
                "linear supports inference only; use torch.no_grad() or torch.inference_mode()");

    // The C++ kernel reads rows consecutively. Tensor views may have other strides.
    const auto input_rows = input.resolve_neg().contiguous();
    const auto weight_rows = weight.resolve_neg().contiguous();
    const auto bias_values = bias ? bias->resolve_neg().contiguous() : at::Tensor{};
    auto output = at::empty({input.size(0), weight.size(0)}, input.options());

    cpu_linear_lab::linear_forward(input_rows.const_data_ptr<float>(),
                                   weight_rows.const_data_ptr<float>(),
                                   bias ? bias_values.const_data_ptr<float>() : nullptr,
                                   output.mutable_data_ptr<float>(),
                                   input.size(0), input.size(1), weight.size(0));
    return output;
}

}  // namespace

TORCH_LIBRARY(cpu_linear_lab, library) {
    library.def("linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor");
}

TORCH_LIBRARY_IMPL(cpu_linear_lab, CPU, library) {
    library.impl("linear", &linear_cpu);
}
