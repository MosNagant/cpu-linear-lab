#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cpu_linear_lab {

// NEON uses dot-product instructions when the compiler target declares support,
// and baseline widening Advanced SIMD instructions on other AArch64 targets.
bool neon_available() noexcept;

// Bytes in [ceil(N/4), ceil(K/16), 4, 16]. Tail channels/features are zero padded.
// K must be <= 131071. Size overflow throws std::length_error.
std::size_t packed_weight_size(std::size_t in_features, std::size_t out_features);

// Caller provides non-overlapping row-major [N, K] input and packed destination.
void pack_int8_weight(const std::int8_t* weight, std::int8_t* packed,
                      std::size_t in_features, std::size_t out_features);

// Compute exact INT32 output [M, N] from input [M, K] and the layout above.
// K <= 131071 guarantees any INT8 dot product fits in INT32.
// M=0 or N=0 accesses no buffers; K=0 writes zeros.
// use_neon=true on an unsupported build throws std::invalid_argument.
void packed_int8_accumulate(const std::int8_t* input, const std::int8_t* packed,
                           std::int32_t* accum, std::size_t rows,
                           std::size_t in_features, std::size_t out_features,
                           bool use_neon);

// Restore FP32 outputs using finite positive per-row/per-channel scales.
// All scales are checked before writing. nullptr bias means zero bias.
void restore_int8_output(const std::int32_t* accum, const float* input_scales,
                         const float* weight_scales, const float* bias,
                         float* output, std::size_t rows, std::size_t out_features);

// Owns a quantized, packed copy of FP32 weights and the channel scales.
// Const accessors allow many calls to reuse one immutable weight object.
class PackedInt8Weight {
public:
    PackedInt8Weight(const float* weight, std::size_t out_features,
                     std::size_t in_features);

    std::size_t in_features() const noexcept { return in_features_; }
    std::size_t out_features() const noexcept { return out_features_; }
    const std::vector<std::int8_t>& values() const noexcept { return values_; }
    const std::vector<float>& scales() const noexcept { return scales_; }

private:
    std::size_t in_features_;
    std::size_t out_features_;
    std::vector<std::int8_t> values_;
    std::vector<float> scales_;
};

}  // namespace cpu_linear_lab
