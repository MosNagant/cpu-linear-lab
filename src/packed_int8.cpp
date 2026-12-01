#include "cpu_linear_lab/packed_int8.h"

#include "cpu_linear_lab/int8_linear.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define CPU_LINEAR_HAS_NEON 1
#else
#define CPU_LINEAR_HAS_NEON 0
#endif

namespace cpu_linear_lab {
namespace {

std::size_t checked_product(std::size_t left, std::size_t right) {
    if (right != 0 && left > std::numeric_limits<std::size_t>::max() / right) {
        throw std::length_error("INT8 tensor dimensions overflow size_t");
    }
    return left * right;
}

void accumulate_scalar(const std::int8_t* input, const std::int8_t* packed,
                       std::int32_t* output, std::size_t rows,
                       std::size_t features, std::size_t channels) {
    const std::size_t feature_blocks = (features + 15) / 16;
    const std::size_t channel_blocks = channels / 4 + (channels % 4 != 0);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t block = 0; block < channel_blocks; ++block) {
            const std::size_t active_channels = std::min(std::size_t{4}, channels - block * 4);
            std::int32_t sums[4] = {};
            for (std::size_t i = 0; i < features; ++i) {
                const std::int32_t value = input[row * features + i];
                const std::size_t offset = (block * feature_blocks + i / 16) * 64 + i % 16;
                for (std::size_t channel = 0; channel < active_channels; ++channel) {
                    sums[channel] += value * static_cast<std::int32_t>(packed[offset + channel * 16]);
                }
            }
            for (std::size_t channel = 0; channel < active_channels; ++channel) {
                output[row * channels + block * 4 + channel] = sums[channel];
            }
        }
    }
}

#if CPU_LINEAR_HAS_NEON
void accumulate_neon(const std::int8_t* input, const std::int8_t* packed,
                     std::int32_t* output, std::size_t rows,
                     std::size_t features, std::size_t channels) {
    const std::size_t feature_blocks = (features + 15) / 16;
    const std::size_t channel_blocks = channels / 4 + (channels % 4 != 0);
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t block = 0; block < channel_blocks; ++block) {
            int32x4_t sums[4] = {vdupq_n_s32(0), vdupq_n_s32(0),
                                vdupq_n_s32(0), vdupq_n_s32(0)};
            for (std::size_t feature_block = 0; feature_block < feature_blocks; ++feature_block) {
                const std::size_t start = feature_block * 16;
                const std::int8_t* input_block = input + row * features + start;
                std::int8_t tail[16] = {};
                if (features - start < 16) {
                    std::copy_n(input_block, features - start, tail);
                    input_block = tail;
                }
                const int8x16_t values = vld1q_s8(input_block);
                const std::int8_t* weight_block = packed + (block * feature_blocks + feature_block) * 64;
                for (std::size_t channel = 0; channel < 4; ++channel) {
                    const int8x16_t weights = vld1q_s8(weight_block + channel * 16);
#if defined(__ARM_FEATURE_DOTPROD)
                    sums[channel] = vdotq_s32(sums[channel], values, weights);
#else
                    const int16x8_t low = vmull_s8(vget_low_s8(values), vget_low_s8(weights));
                    const int16x8_t high = vmull_s8(vget_high_s8(values), vget_high_s8(weights));
                    // Widen before adding adjacent products: two (-128)*(-128)
                    // products sum to 32768, which exceeds signed INT16.
                    sums[channel] = vpadalq_s16(sums[channel], low);
                    sums[channel] = vpadalq_s16(sums[channel], high);
#endif
                }
            }
            const std::size_t active_channels = std::min(std::size_t{4}, channels - block * 4);
            for (std::size_t channel = 0; channel < active_channels; ++channel) {
                output[row * channels + block * 4 + channel] = vaddvq_s32(sums[channel]);
            }
        }
    }
}
#endif

}  // namespace

bool neon_available() noexcept {
    return CPU_LINEAR_HAS_NEON != 0;
}

std::size_t packed_weight_size(std::size_t in_features, std::size_t out_features) {
    if (in_features > 131071) {
        throw std::invalid_argument("INT32 accumulation supports at most 131071 features");
    }
    const std::size_t feature_blocks = (in_features + 15) / 16;
    const std::size_t channel_blocks = out_features / 4 + (out_features % 4 != 0);
    return checked_product(channel_blocks, feature_blocks * 64);
}

void pack_int8_weight(const std::int8_t* weight, std::int8_t* packed,
                      std::size_t in_features, std::size_t out_features) {
    const std::size_t bytes = packed_weight_size(in_features, out_features);
    if (bytes == 0) {
        return;
    }
    std::fill_n(packed, bytes, std::int8_t{0});
    const std::size_t feature_blocks = (in_features + 15) / 16;
    for (std::size_t out = 0; out < out_features; ++out) {
        for (std::size_t block = 0; block < feature_blocks; ++block) {
            const std::size_t start = block * 16;
            const std::size_t length = std::min(std::size_t{16}, in_features - start);
            const std::size_t offset = ((out / 4) * feature_blocks + block) * 64 + (out % 4) * 16;
            std::copy_n(weight + out * in_features + start, length, packed + offset);
        }
    }
}

void packed_int8_accumulate(const std::int8_t* input, const std::int8_t* packed,
                           std::int32_t* accum, std::size_t rows,
                           std::size_t in_features, std::size_t out_features,
                           bool use_neon) {
    if (use_neon && !neon_available()) {
        throw std::invalid_argument("NEON requires an AArch64 build");
    }
    if (rows == 0 || out_features == 0) {
        return;
    }
    packed_weight_size(in_features, out_features);
    checked_product(rows, in_features);
    const std::size_t count = checked_product(rows, out_features);
    if (in_features == 0) {
        std::fill_n(accum, count, std::int32_t{0});
        return;
    }
#if CPU_LINEAR_HAS_NEON
    if (use_neon) {
        accumulate_neon(input, packed, accum, rows, in_features, out_features);
        return;
    }
#endif
    accumulate_scalar(input, packed, accum, rows, in_features, out_features);
}

void restore_int8_output(const std::int32_t* accum, const float* input_scales,
                         const float* weight_scales, const float* bias,
                         float* output, std::size_t rows, std::size_t out_features) {
    if (rows == 0 || out_features == 0) {
        return;
    }
    checked_product(rows, out_features);
    for (std::size_t row = 0; row < rows; ++row) {
        if (!std::isfinite(input_scales[row]) || input_scales[row] <= 0) {
            throw std::invalid_argument("input scales must be finite and positive");
        }
    }
    for (std::size_t out = 0; out < out_features; ++out) {
        if (!std::isfinite(weight_scales[out]) || weight_scales[out] <= 0) {
            throw std::invalid_argument("weight scales must be finite and positive");
        }
    }
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t out = 0; out < out_features; ++out) {
            double value = static_cast<double>(accum[row * out_features + out]) *
                           input_scales[row] * weight_scales[out];
            if (bias != nullptr) {
                value += bias[out];
            }
            output[row * out_features + out] = static_cast<float>(value);
        }
    }
}

PackedInt8Weight::PackedInt8Weight(const float* weight, std::size_t out_features,
                                 std::size_t in_features)
    : in_features_(in_features),
      out_features_(out_features),
      values_(packed_weight_size(in_features, out_features)),
      scales_(out_features) {
    std::vector<std::int8_t> row_major(checked_product(in_features, out_features));
    quantize_rows(weight, row_major.data(), scales_.data(), out_features, in_features);
    pack_int8_weight(row_major.data(), values_.data(), in_features, out_features);
}

}  // namespace cpu_linear_lab
