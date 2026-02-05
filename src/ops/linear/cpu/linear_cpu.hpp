#pragma once
#include "../../../core/llaisys_core.hpp"
#include <cstddef>

namespace llaisys::ops::cpu {

// in: [N, K]
// weight: [M, K]   (no transpose in memory)
// out: [N, M]
// bias: optional, [M] (can be nullptr)
void linear(std::byte *out,
            const std::byte *in,
            const std::byte *weight,
            const std::byte *bias,
            llaisysDataType_t dtype,
            size_t N, size_t K, size_t M);

} // namespace llaisys::ops::cpu