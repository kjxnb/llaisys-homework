#pragma once
#include "../../../core/llaisys_core.hpp"
#include <cstddef>
#include "../../../tensor/tensor.hpp"

namespace llaisys::ops::cpu {

// q: [S, nhead, d]
// k: [T, nkvhead, d]
// v: [T, nkvhead, dv]
// out(attn_val): [S, nhead, dv]
void self_attention(std::byte *out,
                    const std::byte *q,
                    const std::byte *k,
                    const std::byte *v,
                    llaisysDataType_t dtype,
                    size_t S, size_t nhead, size_t T, size_t nkvhead,
                    size_t d, size_t dv,
                    float scale);

} // namespace llaisys::ops::cpu