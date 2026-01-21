#pragma once
#include "../../../core/llaisys_core.hpp"
#include <cstddef>
#include <cstdint>

namespace llaisys::ops::cpu {

// out: [N, D]  (byte buffer)
// index: [N] int64
// weight: [V, D] (byte buffer)
// dtype: weight/out dtype
void embedding(std::byte *out,
               const int64_t *index,
               const std::byte *weight,
               llaisysDataType_t dtype,
               size_t N, size_t D, size_t V);

} // namespace llaisys::ops::cpu