#pragma once
#include "../../../core/llaisys_core.hpp"
#include <cstddef>

namespace llaisys::ops::cpu {

// in/out: [S, H, D], pos_ids: [S] (int64)
void rope(std::byte *out,
          const std::byte *in,
          const int64_t *pos_ids,
          llaisysDataType_t dtype,
          size_t S, size_t H, size_t D,
          float theta);

} // namespace llaisys::ops::cpu