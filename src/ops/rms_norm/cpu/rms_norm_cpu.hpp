#pragma once
#include "../../../core/llaisys_core.hpp"
#include <cstddef>

namespace llaisys::ops::cpu {

// out: [N, D], in: [N, D], weight: [D]
void rms_norm(std::byte *out,
              const std::byte *in,
              const std::byte *weight,
              llaisysDataType_t dtype,
              size_t N, size_t D,
              float eps);

} // namespace llaisys::ops::cpu
