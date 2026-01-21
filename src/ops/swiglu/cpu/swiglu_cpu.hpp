#pragma once
#include "../../../core/llaisys_core.hpp"
#include "../../../tensor/tensor.hpp"
#include <cstddef>

namespace llaisys::ops::cpu {

// out, gate, up: contiguous 2D, same shape, same dtype
void swiglu(std::byte *out,
            const std::byte *gate,
            const std::byte *up,
            llaisysDataType_t dtype,
            size_t numel);

} // namespace llaisys::ops::cpu
