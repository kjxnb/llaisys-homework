#pragma once
#include "../../../tensor/tensor.hpp"
#include <cstddef>

namespace llaisys::ops::cpu {

void rearrange(std::byte *out,
               const std::byte *in,
               llaisysDataType_t dtype,
               const std::vector<size_t> &shape,
               const std::vector<ptrdiff_t> &in_strides);

} // namespace llaisys::ops::cpu
