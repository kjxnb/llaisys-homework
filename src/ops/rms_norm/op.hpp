#pragma once

#include "../../tensor/tensor.hpp"

namespace llaisys::ops {
// 这里仅保留函数声明：实现放在 op.cpp 里，避免在头文件中写实现引起递归包含/编译膨胀
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps);
} // namespace llaisys::ops
