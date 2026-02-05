#include "op.hpp"

<<<<<<< HEAD
namespace llaisys::ops {
void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    TO_BE_IMPLEMENTED();
}
=======
// 引入 CPU kernel 的声明，避免在本文件中调用 cpu::argmax 时出现“cpu 未声明”的编译错误
#include "cpu/argmax_cpu.hpp"



namespace llaisys::ops {

void argmax(tensor_t max_idx, tensor_t max_val, tensor_t vals) {
    CHECK_SAME_DEVICE(max_idx, max_val, vals);

    // 题目假设：vals 是 1D；max_* 都是 1 元素的 1D 张量
    ASSERT(vals->ndim() == 1, "Argmax: vals must be 1D for task-2.1.");
    ASSERT(max_idx->ndim() == 1 && max_val->ndim() == 1, "Argmax: outputs must be 1D.");
    ASSERT(max_idx->numel() == 1 && max_val->numel() == 1, "Argmax: outputs must have exactly 1 element.");
    ASSERT(vals->numel() > 0, "Argmax: vals must be non-empty.");

    // dtype 约定：max_idx 用 int64
    ASSERT(max_idx->dtype() == LLAISYS_DTYPE_I64, "Argmax: max_idx dtype must be int64.");
    CHECK_SAME_DTYPE(max_val->dtype(), vals->dtype());

    // 暂时只支持 contiguous
    ASSERT(vals->isContiguous() && max_idx->isContiguous() && max_val->isContiguous(),
           "Argmax: all tensors must be contiguous.");

    // CPU 直接算
    if (vals->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::argmax(max_idx->data(), max_val->data(), vals->data(), vals->dtype(), vals->numel());
    }

    // 其他设备：先切换 runtime 设备上下文（和 add 一样）
    llaisys::core::context().setDevice(vals->deviceType(), vals->deviceId());

    switch (vals->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::argmax(max_idx->data(), max_val->data(), vals->data(), vals->dtype(), vals->numel());
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        TO_BE_IMPLEMENTED(); // 后续作业再做 GPU kernel
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}

>>>>>>> 2901baa (init: upload code without model weights)
} // namespace llaisys::ops
