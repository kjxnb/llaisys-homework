#include "op.hpp"

<<<<<<< HEAD
namespace llaisys::ops {
void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    TO_BE_IMPLEMENTED();
}
} // namespace llaisys::ops
=======
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/embedding_cpu.hpp"

namespace llaisys::ops {

void embedding(tensor_t out, tensor_t index, tensor_t weight) {
    CHECK_SAME_DEVICE(out, index, weight);

    // 形状检查：weight [V, D], index [N], out [N, D]
    ASSERT(weight->ndim() == 2, "Embedding: weight must be 2D.");
    ASSERT(index->ndim() == 1, "Embedding: index must be 1D.");
    ASSERT(out->ndim() == 2, "Embedding: out must be 2D.");

    const size_t V = weight->shape()[0];
    const size_t D = weight->shape()[1];
    const size_t N = index->shape()[0];

    ASSERT(out->shape()[0] == N && out->shape()[1] == D, "Embedding: out shape must be [N, D].");
    ASSERT(index->dtype() == LLAISYS_DTYPE_I64, "Embedding: index dtype must be int64.");
    CHECK_SAME_DTYPE(out->dtype(), weight->dtype());

    // 先只支持 contiguous（和 add 的风格一致）
    ASSERT(out->isContiguous() && index->isContiguous() && weight->isContiguous(),
           "Embedding: all tensors must be contiguous.");

    // CPU 直接算
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::embedding(
            out->data(),
            reinterpret_cast<const int64_t *>(index->data()),
            weight->data(),
            weight->dtype(),
            N, D, V);
    }

    // 其他设备：切换 runtime 上下文（后续再实现 GPU kernel）
    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::embedding(
            out->data(),
            reinterpret_cast<const int64_t *>(index->data()),
            weight->data(),
            weight->dtype(),
            N, D, V);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        TO_BE_IMPLEMENTED();
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}

} // namespace llaisys::ops
>>>>>>> 2901baa (init: upload code without model weights)
