#include "op.hpp"

<<<<<<< HEAD
namespace llaisys::ops {
void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    TO_BE_IMPLEMENTED();
}
} // namespace llaisys::ops
=======
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/linear_cpu.hpp"

namespace llaisys::ops {

void linear(tensor_t out, tensor_t in, tensor_t weight, tensor_t bias) {
    // bias 可空：所以只对非空的 bias 做 CHECK_SAME_DEVICE
    if (bias) {
        CHECK_SAME_DEVICE(out, in, weight, bias);
    } else {
        CHECK_SAME_DEVICE(out, in, weight);
    }

    ASSERT(out->ndim() == 2 && in->ndim() == 2 && weight->ndim() == 2,
           "Linear: out/in/weight must be 2D.");

    // 形状：
    // in: [N, K]
    // weight: [M, K]
    // out: [N, M]
    const size_t N = in->shape()[0];
    const size_t K = in->shape()[1];
    const size_t M = weight->shape()[0];

    ASSERT(weight->shape()[1] == K, "Linear: weight shape must be [M, K] with same K as input.");
    ASSERT(out->shape()[0] == N && out->shape()[1] == M, "Linear: out shape must be [N, M].");

    CHECK_SAME_DTYPE(out->dtype(), in->dtype(), weight->dtype());
    if (bias) {
        CHECK_SAME_DTYPE(bias->dtype(), out->dtype());
        ASSERT(bias->ndim() == 1 && bias->shape()[0] == M, "Linear: bias must be 1D of shape [M].");
    }

    ASSERT(out->isContiguous() && in->isContiguous() && weight->isContiguous(),
           "Linear: out/in/weight must be contiguous.");
    if (bias) {
        ASSERT(bias->isContiguous(), "Linear: bias must be contiguous.");
    }

    // CPU
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::linear(out->data(), in->data(), weight->data(),
                           bias ? bias->data() : nullptr,
                           out->dtype(), N, K, M);
    }

    // 其他设备：同 add 的套路（先切设备上下文）
    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::linear(out->data(), in->data(), weight->data(),
                           bias ? bias->data() : nullptr,
                           out->dtype(), N, K, M);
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
