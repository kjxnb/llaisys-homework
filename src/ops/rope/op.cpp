#include "op.hpp"

<<<<<<< HEAD
namespace llaisys::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    TO_BE_IMPLEMENTED();
}
=======
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"

#include "cpu/rope_cpu.hpp"

namespace llaisys::ops {

void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(out, in, pos_ids);

    ASSERT(in->ndim() == 3 && out->ndim() == 3, "RoPE: in/out must be 3D [S,H,D].");
    ASSERT(pos_ids->ndim() == 1, "RoPE: pos_ids must be 1D [S].");

    ASSERT(in->isContiguous() && out->isContiguous() && pos_ids->isContiguous(),
           "RoPE: all tensors must be contiguous.");

    CHECK_SAME_DTYPE(in->dtype(), out->dtype());

    // pos_ids must be int64
    ASSERT(pos_ids->dtype() == LLAISYS_DTYPE_I64, "RoPE: pos_ids must be int64.");

    const size_t S = in->shape()[0];
    const size_t H = in->shape()[1];
    const size_t D = in->shape()[2];

    ASSERT(out->shape()[0] == S && out->shape()[1] == H && out->shape()[2] == D,
           "RoPE: out shape must equal in shape.");

    ASSERT(pos_ids->shape()[0] == S, "RoPE: pos_ids shape must be [S].");
    ASSERT(D % 2 == 0, "RoPE: D must be even.");

    // CPU always supported
    if (out->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::rope(out->data(),
                         in->data(),
                         reinterpret_cast<const int64_t *>(pos_ids->data()),
                         out->dtype(),
                         S, H, D, theta);
    }

    llaisys::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::rope(out->data(),
                         in->data(),
                         reinterpret_cast<const int64_t *>(pos_ids->data()),
                         out->dtype(),
                         S, H, D, theta);
#ifdef ENABLE_NVIDIA_API
    case LLAISYS_DEVICE_NVIDIA:
        TO_BE_IMPLEMENTED();
        return;
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}

>>>>>>> 2901baa (init: upload code without model weights)
} // namespace llaisys::ops
