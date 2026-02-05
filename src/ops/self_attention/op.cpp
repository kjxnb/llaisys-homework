#include "op.hpp"

<<<<<<< HEAD
namespace llaisys::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    TO_BE_IMPLEMENTED();
}
=======
#include "../../core/llaisys_core.hpp"
#include "../../utils.hpp"
#include "cpu/self_attention_cpu.hpp"

namespace llaisys::ops {

void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale) {
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());

    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "self_attention: all tensors must be contiguous.");

    ASSERT(q->ndim() == 3 && k->ndim() == 3 && v->ndim() == 3 && attn_val->ndim() == 3,
           "self_attention: all tensors must be 3D.");

    size_t S = q->shape()[0];
    size_t nhead = q->shape()[1];
    size_t d = q->shape()[2];

    size_t T = k->shape()[0];
    size_t nkvhead = k->shape()[1];
    size_t dk = k->shape()[2];

    size_t dv = v->shape()[2];

    ASSERT(dk == d, "self_attention: k last dim must equal q last dim.");
    ASSERT(v->shape()[0] == T && v->shape()[1] == nkvhead, "self_attention: v shape mismatch with k.");

    ASSERT(attn_val->shape()[0] == S && attn_val->shape()[1] == nhead && attn_val->shape()[2] == dv,
           "self_attention: attn_val shape must be [S, nhead, dv].");

    // GQA typical constraint
    ASSERT(nhead % nkvhead == 0, "self_attention: require nhead % nkvhead == 0 for GQA mapping.");

    // CPU always supported
    if (attn_val->deviceType() == LLAISYS_DEVICE_CPU) {
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                   attn_val->dtype(), S, nhead, T, nkvhead, d, dv, scale);
    }

    llaisys::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());
    switch (attn_val->deviceType()) {
    case LLAISYS_DEVICE_CPU:
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                   attn_val->dtype(), S, nhead, T, nkvhead, d, dv, scale);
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
