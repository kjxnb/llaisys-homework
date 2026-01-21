#include "swiglu_cpu.hpp"
#include "../../../utils.hpp"
#include <cmath>
#include <algorithm>

template <typename T>
static inline float to_f32(const T &x) {
    return llaisys::utils::cast<float>(x);
}
template <typename T>
static inline T from_f32(float x) {
    return llaisys::utils::cast<T>(x);
}

template <typename T>
static inline float sigmoid_f32(float x) {
    // 稳定一点的写法：避免 exp 溢出
    if (x >= 0.0f) {
        float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = std::exp(x);
        return z / (1.0f + z);
    }
}

template <typename T>
static void swiglu_(T *out, const T *gate, const T *up, size_t numel) {
    for (size_t i = 0; i < numel; i++) {
        float g = to_f32(gate[i]);
        float u = to_f32(up[i]);
        float s = sigmoid_f32<T>(g);
        // 任务-2.7 的定义：out = up * (gate / (1 + exp(-gate))) = up * gate * sigmoid(gate)
        // 这里用 float32 做中间计算，再 cast 回目标 dtype，能在 f16/bf16 下和 PyTorch 更一致。
        out[i] = from_f32<T>(u * g * s);
    }
}

namespace llaisys::ops::cpu {

void swiglu(std::byte *out_,
            const std::byte *gate_,
            const std::byte *up_,
            llaisysDataType_t dtype,
            size_t numel) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return swiglu_(reinterpret_cast<float *>(out_),
                       reinterpret_cast<const float *>(gate_),
                       reinterpret_cast<const float *>(up_),
                       numel);
    case LLAISYS_DTYPE_F16:
        return swiglu_(reinterpret_cast<llaisys::fp16_t *>(out_),
                       reinterpret_cast<const llaisys::fp16_t *>(gate_),
                       reinterpret_cast<const llaisys::fp16_t *>(up_),
                       numel);
    case LLAISYS_DTYPE_BF16:
        return swiglu_(reinterpret_cast<llaisys::bf16_t *>(out_),
                       reinterpret_cast<const llaisys::bf16_t *>(gate_),
                       reinterpret_cast<const llaisys::bf16_t *>(up_),
                       numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu
