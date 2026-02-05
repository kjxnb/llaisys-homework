#include "argmax_cpu.hpp"

#include "../../../utils.hpp"

#include <cmath>

template <typename T>
void argmax_(int64_t *out_idx, T *out_val, const T *vals, size_t numel) {
    // 假设 numel > 0（测试一般也是这样）
    int64_t best_i = 0;

    // 用 float 做比较（对 fp16/bf16 更稳定、更统一）
    float best_v = llaisys::utils::cast<float>(vals[0]);

    for (size_t i = 1; i < numel; i++) {
        float v = llaisys::utils::cast<float>(vals[i]);
        if (v > best_v) {
            best_v = v;
            best_i = static_cast<int64_t>(i);
        }
    }

    out_idx[0] = best_i;
    out_val[0] = llaisys::utils::cast<T>(best_v);
}

namespace llaisys::ops::cpu {

void argmax(std::byte *max_idx,
            std::byte *max_val,
            const std::byte *vals,
            llaisysDataType_t val_type,
            size_t numel) {
    auto *out_idx = reinterpret_cast<int64_t *>(max_idx);

    switch (val_type) {
    case LLAISYS_DTYPE_F32:
        return argmax_(out_idx,
                       reinterpret_cast<float *>(max_val),
                       reinterpret_cast<const float *>(vals),
                       numel);
    case LLAISYS_DTYPE_BF16:
        return argmax_(out_idx,
                       reinterpret_cast<llaisys::bf16_t *>(max_val),
                       reinterpret_cast<const llaisys::bf16_t *>(vals),
                       numel);
    case LLAISYS_DTYPE_F16:
        return argmax_(out_idx,
                       reinterpret_cast<llaisys::fp16_t *>(max_val),
                       reinterpret_cast<const llaisys::fp16_t *>(vals),
                       numel);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(val_type);
    }
}
} // namespace llaisys::ops::cpu