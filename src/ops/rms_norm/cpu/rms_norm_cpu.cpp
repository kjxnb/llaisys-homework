#include "rms_norm_cpu.hpp"

#include "../../../utils.hpp"
#include <cmath>
#include <type_traits>

template <typename T>
static void rms_norm_(T *out,
                      const T *in,
                      const T *w,
                      size_t N, size_t D,
                      float eps) {
    for (size_t i = 0; i < N; i++) {
        const T *row = in + i * D;
        T *out_row = out + i * D;

        // 1) mean(x^2)
        float mean_sq = 0.0f;
        for (size_t j = 0; j < D; j++) {
            float x = llaisys::utils::cast<float>(row[j]);
            mean_sq += x * x;
        }
        mean_sq /= static_cast<float>(D);

        // 2) inv_rms = 1 / sqrt(mean_sq + eps)
        float inv_rms = 1.0f / std::sqrt(mean_sq + eps);

        // 3) y = x * inv_rms * w
        for (size_t j = 0; j < D; j++) {
            float x = llaisys::utils::cast<float>(row[j]);
            float ww = llaisys::utils::cast<float>(w[j]);
            out_row[j] = llaisys::utils::cast<T>(x * inv_rms * ww);
        }
    }
}

namespace llaisys::ops::cpu {

void rms_norm(std::byte *out_,
              const std::byte *in_,
              const std::byte *weight_,
              llaisysDataType_t dtype,
              size_t N, size_t D,
              float eps) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rms_norm_(reinterpret_cast<float *>(out_),
                         reinterpret_cast<const float *>(in_),
                         reinterpret_cast<const float *>(weight_),
                         N, D, eps);
    case LLAISYS_DTYPE_F16:
        return rms_norm_(reinterpret_cast<llaisys::fp16_t *>(out_),
                         reinterpret_cast<const llaisys::fp16_t *>(in_),
                         reinterpret_cast<const llaisys::fp16_t *>(weight_),
                         N, D, eps);
    case LLAISYS_DTYPE_BF16:
        return rms_norm_(reinterpret_cast<llaisys::bf16_t *>(out_),
                         reinterpret_cast<const llaisys::bf16_t *>(in_),
                         reinterpret_cast<const llaisys::bf16_t *>(weight_),
                         N, D, eps);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu