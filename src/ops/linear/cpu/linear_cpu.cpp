#include "linear_cpu.hpp"

#include "../../../utils.hpp"
#include <type_traits>

template <typename T>
static void linear_(T *out,
                    const T *in,
                    const T *weight,
                    const T *bias,
                    size_t N, size_t K, size_t M) {
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < M; j++) {
            float acc = 0.0f;
            // weight 是 [M, K]，第 j 行就是 weight[j*K + k]
            for (size_t k = 0; k < K; k++) {
                float a = llaisys::utils::cast<float>(in[i * K + k]);
                float w = llaisys::utils::cast<float>(weight[j * K + k]);
                acc += a * w;
            }
            if (bias) {
                acc += llaisys::utils::cast<float>(bias[j]);
            }
            out[i * M + j] = llaisys::utils::cast<T>(acc);
        }
    }
}

namespace llaisys::ops::cpu {

void linear(std::byte *out_,
            const std::byte *in_,
            const std::byte *weight_,
            const std::byte *bias_,
            llaisysDataType_t dtype,
            size_t N, size_t K, size_t M) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return linear_(reinterpret_cast<float *>(out_),
                       reinterpret_cast<const float *>(in_),
                       reinterpret_cast<const float *>(weight_),
                       bias_ ? reinterpret_cast<const float *>(bias_) : nullptr,
                       N, K, M);
    case LLAISYS_DTYPE_F16:
        return linear_(reinterpret_cast<llaisys::fp16_t *>(out_),
                       reinterpret_cast<const llaisys::fp16_t *>(in_),
                       reinterpret_cast<const llaisys::fp16_t *>(weight_),
                       bias_ ? reinterpret_cast<const llaisys::fp16_t *>(bias_) : nullptr,
                       N, K, M);
    case LLAISYS_DTYPE_BF16:
        return linear_(reinterpret_cast<llaisys::bf16_t *>(out_),
                       reinterpret_cast<const llaisys::bf16_t *>(in_),
                       reinterpret_cast<const llaisys::bf16_t *>(weight_),
                       bias_ ? reinterpret_cast<const llaisys::bf16_t *>(bias_) : nullptr,
                       N, K, M);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu