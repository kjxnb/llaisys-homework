#include "self_attention_cpu.hpp"
#include "../../../utils.hpp"
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>

template <typename T>
static inline float to_f32(const T &x) {
    return llaisys::utils::cast<float>(x);
}
template <typename T>
static inline T from_f32(float x) {
    return llaisys::utils::cast<T>(x);
}

template <typename T>
static void self_attention_(T *out,
                            const T *q,
                            const T *k,
                            const T *v,
                            size_t S, size_t nhead, size_t Tlen, size_t nkvhead,
                            size_t d, size_t dv,
                            float scale) {
    // GQA mapping
    if (nkvhead == 0) return;
    size_t group = nhead / nkvhead;
    // 简单防御：如果不整除，你可以先按最保守的做法取模
    bool divisible = (nhead % nkvhead == 0);

    // cache 对齐：q 对应 k/v 的最后 S 个位置
    // abs_pos = (Tlen - S) + t
    size_t base = (Tlen >= S) ? (Tlen - S) : 0;

    for (size_t t = 0; t < S; t++) {
        size_t abs_pos = base + t; // query 的绝对位置
        for (size_t h = 0; h < nhead; h++) {
            size_t kv_h = divisible ? (h / group) : (h % nkvhead);

            const T *q_vec = q + (t * nhead + h) * d;
            T *out_vec = out + (t * nhead + h) * dv;

            // ---------- pass 1: 求 max(logits)（只在允许的 j 范围）
            float max_logit = -std::numeric_limits<float>::infinity();

            size_t j_max = std::min(abs_pos, Tlen - 1);
            for (size_t j = 0; j <= j_max; j++) {
                const T *k_vec = k + (j * nkvhead + kv_h) * d;

                float dot = 0.0f;
                for (size_t p = 0; p < d; p++) {
                    dot += to_f32(q_vec[p]) * to_f32(k_vec[p]);
                }
                float logit = dot * scale;
                if (logit > max_logit) max_logit = logit;
            }

            // ---------- pass 2: 求 sumexp，并累加 numerator（softmax * V）
            // out_acc 用 float 累加更稳定
            std::vector<float> out_acc(dv, 0.0f);
            float denom = 0.0f;

            for (size_t j = 0; j <= j_max; j++) {
                const T *k_vec = k + (j * nkvhead + kv_h) * d;
                const T *v_vec = v + (j * nkvhead + kv_h) * dv;

                float dot = 0.0f;
                for (size_t p = 0; p < d; p++) {
                    dot += to_f32(q_vec[p]) * to_f32(k_vec[p]);
                }
                float logit = dot * scale;
                float w = std::exp(logit - max_logit); // 数值稳定 softmax
                denom += w;

                for (size_t p = 0; p < dv; p++) {
                    out_acc[p] += w * to_f32(v_vec[p]);
                }
            }

            float inv = (denom == 0.0f) ? 0.0f : (1.0f / denom);
            for (size_t p = 0; p < dv; p++) {
                out_vec[p] = from_f32<T>(out_acc[p] * inv);
            }
        }
    }
}

namespace llaisys::ops::cpu {

void self_attention(std::byte *out_,
                    const std::byte *q_,
                    const std::byte *k_,
                    const std::byte *v_,
                    llaisysDataType_t dtype,
                    size_t S, size_t nhead, size_t T, size_t nkvhead,
                    size_t d, size_t dv,
                    float scale) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return self_attention_(reinterpret_cast<float *>(out_),
                               reinterpret_cast<const float *>(q_),
                               reinterpret_cast<const float *>(k_),
                               reinterpret_cast<const float *>(v_),
                               S, nhead, T, nkvhead, d, dv, scale);
    case LLAISYS_DTYPE_F16:
        return self_attention_(reinterpret_cast<llaisys::fp16_t *>(out_),
                               reinterpret_cast<const llaisys::fp16_t *>(q_),
                               reinterpret_cast<const llaisys::fp16_t *>(k_),
                               reinterpret_cast<const llaisys::fp16_t *>(v_),
                               S, nhead, T, nkvhead, d, dv, scale);
    case LLAISYS_DTYPE_BF16:
        return self_attention_(reinterpret_cast<llaisys::bf16_t *>(out_),
                               reinterpret_cast<const llaisys::bf16_t *>(q_),
                               reinterpret_cast<const llaisys::bf16_t *>(k_),
                               reinterpret_cast<const llaisys::bf16_t *>(v_),
                               S, nhead, T, nkvhead, d, dv, scale);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu