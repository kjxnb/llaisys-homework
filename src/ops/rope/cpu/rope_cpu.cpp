#include "rope_cpu.hpp"

#include "../../../utils.hpp"
#include <cmath>

template <typename T>
static void rope_(T *out,
                  const T *in,
                  const int64_t *pos_ids,
                  size_t S, size_t H, size_t D,
                  float theta) {
    // D must be even
    const size_t half = D / 2;

    // 预计算 inv_freq[j] = 1 / theta^(2j/D)
    // 这样 phi = pos * inv_freq[j]
    // 这里使用 double 计算 sin/cos：在大 shape + 大 pos 的场景下能显著降低数值误差，保证与 Torch 的 allclose 容差对齐
    std::vector<double> inv_freq(half);
    for (size_t j = 0; j < half; j++) {
        double exponent = (2.0 * static_cast<double>(j)) / static_cast<double>(D);
        inv_freq[j] = std::pow(static_cast<double>(theta), -exponent);
    }

    // 遍历每个 token (i), 每个 head (h)
    // 每个向量长度 D，前 half 是 a，后 half 是 b
    for (size_t i = 0; i < S; i++) {
        double pos = static_cast<double>(pos_ids[i]); // p_i
        for (size_t h = 0; h < H; h++) {
            const T *x = in + (i * H + h) * D;
            T *y = out + (i * H + h) * D;

            for (size_t j = 0; j < half; j++) {
                double a = static_cast<double>(llaisys::utils::cast<float>(x[j]));
                double b = static_cast<double>(llaisys::utils::cast<float>(x[j + half]));

                double phi = pos * inv_freq[j];
                double c = std::cos(phi);
                double s = std::sin(phi);

                double ap = a * c - b * s;
                double bp = b * c + a * s;

                y[j] = llaisys::utils::cast<T>(static_cast<float>(ap));
                y[j + half] = llaisys::utils::cast<T>(static_cast<float>(bp));
            }
        }
    }
}

namespace llaisys::ops::cpu {

void rope(std::byte *out_,
          const std::byte *in_,
          const int64_t *pos_ids,
          llaisysDataType_t dtype,
          size_t S, size_t H, size_t D,
          float theta) {
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
        return rope_(reinterpret_cast<float *>(out_),
                     reinterpret_cast<const float *>(in_),
                     pos_ids, S, H, D, theta);
    case LLAISYS_DTYPE_F16:
        return rope_(reinterpret_cast<llaisys::fp16_t *>(out_),
                     reinterpret_cast<const llaisys::fp16_t *>(in_),
                     pos_ids, S, H, D, theta);
    case LLAISYS_DTYPE_BF16:
        return rope_(reinterpret_cast<llaisys::bf16_t *>(out_),
                     reinterpret_cast<const llaisys::bf16_t *>(in_),
                     pos_ids, S, H, D, theta);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

} // namespace llaisys::ops::cpu
