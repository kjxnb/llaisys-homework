#include "rearrange_cpu.hpp"
#include "../../../utils.hpp"
#include <cstring>   // std::memcpy
#include <functional> // std::multiplies
#include <vector>
#include <numeric>

namespace llaisys::ops::cpu {

static inline size_t numel_of(const std::vector<size_t> &shape) {
    return std::accumulate(shape.begin(), shape.end(), size_t(1), std::multiplies<size_t>());
}

// 把 linear 下标 -> 多维 index（row-major）
static inline void unravel_index(size_t linear,
                                 const std::vector<size_t> &shape,
                                 std::vector<size_t> &idx) {
    size_t ndim = shape.size();
    for (size_t d = 0; d < ndim; ++d) idx[d] = 0;
    for (size_t d = ndim; d-- > 0; ) {
        size_t s = shape[d];
        idx[d] = linear % s;
        linear /= s;
    }
}

void rearrange(std::byte *out,
               const std::byte *in,
               llaisysDataType_t dtype,
               const std::vector<size_t> &shape,
               const std::vector<ptrdiff_t> &in_strides) {
    size_t ndim = shape.size();
    size_t n = numel_of(shape);
    size_t esz = llaisys::utils::dsize(dtype);

    std::vector<size_t> idx(ndim);

    for (size_t linear = 0; linear < n; ++linear) {
        unravel_index(linear, shape, idx);

        // 计算输入的元素偏移（元素单位）
        ptrdiff_t off_in = 0;
        for (size_t d = 0; d < ndim; ++d) {
            off_in += static_cast<ptrdiff_t>(idx[d]) * in_strides[d];
        }

        // copy one element (esz bytes)
        std::memcpy(out + linear * esz, in + static_cast<size_t>(off_in) * esz, esz);
    }
}

} // namespace llaisys::ops::cpu
