#include "embedding_cpu.hpp"

#include "../../../utils.hpp"
#include <cstring>

namespace llaisys::ops::cpu {

void embedding(std::byte *out,
               const int64_t *index,
               const std::byte *weight,
               llaisysDataType_t dtype,
               size_t N, size_t D, size_t V) {
    const size_t elem_size = llaisys::utils::dsize(dtype);
    const size_t row_bytes = D * elem_size;

    // 目前只支持项目常用的几种 dtype（和 add 保持一致）
    switch (dtype) {
    case LLAISYS_DTYPE_F32:
    case LLAISYS_DTYPE_F16:
    case LLAISYS_DTYPE_BF16:
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }

    for (size_t i = 0; i < N; i++) {
        int64_t idx = index[i];
        ASSERT(idx >= 0 && static_cast<size_t>(idx) < V, "Embedding: index out of range.");
        const std::byte *src_row = weight + static_cast<size_t>(idx) * row_bytes;
        std::byte *dst_row = out + i * row_bytes;
        std::memcpy(dst_row, src_row, row_bytes);
    }
}

} // namespace llaisys::ops::cpu