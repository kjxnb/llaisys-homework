#include "tensor.hpp"

#include "../utils.hpp"

#include <cstring>
#include <numeric>
#include <sstream>

namespace llaisys {

Tensor::Tensor(TensorMeta meta, core::storage_t storage, size_t offset)
    : _meta(std::move(meta)), _storage(std::move(storage)), _offset(offset) {}

tensor_t Tensor::create(const std::vector<size_t> &shape,
                        llaisysDataType_t dtype,
                        llaisysDeviceType_t device_type,
                        int device) {
    size_t ndim_ = shape.size();
    std::vector<ptrdiff_t> strides(ndim_);
    size_t stride = 1;
    for (size_t i = 1; i <= ndim_; i++) {
        strides[ndim_ - i] = stride;
        stride *= shape[ndim_ - i];
    }
    TensorMeta meta{dtype, shape, strides};
    size_t total_elems = stride;
    size_t dtype_size = utils::dsize(dtype);

    if (device_type == LLAISYS_DEVICE_CPU && core::context().runtime().deviceType() != LLAISYS_DEVICE_CPU) {
        auto storage = core::context().runtime().allocateHostStorage(total_elems * dtype_size);
        return std::shared_ptr<Tensor>(new Tensor(meta, storage));
    } else {
        core::context().setDevice(device_type, device);
        auto storage = core::context().runtime().allocateDeviceStorage(total_elems * dtype_size);
        return std::shared_ptr<Tensor>(new Tensor(meta, storage));
    }
}

std::byte *Tensor::data() {
    return _storage->memory() + _offset;
}

const std::byte *Tensor::data() const {
    return _storage->memory() + _offset;
}

size_t Tensor::ndim() const {
    return _meta.shape.size();
}

const std::vector<size_t> &Tensor::shape() const {
    return _meta.shape;
}

const std::vector<ptrdiff_t> &Tensor::strides() const {
    return _meta.strides;
}

llaisysDataType_t Tensor::dtype() const {
    return _meta.dtype;
}

llaisysDeviceType_t Tensor::deviceType() const {
    return _storage->deviceType();
}

int Tensor::deviceId() const {
    return _storage->deviceId();
}

size_t Tensor::numel() const {
    return std::accumulate(_meta.shape.begin(), _meta.shape.end(), size_t(1), std::multiplies<size_t>());
}

size_t Tensor::elementSize() const {
    return utils::dsize(_meta.dtype);
}

std::string Tensor::info() const {
    std::stringstream ss;

    ss << "Tensor: "
       << "shape[ ";
    for (auto s : this->shape()) {
        ss << s << " ";
    }
    ss << "] strides[ ";
    for (auto s : this->strides()) {
        ss << s << " ";
    }
    ss << "] dtype=" << this->dtype();

    return ss.str();
}

template <typename T>
void print_data(const T *data, const std::vector<size_t> &shape, const std::vector<ptrdiff_t> &strides, size_t dim) {
    if (dim == shape.size() - 1) {
        for (size_t i = 0; i < shape[dim]; i++) {
            if constexpr (std::is_same_v<T, bf16_t> || std::is_same_v<T, fp16_t>) {
                std::cout << utils::cast<float>(data[i * strides[dim]]) << " ";
            } else {
                std::cout << data[i * strides[dim]] << " ";
            }
        }
        std::cout << std::endl;
    } else if (dim < shape.size() - 1) {
        for (size_t i = 0; i < shape[dim]; i++) {
            print_data(data + i * strides[dim], shape, strides, dim + 1);
        }
    }
}

void debug_print(const std::byte *data, const std::vector<size_t> &shape, const std::vector<ptrdiff_t> &strides, llaisysDataType_t dtype) {
    switch (dtype) {
    case LLAISYS_DTYPE_BYTE:
        return print_data(reinterpret_cast<const char *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_BOOL:
        return print_data(reinterpret_cast<const bool *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I8:
        return print_data(reinterpret_cast<const int8_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I16:
        return print_data(reinterpret_cast<const int16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I32:
        return print_data(reinterpret_cast<const int32_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_I64:
        return print_data(reinterpret_cast<const int64_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U8:
        return print_data(reinterpret_cast<const uint8_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U16:
        return print_data(reinterpret_cast<const uint16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U32:
        return print_data(reinterpret_cast<const uint32_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_U64:
        return print_data(reinterpret_cast<const uint64_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F16:
        return print_data(reinterpret_cast<const fp16_t *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F32:
        return print_data(reinterpret_cast<const float *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_F64:
        return print_data(reinterpret_cast<const double *>(data), shape, strides, 0);
    case LLAISYS_DTYPE_BF16:
        return print_data(reinterpret_cast<const bf16_t *>(data), shape, strides, 0);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

void Tensor::debug() const {
    core::context().setDevice(this->deviceType(), this->deviceId());
    core::context().runtime().api()->device_synchronize();
    std::cout << this->info() << std::endl;
    if (this->deviceType() == LLAISYS_DEVICE_CPU) {
        debug_print(this->data(), this->shape(), this->strides(), this->dtype());
    } else {
        auto tmp_tensor = create({this->_storage->size()}, this->dtype());
        core::context().runtime().api()->memcpy_sync(
            tmp_tensor->data(),
            this->data(),
            this->numel() * this->elementSize(),
            LLAISYS_MEMCPY_D2H);
        debug_print(tmp_tensor->data(), this->shape(), this->strides(), this->dtype());
    }
}

bool Tensor::isContiguous() const {
<<<<<<< HEAD
    TO_BE_IMPLEMENTED();
=======
    const auto &shp = _meta.shape;
    const auto &st  = _meta.strides;

    // 维度不一致属于 meta 异常
    if (shp.size() != st.size()) return false;
    // 0-d tensor（标量）通常视为 contiguous
    if (shp.empty()) return true;

    // expected 是“当前维度应该有的元素步长”
    ptrdiff_t expected = 1;

    // 从最后一维往前检查
    for (int i = (int)shp.size() - 1; i >= 0; --i) {
        if (shp[i] == 1) {
            // 这一维只有一个元素，stride 取什么都不影响连续性，放宽
            continue;
        }
        if (st[i] != expected) {
            return false;
        }
        expected *= (ptrdiff_t)shp[i];
    }
>>>>>>> 2901baa (init: upload code without model weights)
    return true;
}

tensor_t Tensor::permute(const std::vector<size_t> &order) const {
<<<<<<< HEAD
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

void Tensor::load(const void *src_) {
    TO_BE_IMPLEMENTED();
=======
    const size_t n = this->ndim();
    if (order.size() != n) {
        throw std::runtime_error("permute: order size mismatch");
    }

    // 检查 order 是否是 0..n-1 的一个排列
    std::vector<bool> used(n, false);
    for (size_t i = 0; i < n; ++i) {
        if (order[i] >= n) {
            throw std::runtime_error("permute: index out of range");
        }
        if (used[order[i]]) {
            throw std::runtime_error("permute: duplicate index in order");
        }
        used[order[i]] = true;
    }

    // 新 shape / strides：按照 order 重新排列
    std::vector<size_t> newShape(n);
    std::vector<ptrdiff_t> newStrides(n);
    for (size_t i = 0; i < n; ++i) {
        newShape[i] = _meta.shape[order[i]];
        newStrides[i] = _meta.strides[order[i]];
    }

    TensorMeta meta{this->dtype(), std::move(newShape), std::move(newStrides)};
    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset));
}

tensor_t Tensor::view(const std::vector<size_t> &newShape) const {
    // 1) 检查 numel 一致
    size_t newNumel = std::accumulate(
        newShape.begin(), newShape.end(),
        size_t(1), std::multiplies<size_t>());

    if (newNumel != this->numel()) {
        throw std::runtime_error("view: numel mismatch");
    }

    // 2) 检查布局兼容：本作业里要求原 tensor 必须连续
    if (!this->isContiguous()) {
        throw std::runtime_error("view: tensor is not contiguous");
    }

    // 3) 计算新 shape 对应的 contiguous strides（注意：stride 单位是“元素”）
    std::vector<ptrdiff_t> newStrides(newShape.size());
    ptrdiff_t stride = 1;
    for (size_t i = 1; i <= newShape.size(); ++i) {
        newStrides[newShape.size() - i] = stride;
        stride *= static_cast<ptrdiff_t>(newShape[newShape.size() - i]);
    }

    // 4) 共享同一块 storage + 保留 offset，只改 meta
    TensorMeta meta{this->dtype(), newShape, newStrides};
    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, _offset));
}

tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    const size_t n = this->ndim();
    if (dim >= n) {
        throw std::runtime_error("slice: dim out of range");
    }
    if (start > end) {
        throw std::runtime_error("slice: start > end");
    }
    if (end > _meta.shape[dim]) {
        throw std::runtime_error("slice: end out of range");
    }

    // 新 shape：只改变被切的那一维长度
    TensorMeta meta = _meta;               // 复制原 meta（shape/strides）
    meta.shape[dim] = end - start;         // 切片后的长度

    // 新 offset：沿 dim 方向平移 start 个单位
    // 注意 strides 的单位是“元素”，offset 单位是“字节”
    size_t byteOffset = _offset + start * static_cast<size_t>(_meta.strides[dim]) * this->elementSize();

    return std::shared_ptr<Tensor>(new Tensor(std::move(meta), _storage, byteOffset));
}


void Tensor::load(const void *src_) {
    if (!src_) throw std::runtime_error("load: src is null");

    core::context().setDevice(this->deviceType(), this->deviceId());
    size_t bytes = this->numel() * this->elementSize();

    if (this->deviceType() == LLAISYS_DEVICE_CPU) {
        std::memcpy(this->data(), src_, bytes);
    } else {
        core::context().runtime().api()->memcpy_sync(
            this->data(),          // dst: device
            src_,                  // src: host
            bytes,
            LLAISYS_MEMCPY_H2D);
    }
>>>>>>> 2901baa (init: upload code without model weights)
}

tensor_t Tensor::contiguous() const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

tensor_t Tensor::reshape(const std::vector<size_t> &shape) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

tensor_t Tensor::to(llaisysDeviceType_t device_type, int device) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

} // namespace llaisys
