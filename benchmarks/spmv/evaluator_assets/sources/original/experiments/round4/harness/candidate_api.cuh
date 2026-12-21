#pragma once
#include "../../../src/matrix_market.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Optional utilities for generated headers. No hidden work is performed by execute.
namespace round4_api {
inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
template<class T> class Buffer {
public:
    T* data = nullptr;
    size_t size = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept : data(other.data), size(other.size) {
        other.data = nullptr; other.size = 0;
    }
    Buffer& operator=(Buffer&& other) noexcept {
        if (this != &other) {
            if (data) cudaFree(data);
            data = other.data; size = other.size;
            other.data = nullptr; other.size = 0;
        }
        return *this;
    }
    ~Buffer() { if (data) cudaFree(data); }
    void upload(const std::vector<T>& host, cudaStream_t stream) {
        if (data || size) throw std::logic_error("Buffer already allocated");
        if (host.size() > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::overflow_error("Buffer size overflow");
        size = host.size();
        if (size) {
            check(cudaMalloc(reinterpret_cast<void**>(&data), size * sizeof(T)), "allocate");
            check(cudaMemcpyAsync(data, host.data(), size * sizeof(T),
                                  cudaMemcpyHostToDevice, stream), "upload");
        }
    }
};
}  // namespace round4_api
