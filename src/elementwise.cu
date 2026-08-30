#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "elementwise.cuh"

namespace kernova {
namespace {

// ===== 核心思想：一个线程处理一个元素（grid-stride 循环）=====
// elementwise 是典型的 memory-bound 算子：几乎没计算，瓶颈在显存带宽。
// 最基础写法：给每个元素分一个线程，并行读写。
template <typename Op>
__global__ void binary_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                              __half* __restrict__ out, size_t n, Op op) {
    // grid-stride：当 n > 总线程数时，每个线程循环处理多个元素
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        out[i] = op(a[i], b[i]);
    }
}

__global__ void silu_kernel(const __half* __restrict__ input, __half* __restrict__ output,
                            size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        // 用 fp32 算 silu（精度更高），最后转回 fp16
        const float x = __half2float(input[i]);
        output[i] = __float2half(x / (1.0f + expf(-x)));
    }
}

struct AddOp {
    __device__ __half operator()(__half a, __half b) const { return __hadd(a, b); }
};

struct MulOp {
    __device__ __half operator()(__half a, __half b) const { return __hmul(a, b); }
};

constexpr int kThreadsPerBlock = 256;

inline int num_blocks(size_t n) {
    return static_cast<int>((n + kThreadsPerBlock - 1) / kThreadsPerBlock);
}

}  // namespace

void elementwise_add_launch(const __half* a, const __half* b, __half* output, size_t n,
                            cudaStream_t stream) {
    binary_kernel<<<num_blocks(n), kThreadsPerBlock, 0, stream>>>(a, b, output, n, AddOp{});
}

void elementwise_mul_launch(const __half* a, const __half* b, __half* output, size_t n,
                            cudaStream_t stream) {
    binary_kernel<<<num_blocks(n), kThreadsPerBlock, 0, stream>>>(a, b, output, n, MulOp{});
}

void silu_launch(const __half* input, __half* output, size_t n, cudaStream_t stream) {
    silu_kernel<<<num_blocks(n), kThreadsPerBlock, 0, stream>>>(input, output, n);
}

}  // namespace kernova
