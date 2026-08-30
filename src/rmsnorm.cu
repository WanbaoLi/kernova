#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "rmsnorm.cuh"

namespace kernova {
namespace {
constexpr int kThreadsPerBlock = 256;

// 每个 block 处理一行（blockIdx.x = 行号）。
__global__ void rmsnorm_kernel(const __half* __restrict__ input, const __half* __restrict__ weight,
                               __half* __restrict__ output, size_t cols, float eps) {
    const size_t row = blockIdx.x;
    const __half* __restrict__ in_row = input + row * cols;
    __half* __restrict__ out_row = output + row * cols;

    __shared__ float
        ssum[kThreadsPerBlock];  // 每线程的局部平方和（用 float，避免 fp16 累加丢精度）
    __shared__ float s_rstd;  // 归约后的行 rstd，广播给所有线程用

    // ---- 第 1 步：每线程跨步累加自己负责元素的 x^2 ----
    float partial_sum = 0;
    for (size_t i = threadIdx.x; i < cols; i += blockDim.x) {
        partial_sum += __half2float(in_row[i]) * __half2float(in_row[i]);
    }
    ssum[threadIdx.x] = partial_sum;
    __syncthreads();  // 保证 ssum 全部写完后才能开始归约

    // ---- 第 2 步：共享内存树形归约求和 ----
    for (size_t stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) ssum[threadIdx.x] += ssum[threadIdx.x + stride];
        __syncthreads();
    }

    // ---- 第 3 步：算 rstd 并广播 ----
    if (threadIdx.x == 0) s_rstd = 1.0f / (sqrtf(ssum[0] / cols) + eps);
    __syncthreads();
    for (size_t i = threadIdx.x; i < cols; i += blockDim.x) {
        out_row[i] = __float2half(__half2float(in_row[i]) * s_rstd * __half2float(weight[i]));
    }
}

}  // namespace

void rmsnorm_launch(const __half* input, const __half* weight, __half* output, size_t rows,
                    size_t cols, float eps, cudaStream_t stream) {
    rmsnorm_kernel<<<static_cast<unsigned>(rows), kThreadsPerBlock, 0, stream>>>(input, weight,
                                                                                 output, cols, eps);
}

}  // namespace kernova
