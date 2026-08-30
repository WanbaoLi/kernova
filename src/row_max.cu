#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "row_max.cuh"

namespace kernova {
namespace {

__device__ __forceinline__ __half half_neg_inf() { return __ushort_as_half(0xFC00); }

// 每个 block 归约一行（blockIdx.x = 行号）。block = 256 线程 = 8 个 warp。
// warp 内用 __shfl_down_sync 归约，跨 warp 只把 8 个结果过一次共享内存。
__global__ void row_max_kernel(const __half* __restrict__ input, __half* __restrict__ output,
                               size_t cols) {
    const size_t row = blockIdx.x;
    const __half* __restrict__ in_row = input + row * cols;

    constexpr int kThreadsPerWarp = 32;
    __shared__ __half warp_max[8];  // 256 / 32 = 8 个 warp，各 1 个结果
    const int lane = threadIdx.x & (kThreadsPerWarp - 1);
    const int warp = threadIdx.x >> 5;

    // 1) 每个线程跨步归约本行自己负责的一段
    __half val = half_neg_inf();
    for (size_t i = threadIdx.x; i < cols; i += blockDim.x) {
        val = __hmax(val, in_row[i]);
    }

    // 2) warp 内归约：shfl_down，零共享内存流量
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = __hmax(val, __shfl_down_sync(0xffffffffu, val, offset));
    }

    // 3) 每个 warp 的 lane0 把结果写进共享内存
    if (lane == 0) warp_max[warp] = val;
    __syncthreads();

    // 4) warp0 再把 8 个 warp 结果归约成 1 个
    if (warp == 0) {
        __half v = (lane < (blockDim.x >> 5)) ? warp_max[lane] : half_neg_inf();
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            v = __hmax(v, __shfl_down_sync(0xffffffffu, v, offset));
        }
        if (lane == 0) output[row] = v;
    }
}

}  // namespace

void row_max_launch(const __half* input, __half* output, size_t rows, size_t cols,
                    cudaStream_t stream) {
    constexpr int kThreadsPerBlock = 256;
    row_max_kernel<<<static_cast<unsigned>(rows), kThreadsPerBlock, 0, stream>>>(input, output,
                                                                                 cols);
}

}  // namespace kernova
