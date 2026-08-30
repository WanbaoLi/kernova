#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace kernova {

// 矩阵乘 C = A @ B：A [m, k]，B [k, n]，C [m, n]。
// 先封装 cuBLAS 保证正确性（后续自己写 GEMM kernel 学习）。
// PyTorch 等价：a @ b
void gemm_launch(cublasHandle_t handle, const __half* a, const __half* b, __half* c, int m, int n,
                 int k, cudaStream_t stream);

}  // namespace kernova
