// TODO: 封装 cuBLAS 的矩阵乘（gemm_launch）。
// 先调 cublasGemmEx 保证正确性，后续自己写 GEMM kernel 学习。
#include <cublas_v2.h>

#include "gemm.cuh"
