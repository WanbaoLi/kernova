#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace kernova {

// 逐元素算子：残差连接、gate 乘法、激活等基础操作。
// PyTorch 等价：a + b；torch.nn.functional.silu(x)；a * b

// out = a + b
void elementwise_add_launch(const __half* a, const __half* b, __half* output, size_t n,
                            cudaStream_t stream);

// out = a * b
void elementwise_mul_launch(const __half* a, const __half* b, __half* output, size_t n,
                            cudaStream_t stream);

// out = silu(x) = x * sigmoid(x)
void silu_launch(const __half* input, __half* output, size_t n, cudaStream_t stream);

}  // namespace kernova
