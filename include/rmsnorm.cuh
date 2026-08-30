#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace kernova {

// RMSNorm：y = x / sqrt(mean(x^2) + eps) * weight
// 每行独立归一化，weight 长度 = cols。
// PyTorch 等价：x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight
void rmsnorm_launch(const __half* input, const __half* weight, __half* output, size_t rows,
                    size_t cols, float eps, cudaStream_t stream);

}  // namespace kernova
