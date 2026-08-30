#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace kernova {

// softmax：沿最后一维（每行 cols 个元素）。
// 先实现 safe softmax（减 max 防溢出），再升级 online softmax（配合 attention）。
// PyTorch 等价：torch.softmax(x, dim=-1)
void softmax_launch(const __half* input, __half* output, size_t rows, size_t cols,
                    cudaStream_t stream);

}  // namespace kernova
