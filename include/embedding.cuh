#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace kernova {

// Token embedding：out[i] = weight[token_ids[i]]
// weight 形状 [vocab_size, hidden_size]；token_ids 长度 = num_tokens。
// 后期支持量化权重（INT8 / FP8）。
// PyTorch 等价：weight[token_ids]
void embedding_launch(const __half* weight, const int* token_ids, __half* output, size_t num_tokens,
                      size_t hidden_size, cudaStream_t stream);

}  // namespace kernova
