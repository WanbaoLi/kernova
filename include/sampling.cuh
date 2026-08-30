#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace kernova {

// 采样：从 logits [batch, vocab_size] 挑出 token id。
// 先实现 greedy（argmax），再逐步加 temperature / top-k / top-p。
// PyTorch 等价：torch.argmax(logits, dim=-1)
void greedy_sample_launch(const float* logits, int* output, size_t batch, size_t vocab_size,
                          cudaStream_t stream);

}  // namespace kernova
