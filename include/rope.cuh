#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace kernova {

// RoPE：对 Q/K 应用旋转位置编码（支持 GQA）。
// 输入 [seq_len, num_heads, head_dim] 连续存放，按 head_dim/2 做旋转，
// 位置从 pos 开始，theta 默认 Qwen3 的 1000000。
// PyTorch 参考：transformers 中 Qwen3 的 apply_rotary_pos_emb。
void rope_launch(const __half* input, __half* output, size_t seq_len, size_t num_heads,
                 size_t head_dim, size_t pos, float rope_theta, cudaStream_t stream);

}  // namespace kernova
