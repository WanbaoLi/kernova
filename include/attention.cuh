#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace kernova {

// 多头注意力（GQA，Qwen3 还有 QK-norm：Q/K 先过 RMSNorm 再点乘）。
//
// 流程：QK^T → scale → softmax → V
// 骨架阶段先写 naive 实现（每个 token 一个 block），后续替换为 flash attention。
//
// 签名待定（依赖 Q/K/V 的布局与 KV cache 设计），实现前先在这里定接口。
//
// 参考 PyTorch 等价：
//   scores = q @ k.transpose(-2, -1) * scale
//   probs = softmax(scores, dim=-1)
//   out = probs @ v

}  // namespace kernova
