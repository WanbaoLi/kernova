#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace kernova {

// SwiGLU 的逐元素部分：out = gate * silu(up)
// 配合 gemm 组成完整 MLP：
//   gate = x @ W_gate, up = x @ W_up, y = (gate * silu(up)) @ W_down
// PyTorch 等价：torch.nn.functional.silu(up) * gate
void swiglu_launch(const __half* gate, const __half* up, __half* output, size_t n,
                   cudaStream_t stream);

}  // namespace kernova
