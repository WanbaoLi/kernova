#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace kernova {

// 二维矩阵按行求 max：out[row] = max(in[row][0..cols))
// 纯 CUDA 接口（raw pointer，不依赖 PyTorch），未来的 C++ 推理框架直接调用这一层。
void row_max_launch(const __half* input, __half* output, size_t rows, size_t cols,
                    cudaStream_t stream);

}  // namespace kernova
