# 架构设计

## 形态：Python 前端 + C++/CUDA 核心（pybind11 绑定）

不用纯 C++/CUDA，理由：

1. **学习路径友好**：先写 kernel，用 PyTorch 逐算子对照，错了立刻定位；
2. **行业同构**：vLLM / SGLang / TensorRT-LLM 都是「C++/CUDA 算子 + Python 前端」；
3. **工程可行**：tokenizer、权重加载(safetensors)、采样用 Python 生态最省力，
   精力集中在真正值得学的 CUDA kernel 上。

## 分层（从上到下）

```
Python 前端（kernova/，所有 .py 平铺）
  ├─ tokenizer / weights / config    # 输入准备：分词、加载权重
  ├─ model / engine / sampler        # 组装 forward、生成循环、采样
  ├─ ops.py                          # 所有 kernel 的 Python 封装
  └─ test_*.py                       # 每个算子的 PyTorch 对照测试
        │  pybind11
C++/CUDA 核心（src/ + include/）
  ├─ src/*.cu                        # ★ 所有 CUDA kernel（学习重点）
  ├─ src/*_binding.cpp               # PyTorch 绑定
  └─ core/（后期）                    # Tensor/Allocator/Engine，模型执行下沉到 C++
```

## 演进路线

1. **阶段一**：Python 组装 forward，逐个 kernel 用 C++/CUDA 实现 + PyTorch 对照；
2. **阶段二**：KV cache、prefill / decode 分离；
3. **阶段三**：模型执行下沉到 C++ engine（`core/`），Python 只做前端；
4. **阶段四**：量化（FP8 / INT8）、flash attention、CUDA graph 等优化。
