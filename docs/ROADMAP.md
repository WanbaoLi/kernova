# 学习路线图（Roadmap）

目标：从零实现一个能跑 Qwen3-0.6B 的 LLM 推理框架，理解每个环节的细节与性能优化，
并把学习过程整理成开源教程（本仓库即教程）。

## 阶段 0：骨架（当前）

- [x] 项目骨架：CMake + Ninja、PyTorch JIT 对照流程
- [x] 参考算子 `row_max`（模板：声明 / 实现 / 绑定 / Python 封装 / 测试）

## 阶段 1：单算子（每个都对照 PyTorch）

- [ ] `rmsnorm`     —— RMSNorm
- [ ] `elementwise` —— add / mul / silu
- [ ] `embedding`   —— token embedding
- [ ] `softmax`     —— safe softmax → online softmax
- [ ] `rope`        —— 旋转位置编码
- [ ] `swiglu`      —— SwiGLU 激活
- [ ] `gemm`        —— 矩阵乘（先 cuBLAS，后手写 GEMM）
- [ ] `sampling`    —— greedy → top-k → top-p

## 阶段 2：拼出完整 forward

- [ ] 权重加载（safetensors）
- [ ] Qwen3 模型结构（RMSNorm + GQA attention + QK-norm + SwiGLU MLP）
- [ ] `attention`（naive → flash attention）
- [ ] 生成循环（prefill / decode）

## 阶段 3：正确性与优化

- [ ] KV cache
- [ ] 量化（W8A8 / FP8）
- [ ] CUDA graph、算子融合

## 每个算子的学习笔记（写到 `docs/notes/`）

1. 算子数学定义 + PyTorch 等价写法
2. naive CUDA 实现 → 正确性对照
3. 性能分析（ncu）
4. 优化过程记录（每次优化前后耗时对比）

模板见 `docs/notes/_template.md`。
