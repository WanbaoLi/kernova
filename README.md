# kernova

一个从零实现的 LLM 推理框架（支持 Qwen3-0.6B），目标是：学习 CUDA kernel 与推理全流程、
积累 AI Infra 经验，并把开发过程整理成开源教程。

- 形态：**Python 前端 + C++/CUDA 核心**（pybind11 绑定），与 vLLM / SGLang / TensorRT-LLM 同构。
- 学习方法：每个算子先实现 CUDA kernel，再和 PyTorch 逐算子对照验证正确性。
- 架构与路线：见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)、[docs/ROADMAP.md](docs/ROADMAP.md)。

## 目录结构（在哪里写什么）

| 目录 | 作用 | 你在这里写 |
|------|------|-----------|
| `include/` | 所有 `.cuh` 算子声明 | **写 CUDA 接口** |
| `src/` | 所有 `.cu`（kernel 实现）+ `*_binding.cpp`（PyTorch 绑定） | **写 CUDA 实现 + 绑定** |
| `kernova/` | 所有 `.py`（算子封装 `ops.py`、模型 `model.py` 等、测试 `test_*.py`） | **写 Python** |
| `docs/` | 学习笔记 / 教程 | 记录学习过程 |

## 构建（C++ 侧，可选，验证 kernel 能编译）

```bash
cmake -S . -B build -G Ninja
cmake --build build
```

## 测试（Python 侧，主要验证手段）

```bash
cd /home/lwb/kernova
python -m kernova.test_row_max
```

> 首次运行会 JIT 编译 CUDA（几十秒），之后有缓存会快很多。
> 若 JIT 报架构错误：`export TORCH_CUDA_ARCH_LIST=12.0` 再跑。

## 新增一个算子的流程

1. `include/<op>.cuh` 写声明，`src/<op>.cu` 写 kernel + 启动函数；
2. `src/<op>_binding.cpp` 写 PyTorch 绑定；
3. `kernova/ops.py` 里加一个 `def <op>(...)` 封装；
4. `kernova/test_<op>.py` 写对照 `torch` 实现的测试。

## 算子清单（Qwen3 所需）

| 算子 | 状态 | 说明 |
|------|------|------|
| `row_max` | ✅ 完成（参考模板） | 按行求 max |
| `rmsnorm` | ⬜ 待实现 | RMSNorm |
| `elementwise` | ✅ 完成 | add / mul / silu |
| `embedding` | ⬜ 待实现 | token embedding |
| `softmax` | ⬜ 待实现 | safe → online softmax |
| `rope` | ⬜ 待实现 | 旋转位置编码 |
| `swiglu` | ⬜ 待实现 | SwiGLU 激活 |
| `gemm` | ⬜ 待实现 | 矩阵乘（先 cuBLAS） |
| `sampling` | ⬜ 待实现 | greedy / top-k / top-p |
| `attention` | ⬜ 待实现 | GQA（naive → flash） |

## 代码规范

- **C++/CUDA**：Google 风格（`.clang-format` 自动格式化）；类型 `PascalCase`，函数/变量 `snake_case`，常量 `kPascalCase`，宏 `UPPER_SNAKE`，命名空间 `kernova`。
- **Python**：PEP 8（black + ruff），函数/变量 `snake_case`，类 `PascalCase`。
