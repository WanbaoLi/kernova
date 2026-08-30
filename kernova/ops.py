"""算子 Python 封装 + CUDA JIT 编译统一入口。

每个算子对应两个源文件：
- src/<op>.cu            kernel 实现
- src/<op>_binding.cpp   PyTorch 绑定
"""

from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_ROOT = Path(__file__).resolve().parent.parent
_cache = {}


def _load_op(name: str):
    """编译并缓存算子 `name`，返回其 Python 模块。"""
    if name not in _cache:
        _cache[name] = load(
            name=f"kernova_{name}",
            sources=[
                str(_ROOT / "src" / f"{name}.cu"),
                str(_ROOT / "src" / f"{name}_binding.cpp"),
            ],
            extra_include_paths=[str(_ROOT / "include")],
            extra_cuda_cflags=["-O3"],
            verbose=False,
        )
    return _cache[name]


# ===================== 已实现算子 =====================


def row_max(x: torch.Tensor) -> torch.Tensor:
    """按行求 max：[rows, cols] fp16 → [rows] fp16（对照 torch.max）。"""
    assert x.is_cuda and x.dtype == torch.half and x.dim() == 2
    return _load_op("row_max").row_max(x)


# ===================== 待实现算子（TODO） =====================


def rmsnorm(x, weight, eps: float):
    raise NotImplementedError("TODO: 实现 rmsnorm")


def softmax(x):
    raise NotImplementedError("TODO: 实现 softmax")


def rope(x, pos, rope_theta):
    raise NotImplementedError("TODO: 实现 rope")


def swiglu(gate, up):
    raise NotImplementedError("TODO: 实现 swiglu")


def embedding(weight, token_ids):
    raise NotImplementedError("TODO: 实现 embedding")


def gemm(a, b):
    raise NotImplementedError("TODO: 封装 cuBLAS gemm")


def greedy_sample(logits):
    raise NotImplementedError("TODO: 实现 greedy 采样")


def attention(q, k, v):
    raise NotImplementedError("TODO: 实现 attention")


def add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """逐元素加法：a + b（fp16）。"""
    assert a.is_cuda and b.is_cuda and a.dtype == torch.half and b.dtype == torch.half
    return _load_op("elementwise").add(a, b)


def mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """逐元素乘法：a * b（fp16）。"""
    assert a.is_cuda and b.is_cuda and a.dtype == torch.half and b.dtype == torch.half
    return _load_op("elementwise").mul(a, b)


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU 激活：x * sigmoid(x)（fp16）。"""
    assert x.is_cuda and x.dtype == torch.half
    return _load_op("elementwise").silu(x)
