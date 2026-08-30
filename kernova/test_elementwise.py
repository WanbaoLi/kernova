"""elementwise 正确性对照：CUDA kernel vs PyTorch。"""

import torch
import torch.nn.functional as F

from kernova.ops import add, mul, silu


def _check(got: torch.Tensor, ref: torch.Tensor, name: str) -> None:
    # fp16 只有约 3 位有效数字，用相对宽松的容差
    assert torch.allclose(got, ref, rtol=1e-2, atol=1e-2), f"{name} 与 PyTorch 不一致"


def test_add_matches_torch():
    torch.manual_seed(0)
    a = torch.rand(1000, 1000, device="cuda", dtype=torch.half)
    b = torch.rand(1000, 1000, device="cuda", dtype=torch.half)
    _check(add(a, b), (a.float() + b.float()).half(), "add")


def test_mul_matches_torch():
    torch.manual_seed(1)
    a = torch.rand(1000, 1000, device="cuda", dtype=torch.half)
    b = torch.rand(1000, 1000, device="cuda", dtype=torch.half)
    _check(mul(a, b), (a.float() * b.float()).half(), "mul")


def test_silu_matches_torch():
    torch.manual_seed(2)
    x = torch.randn(1000, 1000, device="cuda", dtype=torch.half)
    _check(silu(x), F.silu(x.float()).half(), "silu")


if __name__ == "__main__":
    test_add_matches_torch()
    test_mul_matches_torch()
    test_silu_matches_torch()
    print("PASS: elementwise == PyTorch")

