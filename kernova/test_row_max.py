"""row_max 正确性对照：CUDA kernel vs torch.max。"""

import torch

from kernova.ops import row_max


def test_row_max_matches_torch():
    torch.manual_seed(0)
    x = torch.rand(1000, 1000, device="cuda", dtype=torch.half)

    expected = x.max(dim=1).values  # PyTorch 对照
    got = row_max(x)

    assert torch.equal(got, expected), "row_max 与 torch.max 结果不一致"
    print("PASS: row_max == torch.max")


if __name__ == "__main__":
    test_row_max_matches_torch()
