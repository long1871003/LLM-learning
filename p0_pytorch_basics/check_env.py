#!/usr/bin/env python
"""T0.1 环境自检：跑通即说明 Mac 环境可用。

用法：
    .venv/bin/python p0_pytorch_basics/check_env.py
"""
import platform
import sys


def main() -> int:
    print("=" * 50)
    print("Python :", sys.version.split()[0])
    print("Platform:", platform.platform())
    print("Machine :", platform.machine())

    import numpy as np
    import torch

    print("torch   :", torch.__version__)
    print("numpy   :", np.__version__)

    import matplotlib

    print("matplotlib:", matplotlib.__version__)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device  :", device, "(Intel Mac 上固定用 cpu)")

    x = torch.rand(2, 3)
    w = torch.randn(3, 4, requires_grad=True)
    y = x @ w
    y.sum().backward()
    assert w.grad is not None and w.grad.shape == (3, 4)
    print("matmul + autograd : OK   y.shape =", tuple(y.shape))

    arr = np.arange(6, dtype=np.float32).reshape(2, 3)
    assert torch.from_numpy(arr).sum().item() == 15.0
    print("numpy <-> torch   : OK")

    print("=" * 50)
    print("环境检查通过，可以开始 P0 了。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
