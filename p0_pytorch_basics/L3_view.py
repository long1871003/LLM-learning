#!/usr/bin/env python
"""P0-L3 view vs reshape（2026-12-15）

今晚只有一件事：
  view 不搬数据，内存必须连续；reshape 搬得动就搬。

每一条 print 都是今天在 Python REPL 里亲手敲过的。
以后忘了「为什么 view 报错」，回来跑一遍：

    .venv/bin/python p0_pytorch_basics/L3_view.py
"""
import torch


def main() -> None:
    print("=" * 50)
    print("1. 转置不搬家，只改折法 → 变得不连续")
    print("=" * 50)

    c = torch.tensor([[1, 2, 3], [4, 5, 6]])
    t = c.t()
    print("c =", c)
    print("c.is_contiguous() =", c.is_contiguous())
    print("t =", t)
    print("t.is_contiguous() =", t.is_contiguous())

    assert c.is_contiguous() is True
    assert t.is_contiguous() is False
    assert t.shape == torch.Size([3, 2])

    print()
    print("=" * 50)
    print("2. 不连续时 view 报错，reshape 能过")
    print("=" * 50)

    try:
        t.view(6)
        raise AssertionError("不连续的 t.view(6) 居然没报错")
    except RuntimeError as e:
        print("t.view(6) 报错：", e)

    print("t.reshape(6) =", t.reshape(6))
    print("c.view(3, 2) =", c.view(3, 2))

    # reshape 按「现在看到的排法」读：1,4 然后 2,5 然后 3,6
    assert torch.equal(t.reshape(6), torch.tensor([1, 4, 2, 5, 3, 6]))
    # c 连续，view 按内存直线 1,2,3,4,5,6 重新折成 3 排
    assert torch.equal(c.view(3, 2), torch.tensor([[1, 2], [3, 4], [5, 6]]))

    print("=" * 50)
    print("P0-L3 通过：不连续不能 view，reshape 可以救场。")


if __name__ == "__main__":
    main()
