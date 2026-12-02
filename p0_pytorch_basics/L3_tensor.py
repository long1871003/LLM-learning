#!/usr/bin/env python
"""P0-L3 Tensor 基础（2026-12-02）

这一关的目标只有两件事：
  1. 用括号嵌套表达「维度」——一层括号 = 一维
  2. 能读懂 shape，知道 reshape 只能「换个排列方式」，格子总数不变

每一条 print 都是今天在 Python REPL 里亲手敲过的；每个 assert 都是当时验证过的结论。
以后忘了「shape 怎么读」，回来跑一遍这个文件即可：

    .venv/bin/python p0_pytorch_basics/L3_tensor.py
"""
import torch


def main() -> None:
    print("=" * 50)
    print("1. 括号套几层 = 几维")
    print("=" * 50)

    a = torch.tensor(5)                        # 一个数，没有括号
    b = torch.tensor([1, 2, 3])                # 一排
    c = torch.tensor([[1, 2, 3], [4, 5, 6]])   # 两排，每排 3 个
    print("a =", a)
    print("b =", b)
    print("c =", c)

    # 注意：不能写成 torch.tensor([1,2,3], [4,5,6])，
    # tensor() 只接一个参数，结构信息靠括号嵌套表达。

    print()
    print("=" * 50)
    print("2. shape = 每一层各有多少个格子；ndim = 有几种层级")
    print("=" * 50)
    print("a.shape =", a.shape, " a.ndim =", a.ndim)   # []    -> 0 维
    print("b.shape =", b.shape, " b.ndim =", b.ndim)   # [3]   -> 1 维
    print("c.shape =", c.shape, " c.ndim =", c.ndim)   # [2,3] -> 2 维

    assert a.shape == torch.Size([])
    assert b.shape == torch.Size([3])
    assert c.shape == torch.Size([2, 3])
    assert a.ndim == 0 and b.ndim == 1 and c.ndim == 2

    print()
    print("=" * 50)
    print("3. reshape：只换排列，不改总数（2*3 = 3*2 = 6 = 2*3*1）")
    print("=" * 50)
    print("c.reshape(3, 2)   =", c.reshape(3, 2))
    print("c.reshape(6)      =", c.reshape(6))
    print("c.reshape(2,3,1)  =", c.reshape(2, 3, 1))

    # 元素个数守恒：改完还是 6 个，原 c 也不受影响
    assert c.reshape(3, 2).numel() == 6
    assert c.reshape(2, 3, 1).numel() == 6
    assert c.numel() == 6
    assert c.shape == torch.Size([2, 3]), "reshape 返回新 tensor，原 c 不变"

    print()
    print("=" * 50)
    print("4. dtype：整数 / 小数，相加时低精度往上提升")
    print("=" * 50)
    x = torch.tensor([1.0, 2.0, 3.0])   # 写了小数点 -> 小数
    y = torch.tensor([1, 2, 3])         # 没写小数点 -> 整数
    print("x.dtype =", x.dtype)          # torch.float32
    print("y.dtype =", y.dtype)          # torch.int64
    print("x + y   =", x + y)            # int64 被提升成 float32 -> [2., 4., 6.]

    assert x.dtype == torch.float32
    assert y.dtype == torch.int64
    assert (x + y).dtype == torch.float32

    print("=" * 50)
    print("P0-L3 通过：shape 会读了，reshape 守恒也记住了。")


if __name__ == "__main__":
    main()
