#!/usr/bin/env python
"""P0-L4 开口：中文字符 bigram（2026-12-16）

今晚只有一件事：
  字先变成编号，再数「这个字后面常跟谁」，按次数随机往下抽。

语料：data/tiny_zh.txt（《论语》学而～雍也，Gutenberg #23839，公有领域）

    .venv/bin/python p0_pytorch_basics/L4_bigram_zh.py
"""
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "tiny_zh.txt"


def main() -> None:
    text = CORPUS.read_text(encoding="utf-8")
    print("=" * 50)
    print("1. 语料")
    print("=" * 50)
    print("长度 =", len(text))
    print("开头 =", repr(text[:40]))

    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    print()
    print("=" * 50)
    print("2. stoi / itos：字 ↔ 编号")
    print("=" * 50)
    print("词表大小 =", len(chars))
    print("學 →", stoi["學"], "→", itos[stoi["學"]])
    print("子曰 →", [stoi[ch] for ch in "子曰"])
    assert itos[stoi["學"]] == "學"
    assert [stoi[ch] for ch in "子曰"] == [190, 348]

    nxt = defaultdict(Counter)
    for a, b in zip(text, text[1:]):
        nxt[a][b] += 1

    print()
    print("=" * 50)
    print("3. bigram：这个字后面常跟谁")
    print("=" * 50)
    print("子 后面：", nxt["子"].most_common(8))
    print("曰 后面：", nxt["曰"].most_common(5))
    assert nxt["子"].most_common(1)[0][0] == "曰"
    assert nxt["曰"].most_common(1)[0][0] == "："

    random.seed(0)
    ch = "子"
    out = [ch]
    for _ in range(199):
        bag = list(nxt[ch].elements())
        if not bag:
            break
        ch = random.choice(bag)
        out.append(ch)
    sample = "".join(out)

    print()
    print("=" * 50)
    print("4. 从「子」起头，按次数抽 200 字")
    print("=" * 50)
    print(sample)
    print("采样长度 =", len(sample))
    assert len(sample) == 200

    print("=" * 50)
    print("P0-L4 通过：机器开口了，句子是胡拼的，用词像论语。")


if __name__ == "__main__":
    main()
