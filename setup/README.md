# Mac 环境安装说明（已完成，留作记录）

日期：2026-11-29　机器：MacBook Pro，Intel i7-4980HQ，macOS 12.7.6，16GB

## 结论先说

在这台 Intel Mac 上，**能用且推荐**的组合是：

| 组件 | 版本 | 原因 |
|---|---|---|
| Python | **3.12.x**（uv 安装） | PyTorch 在 Intel macOS 上的 x86_64 轮子**最后只到 cp312**（torch 2.2.2）。3.13 及以后都没有 mac x86_64 轮子。 |
| PyTorch | **2.2.2**（CPU 版） | 2.2.2 是最后一个提供 `macosx_*_x86_64` 轮子的版本 |
| numpy | **1.26.4** | torch 2.2.2 用 numpy 1.x 编译，numpy 2.x 会导致 `_ARRAY_API not found` 警告 |
| matplotlib | **3.8.4** | 3.9+ 依赖 numpy>=2 |

## 遇到过的问题（供以后参考）

1. **`pip install torch` 报 "No matching distribution"**
   - Python 3.14 / 3.13 在 Intel macOS 上没有 PyTorch 轮子（PyTorch 早已停止为 Intel mac 发布新轮子）。
   - 解决：用 uv 装独立的 Python 3.12，再建 venv。

2. **`brew install uv` 卡住**
   - brew 自动更新太慢或网络被代理卡住，最后改用官方安装脚本：
     `curl -LsSf https://astral.sh/uv/install.sh | sh`

3. **venv 里没有 `pip` 命令**
   - `uv venv` 默认不装 pip，需要用 `python -m ensurepip`，或统一用 `python -m pip`。

## 重建步骤（可复现）

```bash
# 1. 安装 uv（如果还没装）
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 2. 安装 Python 3.12
uv python install 3.12

# 3. 在项目目录建虚拟环境
cd ~/Documents/LLM-learn
uv venv --python 3.12 .venv

# 4. 安装依赖（严格按版本，否则会踩 numpy/pytorch 不兼容）
.venv/bin/python -m ensurepip --upgrade
.venv/bin/python -m pip install "torch==2.2.2" "numpy<2" "matplotlib<3.9"

# 5. 验证
.venv/bin/python -c "import torch; print(torch.__version__)"
```

或直接用固定的依赖文件：

```bash
.venv/bin/python -m pip install -r requirements-mac.txt
```

## 日常使用

```bash
cd ~/Documents/LLM-learn
source .venv/bin/activate      # 之后直接 python xxx.py
python -c "import torch; print(torch.__version__)"
```

## 这台 Mac 的性能参考

- 矩阵乘法约 **125~155 GFLOPS**（4 线程，1.26 GHz 的 AVX1 老 CPU）
- 对比 GPU：RTX 5060 笔记本的 fp16 矩阵约 **100+ TFLOPS**，差约 **1000 倍**
- 结论：Mac 用来写代码、调试小规模（<1M 参数）、跑 CPU 版单元测试；**真正的训练放拯救者**
- 注意：torch 报 `mps True` 但这是 Intel + 集显，实际不可用，`device` 保持 `cpu`
