# Gemini 4 Carbon · FreeTimeGS training

Carbon implemented a single-view training loop with custom CUDA rasterization and gradient accumulation, including the perceptual loss backward pass.

重写单视角训练循环，使用 CUDA 加速光栅化、梯度累积和感知损失反向传播。

Development nomination `run-0002` · Hidden pass · Mean 3.463×

Effective source SHA-256 `cc1d9483650aa4fc7e9ddff8313cff12313c5303f212985347ce606420dfe590`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout freetimegs-training --from-agent gemini-4-carbon-high --out ./candidate
```

Changes relative to the task baseline

- [`__main__.py`](changes/__main__.py)
- [`build.py`](changes/build.py)
- [`csrc/ftgs_ext.cu`](changes/csrc/ftgs_ext.cu)
- [`fast_engine.py`](changes/fast_engine.py)
- [`relocation.py`](changes/relocation.py)
- [`train.py`](changes/train.py)
