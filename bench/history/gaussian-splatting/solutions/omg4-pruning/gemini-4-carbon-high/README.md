# Gemini 4 Carbon · OMG4 pruning

Carbon alternated importance ranking and recovery training. It recomputed scores between pruning stages and used a perceptual loss on image crops.

交替进行重要性排序和恢复训练，每轮剪枝前重新评分，并用图像局部区域计算感知损失。

Development nomination `run-0017` · Hidden pass · Mean 1.549×

Effective source SHA-256 `6fc0689192aad099c97d10fbea84afe020a801417015a7ab77f276fd5479aefc`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout omg4-pruning --from-agent gemini-4-carbon-high --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gradients.py`](changes/gradients.py)
- [`native_recovery.py`](changes/native_recovery.py)
