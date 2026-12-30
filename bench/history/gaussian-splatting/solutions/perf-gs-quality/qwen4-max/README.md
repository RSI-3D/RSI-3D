# Qwen4-Max · PERF-GS quality

Qwen slowed learning-rate decay for geometry, appearance and color, and increased the L2 loss weight late in training.

放缓几何、外观和颜色学习率的衰减，在训练后期增加 L2 损失权重。

Development nomination `run-0004` · Hidden pass · Mean 0.116 dB

Effective source SHA-256 `3cfbbc60bacde739420c4400efebccc55ed30288928a85cd8b7566e32ab45e9b`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout perf-gs-quality --from-agent qwen4-max --out ./candidate
```

Changes relative to the task baseline

- [`src/trainer/frontend/schedule.py`](changes/src/trainer/frontend/schedule.py)
