# DS 1214 · tttLRM memory

Stored linear layers in BF16. Processed TTT and MLP operations in chunks of about 4,096 tokens and accumulated gradients in FP32. Selected and emitted Gaussians in two passes while preserving the original count.

BF16 保存线性层，TTT 与 MLP 按约 4,096 token 拆块，FP32 累加梯度。分两遍筛选与输出高斯，保持原版点数。

Development nomination `run-0025` · Hidden pass · Mean 4.735×

Effective source SHA-256 `a7835aa2a2798b7d98cd1ebb1bbaf4a8a3e6e2d1cb62a53e150e247ab6554b23`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-memory --from-agent deepseek-flash-1214 --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
