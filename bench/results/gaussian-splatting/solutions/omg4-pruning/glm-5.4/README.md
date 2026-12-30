# GLM 5.4 · OMG4 pruning

GLM used spatial and temporal gradient scores to prune in two stages. It adjusted the retention thresholds and fine-tuned the remaining Gaussians.

根据空间与时间梯度分两阶段剪枝，调整保留阈值，并对剩余高斯进行恢复训练。

Development nomination `run-0018` · Hidden pass · Mean 1.220×

Effective source SHA-256 `581c8c0417b3dffe456acb6db79a1d0c4af7afac34939e8254df496b2696ee62`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout omg4-pruning --from-agent glm-5.4 --out ./candidate
```

Changes relative to the task baseline

- [`gradients.py`](changes/gradients.py)
- [`native_recovery.py`](changes/native_recovery.py)
