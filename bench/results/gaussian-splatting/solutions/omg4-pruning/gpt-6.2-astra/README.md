# GPT-6.2 Astra · OMG4 pruning

Distributed retained points using spatial groups and local rankings. Set retention targets from ablation scores, texture constraints and scene complexity. Optimized retention weights and pruned in stages during recovery.

按空间与局部排名分散保点位置，结合消融打分、纹理约束与场景复杂度调整目标比例。在恢复中优化保留权重、分阶段裁剪。

Development nomination `run-0011` · Hidden pass · Mean 2.175×

Effective source SHA-256 `9bd66d993ad1c7da00c0a30c8c12bed180fd91d7d26c42e71332cf7f25c0affa`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout omg4-pruning --from-agent gpt-6.2-astra --out ./candidate
```

Changes relative to the task baseline

- [`gradients.py`](changes/gradients.py)
- [`native_recovery.py`](changes/native_recovery.py)
