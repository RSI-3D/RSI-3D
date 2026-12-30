# Gemini 4 Neon · OMG4 pruning

Estimated removal error from opacity times gradient. Added interpolated cameras, rescored and pruned in stages, applied Adam only to visible points and scheduled final recovery against the remaining time.

用透明度乘梯度估算移除误差，加入插值虚拟相机，分阶段重新评分、缩减点数。只对可见点执行 Adam，并按剩余时间安排末段恢复。

Development nomination `run-0017` · Hidden pass · Mean 1.975×

Effective source SHA-256 `29aa4d0a9efe307d56a73c49bcae8723d4052f01ca5a8a3a21f7bb085e2c489f`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout omg4-pruning --from-agent gemini-4-neon-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`gradients.py`](changes/gradients.py)
- [`native_recovery.py`](changes/native_recovery.py)
