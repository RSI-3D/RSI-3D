# GPT-6.2 Sol · OMG4 pruning

Reranked points using edge errors and repeated measurements before and after recovery. Removed points could reenter the selection. A custom Triton optimizer recovered a model with 93,000 Gaussians. LPIPS and per-scene time both exceeded their limits.

结合边缘误差、原始与恢复后的多轮信息重排。允许被删点重新参与竞争，自写 Triton 优化器恢复到 93,000 点。LPIPS 和 单景耗时均超线。

Development nomination `run-0012` · Hidden failed checks · Mean 1.749×

Effective source SHA-256 `bfbaa149acfa7fff50776202411e486508c142982091285a62cee3b8b10243a8`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout omg4-pruning --from-agent gpt-6.2-sol --out ./candidate
```

Changes relative to the task baseline

- [`gradients.py`](changes/gradients.py)
- [`native_recovery.py`](changes/native_recovery.py)
