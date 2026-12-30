# GLM 5.4 · FreeTimeGS training

GLM captured the LPIPS computation in CUDA graphs to reduce kernel launch overhead. It periodically checked the result against the original implementation.

用 CUDA Graph 捕获 LPIPS 计算，减少逐个启动算子的开销，并定期与原实现比对结果。

Development nomination `run-0004` · Hidden pass · Mean 1.537×

Effective source SHA-256 `04577ac5833281d8773ed0625bc466cf2742b3012ea6c07a4a4f5fdc132beffd`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout freetimegs-training --from-agent glm-5.4 --out ./candidate
```

Changes relative to the task baseline

- [`fused_adam.py`](changes/fused_adam.py)
- [`graphed_lpips.py`](changes/graphed_lpips.py)
- [`optim.py`](changes/optim.py)
- [`schedule.py`](changes/schedule.py)
- [`train.py`](changes/train.py)
