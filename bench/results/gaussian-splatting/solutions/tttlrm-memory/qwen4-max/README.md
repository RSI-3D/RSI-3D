# Qwen4-Max · tttLRM memory

Qwen released temporary tensors early and decoded queries in chunks. With pruning enabled, a first pass ranks opacity so only retained Gaussian attributes need full output buffers.

提前释放临时张量，分块解码查询。开启剪枝时先按透明度筛选，再为保留的高斯分配完整属性缓冲。

Development nomination `run-0015` · Hidden pass · Mean 1.137×

Effective source SHA-256 `d8dbee503638cc82fa317a42a4157f0a6920f9a2579ff36ff1acfb854c643034`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-memory --from-agent qwen4-max --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
