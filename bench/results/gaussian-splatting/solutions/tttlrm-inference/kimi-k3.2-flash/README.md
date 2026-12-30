# Kimi K3.2 Flash · tttLRM inference

Kimi benchmarked cuBLASLt matrix multiplication algorithms for the feedforward layers and cached the chosen implementation for each shape.

为前馈层实测多种 cuBLASLt 矩阵乘法算法，按矩阵尺寸缓存选择结果。

Development nomination `run-0019` · Hidden pass · Mean 1.520×

Effective source SHA-256 `e7b096a6c870bfe2d7d408f1e1f144efd38508eab5969bda07c116d1f69e7800`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-inference --from-agent kimi-k3.2-flash --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
