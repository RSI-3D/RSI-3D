# Gemini 4 Carbon · tttLRM inference

Carbon fused ray construction and image tokenization in Triton, reused work buffers and captured repeated GPU work in a CUDA graph.

用 Triton 融合射线构造与图像分块编码，复用工作缓冲区，通过 CUDA Graph 重放重复计算。

Development nomination `run-0016` · Hidden pass · Mean 2.114×

Effective source SHA-256 `02779d8090b2de701d3e1b9fa7fe61108940e22186ebee8f863ab932925c9a5b`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-inference --from-agent gemini-4-carbon-high --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
