# DS 1214 · FastGS rendering

Added an inference-only CUDA extension. Packed quantized depth and tile ID into a 32-bit key to reduce sorting traffic, while retaining a second path for a different key width.

新增纯推理 CUDA 扩展，把量化深度和图块编号压入 32 位排序键，缩小排序数据量，保留另一条键宽路径。

Development nomination `run-0033` · Hidden pass · Mean 1.367×

Effective source SHA-256 `89f6af3d28d6b6d06569e955433a9407a89142b593d7b737453c53d46ded404c`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-rendering --from-agent deepseek-flash-1214 --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`fastgs_infer/infer_binding.cpp`](changes/fastgs_infer/infer_binding.cpp)
- [`fastgs_infer/infer_ops.cu`](changes/fastgs_infer/infer_ops.cu)
- [`fastgs_infer/infer_ops.h`](changes/fastgs_infer/infer_ops.h)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
