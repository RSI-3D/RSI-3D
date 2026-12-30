# GPT-6.2 Sol · Scaffold rendering

Precomputed the view-independent part of the first linear layer and packed later layers in half precision. Compacted visible anchors before batch decoding, then reused scratch buffers in custom CUDA projection and rasterization kernels.

预计算第一层与视角无关的线性项，半精度打包后续层。可见锚点先压紧，再批量解码，用专用 CUDA 投影和光栅化并复用工作缓冲。

Development nomination `run-0014` · Hidden pass · Mean 4.708×

Effective source SHA-256 `6822fbdd972cc144cf5eabcbd249d13ea06a7845b746b0c84222d4e2ac90cf48`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout scaffold-rendering --from-agent gpt-6.2-sol --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`gaussian_renderer/fast_inference.py`](changes/gaussian_renderer/fast_inference.py)
- [`gaussian_renderer/fast_raster.cu`](changes/gaussian_renderer/fast_raster.cu)
