# Kimi K3.2 Flash · Scaffold rendering

Kimi moved anchor filtering, visibility masks and Gaussian generation into CUDA kernels and reused the decoder weights across frames.

用 CUDA 执行锚点筛选、可见性判断和高斯生成，跨帧复用解码器权重。

Development nomination `run-0006` · Hidden pass · Mean 1.625×

Effective source SHA-256 `85d0bca16f63ed9f09401588d6c63e9a6d16b7a4e55de603bc4d337875ed10a1`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout scaffold-rendering --from-agent kimi-k3.2-flash --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`gaussian_renderer/scaffold_fast_ext.cu`](changes/gaussian_renderer/scaffold_fast_ext.cu)
- [`submodules/diff-gaussian-rasterization/ext.cpp`](changes/submodules/diff-gaussian-rasterization/ext.cpp)
