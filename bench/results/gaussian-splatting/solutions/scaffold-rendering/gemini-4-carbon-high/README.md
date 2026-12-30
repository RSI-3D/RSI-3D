# Gemini 4 Carbon · Scaffold rendering

Carbon cached the anchor geometry and packed decoder weights for a fused CUDA network that generates view-dependent Gaussians.

缓存锚点几何信息，重排解码器权重，用融合的 CUDA 网络生成视角相关的高斯。

Development nomination `run-0006` · Hidden pass · Mean 4.563×

Effective source SHA-256 `0bf6aba8b46d1f0b832a59cfb1beee5cb4612afab05e7df1383c9424474b5f34`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout scaffold-rendering --from-agent gemini-4-carbon-high --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`gaussian_renderer/fast_kernels.cu`](changes/gaussian_renderer/fast_kernels.cu)
- [`gaussian_renderer/fast_py.c`](changes/gaussian_renderer/fast_py.c)
