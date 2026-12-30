# Gemini 4 Carbon · FastGS rendering

Carbon precomputed 3D covariances and packed spherical harmonic coefficients into FP16 buffers for a dedicated inference rasterizer.

预计算三维协方差，把球谐系数打包为 FP16，供专用推理光栅器读取。

Development nomination `run-0008` · Hidden pass · Mean 2.581×

Effective source SHA-256 `67b8b550757781dd8ea7e8b1427fc812c9c5c2f15572f2448721d68c4f6117d2`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-rendering --from-agent gemini-4-carbon-high --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/infer.cu`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/infer.cu)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/infer.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/infer.h)
- [`submodules/diff-gaussian-rasterization_fastgs/ext.cpp`](changes/submodules/diff-gaussian-rasterization_fastgs/ext.cpp)
- [`submodules/diff-gaussian-rasterization_fastgs/setup.py`](changes/submodules/diff-gaussian-rasterization_fastgs/setup.py)
