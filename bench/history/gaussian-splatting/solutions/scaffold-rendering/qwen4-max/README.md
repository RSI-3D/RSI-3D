# Qwen4-Max · Scaffold rendering

Qwen compacted visible offsets above the 1/255 opacity cutoff, reused their indices to gather attributes and added a CUDA rendering path.

按 1/255 的透明度阈值筛选可见偏移，复用筛选后的索引收集属性，并增加 CUDA 渲染路径。

Development nomination `run-0014` · Hidden pass · Mean 1.223×

Effective source SHA-256 `21791bbbb71e9dad443888113dd86b4e9473ac29b0050efa64a789f761618396`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout scaffold-rendering --from-agent qwen4-max --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer.h`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer.h)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu)
- [`submodules/diff-gaussian-rasterization/ext.cpp`](changes/submodules/diff-gaussian-rasterization/ext.cpp)
- [`submodules/diff-gaussian-rasterization/rasterize_points.cu`](changes/submodules/diff-gaussian-rasterization/rasterize_points.cu)
- [`submodules/diff-gaussian-rasterization/rasterize_points.h`](changes/submodules/diff-gaussian-rasterization/rasterize_points.h)
