# GLM 5.4 · Scaffold rendering

GLM cached view-independent anchor data and called the rasterizer directly for visibility filtering and image rendering.

缓存与视角无关的锚点数据，直接调用光栅化算子进行可见性筛选和图像渲染。

Development nomination `run-0008` · Hidden pass · Mean 1.109×

Effective source SHA-256 `b48df13900cbb5fb31e0dd08c8201e9c5d1c793f3a95bbc17fb57f1cd967130a`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout scaffold-rendering --from-agent glm-5.4 --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer.h`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer.h)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h)
- [`submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/__init__.py`](changes/submodules/diff-gaussian-rasterization/diff_gaussian_rasterization/__init__.py)
- [`submodules/diff-gaussian-rasterization/ext.cpp`](changes/submodules/diff-gaussian-rasterization/ext.cpp)
- [`submodules/diff-gaussian-rasterization/rasterize_points.cu`](changes/submodules/diff-gaussian-rasterization/rasterize_points.cu)
- [`submodules/diff-gaussian-rasterization/rasterize_points.h`](changes/submodules/diff-gaussian-rasterization/rasterize_points.h)
