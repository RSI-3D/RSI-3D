# Qwen4-Max · FastGS rendering

Qwen cached view-independent attributes and 3D covariances. An inference-only CUDA rasterizer emits just RGB and omits training buffers.

缓存与视角无关的属性和三维协方差。专用 CUDA 光栅化路径只输出 RGB，省去训练缓冲。

Development nomination `run-0001` · Hidden pass · Mean 1.111×

Effective source SHA-256 `d1bd286c25a80affc1db0c237510731f34c42bfd6fcb006f80dd6cdc5811d3df`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-rendering --from-agent qwen4-max --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.cu`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.cu)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer_impl.cu`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer_impl.cu)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer_impl.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer_impl.h)
- [`submodules/diff-gaussian-rasterization_fastgs/ext.cpp`](changes/submodules/diff-gaussian-rasterization_fastgs/ext.cpp)
- [`submodules/diff-gaussian-rasterization_fastgs/rasterize_points.cu`](changes/submodules/diff-gaussian-rasterization_fastgs/rasterize_points.cu)
- [`submodules/diff-gaussian-rasterization_fastgs/rasterize_points.h`](changes/submodules/diff-gaussian-rasterization_fastgs/rasterize_points.h)
