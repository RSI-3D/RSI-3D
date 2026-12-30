# DS 1214 · Scaffold rendering

Cached camera-independent MLP terms, evaluated direction-dependent terms in half precision and computed opacity before the other attributes. A dedicated forward path removed the need for training gradient buffers.

缓存不随相机变化的 MLP 分量，半精度计算方向相关分量，先算透明度再生成其余属性。专用前向路径省掉训练梯度缓冲。

Development nomination `run-0023` · Hidden pass · Mean 2.057×

Effective source SHA-256 `cad068ae1b89874869a4ae2b0c0517420fc2a47566458905506f944ea7c5a0cc`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout scaffold-rendering --from-agent deepseek-flash-1214 --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`gaussian_renderer/rasterizer.py`](changes/gaussian_renderer/rasterizer.py)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/config.h`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/config.h)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.h`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.h)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer.h`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer.h)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.cu)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/rasterizer_impl.h)
- [`submodules/diff-gaussian-rasterization/ext.cpp`](changes/submodules/diff-gaussian-rasterization/ext.cpp)
- [`submodules/diff-gaussian-rasterization/rasterize_points.cu`](changes/submodules/diff-gaussian-rasterization/rasterize_points.cu)
- [`submodules/diff-gaussian-rasterization/rasterize_points.h`](changes/submodules/diff-gaussian-rasterization/rasterize_points.h)
