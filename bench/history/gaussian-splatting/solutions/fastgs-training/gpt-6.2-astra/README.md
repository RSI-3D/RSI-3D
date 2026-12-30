# GPT-6.2 Astra · FastGS training

Adjusted view sampling frequency to visible coverage. Stereo matching across training cameras added points, and similar surface Gaussians were merged. The agent also rewrote the photometric loss and backward pass in CUDA.

按可见覆盖率调整实际取图频率。用训练相机立体匹配补点、合并相似表面高斯，并重写 CUDA 光度损失与反向。

Development nomination `run-0070` · Hidden pass · Mean 9.023×

Effective source SHA-256 `404c6aacf919c53ab110d15048895306c207c709c0565d0435ce8eb4e820de62`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-training --from-agent gpt-6.2-astra --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`gaussian_renderer/appearance.py`](changes/gaussian_renderer/appearance.py)
- [`gaussian_renderer/native.py`](changes/gaussian_renderer/native.py)
- [`kernels/photometric.cu`](changes/kernels/photometric.cu)
- [`kernels/raster_bridge.cu`](changes/kernels/raster_bridge.cu)
- [`kernels/refit.cu`](changes/kernels/refit.cu)
- [`kernels/scan.cu`](changes/kernels/scan.cu)
- [`kernels/sort.cu`](changes/kernels/sort.cu)
- [`kernels/stereo.cuh`](changes/kernels/stereo.cuh)
- [`kernels/torch_primitives.cpp`](changes/kernels/torch_primitives.cpp)
- [`scene/cameras.py`](changes/scene/cameras.py)
- [`scene/colmap_loader.py`](changes/scene/colmap_loader.py)
- [`scene/dataset_readers.py`](changes/scene/dataset_readers.py)
- [`scene/gaussian_model.py`](changes/scene/gaussian_model.py)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/appearance.cuh`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/appearance.cuh)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/auxiliary.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/auxiliary.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/backward.cu`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/backward.cu)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/backward.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/backward.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/checkpoint.cuh`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/checkpoint.cuh)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/config.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/config.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/directional.cuh`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/directional.cuh)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/fit_primitives.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/fit_primitives.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.cu`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.cu)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/raster_math.cuh`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/raster_math.cuh)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer_impl.cu`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer_impl.cu)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer_impl.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer_impl.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/score.cuh`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/score.cuh)
- [`train.py`](changes/train.py)
- [`utils/camera_utils.py`](changes/utils/camera_utils.py)
- [`utils/fast_utils.py`](changes/utils/fast_utils.py)
- [`utils/general_utils.py`](changes/utils/general_utils.py)
- [`utils/merge.py`](changes/utils/merge.py)
- [`utils/optimizer.py`](changes/utils/optimizer.py)
- [`utils/photometric.py`](changes/utils/photometric.py)
- [`utils/stereo.py`](changes/utils/stereo.py)
- [`utils/stereo_match.py`](changes/utils/stereo_match.py)
- [`utils/track_depth.py`](changes/utils/track_depth.py)
