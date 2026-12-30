# Gemini Helium · FastGS training

Helium reordered Gaussians in Morton order, reused CUDA workspaces and fused loss computation and Adam updates.

按 Morton 顺序重排高斯，复用 CUDA 缓冲区，分别融合图像损失计算和 Adam 参数更新。

Development nomination `run-0010` · Hidden pass · Mean 2.901×

Effective source SHA-256 `a66c8efece1b6cd91a11505eea7210e6379b6a35155c2e598fcbb0391c8b9dcc`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-training --from-agent gemini-helium-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`fastgs_opt/__init__.py`](changes/fastgs_opt/__init__.py)
- [`fastgs_opt/bwd_prep.cu`](changes/fastgs_opt/bwd_prep.cu)
- [`fastgs_opt/cub_scan.cu`](changes/fastgs_opt/cub_scan.cu)
- [`fastgs_opt/cub_sort_u32.cu`](changes/fastgs_opt/cub_sort_u32.cu)
- [`fastgs_opt/cub_sort_u64.cu`](changes/fastgs_opt/cub_sort_u64.cu)
- [`fastgs_opt/kernels_common.cuh`](changes/fastgs_opt/kernels_common.cuh)
- [`fastgs_opt/loss_ssim.cu`](changes/fastgs_opt/loss_ssim.cu)
- [`fastgs_opt/rasterizer_bwd.cu`](changes/fastgs_opt/rasterizer_bwd.cu)
- [`fastgs_opt/rasterizer_fwd.cu`](changes/fastgs_opt/rasterizer_fwd.cu)
- [`fastgs_opt/rasterizer_internal.cuh`](changes/fastgs_opt/rasterizer_internal.cuh)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`scene/cameras.py`](changes/scene/cameras.py)
- [`scene/colmap_loader.py`](changes/scene/colmap_loader.py)
- [`scene/dataset_readers.py`](changes/scene/dataset_readers.py)
- [`scene/gaussian_model.py`](changes/scene/gaussian_model.py)
- [`train.py`](changes/train.py)
- [`utils/camera_utils.py`](changes/utils/camera_utils.py)
- [`utils/fast_utils.py`](changes/utils/fast_utils.py)
- [`utils/general_utils.py`](changes/utils/general_utils.py)
