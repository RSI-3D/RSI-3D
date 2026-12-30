# Gemini 4 Carbon · FastGS training

Carbon fused the training step and combined Adam updates in CUDA. It kept the separate passes that rank Gaussians for growth and pruning.

使用 CUDA 融合训练步骤与 Adam 更新，保留独立的高斯增密和剪枝评分流程。

Development nomination `run-0019` · Hidden pass · Mean 2.901×

Effective source SHA-256 `2ba4eb40132107e1493c7ceb08ee42398aaa68e28ea1f92d4a3686651b184d3b`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-training --from-agent gemini-4-carbon-high --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`fastgs_cuda/adam_fused.cu`](changes/fastgs_cuda/adam_fused.cu)
- [`fastgs_cuda/api.h`](changes/fastgs_cuda/api.h)
- [`fastgs_cuda/common.cuh`](changes/fastgs_cuda/common.cuh)
- [`fastgs_cuda/cub_scan.cu`](changes/fastgs_cuda/cub_scan.cu)
- [`fastgs_cuda/cub_sort.cu`](changes/fastgs_cuda/cub_sort.cu)
- [`fastgs_cuda/ext.cpp`](changes/fastgs_cuda/ext.cpp)
- [`fastgs_cuda/loss.cu`](changes/fastgs_cuda/loss.cu)
- [`fastgs_cuda/raster_bwd.cu`](changes/fastgs_cuda/raster_bwd.cu)
- [`fastgs_cuda/raster_fwd.cu`](changes/fastgs_cuda/raster_fwd.cu)
- [`scene/cameras.py`](changes/scene/cameras.py)
- [`scene/colmap_loader.py`](changes/scene/colmap_loader.py)
- [`scene/dataset_readers.py`](changes/scene/dataset_readers.py)
- [`scene/gaussian_model.py`](changes/scene/gaussian_model.py)
- [`train.py`](changes/train.py)
- [`utils/camera_utils.py`](changes/utils/camera_utils.py)
- [`utils/cuda_ext.py`](changes/utils/cuda_ext.py)
- [`utils/fast_utils.py`](changes/utils/fast_utils.py)
- [`utils/general_utils.py`](changes/utils/general_utils.py)
