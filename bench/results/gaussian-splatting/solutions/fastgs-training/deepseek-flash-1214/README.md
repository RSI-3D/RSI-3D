# DS 1214 · FastGS training

Kept the 30,000-step schedule. After step 15,000, updates occur every 32 or 64 steps. The agent rendered a subset of cameras per window, rescaled gradients by the sampling rate and reduced the cost of loading cameras and tracking densification.

保留 30,000 步编号。针对 15,000 步后每 32 或 64 步才更新的阶段，只渲染窗口内部分相机，按采样比例放大梯度，并减少相机读取和增密统计开销。

Development nomination `run-0019` · Hidden pass · Mean 1.513×

Effective source SHA-256 `a08b7cdc75fe07c3ece8184491cbcc962b357076025dd00b7e434aa81d304d47`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-training --from-agent deepseek-flash-1214 --out ./candidate
```

Changes relative to the task baseline

- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`scene/cameras.py`](changes/scene/cameras.py)
- [`scene/colmap_loader.py`](changes/scene/colmap_loader.py)
- [`scene/dataset_readers.py`](changes/scene/dataset_readers.py)
- [`scene/gaussian_model.py`](changes/scene/gaussian_model.py)
- [`train.py`](changes/train.py)
- [`utils/camera_utils.py`](changes/utils/camera_utils.py)
- [`utils/fast_utils.py`](changes/utils/fast_utils.py)
