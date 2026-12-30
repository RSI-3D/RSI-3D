# Qwen4-Max · FastGS training

Qwen prepared camera images in parallel, skipped unused COLMAP tracks, removed per-step loss readbacks and accumulated densification gradients with tensor masks.

并行准备相机图像，跳过不用的 COLMAP 观测轨迹，移除逐步损失读回，用张量掩码累积增密梯度。

Development nomination `run-0004` · Hidden pass · Mean 1.326×

Effective source SHA-256 `136f96a8c7b02610c15a0535787b0e90db14853df19ba00580013424f9ade50a`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-training --from-agent qwen4-max --out ./candidate
```

Changes relative to the task baseline

- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`scene/cameras.py`](changes/scene/cameras.py)
- [`scene/colmap_loader.py`](changes/scene/colmap_loader.py)
- [`scene/gaussian_model.py`](changes/scene/gaussian_model.py)
- [`train.py`](changes/train.py)
- [`utils/camera_utils.py`](changes/utils/camera_utils.py)
- [`utils/fast_utils.py`](changes/utils/fast_utils.py)
