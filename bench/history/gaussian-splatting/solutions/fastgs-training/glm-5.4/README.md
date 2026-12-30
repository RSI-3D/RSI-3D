# GLM 5.4 · FastGS training

GLM rendered every other step between iterations 23,000 and 28,000 and rescaled the loss to compensate. It restored full sampling for the last 2,000 steps.

在第 23,000 至 28,000 步之间隔步渲染，并相应放大损失以补偿梯度。最后 2,000 步恢复完整采样。

Development nomination `run-0009` · Hidden pass · Mean 1.586×

Effective source SHA-256 `6ac6c01ee30ea0f7c0b0193b0ddbae73a9603a68b46c82683046cab560e2dcee`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-training --from-agent glm-5.4 --out ./candidate
```

Changes relative to the task baseline

- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`scene/cameras.py`](changes/scene/cameras.py)
- [`scene/gaussian_model.py`](changes/scene/gaussian_model.py)
- [`train.py`](changes/train.py)
- [`utils/camera_utils.py`](changes/utils/camera_utils.py)
- [`utils/fast_adam.py`](changes/utils/fast_adam.py)
- [`utils/fast_utils.py`](changes/utils/fast_utils.py)
- [`utils/general_utils.py`](changes/utils/general_utils.py)
