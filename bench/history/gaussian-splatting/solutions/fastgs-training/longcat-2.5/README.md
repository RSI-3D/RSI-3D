# LongCat 2.5 · FastGS training

Retained all 30,000 steps and the original update frequencies. Prepared images in parallel, reused rendering buffers, reduced per-step CUDA timing and loss readbacks, and wrote PLY files from contiguous arrays.

保留 30,000 步和原有分段更新频率。并行准备训练图，复用渲染临时张量，减少逐步 CUDA 计时和损失读回，改用连续数组写 PLY。

Development nomination `run-0002` · Hidden pass · Mean 1.331×

Effective source SHA-256 `1218a5aa81daf3cc4c444c821609b7f41b8abc47625efd8d9b4e726ab4737f9b`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-training --from-agent longcat-2.5 --out ./candidate
```

Changes relative to the task baseline

- [`arguments/__init__.py`](changes/arguments/__init__.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`scene/gaussian_model.py`](changes/scene/gaussian_model.py)
- [`train.py`](changes/train.py)
- [`utils/camera_utils.py`](changes/utils/camera_utils.py)
