# Gemini 4 Neon · FreeTimeGS training

Prefetched memory-mapped video frames asynchronously. Added a custom dynamic rasterizer and fused Adam kernel, with specialized kernels for image loss, visibility updates and Gaussian relocation.

异步预取内存映射的视频帧，自写动态光栅化和融合 Adam，把图像损失、可见性更新和高斯重定位搬入专用算子。

Development nomination `run-0002` · Hidden pass · Mean 4.135×

Effective source SHA-256 `3766480b9fd1f551d9cec916009b9f0144330a65e1788d4c1e138bf6009c0390`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout freetimegs-training --from-agent gemini-4-neon-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`_ftgs_kernels.cu`](changes/_ftgs_kernels.cu)
- [`_ftgs_rasterizer.cu`](changes/_ftgs_rasterizer.cu)
- [`build.py`](changes/build.py)
- [`fast_kernels.py`](changes/fast_kernels.py)
- [`optim.py`](changes/optim.py)
- [`relocation.py`](changes/relocation.py)
- [`schedule.py`](changes/schedule.py)
- [`state.py`](changes/state.py)
- [`train.py`](changes/train.py)
