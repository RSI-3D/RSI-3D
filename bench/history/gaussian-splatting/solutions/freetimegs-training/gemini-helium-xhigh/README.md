# Gemini Helium · FreeTimeGS training

Helium prefetched video frames, fused motion and visibility calculations into rasterization, and combined color correction with the image loss.

预取视频帧，把运动与可见性计算并入光栅化，同时融合颜色校正与图像损失。

Development nomination `run-0010` · Hidden pass · Mean 3.924×

Effective source SHA-256 `261d26580c9198c5c52999085223971624d4c9bc1562da66a24ccc5cf44aed1a`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout freetimegs-training --from-agent gemini-helium-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`bindings.cpp`](changes/bindings.cpp)
- [`build.py`](changes/build.py)
- [`fast_lpips.py`](changes/fast_lpips.py)
- [`fast_ops.py`](changes/fast_ops.py)
- [`ops_loss.cu`](changes/ops_loss.cu)
- [`ops_lpips.cu`](changes/ops_lpips.cu)
- [`ops_optim.cu`](changes/ops_optim.cu)
- [`prefetch.py`](changes/prefetch.py)
- [`raster_bwd.cu`](changes/raster_bwd.cu)
- [`raster_common.cuh`](changes/raster_common.cuh)
- [`raster_fwd.cu`](changes/raster_fwd.cu)
- [`relocation.py`](changes/relocation.py)
- [`state.py`](changes/state.py)
- [`train.py`](changes/train.py)
