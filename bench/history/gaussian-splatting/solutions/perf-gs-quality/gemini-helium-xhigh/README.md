# Gemini Helium · PERF-GS quality

Helium ran 4,600 steps with third-order spherical harmonics. It used a rotating checkerboard for early gradient updates and averaged parameters over the final 400 steps.

训练 4,600 步，使用三阶球谐。前期轮换棋盘格像素计算梯度，最后 400 步对参数做指数移动平均。

Development nomination `run-0008` · Hidden failed checks · Mean 0.634 dB

Effective source SHA-256 `876848f88f2bec0e8a2ead498e1f0f1798620c28963da0290b76befeff0138b6`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout perf-gs-quality --from-agent gemini-helium-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`shaders/common/fixed_point.slang`](changes/shaders/common/fixed_point.slang)
- [`shaders/common/scan.slang`](changes/shaders/common/scan.slang)
- [`shaders/densify/removal_cost.slang`](changes/shaders/densify/removal_cost.slang)
- [`shaders/losses/l1_l2_loss.slang`](changes/shaders/losses/l1_l2_loss.slang)
- [`shaders/losses/ssim_loss.slang`](changes/shaders/losses/ssim_loss.slang)
- [`shaders/optimizers/adam.slang`](changes/shaders/optimizers/adam.slang)
- [`shaders/optimizers/ema.slang`](changes/shaders/optimizers/ema.slang)
- [`shaders/rasterize/cluster_cull.slang`](changes/shaders/rasterize/cluster_cull.slang)
- [`shaders/rasterize/tile_binned/backward_persplat.slang`](changes/shaders/rasterize/tile_binned/backward_persplat.slang)
- [`shaders/rasterize/tile_binned/bin_count.slang`](changes/shaders/rasterize/tile_binned/bin_count.slang)
- [`shaders/rasterize/tile_binned/forward.slang`](changes/shaders/rasterize/tile_binned/forward.slang)
- [`shaders/rasterize/tile_binned/fused_proj_sh_adam.slang`](changes/shaders/rasterize/tile_binned/fused_proj_sh_adam.slang)
- [`shaders/rasterize/tile_binned/live_buckets.slang`](changes/shaders/rasterize/tile_binned/live_buckets.slang)
- [`shaders/rasterize/tile_binned/projection_backward.slang`](changes/shaders/rasterize/tile_binned/projection_backward.slang)
- [`shaders/rasterize/tile_binned/sh_backward.slang`](changes/shaders/rasterize/tile_binned/sh_backward.slang)
- [`shaders/rasterize/tile_binned/tile_ranges.slang`](changes/shaders/rasterize/tile_binned/tile_ranges.slang)
- [`shaders/structure/structure_tensor.slang`](changes/shaders/structure/structure_tensor.slang)
- [`src/trainer/backend/compute/device.py`](changes/src/trainer/backend/compute/device.py)
- [`src/trainer/backend/compute/fixed_point.py`](changes/src/trainer/backend/compute/fixed_point.py)
- [`src/trainer/backend/compute/gpu.py`](changes/src/trainer/backend/compute/gpu.py)
- [`src/trainer/backend/densify/structure_tensor.py`](changes/src/trainer/backend/densify/structure_tensor.py)
- [`src/trainer/backend/export.py`](changes/src/trainer/backend/export.py)
- [`src/trainer/backend/memory/buffers.py`](changes/src/trainer/backend/memory/buffers.py)
- [`src/trainer/backend/optimize/adam.py`](changes/src/trainer/backend/optimize/adam.py)
- [`src/trainer/backend/render/backward.py`](changes/src/trainer/backend/render/backward.py)
- [`src/trainer/backend/render/losses.py`](changes/src/trainer/backend/render/losses.py)
- [`src/trainer/backend/render/pipeline.py`](changes/src/trainer/backend/render/pipeline.py)
- [`src/trainer/backend/render/rasterizer.py`](changes/src/trainer/backend/render/rasterizer.py)
- [`src/trainer/backend/render/targets.py`](changes/src/trainer/backend/render/targets.py)
- [`src/trainer/config/resolve.py`](changes/src/trainer/config/resolve.py)
- [`src/trainer/data/ply.py`](changes/src/trainer/data/ply.py)
- [`src/trainer/frontend/app.py`](changes/src/trainer/frontend/app.py)
- [`src/trainer/frontend/densification.py`](changes/src/trainer/frontend/densification.py)
- [`src/trainer/frontend/factory.py`](changes/src/trainer/frontend/factory.py)
- [`src/trainer/frontend/schedule.py`](changes/src/trainer/frontend/schedule.py)
- [`src/trainer/frontend/settings.py`](changes/src/trainer/frontend/settings.py)
