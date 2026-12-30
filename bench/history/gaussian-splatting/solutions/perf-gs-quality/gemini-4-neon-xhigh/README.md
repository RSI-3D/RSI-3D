# Gemini 4 Neon · PERF-GS quality

Used 3,700 steps, a capacity of 3.1 million Gaussians and degree-3 harmonics. Adjusted annealing and loss weights, applied an exponential moving average over the last 100 steps and optimized binning, backpropagation and model packing.

3,700 步，容量 310 万点，三阶球谐。调整退火和损失，末尾 100 步使用指数移动平均，优化分桶、反向与模型打包。

Development nomination `run-0010` · Hidden pass · Mean 0.572 dB

Effective source SHA-256 `881f3c5816bd87f4e6a9d5a1c62ef4ba15d97eb695ff4a1bdc7d0e4129ff160a`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout perf-gs-quality --from-agent gemini-4-neon-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`shaders/common/half_pack.slang`](changes/shaders/common/half_pack.slang)
- [`shaders/common/scan.slang`](changes/shaders/common/scan.slang)
- [`shaders/densify/accumulate_iter.slang`](changes/shaders/densify/accumulate_iter.slang)
- [`shaders/densify/score_structure_aware.slang`](changes/shaders/densify/score_structure_aware.slang)
- [`shaders/densify/sh_carry.slang`](changes/shaders/densify/sh_carry.slang)
- [`shaders/export/pack_ply.slang`](changes/shaders/export/pack_ply.slang)
- [`shaders/losses/l1_l2_loss.slang`](changes/shaders/losses/l1_l2_loss.slang)
- [`shaders/losses/ssim_loss.slang`](changes/shaders/losses/ssim_loss.slang)
- [`shaders/optimizers/adam.slang`](changes/shaders/optimizers/adam.slang)
- [`shaders/optimizers/ema.slang`](changes/shaders/optimizers/ema.slang)
- [`shaders/primitives/gaussian/eval.slang`](changes/shaders/primitives/gaussian/eval.slang)
- [`shaders/primitives/gaussian/sh.slang`](changes/shaders/primitives/gaussian/sh.slang)
- [`shaders/rasterize/cluster_cull.slang`](changes/shaders/rasterize/cluster_cull.slang)
- [`shaders/rasterize/tile_binned/backward_persplat.slang`](changes/shaders/rasterize/tile_binned/backward_persplat.slang)
- [`shaders/rasterize/tile_binned/bin_count.slang`](changes/shaders/rasterize/tile_binned/bin_count.slang)
- [`shaders/rasterize/tile_binned/forward.slang`](changes/shaders/rasterize/tile_binned/forward.slang)
- [`shaders/rasterize/tile_binned/projection_backward.slang`](changes/shaders/rasterize/tile_binned/projection_backward.slang)
- [`shaders/rasterize/tile_binned/sh_backward.slang`](changes/shaders/rasterize/tile_binned/sh_backward.slang)
- [`shaders/rasterize/tile_binned/sh_forward.slang`](changes/shaders/rasterize/tile_binned/sh_forward.slang)
- [`shaders/rasterize/tile_binned/tile_ranges.slang`](changes/shaders/rasterize/tile_binned/tile_ranges.slang)
- [`shaders/structure/structure_tensor.slang`](changes/shaders/structure/structure_tensor.slang)
- [`src/trainer/backend/densify/densifier.py`](changes/src/trainer/backend/densify/densifier.py)
- [`src/trainer/backend/densify/morton.py`](changes/src/trainer/backend/densify/morton.py)
- [`src/trainer/backend/export.py`](changes/src/trainer/backend/export.py)
- [`src/trainer/backend/memory/buffers.py`](changes/src/trainer/backend/memory/buffers.py)
- [`src/trainer/backend/memory/primitive_io.py`](changes/src/trainer/backend/memory/primitive_io.py)
- [`src/trainer/backend/optimize/adam.py`](changes/src/trainer/backend/optimize/adam.py)
- [`src/trainer/backend/optimize/ema.py`](changes/src/trainer/backend/optimize/ema.py)
- [`src/trainer/backend/render/losses.py`](changes/src/trainer/backend/render/losses.py)
- [`src/trainer/backend/render/pipeline.py`](changes/src/trainer/backend/render/pipeline.py)
- [`src/trainer/backend/render/rasterizer.py`](changes/src/trainer/backend/render/rasterizer.py)
- [`src/trainer/backend/render/targets.py`](changes/src/trainer/backend/render/targets.py)
- [`src/trainer/config/config.py`](changes/src/trainer/config/config.py)
- [`src/trainer/config/resolve.py`](changes/src/trainer/config/resolve.py)
- [`src/trainer/data/ply.py`](changes/src/trainer/data/ply.py)
- [`src/trainer/data/stereo.py`](changes/src/trainer/data/stereo.py)
- [`src/trainer/frontend/app.py`](changes/src/trainer/frontend/app.py)
- [`src/trainer/frontend/cli.py`](changes/src/trainer/frontend/cli.py)
- [`src/trainer/frontend/schedule.py`](changes/src/trainer/frontend/schedule.py)
- [`src/trainer/frontend/settings.py`](changes/src/trainer/frontend/settings.py)
