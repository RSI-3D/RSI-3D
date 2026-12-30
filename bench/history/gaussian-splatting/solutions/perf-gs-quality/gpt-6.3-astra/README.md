# GPT-6.3 Astra · PERF-GS quality

Trained for 5,020 steps with a cap of 2.35 million Gaussians, increasing the harmonic degree every 760 steps. Scaled geometric learning rates by projected size and split Gaussians symmetrically along the principal axis. Increased L2 and reduced SSIM weighting late in training, and fused projection and harmonic updates.

5,020 步，容量 235 万点，每 760 步增加一阶球谐。按投影尺度调几何学习率，沿主轴对称分裂，后期提高 L2、降低 SSIM 损失权重，融合投影及球谐更新。

Development nomination `run-0032` · Hidden pass · Mean 0.981 dB

Effective source SHA-256 `b0cafd4992c8f794e5f5d81c86e26d9e6addb79a6110f5cdec19d828f95ece93`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout perf-gs-quality --from-agent gpt-6.3-astra --out ./candidate
```

Changes relative to the task baseline

- [`shaders/densify/split_and_clone.slang`](changes/shaders/densify/split_and_clone.slang)
- [`shaders/losses/ssim_loss.slang`](changes/shaders/losses/ssim_loss.slang)
- [`shaders/optimizers/adam.slang`](changes/shaders/optimizers/adam.slang)
- [`shaders/optimizers/project_step.slang`](changes/shaders/optimizers/project_step.slang)
- [`shaders/optimizers/sh_update.slang`](changes/shaders/optimizers/sh_update.slang)
- [`shaders/primitives/gaussian/accutile.slang`](changes/shaders/primitives/gaussian/accutile.slang)
- [`shaders/rasterize/cluster_cull.slang`](changes/shaders/rasterize/cluster_cull.slang)
- [`shaders/rasterize/tile_binned/backward_persplat.slang`](changes/shaders/rasterize/tile_binned/backward_persplat.slang)
- [`shaders/rasterize/tile_binned/bin_count.slang`](changes/shaders/rasterize/tile_binned/bin_count.slang)
- [`shaders/rasterize/tile_binned/forward.slang`](changes/shaders/rasterize/tile_binned/forward.slang)
- [`shaders/rasterize/tile_binned/projection_backward.slang`](changes/shaders/rasterize/tile_binned/projection_backward.slang)
- [`shaders/rasterize/tile_binned/splat_tiles.slang`](changes/shaders/rasterize/tile_binned/splat_tiles.slang)
- [`src/trainer/backend/optimize/adam.py`](changes/src/trainer/backend/optimize/adam.py)
- [`src/trainer/backend/render/backward.py`](changes/src/trainer/backend/render/backward.py)
- [`src/trainer/backend/render/pipeline.py`](changes/src/trainer/backend/render/pipeline.py)
- [`src/trainer/backend/render/rasterizer.py`](changes/src/trainer/backend/render/rasterizer.py)
- [`src/trainer/backend/render/targets.py`](changes/src/trainer/backend/render/targets.py)
- [`src/trainer/config/config.py`](changes/src/trainer/config/config.py)
- [`src/trainer/config/resolve.py`](changes/src/trainer/config/resolve.py)
- [`src/trainer/frontend/app.py`](changes/src/trainer/frontend/app.py)
- [`src/trainer/frontend/schedule.py`](changes/src/trainer/frontend/schedule.py)
- [`src/trainer/frontend/settings.py`](changes/src/trainer/frontend/settings.py)
