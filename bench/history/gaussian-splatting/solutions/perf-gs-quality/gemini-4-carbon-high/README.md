# Gemini 4 Carbon · PERF-GS quality

Carbon changed the Gaussian growth budget and spherical harmonic schedule, then restored full pixel sampling for the final refinement steps.

调整高斯增密预算和球谐升阶时机，在训练末段恢复全像素采样，细化画面。

Development nomination `run-0005` · Hidden pass · Mean 0.618 dB

Effective source SHA-256 `3d490f6738c8125e29d6026dc60b72c2217ee43bc260128bd496c027bae37919`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout perf-gs-quality --from-agent gemini-4-carbon-high --out ./candidate
```

Changes relative to the task baseline

- [`shaders/common/scan.slang`](changes/shaders/common/scan.slang)
- [`shaders/losses/l1_l2_loss.slang`](changes/shaders/losses/l1_l2_loss.slang)
- [`shaders/losses/ssim_loss.slang`](changes/shaders/losses/ssim_loss.slang)
- [`shaders/optimizers/adam.slang`](changes/shaders/optimizers/adam.slang)
- [`shaders/primitives/gaussian/export_ply.slang`](changes/shaders/primitives/gaussian/export_ply.slang)
- [`shaders/rasterize/tile_binned/backward_persplat.slang`](changes/shaders/rasterize/tile_binned/backward_persplat.slang)
- [`shaders/rasterize/tile_binned/bin_count.slang`](changes/shaders/rasterize/tile_binned/bin_count.slang)
- [`shaders/rasterize/tile_binned/depth_order.slang`](changes/shaders/rasterize/tile_binned/depth_order.slang)
- [`shaders/rasterize/tile_binned/forward.slang`](changes/shaders/rasterize/tile_binned/forward.slang)
- [`shaders/rasterize/tile_binned/sh_backward.slang`](changes/shaders/rasterize/tile_binned/sh_backward.slang)
- [`shaders/rasterize/tile_binned/tile_ranges.slang`](changes/shaders/rasterize/tile_binned/tile_ranges.slang)
- [`src/trainer/backend/compute/algorithms.py`](changes/src/trainer/backend/compute/algorithms.py)
- [`src/trainer/backend/compute/device.py`](changes/src/trainer/backend/compute/device.py)
- [`src/trainer/backend/compute/gpu.py`](changes/src/trainer/backend/compute/gpu.py)
- [`src/trainer/backend/densify/removal.py`](changes/src/trainer/backend/densify/removal.py)
- [`src/trainer/backend/densify/statistics.py`](changes/src/trainer/backend/densify/statistics.py)
- [`src/trainer/backend/densify/structure_densifier.py`](changes/src/trainer/backend/densify/structure_densifier.py)
- [`src/trainer/backend/export.py`](changes/src/trainer/backend/export.py)
- [`src/trainer/backend/memory/buffers.py`](changes/src/trainer/backend/memory/buffers.py)
- [`src/trainer/backend/memory/primitive_io.py`](changes/src/trainer/backend/memory/primitive_io.py)
- [`src/trainer/backend/optimize/adam.py`](changes/src/trainer/backend/optimize/adam.py)
- [`src/trainer/backend/optimize/regularization.py`](changes/src/trainer/backend/optimize/regularization.py)
- [`src/trainer/backend/render/backward.py`](changes/src/trainer/backend/render/backward.py)
- [`src/trainer/backend/render/losses.py`](changes/src/trainer/backend/render/losses.py)
- [`src/trainer/backend/render/pipeline.py`](changes/src/trainer/backend/render/pipeline.py)
- [`src/trainer/backend/render/rasterizer.py`](changes/src/trainer/backend/render/rasterizer.py)
- [`src/trainer/backend/render/stbn_mask.py`](changes/src/trainer/backend/render/stbn_mask.py)
- [`src/trainer/backend/render/stbn_table.py`](changes/src/trainer/backend/render/stbn_table.py)
- [`src/trainer/backend/render/targets.py`](changes/src/trainer/backend/render/targets.py)
- [`src/trainer/config/config.py`](changes/src/trainer/config/config.py)
- [`src/trainer/config/resolve.py`](changes/src/trainer/config/resolve.py)
- [`src/trainer/data/lens_calibration.py`](changes/src/trainer/data/lens_calibration.py)
- [`src/trainer/data/ply.py`](changes/src/trainer/data/ply.py)
- [`src/trainer/data/stereo.py`](changes/src/trainer/data/stereo.py)
- [`src/trainer/frontend/app.py`](changes/src/trainer/frontend/app.py)
- [`src/trainer/frontend/cli.py`](changes/src/trainer/frontend/cli.py)
- [`src/trainer/frontend/sampling.py`](changes/src/trainer/frontend/sampling.py)
- [`src/trainer/frontend/scene.py`](changes/src/trainer/frontend/scene.py)
- [`src/trainer/frontend/schedule.py`](changes/src/trainer/frontend/schedule.py)
- [`src/trainer/frontend/settings.py`](changes/src/trainer/frontend/settings.py)
- [`src/trainer/frontend/viewer/session.py`](changes/src/trainer/frontend/viewer/session.py)
