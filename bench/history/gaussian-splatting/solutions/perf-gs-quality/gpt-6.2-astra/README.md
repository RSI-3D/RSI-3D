# GPT-6.2 Astra · PERF-GS quality

Trained for 6,225 steps with degree-3 spherical harmonics and a capacity of about 1.96 million Gaussians. Optimized the backward pass, harmonic updates and target image delivery. Adjusted the densification cutoff, increased the L2 weight late in training and averaged parameters.

6,225 步，最高三阶球谐，容量约 196 万点。优化反向、球谐更新与目标图供给，调整增密截止点，训练后段提高 L2 权重并平均参数。

Development nomination `run-0031` · Hidden pass · Mean 0.897 dB

Effective source SHA-256 `d1996430dfa285c44c700c25ae1e96deb2cb35f221fc5f8749b28491b6164951`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout perf-gs-quality --from-agent gpt-6.2-astra --out ./candidate
```

Changes relative to the task baseline

- [`shaders/common/fixed_point.slang`](changes/shaders/common/fixed_point.slang)
- [`shaders/densify/accumulate_iter.slang`](changes/shaders/densify/accumulate_iter.slang)
- [`shaders/densify/decide_actions_simple.slang`](changes/shaders/densify/decide_actions_simple.slang)
- [`shaders/densify/decide_actions_structure.slang`](changes/shaders/densify/decide_actions_structure.slang)
- [`shaders/densify/score_structure_aware.slang`](changes/shaders/densify/score_structure_aware.slang)
- [`shaders/densify/split_and_clone.slang`](changes/shaders/densify/split_and_clone.slang)
- [`shaders/densify/split_anisotropic.slang`](changes/shaders/densify/split_anisotropic.slang)
- [`shaders/losses/l1_l2_loss.slang`](changes/shaders/losses/l1_l2_loss.slang)
- [`shaders/losses/sample_target.slang`](changes/shaders/losses/sample_target.slang)
- [`shaders/losses/ssim_loss.slang`](changes/shaders/losses/ssim_loss.slang)
- [`shaders/mip/compute_3d_filter.slang`](changes/shaders/mip/compute_3d_filter.slang)
- [`shaders/optimizers/adam.slang`](changes/shaders/optimizers/adam.slang)
- [`shaders/optimizers/model_average.slang`](changes/shaders/optimizers/model_average.slang)
- [`shaders/primitives/gaussian/export.slang`](changes/shaders/primitives/gaussian/export.slang)
- [`shaders/rasterize/cluster_cull.slang`](changes/shaders/rasterize/cluster_cull.slang)
- [`shaders/rasterize/tile_binned/backward_persplat.slang`](changes/shaders/rasterize/tile_binned/backward_persplat.slang)
- [`shaders/rasterize/tile_binned/bin_count.slang`](changes/shaders/rasterize/tile_binned/bin_count.slang)
- [`shaders/rasterize/tile_binned/forward.slang`](changes/shaders/rasterize/tile_binned/forward.slang)
- [`shaders/rasterize/tile_binned/sh_adam.slang`](changes/shaders/rasterize/tile_binned/sh_adam.slang)
- [`shaders/rasterize/tile_binned/sh_backward.slang`](changes/shaders/rasterize/tile_binned/sh_backward.slang)
- [`shaders/rasterize/tile_binned/tile_ranges.slang`](changes/shaders/rasterize/tile_binned/tile_ranges.slang)
- [`shaders/structure/structure_tensor.slang`](changes/shaders/structure/structure_tensor.slang)
- [`src/trainer/backend/compute/device.py`](changes/src/trainer/backend/compute/device.py)
- [`src/trainer/backend/compute/kernels.py`](changes/src/trainer/backend/compute/kernels.py)
- [`src/trainer/backend/densify/densifier.py`](changes/src/trainer/backend/densify/densifier.py)
- [`src/trainer/backend/densify/statistics.py`](changes/src/trainer/backend/densify/statistics.py)
- [`src/trainer/backend/densify/structure_tensor.py`](changes/src/trainer/backend/densify/structure_tensor.py)
- [`src/trainer/backend/export.py`](changes/src/trainer/backend/export.py)
- [`src/trainer/backend/memory/buffers.py`](changes/src/trainer/backend/memory/buffers.py)
- [`src/trainer/backend/memory/primitive_io.py`](changes/src/trainer/backend/memory/primitive_io.py)
- [`src/trainer/backend/optimize/adam.py`](changes/src/trainer/backend/optimize/adam.py)
- [`src/trainer/backend/render/backward.py`](changes/src/trainer/backend/render/backward.py)
- [`src/trainer/backend/render/losses.py`](changes/src/trainer/backend/render/losses.py)
- [`src/trainer/backend/render/mip_filter.py`](changes/src/trainer/backend/render/mip_filter.py)
- [`src/trainer/backend/render/pipeline.py`](changes/src/trainer/backend/render/pipeline.py)
- [`src/trainer/backend/render/rasterizer.py`](changes/src/trainer/backend/render/rasterizer.py)
- [`src/trainer/backend/render/targets.py`](changes/src/trainer/backend/render/targets.py)
- [`src/trainer/config/config.py`](changes/src/trainer/config/config.py)
- [`src/trainer/config/resolve.py`](changes/src/trainer/config/resolve.py)
- [`src/trainer/data/ply.py`](changes/src/trainer/data/ply.py)
- [`src/trainer/frontend/app.py`](changes/src/trainer/frontend/app.py)
- [`src/trainer/frontend/cli.py`](changes/src/trainer/frontend/cli.py)
- [`src/trainer/frontend/profiling/instrumentation.py`](changes/src/trainer/frontend/profiling/instrumentation.py)
- [`src/trainer/frontend/sampling.py`](changes/src/trainer/frontend/sampling.py)
- [`src/trainer/frontend/schedule.py`](changes/src/trainer/frontend/schedule.py)
- [`src/trainer/frontend/settings.py`](changes/src/trainer/frontend/settings.py)
- [`src/trainer/frontend/viewer/viewer.py`](changes/src/trainer/frontend/viewer/viewer.py)
