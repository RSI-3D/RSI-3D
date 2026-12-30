# GPT-6.2 Sol · PERF-GS quality

Ran 3,100 steps with interleaved sampling across camera pose groups and degree-3 harmonics. Set the post-densification retention ratio to 0.86 and optimized the binning, scan and backward shaders.

3,100 步。按相机位姿分组交错采样，用三阶球谐，增密后保留比例设为 0.86。优化分桶、扫描和反向着色器。

Development nomination `run-0015` · Hidden pass · Mean 0.542 dB

Effective source SHA-256 `cc7c6b47f2711422cd9d0898713eeb538624a8e9a3f1a7fce4aabc5cdc0ad493`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout perf-gs-quality --from-agent gpt-6.2-sol --out ./candidate
```

Changes relative to the task baseline

- [`shaders/common/scan.slang`](changes/shaders/common/scan.slang)
- [`shaders/mip/compute_3d_filter.slang`](changes/shaders/mip/compute_3d_filter.slang)
- [`shaders/rasterize/cluster_cull.slang`](changes/shaders/rasterize/cluster_cull.slang)
- [`shaders/rasterize/tile_binned/backward_persplat.slang`](changes/shaders/rasterize/tile_binned/backward_persplat.slang)
- [`shaders/rasterize/tile_binned/bin_count.slang`](changes/shaders/rasterize/tile_binned/bin_count.slang)
- [`shaders/rasterize/tile_binned/bin_emit.slang`](changes/shaders/rasterize/tile_binned/bin_emit.slang)
- [`shaders/rasterize/tile_binned/depth_order.slang`](changes/shaders/rasterize/tile_binned/depth_order.slang)
- [`shaders/rasterize/tile_binned/forward.slang`](changes/shaders/rasterize/tile_binned/forward.slang)
- [`shaders/rasterize/tile_binned/sh_backward.slang`](changes/shaders/rasterize/tile_binned/sh_backward.slang)
- [`shaders/rasterize/tile_binned/splat_tiles.slang`](changes/shaders/rasterize/tile_binned/splat_tiles.slang)
- [`src/trainer/backend/compute/algorithms.py`](changes/src/trainer/backend/compute/algorithms.py)
- [`src/trainer/backend/compute/gpu.py`](changes/src/trainer/backend/compute/gpu.py)
- [`src/trainer/backend/compute/kernels.py`](changes/src/trainer/backend/compute/kernels.py)
- [`src/trainer/backend/export.py`](changes/src/trainer/backend/export.py)
- [`src/trainer/backend/memory/primitive_io.py`](changes/src/trainer/backend/memory/primitive_io.py)
- [`src/trainer/backend/optimize/adam.py`](changes/src/trainer/backend/optimize/adam.py)
- [`src/trainer/backend/render/backward.py`](changes/src/trainer/backend/render/backward.py)
- [`src/trainer/backend/render/rasterizer.py`](changes/src/trainer/backend/render/rasterizer.py)
- [`src/trainer/backend/render/targets.py`](changes/src/trainer/backend/render/targets.py)
- [`src/trainer/config/config.py`](changes/src/trainer/config/config.py)
- [`src/trainer/config/resolve.py`](changes/src/trainer/config/resolve.py)
- [`src/trainer/frontend/app.py`](changes/src/trainer/frontend/app.py)
- [`src/trainer/frontend/cli.py`](changes/src/trainer/frontend/cli.py)
- [`src/trainer/frontend/densification.py`](changes/src/trainer/frontend/densification.py)
- [`src/trainer/frontend/reporting/training_reporter.py`](changes/src/trainer/frontend/reporting/training_reporter.py)
- [`src/trainer/frontend/sampling.py`](changes/src/trainer/frontend/sampling.py)
- [`src/trainer/frontend/settings.py`](changes/src/trainer/frontend/settings.py)
