# Scaffold-GS rendering acceleration

Neural rendering · 1 h of development per agent · 2 hidden scenes

## Objective

Minimize the time to produce RGB frames on the assigned GPU. Three fresh processes warm up on a synthetic camera and render every prescribed camera once in shuffled order. The judge starts its CUDA clock before releasing the poses and stops it after taking a private GPU snapshot of the complete sweep. The interval includes rendering, RGB conversion, device copies and dispatch gaps. Host readback, hashing and quality evaluation follow the interval. The reported time per frame is the median of the three sweep times divided by the number of views. Each view must have identical pixels across all three sweeps. The judge evaluates those exact pixels. Setup including warm-up may add at most 10 seconds and 2 GiB to the paired reference, with absolute caps of 180 seconds and 20 GiB.

## Development

Develop with seed 0 on room, garden, truck.

The speed score is the arithmetic mean of the per-scene ratios, including slowdowns. Each numerator is the mean of five complete baseline runs on the same physical 24 GiB GPU, scene and seed.

GLM headers are supplied read-only at the extension include paths. Build in a scratch copy to keep generated files outside /work/src. The original headers are supplied again during official replay.

## Submission contract

Edit `gaussian_renderer/` and `submodules/`. The driver loads the frozen scene and MLPs in `/checkpoints/<scene>`. It calls `gaussian_renderer.prepare(model, pipe, bg)` when supplied, or `prefilter_voxel` and `render`. Return an RGB tensor for each camera.

<!-- dev-reference -->

The [shared rules](../../../docs/gaussian-splatting/AGENT.md) apply to this task.

## Previous Dev measurements · RTX 4090

These figures come from earlier runs. Live evaluations use the paired baseline for the assigned GPU.

Default Dev rendering time is 4.94 ms/frame (mean across Dev scenes and 24 GiB reference GPUs).

### Seed-0 Dev reference measurements

```text
scene views PSNR (dB) SSIM LPIPS
room 39 32.15800579 0.93217873 0.26840738
garden 24 27.29041346 0.85059517 0.15753865
truck 32 25.83797914 0.88609597 0.17398234
```

### Dev quality over baseline seeds 0–4 (mean ± sample SD)

```text
scene  PSNR (dB)  SSIM  LPIPS
room  32.158006 ± 0.000000  0.932179 ± 0.000000  0.268407 ± 0.000000
garden  27.290413 ± 0.000000  0.850595 ± 0.000000  0.157539 ± 0.000000
truck  25.837979 ± 0.000000  0.886096 ± 0.000000  0.173982 ± 0.000000
```
