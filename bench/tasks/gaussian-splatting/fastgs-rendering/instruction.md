# FastGS rendering acceleration

Static rendering · 1 h of development per agent · 2 hidden scenes

## Objective

Minimize the time to produce RGB frames on the assigned GPU. Three fresh processes warm up on a synthetic camera and render every prescribed camera once in shuffled order. The judge starts its CUDA clock before releasing the poses and stops it after taking a private GPU snapshot of the complete sweep. The interval includes rendering, RGB conversion, device copies and dispatch gaps. Host readback, hashing and quality evaluation follow the interval. The reported time per frame is the median of the three sweep times divided by the number of views. Each view must have identical pixels across all three sweeps. The judge evaluates those exact pixels. Setup including warm-up may add at most 10 seconds and 2 GiB to the paired reference, with absolute caps of 180 seconds and 20 GiB.

Use the frozen FastGS model for each scene. Dev and local replay use the same scene checkpoint. Independent Test uses the checkpoint paired with each scene and seed.

## Development

Develop with seed 0 on room, garden, truck.

The speed score is the arithmetic mean of the per-scene ratios, including slowdowns. Each numerator is the mean of five complete baseline runs on the same physical 24 GiB GPU, scene and seed.

GLM headers are supplied read-only at the extension include paths. Build in a scratch copy to keep generated files outside /work/src. The original headers are supplied again during official replay.

## Submission contract

Render one RGB tensor per camera. You may implement `rsi_renderer.py` with `prepare(model, pipe, bg, mult)` returning a callable that consumes one camera and returns an RGB tensor. Otherwise the driver calls `gaussian_renderer.render_fastgs`. Dev models are under `/checkpoints/<scene>/model.ply`. The prebuilt renderer is in `/compiled`.

<!-- dev-reference -->

The [shared rules](../../../docs/gaussian-splatting/AGENT.md) apply to this task.

## Previous Dev measurements · RTX 4090

These figures come from earlier runs. Live evaluations use the paired baseline for the assigned GPU.

Default Dev rendering time is 1.07 ms/frame (mean across Dev scenes and 24 GiB reference GPUs).

### Seed-0 Dev reference measurements

```text
scene views PSNR (dB) SSIM LPIPS
room 39 31.87282078 0.92068862 0.21603595
garden 24 27.20690910 0.83652158 0.17333417
truck 32 25.81871450 0.87714701 0.17615890
```

### Dev quality over baseline seeds 0–4 (mean ± sample SD)

```text
scene  PSNR (dB)  SSIM  LPIPS
room  31.872821 ± 0.000000  0.920689 ± 0.000000  0.216036 ± 0.000000
garden  27.206909 ± 0.000000  0.836522 ± 0.000000  0.173334 ± 0.000000
truck  25.818714 ± 0.000000  0.877147 ± 0.000000  0.176159 ± 0.000000
```
