# FastGS training acceleration

Static reconstruction · 3 h of development per agent · 2 hidden scenes

## Objective

Start from the supplied COLMAP points. The frozen commands preserve the upstream dataset presets. Training-view stereo and other general preprocessing are allowed within the fitting time. Return one standard FastGS PLY. The judge reloads and renders all prescribed cameras.

## Development

Develop with seed 0 on room, garden, truck. Every scene must qualify separately.

Maximize the arithmetic mean of the per-scene ratios (baseline divided by candidate). Every scene ratio must be at least 0.95. Both sides use host monotonic time from launch to successful export, including candidate setup, compilation, fitting and output. Frozen common data staging and independent judging are outside this interval.

Both local profiling and official fitting receive only the training views and their filtered COLMAP tracks. In Dev, room uses 272 training views and 39 held-out views, garden 161 and 24, and truck 219 and 32. Train on every supplied training view. The judge already made the split.

GLM headers are supplied read-only at the extension include paths. Build in a scratch copy to keep generated files outside /work/src. The original headers are supplied again during official replay.

## Submission contract

Edit the training pipeline and kernels in `/work/src`. Keep the supplied `train.py` interface. Use `/compiled` for the baseline CUDA library and `/baseline/commands.json` for the original commands. The independent renderer is fixed.

<!-- dev-reference -->

The [shared rules](../../../docs/gaussian-splatting/AGENT.md) apply to this task.

## Previous Dev measurements · RTX 4090

These figures come from earlier runs. Live evaluations use the paired baseline for the assigned GPU.

### Seed-0 Dev reference measurements

```text
scene views seconds gaussians psnr ssim lpips
room 39 161.28871117 205349 31.79867965 0.92031122 0.21707762
garden 24 226.57870318 741930 27.23778884 0.83669680 0.17363099
truck 32 123.69117830 252132 25.78481120 0.87652892 0.17671518
```

### Dev quality over baseline seeds 0–4 (mean ± sample SD)

```text
scene  PSNR (dB)  SSIM  LPIPS
room  31.833553 ± 0.059700  0.920494 ± 0.000192  0.216711 ± 0.000541
garden  27.209846 ± 0.025969  0.836843 ± 0.000320  0.173187 ± 0.000565
truck  25.749113 ± 0.026606  0.876408 ± 0.000200  0.177583 ± 0.000519
```
