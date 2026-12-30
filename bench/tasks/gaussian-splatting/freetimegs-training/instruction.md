# FreeTimeGS training acceleration

Dynamic reconstruction · 6 h of development per agent · 2 hidden scenes

## Objective

Start from each supplied RoMa/UFM init.pt and train camera color parameters from scratch. The sandbox maps the admitted training camera RGBs and blanks excluded cameras. Produce gaussians.pt and color_correctors.pt. The frozen judge scores 300 cam00 frames, using the mean training-camera color transform for both baseline and candidate on every scene. The host charges the entire fitting process including candidate compilation, loading and export.

## Development

Develop with seed 0 on coffee, beef. Every scene must qualify separately.

Maximize the arithmetic mean of the per-scene ratios (baseline divided by candidate). Every scene ratio must be at least 0.95.

Local and official fitting mask RGB, intrinsics and extrinsics of excluded cameras. The judge retains the original poses and targets.

Full runs use `FTGS_TAIL_AVERAGE=1`.

## Submission contract

Edit the `ftgspp.train` package. The evaluator supplies `config.toml` and a result directory with `init.pt`. The balanced sampler and tail averaging are enabled. Preserve the native output layout.

<!-- dev-reference -->

The [shared rules](../../../docs/gaussian-splatting/AGENT.md) apply to this task.

## Previous Dev measurements · RTX 4090

These figures come from earlier runs. Live evaluations use the paired baseline for the assigned GPU.

The earlier Dev run used raw color on Coffee. The current evaluator averages training-camera corrections on both scenes.

### Seed-0 Dev reference measurements

```text
scene views seconds psnr ssim lpips
coffee 300 763.83958767 29.76405013 0.92353717 0.09237024
beef 300 845.65882709 34.63927010 0.96093008 0.06465427
```

### Dev quality over baseline seeds 0–4 (mean ± sample SD)

```text
scene  PSNR (dB)  SSIM  LPIPS
coffee  29.771938 ± 0.125839  0.923880 ± 0.000243  0.092427 ± 0.000295
beef  34.524973 ± 0.086456  0.960623 ± 0.000256  0.064946 ± 0.000307
```
