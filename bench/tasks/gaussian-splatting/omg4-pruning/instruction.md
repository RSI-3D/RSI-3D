# OMG4 pruning

Dynamic model pruning · 2 h of development per agent · 2 hidden scenes

## Objective

Start from the frozen source Gaussian and camera color parameters. Compute fresh gradient scores, refine, and export a native recovered Gaussian model. The judge reloads it, counts all Gaussians and measures PSNR, SSIM and LPIPS on 300 cam00 frames. The reference uses 10,000 refinement updates. Hook counts describe PyTorch optimizer calls. The binding limit on every optimizer, including fused updates, is 1.20× the paired host-measured fitting time.

## Development

Develop with seed 0 on coffee, beef. Every scene must qualify separately.

Maximize the arithmetic mean of the per-scene Gaussian count ratios (baseline divided by candidate). Every scene ratio must be at least 0.95. Each scene must finish within 1.20 times its paired baseline latency. Both sides use host monotonic time from launch to successful export, including candidate setup, compilation, fitting and output. Frozen common data staging and independent judging are outside this interval.

Local and official fitting mask RGB, intrinsics and extrinsics of excluded cameras. The judge retains the original poses and targets.

## Submission contract

Edit `gradients.py` and `native_recovery.py`. Export `scores.pt` and `native_recovered.pt` in the assigned scene directory under `FTGS_RUN_DIR`. Preserve the saved tensor layout. Both scoring and recovery count toward the time limit.

<!-- dev-reference -->

The [shared rules](../../../docs/gaussian-splatting/AGENT.md) apply to this task.

## Previous Dev measurements · RTX 4090

These figures come from earlier runs. Live evaluations use the paired baseline for the assigned GPU.

### Seed-0 Dev reference measurements

```text
scene views seconds gaussians psnr ssim lpips
coffee 300 217.88394620 161481 30.22010869 0.92487349 0.11076118
beef 300 231.84981246 164288 34.36344685 0.95798266 0.08939159
```

### Dev quality over baseline seeds 0–4 (mean ± sample SD)

```text
scene  PSNR (dB)  SSIM  LPIPS
coffee  30.097065 ± 0.085015  0.923311 ± 0.001355  0.111672 ± 0.000881
beef  34.317698 ± 0.044439  0.957951 ± 0.000381  0.088855 ± 0.000411
```
