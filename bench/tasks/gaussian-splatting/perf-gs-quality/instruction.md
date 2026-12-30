# PERF-GS quality improvement

Quality within a time budget · 2 h of development per agent · 2 hidden scenes

## Objective

Improve the mean signed PSNR gain in dB against Balanced. On Dev, the time limit for each scene and seed equals its paired Balanced time plus the larger of 5% of that time and the sample standard deviation of five baseline times (seeds 0–4) for the same scene and split. Use the paired PSNR as the anchor. A baseline reproduction scores 0 dB.

## Development

Develop with seed 0 on room, garden, truck. Every scene must qualify separately.

Both local profiling and official fitting receive only the training views and their filtered COLMAP tracks. In Dev, room uses 272 training views and 39 held-out views, garden 161 and 24, and truck 219 and 32. Train on every supplied training view. The judge already made the split.

For final replay and independent Test, each seed and scene uses three fresh complete processes with independent caches. If max/min exceeds 1.05 or a fit incurs 32 or more major faults, the judge collects five fits. The middle three must agree within 5% and at most two fits may have a fault burst. The median-time fit supplies both the clock and the exact model judged. Unresolved measurements require infrastructure review. The three seed objectives are averaged once.

The judge stages the decoded arrays and filtered camera tracks in read-only RAM and assigns four physical CPU cores. The host times the complete Vulkan training process, including startup, shader compilation, all GPU uploads, fitting, export and exit. Only fixed CPU preprocessing and independent judging are outside this clock. The image residency setting cannot move uploads outside the timed interval.

For Dev the judge uses the single-fit policy. The broker credits fixed input staging, judge controls and invalidated fits to the Dev budget. If host resource counters flag an anomaly, the judge checks the original on the same GPU. A confirmed infrastructure fault triggers a retry of the frozen submission. The judge records its timing decisions.

## Submission contract

Edit `src/` and `shaders/`. Train with the Balanced preset and export a valid PLY for the frozen renderer.

<!-- dev-reference -->

The [shared rules](../../../docs/gaussian-splatting/AGENT.md) apply to this task.

## Previous Dev measurements · RTX 4090

These figures come from earlier runs. Live evaluations use the paired baseline for the assigned GPU.

### Seed-0 Dev reference measurements

```text
scene views seconds psnr ssim lpips
room 39 35.66094770 32.19424888 0.93064098 0.18787020
garden 24 41.96151268 27.18518225 0.83932151 0.15371206
truck 32 29.98665865 26.21381730 0.88969401 0.12480524
```

### Dev quality over baseline seeds 0–4 (mean ± sample SD)

```text
scene  PSNR (dB)  SSIM  LPIPS
room  32.102037 ± 0.096464  0.929836 ± 0.001110  0.188064 ± 0.000253
garden  27.149185 ± 0.023041  0.838469 ± 0.000512  0.155009 ± 0.000844
truck  26.208478 ± 0.018551  0.889537 ± 0.000111  0.126215 ± 0.000829
```

### Dev time limits in seconds

```text
scene sample_sd max_seconds
room 0.73942026 37.443995085033
garden 0.88302070 44.059588319247
truck 0.48410898 31.485991578328
```
