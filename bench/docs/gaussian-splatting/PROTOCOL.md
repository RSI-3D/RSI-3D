# Protocol v1

A run consists of a fixed task, development budget, GPU, starting source tree and evaluator. Edit one general method and reuse it across all scenes and seeds. An input-dependent policy may use observed geometry and training signals. Selecting presets from a scene name, paths, resolution or camera-count fingerprints is prohibited.

## Reference and development

1. Calibrate the original modified source on the local device for seeds 0 through 4. The cache separates GPU UUIDs, evaluator fingerprints, input identities and timing regimes. Rendering uses five timing repetitions per seed and scene. Each repetition consists of three shuffled sweeps. The reference averages frame and setup times and keeps the largest setup memory reading.
2. Start the development clock after environment preparation and calibration. Run the editor on one GPU. The broker freezes an overlay before queuing the judge. Each trial starts from the supplied tree plus the frozen overlay, so omitted baseline files are inherited. CUDA builds run offline. Build time is amortized over scenes in the timed training and pruning tasks.
3. Evaluate Dev seed 0 against baseline seed 0. The quality allowance for a metric is the larger of its sample standard deviation across five baseline seeds and its floor. Floors are 0.05 dB PSNR, 0.001 SSIM and 0.002 LPIPS. Apply these checks per scene, or to the mean across scenes for tttLRM with its additional per-scene PSNR guard.
4. Keep the highest qualifying full Dev score. A diagnostic uses a single scene and is ineligible. Compilation, execution errors and invalid trials never replace a nomination. Freeze a single source SHA-256 before final scoring.

### What the agent sees

The broker writes the assigned [task](../../tasks/gaussian-splatting/) and [common rules](AGENT.md) to the same card as the seed-0 reference and the five-seed quality statistics. For rendering it reports device-specific time per scene. For PERF-GS it reports the actual Dev time caps. For tttLRM it computes quality variation across five scene means. The agent can see the original implementation and Dev inputs. Independent test references stay outside the editor.

Full Dev feedback includes measurements, paired baselines, signed margins, failed constraints and scene objectives. The diagnostic `three_seed_preview` assumes the observed seed-0 quality change persists across Dev seeds 1–3. It compares the change to one SD of those baseline seeds, with the favorable sign for each metric. This sensitivity check cannot affect selection. The final verdict follows the three-sigma protocol below.

For PERF-GS, the broker credits fixed input staging, judge control runs and fits invalidated by those controls. A slow submission alone never earns credit. The response reports the credit for that request and the run records the total. The candidate's measured time and task time cap stay unchanged.

## Final measurements

Replay uses the Dev scenes. Test requires independent scenes. Both run seeds 1, 2 and 3. Use the same input and seed on the reference and candidate sides. The five-seed calibration and three-seed final comparison have different roles.

For each quality metric, first average scenes within each baseline seed. Compute the sample standard deviation σ of those **three** means. Compare the average candidate metric with the average baseline metric using these tolerances.

| Metric | Permitted loss |
| --- | --- |
| PSNR | max(0.10 dB, 3σ) |
| SSIM | max(0.002, 3σ) |
| LPIPS | max(0.002, 3σ) in the increasing direction |

All signed margins must be nonnegative up to 1e−12. Average per-scene ratios within a seed, then average the three seed objectives. For tttLRM memory, each seed uses the largest reference peak divided by the largest candidate peak over its scenes. PERF-GS uses candidate minus baseline PSNR in dB. Final checks on time budgets and per-scene quality use the three-seed means. See [the scoring implementation](../../harness/gaussian-splatting/rsi3d/scoring.py).

| Task family | Measurement and additional constraints |
| --- | --- |
| Training | Host process wall time through export, including amortized build. The independent judge reloads the output. FreeTimeGS applies the mean training-camera color transform on both sides. |
| Rendering | Private host-controlled CUDA timing from camera release through capture of every RGB result. Three fresh workers must agree on the output. Use the median sweep. Setup must stay within baseline plus 10 s and 2 GiB, with absolute limits of 180 s and 20 GiB. |
| PERF-GS quality | Shared targets are prepared outside the clock. Model-specific work and export are timed. The final judge takes the middle fit of three repetitions, extends to five under instability and rejects unresolved timing faults. The time allowance is max(1 sample SD, 5% of reference time). |
| OMG4 | Count Gaussians after reloading the recovered model. The total time for ranking and recovery is limited to 1.20 times reference time. |
| tttLRM inference | Host time from release of actual inputs to receipt of sealed FP32 Gaussians, excluding subsequent persistence and teardown. |
| tttLRM memory | Maximum of NVML and reported device peak. Per-scene runtime is capped at 1.25 times the reference. Both tttLRM tasks use a host cgroup limit of 8 GiB, a locked-memory limit of 512 MiB and a per-scene PSNR guard of 0.30 dB. |

Each scene must reach a ratio of 0.95 on training, pruning, inference and memory. Rendering has no such floor. Calibration failures and invalid measurement conditions are errors. They do not generate fabricated scores.

## Aggregation

For a ratio r the task points equal 100 × (1 − 1/r). For a PSNR gain d the task points equal 100 × (1 − 10^(−d/10)). The default points field includes measured results that missed a constraint. The strict_points field assigns zero to those results. Always report passed and failed alongside the objective. A complete suite averages eight tasks with equal weight.

The archive contains earlier development receipts and version labels. The new runner uses one published protocol and fresh local references. Compare historical claims with the archived receipts, and compare local methods on the same device and split.
