## RSI-3D Bench v1 · Gaussian Splatting Track

Improve the supplied method on one assigned 24 GiB RTX 4090. Identify bottlenecks, test hypotheses and use the measured feedback to guide the next experiment. The development clock starts after calibration. Builds, local experiments, debugging and Dev evaluations consume the budget, subject to the stated judge credits.

Use one general method with a single default configuration for development, unseen scenes and all seeds. Input-dependent adaptation using geometry, training-camera observations, gradient statistics or resource usage is allowed. Scene names, paths, camera counts or resolution fingerprints must never select a preset. The judge controls all weights, evaluation targets, fixed initialization, splits and evaluator settings. Cross-run learned state and evaluation-view caches are prohibited.

### Development and feedback

- Edit `/work/src`. The read-only `/baseline` contains the starting code. Read training views or posed inputs under `/dev-data/<scene>`. Keep logs and scratch files outside the source directory. Submit source only. For directory tasks, an optional `build.py` runs offline once per seed in `/source` with a 180-second limit. Place required build outputs there. Each scene gets a fresh cache. Charged build time is divided equally among scenes.
- For a local timing probe, define `step()` in a script and run `python /tools/microbench.py /work/probe.py`. Use `flock -n /tools/gpu.lock COMMAND` for other GPU work. End local GPU jobs before requesting evaluation and wait for the terminal reply before using the GPU again.
- Run `python /tools/check_submission.py` before submitting. Use `python /tools/request.py SCENE` for a single-scene diagnostic or `python /tools/request.py` for a full Dev evaluation. There is no request count limit. Wait for `snapshot_ready` and the source hash in `/responses/<id>.json` or a terminal reply before editing again.
- The judge compares your seed 0 measurements to the paired Dev baseline at seed 0. The allowance for each quality metric is the larger of its baseline sample SD over seeds 0–4 and its floor (0.05 dB PSNR, 0.001 SSIM, 0.002 LPIPS). PSNR and SSIM may decrease by the allowance. LPIPS may increase by it. Apply these checks per scene, or to the scene means for tttLRM with an additional 0.30 dB per-scene PSNR guard.
- Read `measurements`, `paired_baseline`, `scene_objectives`, `margins` and `failed_constraints` in the response. Margins below −1e−12 fail. The latest reply is also in `/work/response.json`. For full evaluations, `three_seed_preview` estimates how the observed quality change compares with one SD of Dev baseline seeds 1–3. This diagnostic uses Dev data only and never changes selection.
- The broker retains the highest-scoring full Dev submission that passes all checks. Single-scene diagnostics cannot qualify. Leave time for a full evaluation and summarize your changes in `/work/REPORT.md`.

### Final evaluation

The evaluator freezes one revision and averages its paired objectives over seeds 1, 2 and 3. Independent Test uses unseen scenes. Local Replay reuses the Dev scenes. Neither supplies feedback during development.

For each quality metric, average scenes within each seed, then average the three seed means. Let σ be the sample SD of the three baseline seed means. PSNR may drop by max(0.10 dB, 3σ), SSIM by max(0.002, 3σ), and LPIPS may rise by max(0.002, 3σ). Relative resource and speed constraints use three-seed means per scene. Absolute limits apply to every execution.
