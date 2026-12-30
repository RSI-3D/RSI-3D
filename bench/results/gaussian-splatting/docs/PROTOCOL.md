# Results protocol

This edition reproduces the Gaussian Splatting Track published on 28 December 2026. The eight tasks and their order match the [website export](../data/results.csv). The [index](../data/index.csv) records separate development and test editions. Several v3.1 and v3.2 runs share this release. The 22 unique archived cards describe their original development conditions. The final rules below apply to the frozen submissions shown on the website.

## From development to test

- The task budget covers development, compilation and evaluation. The original broker isolated each submitted revision and returned measurements, constraints and signed margins.
- Only a full passing Dev run on seed 0 qualified for nomination. The highest qualifying objective was retained, including across resumed segments. Diagnostics and incomplete runs remain visible in the trajectory data.
- Each selected revision was evaluated on new scenes with seeds 1, 2 and 3. Training, rendering and pruning use two hidden scenes per task. Each feedforward task uses ten. The release has 88 nominations, 264 seed records and 1,056 paired scene observations. The anonymous scene identifiers are local indices. The two tttLRM tasks preserve matched scene order.
- Five baseline seeds were used for calibration. The three test seeds determine the release quality tolerances. The original development scores and trial verdicts are preserved.
- The public numeric records start after host validation. They omit images, scene names, checkpoint data, account details, machine IDs and logs. They do not establish whether a raw run met all physical isolation or measurement conditions. The evaluator checked those conditions when it recorded the measurements.

## Within each test seed

| Task | Objective |
| --- | --- |
| FastGS and FreeTimeGS training | Scene mean of baseline seconds divided by candidate seconds, through model export |
| PERF-GS quality | Scene mean of candidate PSNR minus baseline PSNR in dB |
| Scaffold and FastGS rendering | Scene mean of baseline milliseconds per frame divided by candidate milliseconds per frame |
| OMG4 pruning | Scene mean of baseline Gaussian count divided by recovered count |
| tttLRM inference | Scene mean of baseline seconds divided by candidate seconds, through receipt of the sealed reconstruction |
| tttLRM memory | Maximum baseline peak across scenes divided by maximum candidate peak across scenes |

For rendering, the baseline uses the matched device's five-run reference for frame and setup metrics. PERF-GS uses its matched median timing measurements. FreeTimeGS uses the mean training-camera color correction on both sides. These calibrated or corrected measurements are already present in the paired records. The offline evaluator does not estimate them from timing logs or apply a second correction.

## Across seeds

Average the three seed objectives. For each quality metric, average scenes within each seed for each method, then average the three seed means. Compute the sample standard deviation σ of the three baseline seed means with denominator 2.

| Metric | Allowed deterioration | Direction |
| --- | --- | --- |
| PSNR | max(0.10 dB, 3σ) | Higher is better |
| SSIM | max(0.002, 3σ) | Higher is better |
| LPIPS | max(0.002, 3σ) | Lower is better |

Check the following limits on each scene using its three-seed means unless a maximum is specified.

- Training, pruning and tttLRM objectives must have a mean paired scene ratio of at least 0.95. The memory check uses scene-specific peak ratios here.
- Both tttLRM tasks also require PSNR within 0.30 dB of the reference per scene.
- PERF-GS seconds cannot exceed baseline mean plus the larger of its sample standard deviation and 5% of that mean. OMG4 and tttLRM memory allow 1.20 and 1.25 times their respective baseline mean times.
- Rendering setup permits up to 10 extra seconds and 2 extra GiB over the corresponding baseline means. The absolute ceilings of 180 seconds and 20 GiB apply to each execution.

A margin below −1e−12 fails a numerical check. The release does not use the old per-scene one-standard-deviation quality policy. Inspect [scoring.py](../../../harness/gaussian-splatting/rsi3d/scoring.py) for the complete numerical implementation.

## Ranking and estimated cost

The website first rounds the mean objective to seven decimal places. For a ratio r, the normalized score is 100 × (1 − 1/r). For a PSNR gain Δ in dB, it is 100 × (1 − 10^(−Δ/10)). The agent score is the equal-weight mean of eight task scores. The default retains measured values even when checks failed. The strict view assigns zero to failed tasks.

Each cost row multiplies logged uncached input, cache reads and output by the three published rates per million tokens. Reasoning is included in output. The [rate snapshots](../data/rates.json) and [task-level subtotals](../data/costs.csv) preserve the published tiers. Estimates exclude GPU time, subscriptions, search and independent retesting. A frontier point has no competitor at equal or lower cost with equal or higher score and at least one strict advantage.

## Additional analyses

The findings command compares agent pairs within each task, counts joint quality gains and compares speed and memory submissions on matched scenes. These descriptive comparisons have no effect on nomination or score. Measurements share submissions and cannot be treated as independent experimental replications.
