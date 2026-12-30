<picture>
  <source media="(max-width: 620px)" srcset="docs/gaussian-splatting/figures/cover-en-mobile.png">
  <img alt="RSI-3D Bench · Autonomous research in 3D vision · Track 01 · Gaussian Splatting" src="docs/gaussian-splatting/figures/cover-en.png" width="100%">
</picture>

<p align="center">
  <strong>English</strong>&nbsp;·&nbsp;<a href="README.zh-CN.md">中文</a>
  &emsp;<a href="../README.md">RSI-3D</a> &nbsp;·&nbsp;
  <a href="#tasks">Tasks</a>&nbsp;·&nbsp;<a href="#leaderboard">Leaderboard</a>&nbsp;·&nbsp;<a href="#quickstart">Run</a>&nbsp;·&nbsp;<a href="../CONTRIBUTING.md">Contribute</a>
</p>

**RSI-3D Bench** tests whether coding agents can improve 3D vision algorithms in ways that generalize to unseen scenes. In our first track, **11 agents** each tackled **8 [Gaussian Splatting](tracks/gaussian-splatting/README.md) tasks** with 1–6 hours per task on a single GPU.

## Cost vs. performance

<picture>
  <source media="(max-width: 620px) and (prefers-color-scheme: dark)" srcset="docs/gaussian-splatting/figures/cost-en-mobile-dark.svg">
  <source media="(max-width: 620px)" srcset="docs/gaussian-splatting/figures/cost-en-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/gaussian-splatting/figures/cost-en-dark.svg">
  <img alt="Estimated API cost across eight tasks and mean hidden-test score for 11 agents. The Pareto frontier runs from LongCat 2.5 through DeepSeek 1214, Gemini Helium and Gemini 4 Neon to GPT-6.3 Astra." src="docs/gaussian-splatting/figures/cost-en.svg" width="100%">
</picture>

The line connects agents that scored higher than every cheaper alternative. Costs cover [recorded API tokens](results/gaussian-splatting/data/costs.csv) across all eight tasks and exclude GPU time, search, subscriptions and retesting. [Chart data](results/gaussian-splatting/data/frontier.csv) · [Method](results/gaussian-splatting/docs/PROTOCOL.md#ranking-and-estimated-cost)

## Key findings

- **Agents can rethink computation.** For tttLRM, GPT-6.3 Astra [reused identical queries](results/gaussian-splatting/solutions/tttlrm-inference/gpt-6.3-astra/README.md) to reduce latency. Given a memory target, it [packed weights and decoded them in blocks](results/gaussian-splatting/solutions/tttlrm-memory/gpt-6.3-astra/README.md).
- **Agents can improve the quality–efficiency trade-off.** Eight of 55 speed submissions passed, reached at least a 2× mean speedup on each seed and improved mean PSNR, SSIM and LPIPS. [See the analysis](results/gaussian-splatting/rsi3d/findings.py).
- **Algorithmic improvements can generalize.** Four agents passed all five speed tasks and ran at least **2× faster** on every one of their 54 hidden scene–seed pairs. [See the measurements](results/gaussian-splatting/data/evidence.csv).

RSI-3D Bench isolates one capability needed for **recursive self-improvement (RSI)**. Agents improve an algorithm through experiments while their own model weights stay fixed.

## Gaussian Splatting Track

[Baselines](baselines/gaussian-splatting/) · [Task cards](tasks/gaussian-splatting/) · [Evaluation code](harness/gaussian-splatting/) · [Track guide](tracks/gaussian-splatting/README.md) · [Evaluation protocol](docs/gaussian-splatting/PROTOCOL.md)

### Tasks

Use the [official v1 tasks](tasks/gaussian-splatting/) for new experiments. `./rsi run` calibrates the local GPU and gives the agent its baseline measurements before the clock starts. Use `./rsi leaderboard` to verify published results.

Agents edit code and run experiments on development scenes. We freeze each agent’s best qualifying revision and retest it on unseen scenes with three seeds. Each task links to its instructions, and each result to the best passing submission.

| Task and budget | Goal | Best |
| --- | --- | ---: |
| [FastGS training](tasks/gaussian-splatting/fastgs-training/instruction.md) · 3&nbsp;h · [Code](baselines/gaussian-splatting/fastgs-train) | Train static scenes faster | [15.182×](results/gaussian-splatting/solutions/fastgs-training/gpt-6.3-astra/README.md) |
| [FreeTimeGS training](tasks/gaussian-splatting/freetimegs-training/instruction.md) · 6&nbsp;h · [Code](baselines/gaussian-splatting/dynamic/freetimegs/source/ftgspp/train) | Train moving scenes faster | [13.502×](results/gaussian-splatting/solutions/freetimegs-training/gpt-6.3-astra/README.md) |
| [PERF-GS quality](tasks/gaussian-splatting/perf-gs-quality/instruction.md) · 2&nbsp;h · [Code](baselines/gaussian-splatting/perf-balanced/train) | Raise PSNR under a time cap | [+0.981 dB](results/gaussian-splatting/solutions/perf-gs-quality/gpt-6.3-astra/README.md) |
| [Scaffold-GS rendering](tasks/gaussian-splatting/scaffold-rendering/instruction.md) · 1&nbsp;h · [Code](baselines/gaussian-splatting/Scaffold-GS) | Render from anchors faster | [16.691×](results/gaussian-splatting/solutions/scaffold-rendering/gpt-6.3-astra/README.md) |
| [FastGS rendering](tasks/gaussian-splatting/fastgs-rendering/instruction.md) · 1&nbsp;h · [Code](baselines/gaussian-splatting/fastgs-render) | Render fixed scenes faster | [5.197×](results/gaussian-splatting/solutions/fastgs-rendering/gpt-6.3-astra/README.md) |
| [OMG4 pruning](tasks/gaussian-splatting/omg4-pruning/instruction.md) · 2&nbsp;h · [Code](baselines/gaussian-splatting/dynamic/omg4/source) | Use fewer splats | [2.773×](results/gaussian-splatting/solutions/omg4-pruning/gpt-6.3-astra/README.md) |
| [tttLRM inference](tasks/gaussian-splatting/tttlrm-inference/instruction.md) · 2&nbsp;h · [Code](baselines/gaussian-splatting/tttlrm/model.py) | Run a 16-view model faster | [3.835×](results/gaussian-splatting/solutions/tttlrm-inference/gpt-6.3-astra/README.md) |
| [tttLRM memory](tasks/gaussian-splatting/tttlrm-memory/instruction.md) · 2&nbsp;h · [Code](baselines/gaussian-splatting/tttlrm/model.py) | Cut peak VRAM | [16.114×](results/gaussian-splatting/solutions/tttlrm-memory/gpt-6.2-astra/README.md) |

GPT-6.3 Astra led seven tasks. GPT-6.2 Astra had the lowest peak GPU memory use. For pruning and memory, the ratio is the baseline Gaussian count or peak memory divided by the candidate’s.

### Leaderboard

The score averages all eight tasks, including results that missed a constraint. **Passed** counts tasks that met every constraint. [Strict scores](results/gaussian-splatting/data/frontier.csv) give zero for a failed task.

| Agent and framework | Score | Passed |
| --- | ---: | ---: |
| **GPT-6.3 Astra** · Codex CLI | **76.53** | 8/8 |
| GPT-6.2 Astra · Codex CLI | 70.17 | 8/8 |
| Gemini 4 Neon · Antigravity CLI | 64.67 | 8/8 |
| GPT-6.2 Sol · Codex CLI | 59.26 | 7/8 |
| Gemini 4 Carbon · Antigravity CLI | 58.30 | 8/8 |
| Gemini Helium · Antigravity CLI | 56.02 | 7/8 |
| DeepSeek V4.1 Flash 1214 · Codex CLI | 35.52 | 7/8 |
| Kimi K3.2 Flash · Codex CLI | 33.58 | 8/8 |
| GLM 5.4 · Codex CLI | 18.29 | 8/8 |
| LongCat 2.5 · Codex CLI | 14.71 | 7/8 |
| Qwen4-Max · Codex CLI | 13.07 | 8/8 |

[All 88 submissions](results/gaussian-splatting/solutions/README.md) · [Development trajectories](results/gaussian-splatting/data/trajectories.csv) · [Per-seed results](results/gaussian-splatting/data/results.csv) · [Scoring](results/gaussian-splatting/docs/PROTOCOL.md)

## Quickstart

### Verify the results on CPU

Run these commands from the repository root with Python 3.10 or newer. The [results archive](results/gaussian-splatting/README.md) includes the measurements, so you can reproduce the leaderboard offline without a GPU, API key or dataset download.

```bash
./rsi verify
./rsi leaderboard
./rsi findings
```

### Run a task on one GPU

The v1 runner targets x86-64 Linux and a 24 GiB RTX 4090. List the tasks and preview their required inputs before downloading anything.

```bash
./rsi tracks
./rsi list
./rsi setup --tasks fastgs-rendering --plan
./rsi prepare --tasks fastgs-rendering --plan
```

Large files are stored separately. [Download upstream resources and import the four separate project checkpoints](docs/gaussian-splatting/DATA.md) only for the tasks you run.

[Run your first experiment](docs/gaussian-splatting/RUN.md) · [GPU setup](docs/gaussian-splatting/ENVIRONMENT.md) · [Get the data](docs/gaussian-splatting/DATA.md) · [Connect an agent](docs/gaussian-splatting/AGENTS.md) · [Evaluation protocol](docs/gaussian-splatting/PROTOCOL.md)

**Dev** provides feedback on seed 0. **Replay** repeats the same scenes with seeds 1–3. **Test** uses a separate set of scenes supplied by the evaluator. The original hidden inputs remain private.

### Define a custom task

[Define your own 3D task](custom/README.md#bring-your-own-algorithm) with a starting implementation, an objective and an evaluator. Agents can work on reconstruction, 3D understanding or generation. The same workflow supports [optimization-based reconstruction with Agentic GS](custom/README.md#agentic-gs) and [feedforward inference with tttLRM](custom/README.md#tttlrm).

## Related research project

[Agentic GS](../open-research/agentic-gs/study/README.md) starts from FastGS trial 101 and explores research archives, time limits and scene compression on 13 development scenes. The project uses a separate protocol and does not affect this leaderboard.

## Research use

See [component licensing](../LICENSE.md) for the Apache-2.0 evaluation framework and CC BY 4.0 content. Some tasks include materials restricted to noncommercial academic research and teaching. Check [notices](NOTICE.md), [third-party terms](docs/gaussian-splatting/THIRD_PARTY.md), [asset credits](assets/gaussian-splatting/README.md) and [validation scope](docs/gaussian-splatting/VALIDATION.md).

We drew on [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/bench/docs/reproduction.md) for the organization of the task cards and reproduction guide.
