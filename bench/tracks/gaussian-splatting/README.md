# Track 01 · Gaussian Splatting

[RSI-3D Bench](../../README.md) · [中文](README.zh-CN.md) · [Data and checkpoints](../../docs/gaussian-splatting/DATA.md) · [First experiment](../../docs/gaussian-splatting/RUN.md) · [Protocol](../../docs/gaussian-splatting/PROTOCOL.md)

Eight tasks cover static and dynamic training, rendering, pruning and feedforward reconstruction. Each task uses one GPU. The development budgets sum to 19 hours. Each task links to its instructions and each result to the best qualifying submission on hidden scenes.

## Tasks

Use the [official v1 tasks](../../tasks/gaussian-splatting/) for new experiments. `./rsi run` calibrates the local GPU and gives the agent its baseline measurements before the clock starts. Use `./rsi leaderboard` to verify published results.

| Task and budget | Goal | Best |
| --- | --- | ---: |
| [FastGS training](../../tasks/gaussian-splatting/fastgs-training/instruction.md) · 3&nbsp;h · [Code](../../baselines/gaussian-splatting/fastgs-train) | Train static scenes faster | [15.182×](../../results/gaussian-splatting/solutions/fastgs-training/gpt-6.3-astra/README.md) |
| [FreeTimeGS training](../../tasks/gaussian-splatting/freetimegs-training/instruction.md) · 6&nbsp;h · [Code](../../baselines/gaussian-splatting/dynamic/freetimegs/source/ftgspp/train) | Train moving scenes faster | [13.502×](../../results/gaussian-splatting/solutions/freetimegs-training/gpt-6.3-astra/README.md) |
| [PERF-GS quality](../../tasks/gaussian-splatting/perf-gs-quality/instruction.md) · 2&nbsp;h · [Code](../../baselines/gaussian-splatting/perf-balanced/train) | Raise PSNR under a time cap | [+0.981 dB](../../results/gaussian-splatting/solutions/perf-gs-quality/gpt-6.3-astra/README.md) |
| [Scaffold-GS rendering](../../tasks/gaussian-splatting/scaffold-rendering/instruction.md) · 1&nbsp;h · [Code](../../baselines/gaussian-splatting/Scaffold-GS) | Render from anchors faster | [16.691×](../../results/gaussian-splatting/solutions/scaffold-rendering/gpt-6.3-astra/README.md) |
| [FastGS rendering](../../tasks/gaussian-splatting/fastgs-rendering/instruction.md) · 1&nbsp;h · [Code](../../baselines/gaussian-splatting/fastgs-render) | Render fixed scenes faster | [5.197×](../../results/gaussian-splatting/solutions/fastgs-rendering/gpt-6.3-astra/README.md) |
| [OMG4 pruning](../../tasks/gaussian-splatting/omg4-pruning/instruction.md) · 2&nbsp;h · [Code](../../baselines/gaussian-splatting/dynamic/omg4/source) | Use fewer splats | [2.773×](../../results/gaussian-splatting/solutions/omg4-pruning/gpt-6.3-astra/README.md) |
| [tttLRM inference](../../tasks/gaussian-splatting/tttlrm-inference/instruction.md) · 2&nbsp;h · [Code](../../baselines/gaussian-splatting/tttlrm/model.py) | Run a 16-view model faster | [3.835×](../../results/gaussian-splatting/solutions/tttlrm-inference/gpt-6.3-astra/README.md) |
| [tttLRM memory](../../tasks/gaussian-splatting/tttlrm-memory/instruction.md) · 2&nbsp;h · [Code](../../baselines/gaussian-splatting/tttlrm/model.py) | Cut peak VRAM | [16.114×](../../results/gaussian-splatting/solutions/tttlrm-memory/gpt-6.2-astra/README.md) |

## Quickstart

Run these commands from the repository root or this directory. The root launcher selects this track by default and also accepts `./rsi --track gaussian-splatting list`.

```bash
./rsi list
./rsi verify
./rsi leaderboard
./rsi findings
./rsi download --plan
./rsi prepare --plan
```

The [results archive](../../results/gaussian-splatting/README.md) and [88 source revisions](../../results/gaussian-splatting/solutions/README.md) support offline CPU verification. For GPU runs, review [input acquisition](../../docs/gaussian-splatting/DATA.md), [runtime setup](../../docs/gaussian-splatting/ENVIRONMENT.md) and the [component terms](../../docs/gaussian-splatting/THIRD_PARTY.md).

## Directory guide

| Contents | Location |
| --- | --- |
| Task cards and starting implementations | [tasks](../../tasks/gaussian-splatting/) · [baselines](../../baselines/gaussian-splatting/) · [native](../../harness/gaussian-splatting/native/) |
| Agent adapters and evaluation | [agents](../../agents/gaussian-splatting/) · [harness](../../harness/gaussian-splatting/) · [rsi3d](../../harness/gaussian-splatting/rsi3d/) |
| Preparation and verification | [tools](../../tools/gaussian-splatting/) · [conf](../../harness/gaussian-splatting/conf/) · [assets](../../assets/gaussian-splatting/) |
| Reproduction and records | [docs](../../docs/gaussian-splatting/) · [history](../../results/gaussian-splatting/) · [tests](../../harness/gaussian-splatting/tests/) · [notices](../../docs/gaussian-splatting/notices/) |
