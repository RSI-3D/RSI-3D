# RSI-3D Bench

**Gaussian Splatting Track · Results edition · 28 December 2026**  
RSI-3D Bench Team · [Track 01](../../tracks/gaussian-splatting/README.md) · [中文说明](README.zh-CN.md)

Can a coding agent improve a 3D vision algorithm under a fixed budget and preserve the gain on unseen scenes? This release follows 11 agents through eight tasks. It pairs each selected development revision with three independent hidden-seed records.

This archive documents the published runs. Start new experiments with the [official v1 task cards](../../tasks/gaussian-splatting/) and the [run guide](../../docs/gaussian-splatting/RUN.md).

## Reproduce the published numbers

Use Python 3.10 or later from this directory. The analysis uses only the standard library. It works offline on CPU, without an API key or data downloads.

```sh
python3 -m rsi3d verify
python3 -m rsi3d leaderboard
python3 -m rsi3d leaderboard --strict
python3 -m rsi3d inspect fastgs-training gpt-6.3-astra
python3 -m rsi3d findings
python3 -m unittest discover -s tests
```

The verifier checks 88 nominations, 264 seed records and 1,763 development requests. It rebuilds the quality and resource checks, the default and strict scores, the token-cost estimates and both Pareto frontiers. The first ranked agent under both policies is GPT-6.3 Astra with 76.53 points. The default policy counts all measured objectives. With `--strict`, failed tasks contribute zero and the denominator stays eight.

## Archived prompts

| Task | Development time | Objective |
| --- | ---: | --- |
| [FastGS training](archive/fastgs-training/README.md) | 3 h | Train and export a static scene faster |
| [FreeTimeGS training](archive/freetimegs-training/README.md) | 6 h | Accelerate dynamic scene reconstruction |
| [PERF-GS quality](archive/perf-gs-quality/README.md) | 2 h | Gain PSNR within a time limit |
| [Scaffold rendering](archive/scaffold-rendering/README.md) | 1 h | Reduce milliseconds per frame |
| [FastGS rendering](archive/fastgs-rendering/README.md) | 1 h | Render a frozen FastGS checkpoint faster |
| [OMG4 pruning](archive/omg4-pruning/README.md) | 2 h | Retain fewer Gaussians after recovery |
| [tttLRM inference](archive/tttlrm-inference/README.md) | 2 h | Reconstruct from posed views faster |
| [tttLRM memory](archive/tttlrm-memory/README.md) | 2 h | Reduce peak device memory |

## Evidence and code

- [Protocol](docs/PROTOCOL.md) describes the scoring rules used on the website. The archived development cards record the instructions supplied in each historical run.
- [Index](data/index.csv) maps every row to a nomination, source digest, Dev card and evaluation edition. [Paired measurements](data/paired/) contain anonymous numeric measurements for each seed.
- [Results](data/results.csv) · [Development trajectories](data/trajectories.csv) · [Costs](data/costs.csv) · [Leaderboard](data/frontier.csv) · [Evidence](data/evidence.csv) · [Task summaries](data/findings.csv)
- [Scoring](../../harness/gaussian-splatting/rsi3d/scoring.py) · [Reconciliation](rsi3d/archive.py) · [Descriptive analyses](rsi3d/findings.py) · [Tests](tests/test_archive.py)
- [All 88 nominations](solutions/README.md) link to the edited files and a checkout command. See [Source restoration](docs/SOURCES.md) for advanced options.

Use `python3 -m rsi3d list` for IDs and `python3 -m rsi3d leaderboard --out ./recomputed` to write new CSV files. Choose a fresh directory.

**Scope.** The archive supports offline analysis of recorded measurements. For new experiments, use the [track runner](../../docs/gaussian-splatting/RUN.md) with the required inputs, model weights and calibration. Original hidden inputs, private conversations and credentials are excluded.
