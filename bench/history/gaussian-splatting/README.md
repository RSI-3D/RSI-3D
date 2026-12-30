# RSI-3D Bench

**Gaussian Splatting Track · Results edition · 28 December 2026**  
RSI-3D Bench Team · [Track 01](../../tracks/gaussian-splatting/README.md) · [中文说明](README.zh-CN.md)

Can a coding agent improve a 3D vision algorithm under a fixed budget and preserve the gain on unseen scenes? This release follows 11 agents through eight tasks. It pairs each selected development revision with three independent hidden-seed records.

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

## Explore the tasks

| Task | Development time | Objective |
| --- | ---: | --- |
| [FastGS training](tasks/fastgs-training/instruction.md) | 3 h | Train and export a static scene faster |
| [FreeTimeGS training](tasks/freetimegs-training/instruction.md) | 6 h | Accelerate dynamic scene reconstruction |
| [PERF-GS quality](tasks/perf-gs-quality/instruction.md) | 2 h | Gain PSNR within a time limit |
| [Scaffold rendering](tasks/scaffold-rendering/instruction.md) | 1 h | Reduce milliseconds per frame |
| [FastGS rendering](tasks/fastgs-rendering/instruction.md) | 1 h | Render a frozen FastGS checkpoint faster |
| [OMG4 pruning](tasks/omg4-pruning/instruction.md) | 2 h | Retain fewer Gaussians after recovery |
| [tttLRM inference](tasks/tttlrm-inference/instruction.md) | 2 h | Reconstruct from posed views faster |
| [tttLRM memory](tasks/tttlrm-memory/instruction.md) | 2 h | Reduce peak device memory |

## Evidence and code

- [Protocol](docs/PROTOCOL.md) describes the scoring rules used on the website. The archived development cards record the instructions supplied in each historical run.
- [Index](results/index.csv) maps every row to a nomination, source digest, Dev card and evaluation edition. [Paired measurements](results/paired/) contain anonymous numeric measurements for each seed.
- [Results](results/results.csv) · [Development trajectories](results/trajectories.csv) · [Costs](results/costs.csv) · [Leaderboard](results/frontier.csv) · [Evidence](results/evidence.csv) · [Task summaries](results/findings.csv)
- [Scoring](rsi3d/scoring.py) · [Reconciliation](rsi3d/archive.py) · [Descriptive analyses](rsi3d/findings.py) · [Tests](tests/test_archive.py)
- [All 88 nominations](solutions/README.md) link to the edited files and a checkout command. See [Source restoration](docs/SOURCES.md) for advanced options.

Use `python3 -m rsi3d list` for IDs and `python3 -m rsi3d leaderboard --out ./recomputed` to write new CSV files. Choose a fresh directory.

**Scope.** The archive supports offline analysis of recorded measurements. For new experiments, use the [track runner](../../docs/gaussian-splatting/RUN.md) with the required inputs, model weights and calibration. Original hidden inputs, private conversations and credentials are excluded.
