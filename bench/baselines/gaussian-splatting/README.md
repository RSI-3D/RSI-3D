# Gaussian Splatting baselines

[Track overview](../../tracks/gaussian-splatting/README.md) · [Task cards](../../tasks/gaussian-splatting/) · [Run a task](../../docs/gaussian-splatting/RUN.md) · [Licenses](../../docs/gaussian-splatting/THIRD_PARTY.md)

Each task links to its instructions and the part of the baseline an agent can edit. Both tttLRM objectives share the same starting model. The two FastGS tasks use separate training and rendering implementations.

| Task | Budget | Objective | Starting code |
| --- | ---: | --- | --- |
| [FastGS training](../../tasks/gaussian-splatting/fastgs-training/instruction.md) | 3 h | Training speedup | [`fastgs-train`](fastgs-train) |
| [FreeTimeGS training](../../tasks/gaussian-splatting/freetimegs-training/instruction.md) | 6 h | Training speedup | [`dynamic/freetimegs/source/ftgspp/train`](dynamic/freetimegs/source/ftgspp/train) |
| [PERF-GS quality](../../tasks/gaussian-splatting/perf-gs-quality/instruction.md) | 2 h | PSNR gain | [`perf-balanced/train`](perf-balanced/train) |
| [Scaffold rendering](../../tasks/gaussian-splatting/scaffold-rendering/instruction.md) | 1 h | Rendering speedup | [`Scaffold-GS`](Scaffold-GS) |
| [FastGS rendering](../../tasks/gaussian-splatting/fastgs-rendering/instruction.md) | 1 h | Rendering speedup | [`fastgs-render`](fastgs-render) |
| [OMG4 pruning](../../tasks/gaussian-splatting/omg4-pruning/instruction.md) | 2 h | Gaussian count reduction | [`dynamic/omg4/source`](dynamic/omg4/source) |
| [tttLRM inference](../../tasks/gaussian-splatting/tttlrm-inference/instruction.md) | 2 h | Inference speedup | [`tttlrm/model.py`](tttlrm/model.py) |
| [tttLRM memory](../../tasks/gaussian-splatting/tttlrm-memory/instruction.md) | 2 h | Peak GPU memory reduction | [`tttlrm/model.py`](tttlrm/model.py) |

## Create an editable copy

From the repository root, choose a new directory for your changes. Keep the checked-in reference code intact.

```bash
./rsi checkout fastgs-training --out ./candidate
./rsi check fastgs-training --repo ./candidate
```

The [source archive](../../history/gaussian-splatting/solutions/README.md) contains the 88 nominated revisions. Use `--from-agent` with `./rsi checkout` to restore one of them.
