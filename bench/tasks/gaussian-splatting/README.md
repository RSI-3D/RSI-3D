# RSI-3D Bench v1 · Gaussian Splatting tasks

Use these eight tasks for new experiments. The broker combines each task's instructions with the [shared rules](../../docs/gaussian-splatting/AGENT.md) and the local GPU's Dev measurements. It saves the exact prompt as `TASK.md` before the development clock starts.

| Task | Budget | Objective |
| --- | ---: | --- |
| [FastGS training](fastgs-training/instruction.md) | 3 h | Train and export a static scene faster |
| [FreeTimeGS training](freetimegs-training/instruction.md) | 6 h | Train and export a dynamic scene faster |
| [PERF-GS quality](perf-gs-quality/instruction.md) | 2 h | Improve PSNR under a time limit |
| [Scaffold-GS rendering](scaffold-rendering/instruction.md) | 1 h | Reduce time per frame |
| [FastGS rendering](fastgs-rendering/instruction.md) | 1 h | Reduce time per frame |
| [OMG4 pruning](omg4-pruning/instruction.md) | 2 h | Reduce Gaussian count after refinement |
| [tttLRM inference](tttlrm-inference/instruction.md) | 2 h | Reconstruct a scene faster from 16 views |
| [tttLRM memory](tttlrm-memory/instruction.md) | 2 h | Reduce peak GPU memory |

From the repository root, run `./rsi card fastgs-training` to see the instructions and previously recorded Dev results without a GPU. After [preparing a GPU and data](../../docs/gaussian-splatting/RUN.md), inspect the full card for that GPU.

```bash
./rsi calibrate --tasks fastgs-training --gpu 0
./rsi card fastgs-training --gpu 0
```

`./rsi develop` and `./rsi run` handle calibration automatically. Only Dev measurements go to the agent. Local Replay and independent Test use different scenes. See the [v1 evaluation protocol](../../docs/gaussian-splatting/PROTOCOL.md).

[中文运行指南](../../docs/gaussian-splatting/RUN.zh-CN.md) · [Published results](../../results/gaussian-splatting/README.md)
