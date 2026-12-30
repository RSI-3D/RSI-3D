# 赛道 01 · 高斯泼溅

[RSI-3D Bench](../../README.zh-CN.md) · [English](README.md) · [资源下载](../../docs/gaussian-splatting/DOWNLOAD.zh-CN.md) · [运行指南](../../docs/gaussian-splatting/RUN.zh-CN.md) · [评测协议](../../docs/gaussian-splatting/PROTOCOL.md)

本赛道包含 8 项优化任务，覆盖静态与动态训练、渲染、剪枝和前馈重建。每个任务使用一张 GPU，八题开发预算共 19 小时。任务名链接到任务卡，最佳结果链接到通过隐藏集检查的提交。

## 任务

新实验统一使用 [v1 正式任务卡](../../tasks/gaussian-splatting/)。`./rsi run` 会在开发计时前完成本机校准，并把基线数据写进 Agent 的任务卡。复核官网成绩请运行 `./rsi leaderboard`。

| 任务与预算 | 优化目标 | 最佳成绩 |
| --- | --- | ---: |
| [FastGS 训练](../../tasks/gaussian-splatting/fastgs-training/instruction.md) · 3&nbsp;h · [源码](../../baselines/gaussian-splatting/fastgs-train) | 加速静态场景训练 | [15.182×](../../results/gaussian-splatting/solutions/fastgs-training/gpt-6.3-astra/README.md) |
| [FreeTimeGS 训练](../../tasks/gaussian-splatting/freetimegs-training/instruction.md) · 6&nbsp;h · [源码](../../baselines/gaussian-splatting/dynamic/freetimegs/source/ftgspp/train) | 加速动态场景训练 | [13.502×](../../results/gaussian-splatting/solutions/freetimegs-training/gpt-6.3-astra/README.md) |
| [PERF-GS 画质](../../tasks/gaussian-splatting/perf-gs-quality/instruction.md) · 2&nbsp;h · [源码](../../baselines/gaussian-splatting/perf-balanced/train) | 在限时内提高 PSNR | [+0.981 dB](../../results/gaussian-splatting/solutions/perf-gs-quality/gpt-6.3-astra/README.md) |
| [Scaffold-GS 渲染](../../tasks/gaussian-splatting/scaffold-rendering/instruction.md) · 1&nbsp;h · [源码](../../baselines/gaussian-splatting/Scaffold-GS) | 加速锚点解码与渲染 | [16.691×](../../results/gaussian-splatting/solutions/scaffold-rendering/gpt-6.3-astra/README.md) |
| [FastGS 渲染](../../tasks/gaussian-splatting/fastgs-rendering/instruction.md) · 1&nbsp;h · [源码](../../baselines/gaussian-splatting/fastgs-render) | 加速固定场景渲染 | [5.197×](../../results/gaussian-splatting/solutions/fastgs-rendering/gpt-6.3-astra/README.md) |
| [OMG4 剪枝](../../tasks/gaussian-splatting/omg4-pruning/instruction.md) · 2&nbsp;h · [源码](../../baselines/gaussian-splatting/dynamic/omg4/source) | 减少剪枝恢复后的高斯数量 | [2.773×](../../results/gaussian-splatting/solutions/omg4-pruning/gpt-6.3-astra/README.md) |
| [tttLRM 推理](../../tasks/gaussian-splatting/tttlrm-inference/instruction.md) · 2&nbsp;h · [源码](../../baselines/gaussian-splatting/tttlrm/model.py) | 加速 16 视角前馈重建 | [3.835×](../../results/gaussian-splatting/solutions/tttlrm-inference/gpt-6.3-astra/README.md) |
| [tttLRM 显存](../../tasks/gaussian-splatting/tttlrm-memory/instruction.md) · 2&nbsp;h · [源码](../../baselines/gaussian-splatting/tttlrm/model.py) | 降低推理峰值显存 | [16.114×](../../results/gaussian-splatting/solutions/tttlrm-memory/gpt-6.2-astra/README.md) |

## 快速上手

以下命令可在仓库根目录和本目录执行。根目录默认选择高斯泼溅赛道，也可显式指定 `./rsi --track gaussian-splatting list`。

```bash
./rsi list
./rsi verify
./rsi leaderboard
./rsi findings
./rsi download --plan
./rsi prepare --plan
```

[历史结果](../../results/gaussian-splatting/README.zh-CN.md)与 [88 份源码](../../results/gaussian-splatting/solutions/README.md)可直接在 CPU 上复核。运行 GPU 实验前，请查阅[资源获取与校验](../../docs/gaussian-splatting/DOWNLOAD.zh-CN.md)、[GPU 环境](../../docs/gaussian-splatting/ENVIRONMENT.md)和[许可清单](../../docs/gaussian-splatting/RELEASE.zh-CN.md)。

## 目录

| 内容 | 位置 |
| --- | --- |
| 任务卡与起始实现 | [tasks](../../tasks/gaussian-splatting/) · [baselines](../../baselines/gaussian-splatting/) · [native](../../harness/gaussian-splatting/native/) |
| Agent 接入与评测 | [agents](../../agents/gaussian-splatting/) · [harness](../../harness/gaussian-splatting/) · [rsi3d](../../harness/gaussian-splatting/rsi3d/) |
| 数据准备与校验 | [tools](../../tools/gaussian-splatting/) · [conf](../../harness/gaussian-splatting/conf/) · [assets](../../assets/gaussian-splatting/) |
| 复现与归档 | [docs](../../docs/gaussian-splatting/) · [history](../../results/gaussian-splatting/) · [tests](../../harness/gaussian-splatting/tests/) · [notices](../../docs/gaussian-splatting/notices/) |
