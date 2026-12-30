<picture>
  <source media="(max-width: 620px)" srcset="docs/gaussian-splatting/figures/cover-zh-mobile.png">
  <img alt="RSI-3D Bench · 三维视觉自主科研能力评测基准 · 首期高斯泼溅赛道" src="docs/gaussian-splatting/figures/cover-zh.png" width="100%">
</picture>

<p align="center">
  <a href="README.md">English</a>&nbsp;·&nbsp;<strong>中文</strong>
  &emsp;<a href="../README.zh-CN.md">RSI-3D</a> &nbsp;·&nbsp;
  <a href="#任务">任务</a>&nbsp;·&nbsp;<a href="#排行榜">排行榜</a>&nbsp;·&nbsp;<a href="#快速上手">快速上手</a>&nbsp;·&nbsp;<a href="../CONTRIBUTING.zh-CN.md">参与研究</a>
</p>

**RSI-3D Bench** 评测编程 Agent 能否自主改进三维视觉算法，并让改进在未见场景上依然有效。首期高斯泼溅赛道中，**11 个 Agent** 各自完成 **8 项任务**，每题使用一张 GPU，研究时间为 1 至 6 小时。

## 成本与性能

<picture>
  <source media="(max-width: 620px) and (prefers-color-scheme: dark)" srcset="docs/gaussian-splatting/figures/cost-zh-mobile-dark.svg">
  <source media="(max-width: 620px)" srcset="docs/gaussian-splatting/figures/cost-zh-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/gaussian-splatting/figures/cost-zh-dark.svg">
  <img alt="11 个 Agent 的八题 API 估算成本与隐藏集综合得分。帕累托前沿依次经过 LongCat 2.5、DeepSeek 1214、Gemini Helium、Gemini 4 Neon 和 GPT-6.3 Astra。" src="docs/gaussian-splatting/figures/cost-zh.svg" width="100%">
</picture>

连线上的每个 Agent 都超过了所有成本更低的方案。成本按八题[已记录的 API 用量](results/gaussian-splatting/data/costs.csv)估算，不含 GPU、搜索、订阅和复测费用。[图表数据](results/gaussian-splatting/data/frontier.csv) · [计算方法](results/gaussian-splatting/docs/PROTOCOL.md#ranking-and-estimated-cost)

## 主要发现

- **Agent 能重新设计计算过程。** 面对同一个 tttLRM，GPT-6.3 Astra 为了加速推理会[复用相同查询](results/gaussian-splatting/solutions/tttlrm-inference/gpt-6.3-astra/README.md)，为了节省显存则会[压缩权重并分块解码](results/gaussian-splatting/solutions/tttlrm-memory/gpt-6.3-astra/README.md)。
- **速度与画质可以同时提升。** 55 份加速提交中，有 8 份通过约束，每个种子的平均加速比都达到 2 倍以上，PSNR、SSIM 和 LPIPS 的总体均值也都改善了。[查看分析](results/gaussian-splatting/rsi3d/findings.py)
- **算法改进可以跨场景泛化。** 在五项加速任务上，有 4 个 Agent 通过了全部约束，且各自在 54 个隐藏场景与种子组合中都实现了至少 **2 倍加速**。[查看逐项数据](results/gaussian-splatting/data/evidence.csv)

自主改进算法是递归自我改进（RSI）所需的一项能力。本轮实验中，编程 Agent 自身的模型权重保持不变。

## 高斯泼溅赛道

[基线源码](baselines/gaussian-splatting/) · [任务卡](tasks/gaussian-splatting/) · [评测代码](harness/gaussian-splatting/) · [赛道指南](tracks/gaussian-splatting/README.zh-CN.md) · [评测协议](docs/gaussian-splatting/PROTOCOL.md)

### 任务

新实验统一使用 [v1 正式任务卡](tasks/gaussian-splatting/)。`./rsi run` 会在开发计时前完成本机校准，并把基线数据写进 Agent 的任务卡。复核官网成绩请运行 `./rsi leaderboard`。

Agent 在开发场景上修改代码并反复实验。我们冻结每个 Agent 的最佳合格版本，在未见场景上用三个种子复测。点击任务名查看任务卡，点击成绩查看隐藏集上通过约束的最佳方案。

| 任务与预算 | 优化目标 | 最佳成绩 |
| --- | --- | ---: |
| [FastGS 训练](tasks/gaussian-splatting/fastgs-training/instruction.md) · 3&nbsp;h · [源码](baselines/gaussian-splatting/fastgs-train) | 加速静态场景训练 | [15.182×](results/gaussian-splatting/solutions/fastgs-training/gpt-6.3-astra/README.md) |
| [FreeTimeGS 训练](tasks/gaussian-splatting/freetimegs-training/instruction.md) · 6&nbsp;h · [源码](baselines/gaussian-splatting/dynamic/freetimegs/source/ftgspp/train) | 加速动态场景训练 | [13.502×](results/gaussian-splatting/solutions/freetimegs-training/gpt-6.3-astra/README.md) |
| [PERF-GS 画质](tasks/gaussian-splatting/perf-gs-quality/instruction.md) · 2&nbsp;h · [源码](baselines/gaussian-splatting/perf-balanced/train) | 在限时内提高 PSNR | [+0.981 dB](results/gaussian-splatting/solutions/perf-gs-quality/gpt-6.3-astra/README.md) |
| [Scaffold-GS 渲染](tasks/gaussian-splatting/scaffold-rendering/instruction.md) · 1&nbsp;h · [源码](baselines/gaussian-splatting/Scaffold-GS) | 加速锚点解码与渲染 | [16.691×](results/gaussian-splatting/solutions/scaffold-rendering/gpt-6.3-astra/README.md) |
| [FastGS 渲染](tasks/gaussian-splatting/fastgs-rendering/instruction.md) · 1&nbsp;h · [源码](baselines/gaussian-splatting/fastgs-render) | 加速固定场景渲染 | [5.197×](results/gaussian-splatting/solutions/fastgs-rendering/gpt-6.3-astra/README.md) |
| [OMG4 剪枝](tasks/gaussian-splatting/omg4-pruning/instruction.md) · 2&nbsp;h · [源码](baselines/gaussian-splatting/dynamic/omg4/source) | 减少剪枝恢复后的高斯数量 | [2.773×](results/gaussian-splatting/solutions/omg4-pruning/gpt-6.3-astra/README.md) |
| [tttLRM 推理](tasks/gaussian-splatting/tttlrm-inference/instruction.md) · 2&nbsp;h · [源码](baselines/gaussian-splatting/tttlrm/model.py) | 加速 16 视角前馈重建 | [3.835×](results/gaussian-splatting/solutions/tttlrm-inference/gpt-6.3-astra/README.md) |
| [tttLRM 显存](tasks/gaussian-splatting/tttlrm-memory/instruction.md) · 2&nbsp;h · [源码](baselines/gaussian-splatting/tttlrm/model.py) | 降低推理峰值显存 | [16.114×](results/gaussian-splatting/solutions/tttlrm-memory/gpt-6.2-astra/README.md) |

GPT-6.3 Astra 在七项任务上领先，GPT-6.2 Astra 的推理峰值显存最低。剪枝和显存两题的倍数分别用基线高斯数量、峰值显存除以优化后的对应值。

### 排行榜

八项任务等权平均。默认分保留未通过约束的实测成绩，通过数只统计满足全部约束的任务。[严格计分结果](results/gaussian-splatting/data/frontier.csv)将未通过的任务计为零分。

| Agent 与运行框架 | 默认分 | 通过数 |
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

[全部 88 份提交](results/gaussian-splatting/solutions/README.md) · [开发轨迹](results/gaussian-splatting/data/trajectories.csv) · [各种子成绩](results/gaussian-splatting/data/results.csv) · [计分方式](results/gaussian-splatting/docs/PROTOCOL.md)

## 快速上手

### 在 CPU 上复核成绩

在项目根目录用 Python 3.10 或更新版本执行以下命令。[结果归档](results/gaussian-splatting/README.zh-CN.md)包含逐项测量记录，离线即可复算排行榜，无需显卡、API 密钥或原始数据。

```bash
./rsi verify
./rsi leaderboard
./rsi findings
```

### 在单张 GPU 上运行任务

v1 评测环境面向 x86-64 Linux 和 24 GiB RTX 4090。先按任务列出所需的资源，这一步不会下载文件。

```bash
./rsi tracks
./rsi list
./rsi setup --tasks fastgs-rendering --plan
./rsi prepare --tasks fastgs-rendering --plan
```

仓库不含大文件。上游模型和视频按需下载，4 份自训检查点单独导入。详见[中文下载说明](docs/gaussian-splatting/DOWNLOAD.zh-CN.md)。

[运行首个实验](docs/gaussian-splatting/RUN.zh-CN.md) · [GPU 环境](docs/gaussian-splatting/ENVIRONMENT.md) · [准备数据](docs/gaussian-splatting/DATA.md) · [接入 Agent](docs/gaussian-splatting/AGENTS.md) · [评测协议](docs/gaussian-splatting/PROTOCOL.md)

**Dev** 使用种子 0 提供实验反馈。**Replay** 在相同场景上用种子 1、2、3 复跑。**Test** 要求评测方另备与开发集互斥的场景。原始隐藏集保持私有。

### 自定义任务

你可以[自定义三维任务](custom/README.zh-CN.md#接入自己的算法)，提供起始代码、优化目标和评测方法，研究三维重建、理解或生成中的问题。现成示例包括 [Agentic GS 优化式重建](custom/README.zh-CN.md#agentic-gs)和 [tttLRM 前馈推理](custom/README.zh-CN.md#tttlrm)。

## 相关研究项目

[Agentic GS](../open-research/agentic-gs/study/README.zh-CN.md) 从 FastGS 第 101 次提交出发，在 13 个开发场景上研究历史资料、训练时限和压缩目标。项目有独立的实验设置，结果不参与本榜单计分。

## 研究用途

原创评测框架、任务卡和图表按[分组件许可](../LICENSE.zh-CN.md)授权。部分任务包含限非商业学术研究和教学的材料。请阅读[逐题许可与下载清单](docs/gaussian-splatting/RELEASE.zh-CN.md)、[第三方声明](NOTICE.md)、[资源署名](assets/gaussian-splatting/README.md)及[验证范围](docs/gaussian-splatting/VALIDATION.md)。

任务卡和复现指南的组织方式参考了 [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/bench/docs/reproduction.md)。
