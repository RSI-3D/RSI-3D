<picture>
  <source media="(max-width: 680px)" srcset="website/readme/header-zh-mobile.webp">
  <img src="website/preview-zh.png" width="100%" alt="RSI-3D · AI Agent 能把三维视觉研究推进多远？ · RSI-3D Team">
</picture>

<p align="center">
  <a href="README.md" title="Switch to English"><img height="27" src=".github/navigation/language-zh.svg" alt="English"></a>
  <a href="#项目动态" title="项目动态"><img height="27" src=".github/navigation/news-zh.svg" alt="项目动态"></a>
  <a href="#rsi-3d-bench" title="RSI-3D Bench"><img height="27" src=".github/navigation/bench.svg" alt="RSI-3D Bench"></a>
  <a href="#开放研究" title="开放研究"><img height="27" src=".github/navigation/research-zh.svg" alt="开放研究"></a>
  <a href="https://rsi-3d.github.io/blog.html?lang=zh" title="博客"><img height="27" src=".github/navigation/blog-zh.svg" alt="博客"></a>
  <a href="#贡献者" title="参与研究"><img height="27" src=".github/navigation/contribute-zh.svg" alt="参与研究"></a>
  <a href="#快速上手" title="快速上手"><img height="27" src=".github/navigation/quickstart-zh.svg" alt="快速上手"></a>
  <br>
  <a href="https://rsi-3d.github.io/?lang=zh" title="官网"><img height="27" src=".github/navigation/website-zh.svg" alt="官网"></a>
  <a href="https://discord.gg/C3SHp3W97" title="加入 RSI-3D Discord"><img height="27" src=".github/community/discord.svg" alt="Discord"></a>
  <a href="https://www.reddit.com/r/RSI_3D/" title="Reddit · r/RSI_3D"><img height="27" src=".github/community/reddit.svg" alt="Reddit · r/RSI_3D"></a>
  <a href=".github/community/wechat.jpg" title="微信扫码，2027 年 1 月 6 日前有效"><img height="27" src=".github/community/wechat-zh.svg" alt="微信群"></a>
  <a href=".github/community/xiaohongshu.png" title="小红书扫码，2027 年 1 月 27 日前有效"><img height="27" src=".github/community/xiaohongshu-zh.svg" alt="小红书群"></a>
</p>

## 项目动态

- **2026/12/31** · [Agentic GS Pose-Free](open-research/agentic-gs/README.zh-CN.md#agentic-gs-pose-free) 从无位姿照片重建原生高斯模型。1 秒档平均耗时 0.911 秒，PSNR 为 29.090 dB。
- **2026/12/31** · [Agentic GS Compact](open-research/agentic-gs/README.zh-CN.md#agentic-gs-compact) 从无位姿照片直接交付压缩场景，支持 0.5、1 和 10 秒三档，文件上限可选 0.5–8 MB。
- **2026/12/31** · [Agentic GS Stream](open-research/agentic-gs/README.zh-CN.md#agentic-gs-stream) 发布。单卡以 30 Hz 重建并编码动态三维场景，支持 10–100 Mbps 七档码率。
- **2026/12/30** · [RSI-3D Bench](bench/README.zh-CN.md) 发布预览版，首期高斯泼溅赛道收录 **11 个 Agent** 在 **8 项任务**上的结果。
- **2026/12/30** · [开放研究](#开放研究)发布首个项目 [Agentic GS](open-research/agentic-gs/README.zh-CN.md)。

## RSI-3D Bench

AI Agent 能否自主改进三维视觉算法，并让改进在未见场景上依然有效？RSI-3D 团队持续维护这套基准，以此探索递归自我改进（RSI）所需的能力。

### 核心发现

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="website/readme/findings-zh-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="website/readme/findings-zh-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="website/readme/findings-zh-dark.png">
  <img width="100%" src="website/readme/findings-zh.png" alt="Agent 重新设计计算过程，兼顾速度与画质，并将改进迁移到新场景。4 个 Agent 在五项加速任务的每个未见场景上都达到至少 2 倍加速。">
</picture>

<details>
<summary>查看实验依据</summary>

- [FreeTimeGS](bench/results/gaussian-splatting/solutions/freetimegs-training/gpt-6.3-astra/README.md) 的训练步数仅减少 2.7%，在未见场景上训练加速 **13.50 倍**。
- [FastGS](bench/results/gaussian-splatting/solutions/fastgs-training/gpt-6.3-astra/README.md) 训练加速 **15.18 倍**，PSNR、SSIM 和 LPIPS 的平均值均有改善。
- [4 个 Agent](bench/README.zh-CN.md#主要发现) 在五项加速任务中通过全部约束，各自在 54 个场景与种子组合上都实现了至少 2 倍加速。

[逐项证据](bench/results/gaussian-splatting/data/evidence.csv) · [复算代码](bench/results/gaussian-splatting/rsi3d/findings.py)

</details>

### 成本与性能

<picture>
  <source media="(max-width: 620px) and (prefers-color-scheme: dark)" srcset="bench/docs/gaussian-splatting/figures/cost-zh-mobile-dark.svg">
  <source media="(max-width: 620px)" srcset="bench/docs/gaussian-splatting/figures/cost-zh-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="bench/docs/gaussian-splatting/figures/cost-zh-dark.svg">
  <img src="bench/docs/gaussian-splatting/figures/cost-zh.svg" width="100%" alt="11 个 Agent 完成 8 项任务的 API 成本估算与得分">
</picture>

<details>
<summary>计分与成本估算</summary>

横轴为八项任务的 API 成本估算，纵轴为隐藏集等权平均分。默认分保留未通过约束的实测收益，严格计分将相应任务记为零分。

[计分说明](bench/results/gaussian-splatting/docs/PROTOCOL.md#ranking-and-estimated-cost) · [两种排名](bench/results/gaussian-splatting/data/frontier.csv) · [用量与成本](bench/results/gaussian-splatting/data/costs.csv)

</details>

### 高斯泼溅赛道

<details>
<summary>FastGS 训练示例</summary>

[八项任务](bench/README.zh-CN.md#任务)覆盖训练、渲染、剪枝与前馈重建。以 FastGS 训练为例，GPT-6.3 Astra 的方案在未见场景上仍保留了大部分加速收益。

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="website/readme/gallery-zh-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="website/readme/gallery-zh-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="website/readme/gallery-zh-dark.png">
  <img width="100%" src="website/readme/gallery-zh.png" alt="GPT-6.3 Astra 的 FastGS 训练方案在 Room、Garden 和 Truck 上开发，开发集加速 17.343 倍，隐藏集加速 15.182 倍。">
</picture>

</details>

[v1 正式任务卡](bench/tasks/gaussian-splatting/) · [基线源码](bench/baselines/gaussian-splatting/README.md) · [赛道指南](bench/tracks/gaussian-splatting/README.zh-CN.md)

### 排行榜

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="website/readme/leaderboard-zh-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="website/readme/leaderboard-zh-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="website/readme/leaderboard-zh-dark.png">
  <img width="100%" src="website/readme/leaderboard-zh.png" alt="隐藏集排行榜，共 11 个 Agent。GPT-6.3 Astra 以 76.53 分居首，随后是 GPT-6.2 Astra 和 Gemini 4 Neon。蓝色标记单项最佳合格成绩，红色表示未通过约束。">
</picture>

[完整大图](website/readme/leaderboard-zh.png) · [文字版榜单](bench/README.zh-CN.md#排行榜) · [88 份提交](bench/results/gaussian-splatting/solutions/README.md) · [原始成绩](bench/results/gaussian-splatting/data/results.csv)

<details>
<summary>优化轨迹</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/fastgs-training-zh-mobile.svg">
  <img width="100%" src="website/readme/fastgs-training-zh.svg" alt="FastGS 训练 · 11 个 Agent 的开发集最佳合格成绩随时间的变化。">
</picture>

<details>
<summary>FreeTimeGS 训练</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/freetimegs-training-zh-mobile.svg">
  <img width="100%" src="website/readme/freetimegs-training-zh.svg" alt="FreeTimeGS 训练 · 11 个 Agent 的开发集最佳合格成绩随时间的变化。">
</picture>

</details>

<details>
<summary>PERF-GS 画质</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/perf-gs-quality-zh-mobile.svg">
  <img width="100%" src="website/readme/perf-gs-quality-zh.svg" alt="PERF-GS 画质 · 11 个 Agent 的开发集最佳合格成绩随时间的变化。">
</picture>

</details>

<details>
<summary>Scaffold-GS 渲染</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/scaffold-rendering-zh-mobile.svg">
  <img width="100%" src="website/readme/scaffold-rendering-zh.svg" alt="Scaffold-GS 渲染 · 11 个 Agent 的开发集最佳合格成绩随时间的变化。">
</picture>

</details>

<details>
<summary>FastGS 渲染</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/fastgs-rendering-zh-mobile.svg">
  <img width="100%" src="website/readme/fastgs-rendering-zh.svg" alt="FastGS 渲染 · 11 个 Agent 的开发集最佳合格成绩随时间的变化。">
</picture>

</details>

<details>
<summary>OMG4 剪枝</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/omg4-pruning-zh-mobile.svg">
  <img width="100%" src="website/readme/omg4-pruning-zh.svg" alt="OMG4 剪枝 · 11 个 Agent 的开发集最佳合格成绩随时间的变化。">
</picture>

</details>

<details>
<summary>tttLRM 推理</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/tttlrm-inference-zh-mobile.svg">
  <img width="100%" src="website/readme/tttlrm-inference-zh.svg" alt="tttLRM 推理 · 11 个 Agent 的开发集最佳合格成绩随时间的变化。">
</picture>

</details>

<details>
<summary>tttLRM 显存</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/tttlrm-memory-zh-mobile.svg">
  <img width="100%" src="website/readme/tttlrm-memory-zh.svg" alt="tttLRM 显存 · 11 个 Agent 的开发集最佳合格成绩随时间的变化。">
</picture>

</details>

[逐次实验数据](bench/results/gaussian-splatting/data/trajectories.csv) · [还原提交代码](bench/results/gaussian-splatting/README.zh-CN.md#查阅提名源码)

</details>

### 评测协议

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="website/readme/protocol-zh-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="website/readme/protocol-zh-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="website/readme/protocol-zh-dark.png">
  <img width="100%" src="website/readme/protocol-zh.png" alt="每个 Agent 独占一张 GPU，每题限时 1 至 6 小时。Agent 自主迭代，冻结最佳合格版本，在未见场景上用三个种子独立复测。">
</picture>

[完整协议](bench/docs/gaussian-splatting/PROTOCOL.md) · [画质约束](bench/results/gaussian-splatting/docs/PROTOCOL.md#across-seeds)

<a id="研究案例"></a>

## 开放研究

我们邀请三维视觉社区与 AI Agent 一起做研究。分享哪些方法有效、哪些尝试失败，让每一轮实验都能启发下一轮探索。

### 研究项目

[Agentic GS](open-research/agentic-gs/README.zh-CN.md) 从 RSI-3D Bench 的一份 FastGS 提交出发。Agent 借鉴多组实验的经验，开发了用于快速重建的 **Fast** 和用于场景压缩的 **Light**。**Stream** 从同步视频在线重建动态场景并传输高斯更新。**Pose-Free** 和 **Compact** 都从 RGB 照片估计相机，分别输出原生模型和独立压缩文件。

<a href="open-research/agentic-gs/README.zh-CN.md">
<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="website/readme/case-zh-mobile-dark.webp">
  <source media="(max-width: 680px)" srcset="website/readme/case-zh-mobile.webp">
  <source media="(prefers-color-scheme: dark)" srcset="website/readme/case-zh-dark.webp">
  <img width="100%" src="website/readme/case-zh.webp" alt="Agentic GS Fast 支持 0.5、1、10 秒三档快速重建。Agentic GS Light 面向 0.4 至 10 MB 的模型压缩。">
</picture>
</a>

[快速重建](open-research/agentic-gs/README.zh-CN.md#agentic-gs-fast) · [模型压缩](open-research/agentic-gs/README.zh-CN.md#agentic-gs-light) · [Pose-Free](open-research/agentic-gs/README.zh-CN.md#agentic-gs-pose-free) · [Compact](open-research/agentic-gs/README.zh-CN.md#agentic-gs-compact) · [动态场景传输](open-research/agentic-gs/README.zh-CN.md#agentic-gs-stream) · [研究过程](open-research/agentic-gs/study/README.zh-CN.md) · [项目目录](open-research/README.zh-CN.md#研究项目) · [社区项目](open-research/community/README.zh-CN.md)

<details>
<summary>查看 Fast 和 Light 在 13 个开发场景上的表现</summary>

本项目采用[独立评测协议](open-research/agentic-gs/docs/PROTOCOL.md)，结果不计入隐藏集排行榜。

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="open-research/agentic-gs/docs/figures/training-zh-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="open-research/agentic-gs/docs/figures/training-zh-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="open-research/agentic-gs/docs/figures/training-zh-dark.png">
  <img src="open-research/agentic-gs/docs/figures/training-zh.png" alt="训练时间与重建画质" width="100%">
</picture>

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="open-research/agentic-gs/docs/figures/light-zh-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="open-research/agentic-gs/docs/figures/light-zh-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="open-research/agentic-gs/docs/figures/light-zh-dark.png">
  <img src="open-research/agentic-gs/docs/figures/light-zh.png" alt="模型大小与重建画质" width="100%">
</picture>

</details>

<a id="研究方向"></a>

### 开放问题

- **3D 重建** · 在保留场景细节的前提下，[优化式重建](open-research/README.zh-CN.md#3d-重建优化式)和[前馈式重建](open-research/README.zh-CN.md#3d-重建前馈式)能有多快？
- **3D 理解** · 模型能否从不同视角[定位物体](open-research/README.zh-CN.md#3d-理解)，并推断物体之间的空间关系？
- **3D 生成** · 能否从单张图像生成在不同视角下几何和纹理都一致的[三维模型](open-research/README.zh-CN.md#3d-生成)？

[浏览开放问题](open-research/README.zh-CN.md#开放问题) · [提出研究任务](open-research/submissions/task-proposal.md)

### 贡献者

[RSI-3D Team](open-research/CONTRIBUTORS.md#rsi-3d-team) 开发并评测了 Agentic GS。欢迎分享新项目、独立复现和负结果。每个项目都会列出贡献者及其分工。

欢迎在 [Discord](https://discord.gg/C3SHp3W97) 或 [Reddit](https://www.reddit.com/r/RSI_3D/) 交流实验，也可以扫码加入[微信群](.github/community/wechat.jpg)（2027 年 1 月 6 日前有效）或[小红书群](.github/community/xiaohongshu.png)（2027 年 1 月 27 日前有效）。

[分享研究项目](open-research/submissions/README.zh-CN.md) · [贡献者名录](open-research/CONTRIBUTORS.md) · [参与指南](CONTRIBUTING.zh-CN.md)

## 快速上手

在仓库根目录运行 `./rsi card fastgs-training` 预览 **v1** 正式任务卡，或用 `./rsi leaderboard` 复核已发布的成绩。两条命令均无需 GPU。

[运行基准评测](bench/docs/gaussian-splatting/RUN.zh-CN.md) · [自定义科研任务](bench/custom/README.zh-CN.md) · [复现 Agentic GS](open-research/agentic-gs/README.zh-CN.md#快速开始)

<details>
<summary>离线复核已发布的结果</summary>

在 Linux 下从仓库根目录运行，需 Bash 和 Python 3.10 或更高版本。无需 GPU、数据集或 API 密钥。

```bash
./rsi verify
./rsi leaderboard
./rsi open-research agentic-gs --reference --profiles fast light
./rsi open-research agentic-gs stream --reference
```

如果从 ZIP 解压后脚本缺少执行权限，先运行 `chmod +x rsi bench/rsi bench/tracks/gaussian-splatting/rsi`。

</details>

<details>
<summary>自定义三维任务</summary>

任何有明确评测指标的三维任务都可以自定义，例如场景重建、三维目标检测或网格生成。你可以[接入自己的算法和评测器](bench/custom/README.zh-CN.md#接入自己的算法)，设定实验预算和 Agent 可修改的范围。

**优化式重建** · 改进 [Agentic GS](bench/custom/README.zh-CN.md#agentic-gs)，在每个场景 1 秒的训练预算内提升重建画质。

```bash
./rsi custom init "$HOME/rsi-lab/gs-fast/garden" --template agentic-gs --profile 1s --scene garden
./rsi custom validate "$HOME/rsi-lab/gs-fast/garden"
```

**前馈式重建** · 以 [tttLRM](bench/custom/README.zh-CN.md#tttlrm) 为例，输入 16 张带位姿的图像，在保持新视角画质的前提下加速推理。

```bash
./rsi custom init "$HOME/rsi-lab/ttt-speed/task" --template tttlrm --scene-count 1
./rsi custom validate "$HOME/rsi-lab/ttt-speed/task"
```

两个示例都可以在没有 GPU 的情况下创建和校验。运行实验时，再按[自定义任务指南](bench/custom/README.zh-CN.md)准备环境和数据。

</details>

[在本地构建项目网站](website/README.zh-CN.md)

## 许可

原创评测框架采用 [Apache-2.0](LICENSES/Apache-2.0.txt)，原创任务卡、文档和图表采用 [CC BY 4.0](LICENSES/CC-BY-4.0.txt)。Agentic GS、第三方代码和数据各有适用条款，其中部分仅限非商业研究。[授权范围](LICENSE.zh-CN.md) · [第三方声明](NOTICE.zh-CN.md)
