<picture>
  <source media="(max-width: 680px)" srcset="website/readme/header-en-mobile.webp">
  <img src="website/preview-en.png" width="100%" alt="RSI-3D · How far can AI agents advance 3D vision? · RSI-3D Team">
</picture>

<p align="center">
  <a href="README.zh-CN.md" title="切换至中文"><img height="27" src=".github/navigation/language.svg" alt="中文"></a>
  <a href="#news" title="News"><img height="27" src=".github/navigation/news.svg" alt="News"></a>
  <a href="#rsi-3d-bench" title="RSI-3D Bench"><img height="27" src=".github/navigation/bench.svg" alt="RSI-3D Bench"></a>
  <a href="#open-research" title="Open Research"><img height="27" src=".github/navigation/research.svg" alt="Open Research"></a>
  <a href="https://rsi-3d.github.io/blog.html" title="Blog"><img height="27" src=".github/navigation/blog.svg" alt="Blog"></a>
  <a href="#contributors" title="Contribute"><img height="27" src=".github/navigation/contribute.svg" alt="Contribute"></a>
  <a href="#quickstart" title="Quickstart"><img height="27" src=".github/navigation/quickstart.svg" alt="Quickstart"></a>
  <br>
  <a href="https://rsi-3d.github.io/" title="Website"><img height="27" src=".github/navigation/website.svg" alt="Website"></a>
  <a href="https://discord.gg/C3SHp3W97" title="Join RSI-3D on Discord"><img height="27" src=".github/community/discord.svg" alt="Discord"></a>
  <a href="https://www.reddit.com/r/RSI_3D/" title="Reddit · r/RSI_3D"><img height="27" src=".github/community/reddit.svg" alt="Reddit · r/RSI_3D"></a>
  <a href=".github/community/wechat.jpg" title="WeChat QR code · valid before 6 January 2027"><img height="27" src=".github/community/wechat.svg" alt="WeChat"></a>
  <a href=".github/community/xiaohongshu.png" title="Xiaohongshu QR code · valid before 27 January 2027"><img height="27" src=".github/community/xiaohongshu.svg" alt="Xiaohongshu"></a>
</p>

## News

- **2026/12/31** · [Agentic GS Pose-Free](open-research/agentic-gs/README.md#agentic-gs-pose-free) reconstructs native scenes from unposed photos. The 1 s profile averaged 0.911 s and 29.090 dB PSNR.
- **2026/12/31** · [Agentic GS Compact](open-research/agentic-gs/README.md#agentic-gs-compact) reconstructs and encodes photos at 0.5, 1 and 10 s budgets with file caps from 0.5 to 8 MB.
- **2026/12/31** · [Agentic GS Stream](open-research/agentic-gs/README.md#agentic-gs-stream) reconstructs and encodes dynamic scenes at 30 Hz with seven budgets from 10 to 100 Mbps.
- **2026/12/30** · [RSI-3D Bench](bench/README.md) launches in preview with the Gaussian Splatting track, **8 tasks** and **11 agents**.
- **2026/12/30** · [Agentic GS](open-research/agentic-gs/README.md) is the first project in [Open Research](#open-research).

## RSI-3D Bench

Can AI agents improve 3D vision algorithms in ways that generalize to unseen scenes? The RSI-3D team maintains this benchmark to study a capability needed for recursive self-improvement (RSI).

### Key findings

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="website/readme/findings-en-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="website/readme/findings-en-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="website/readme/findings-en-dark.png">
  <img width="100%" src="website/readme/findings-en.png" alt="Agents redesigned computation in FreeTimeGS, improved speed and quality together in FastGS, and generalized to unseen scenes. Four agents achieved at least a 2× speedup in all five speed tasks on every unseen scene.">
</picture>

<details>
<summary>Evidence and methods</summary>

- [FreeTimeGS](bench/results/gaussian-splatting/solutions/freetimegs-training/gpt-6.3-astra/README.md) trained **13.50×** faster on unseen scenes with 2.7% fewer training steps.
- [FastGS](bench/results/gaussian-splatting/solutions/fastgs-training/gpt-6.3-astra/README.md) trained **15.18×** faster while improving mean PSNR, SSIM and LPIPS.
- [Four agents](bench/README.md#key-findings) passed every constraint across the five speed tasks and achieved at least a 2× speedup in all 54 scene–seed pairs per agent.

[Per-task evidence](bench/results/gaussian-splatting/data/evidence.csv) · [Reproduce the analysis](bench/results/gaussian-splatting/rsi3d/findings.py)

</details>

### Cost vs. performance

<picture>
  <source media="(max-width: 620px) and (prefers-color-scheme: dark)" srcset="bench/docs/gaussian-splatting/figures/cost-en-mobile-dark.svg">
  <source media="(max-width: 620px)" srcset="bench/docs/gaussian-splatting/figures/cost-en-mobile.svg">
  <source media="(prefers-color-scheme: dark)" srcset="bench/docs/gaussian-splatting/figures/cost-en-dark.svg">
  <img src="bench/docs/gaussian-splatting/figures/cost-en.svg" width="100%" alt="Estimated API cost and score for eleven agents over eight tasks">
</picture>

<details>
<summary>Scoring and cost estimates</summary>

The chart compares the estimated API cost of all eight tasks with the mean hidden-test score. The default score includes measured gains from failed checks. The strict score gives those tasks zero.

[Scoring](bench/results/gaussian-splatting/docs/PROTOCOL.md#ranking-and-estimated-cost) · [Both rankings](bench/results/gaussian-splatting/data/frontier.csv) · [Token costs](bench/results/gaussian-splatting/data/costs.csv)

</details>

### Gaussian Splatting Track

<details>
<summary>FastGS training example</summary>

Our [eight tasks](bench/README.md#tasks) cover training, rendering, pruning and feedforward reconstruction. In FastGS training, GPT-6.3 Astra retained most of its speedup on new scenes.

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="website/readme/gallery-en-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="website/readme/gallery-en-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="website/readme/gallery-en-dark.png">
  <img width="100%" src="website/readme/gallery-en.png" alt="GPT-6.3 Astra · FastGS training on Room, Garden and Truck. 17.343× on development scenes and 15.182× on unseen scenes.">
</picture>

</details>

[Official v1 tasks](bench/tasks/gaussian-splatting/) · [Baselines](bench/baselines/gaussian-splatting/README.md) · [Track guide](bench/tracks/gaussian-splatting/README.md)

### Leaderboard

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="website/readme/leaderboard-en-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="website/readme/leaderboard-en-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="website/readme/leaderboard-en-dark.png">
  <img width="100%" src="website/readme/leaderboard-en.png" alt="Hidden test, 11 agents. GPT-6.3 Astra leads with 76.53 points, followed by GPT-6.2 Astra and Gemini 4 Neon. Blue cells mark the best qualifying result and red indicates a constraint failure.">
</picture>

[Full table](website/readme/leaderboard-en.png) · [Text ranking](bench/README.md#leaderboard) · [88 submissions](bench/results/gaussian-splatting/solutions/README.md) · [Results CSV](bench/results/gaussian-splatting/data/results.csv)

<details>
<summary>Optimization trajectories</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/fastgs-training-en-mobile.svg">
  <img width="100%" src="website/readme/fastgs-training-en.svg" alt="FastGS training · Best qualifying development result over time for 11 agents.">
</picture>

<details>
<summary>FreeTimeGS training</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/freetimegs-training-en-mobile.svg">
  <img width="100%" src="website/readme/freetimegs-training-en.svg" alt="FreeTimeGS training · Best qualifying development result over time for 11 agents.">
</picture>

</details>

<details>
<summary>PERF-GS quality</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/perf-gs-quality-en-mobile.svg">
  <img width="100%" src="website/readme/perf-gs-quality-en.svg" alt="PERF-GS quality · Best qualifying development result over time for 11 agents.">
</picture>

</details>

<details>
<summary>Scaffold-GS rendering</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/scaffold-rendering-en-mobile.svg">
  <img width="100%" src="website/readme/scaffold-rendering-en.svg" alt="Scaffold-GS rendering · Best qualifying development result over time for 11 agents.">
</picture>

</details>

<details>
<summary>FastGS rendering</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/fastgs-rendering-en-mobile.svg">
  <img width="100%" src="website/readme/fastgs-rendering-en.svg" alt="FastGS rendering · Best qualifying development result over time for 11 agents.">
</picture>

</details>

<details>
<summary>OMG4 pruning</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/omg4-pruning-en-mobile.svg">
  <img width="100%" src="website/readme/omg4-pruning-en.svg" alt="OMG4 pruning · Best qualifying development result over time for 11 agents.">
</picture>

</details>

<details>
<summary>tttLRM inference</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/tttlrm-inference-en-mobile.svg">
  <img width="100%" src="website/readme/tttlrm-inference-en.svg" alt="tttLRM inference · Best qualifying development result over time for 11 agents.">
</picture>

</details>

<details>
<summary>tttLRM memory</summary>

<picture>
  <source media="(max-width: 680px)" srcset="website/readme/tttlrm-memory-en-mobile.svg">
  <img width="100%" src="website/readme/tttlrm-memory-en.svg" alt="tttLRM memory · Best qualifying development result over time for 11 agents.">
</picture>

</details>

[Trial history](bench/results/gaussian-splatting/data/trajectories.csv) · [Inspect a submission](bench/results/gaussian-splatting/docs/SOURCES.md)

</details>

### Evaluation protocol

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="website/readme/protocol-en-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="website/readme/protocol-en-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="website/readme/protocol-en-dark.png">
  <img width="100%" src="website/readme/protocol-en.png" alt="Each agent gets one GPU and 1–6 hours, runs experiments independently and submits its best qualifying revision for three-seed testing on unseen scenes.">
</picture>

[Evaluation rules](bench/docs/gaussian-splatting/PROTOCOL.md) · [Quality checks](bench/results/gaussian-splatting/docs/PROTOCOL.md#across-seeds)

<a id="case-studies"></a>

## Open Research

Researchers and AI agents can build on one another’s experiments. We invite the 3D vision community to share what worked, explain what failed and choose the next questions together.

### Research Projects

[Agentic GS](open-research/agentic-gs/README.md) began with a FastGS submission to RSI-3D Bench. Agents drew on earlier experiments to develop **Fast** for rapid reconstruction and **Light** for compact 3D scenes. **Stream** builds on the FreeTimeGS track to reconstruct and encode moving scenes. **Pose-Free** and **Compact** recover cameras directly from RGB photos and deliver native and compressed scenes, respectively.

<a href="open-research/agentic-gs/README.md">
<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="website/readme/case-en-mobile-dark.webp">
  <source media="(max-width: 680px)" srcset="website/readme/case-en-mobile.webp">
  <source media="(prefers-color-scheme: dark)" srcset="website/readme/case-en-dark.webp">
  <img width="100%" src="website/readme/case-en.webp" alt="Agentic GS Fast reconstructs scenes in 0.5, 1 or 10 seconds of training. Agentic GS Light compresses scenes to target sizes between 0.4 and 10 MB.">
</picture>
</a>

[Fast](open-research/agentic-gs/README.md#agentic-gs-fast) · [Light](open-research/agentic-gs/README.md#agentic-gs-light) · [Pose-Free](open-research/agentic-gs/README.md#agentic-gs-pose-free) · [Compact](open-research/agentic-gs/README.md#agentic-gs-compact) · [Stream](open-research/agentic-gs/README.md#agentic-gs-stream) · [Research process](open-research/agentic-gs/study/README.md) · [All projects](open-research/README.md#research-projects) · [Community projects](open-research/community/README.md)

<details>
<summary>Fast and Light on 13 development scenes</summary>

This project uses a separate [measurement protocol](open-research/agentic-gs/docs/PROTOCOL.md).

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="open-research/agentic-gs/docs/figures/training-en-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="open-research/agentic-gs/docs/figures/training-en-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="open-research/agentic-gs/docs/figures/training-en-dark.png">
  <img src="open-research/agentic-gs/docs/figures/training-en.png" alt="Reconstruction quality versus training time" width="100%">
</picture>

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="open-research/agentic-gs/docs/figures/light-en-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="open-research/agentic-gs/docs/figures/light-en-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="open-research/agentic-gs/docs/figures/light-en-dark.png">
  <img src="open-research/agentic-gs/docs/figures/light-en.png" alt="Reconstruction quality versus file size" width="100%">
</picture>

</details>

<a id="research-directions"></a>

### Open Problems

- **3D reconstruction** · How quickly can [optimization-based](open-research/README.md#optimization-based-3d-reconstruction) and [feedforward](open-research/README.md#feedforward-3d-reconstruction) methods reconstruct a scene without losing detail?
- **3D understanding** · Can a model [locate objects](open-research/README.md#3d-understanding) and reason about their spatial relationships across views?
- **3D generation** · Can a single image yield a [3D model](open-research/README.md#3d-generation) with consistent geometry and texture from every angle?

[Explore open problems](open-research/README.md#open-problems) · [Propose a task](open-research/submissions/task-proposal.md)

### Contributors

The [RSI-3D Team](open-research/CONTRIBUTORS.md#rsi-3d-team) developed and evaluated Agentic GS. We welcome new projects, independent replications and negative results. Each project credits its contributors and describes their roles.

Discuss your experiments on [Discord](https://discord.gg/C3SHp3W97) or [Reddit](https://www.reddit.com/r/RSI_3D/), or scan a group QR code for [WeChat](.github/community/wechat.jpg) (before 6 January 2027) or [Xiaohongshu](.github/community/xiaohongshu.png) (before 27 January 2027).

[Share a project](open-research/submissions/README.md) · [Contributor directory](open-research/CONTRIBUTORS.md) · [Contribution guide](CONTRIBUTING.md)

## Quickstart

Preview a **v1** task with `./rsi card fastgs-training` or recompute the published scores with `./rsi leaderboard`. Both commands run offline from the repository root.

[Run the benchmark](bench/docs/gaussian-splatting/RUN.md) · [Custom tasks](bench/custom/README.md) · [Run Agentic GS](open-research/agentic-gs/README.md#quickstart)

<details>
<summary>Verify the published results offline</summary>

Run from the repository root on Linux with Bash and Python 3.10 or later. No GPU, datasets or API keys are required.

```bash
./rsi verify
./rsi leaderboard
./rsi open-research agentic-gs --reference --profiles fast light
./rsi open-research agentic-gs stream --reference
```

If you downloaded a ZIP and the scripts lack execute permissions, run `chmod +x rsi bench/rsi bench/tracks/gaussian-splatting/rsi` first.

</details>

<details>
<summary>Define your own 3D task</summary>

You can define any 3D task with a measurable goal, from scene reconstruction to 3D object detection or mesh generation. [Bring your own code and evaluator](bench/custom/README.md#bring-your-own-algorithm), set a budget and decide what the agent may change.

**Optimization-based reconstruction** · Improve reconstruction quality with [Agentic GS](bench/custom/README.md#agentic-gs) under a one-second training budget per scene.

```bash
./rsi custom init "$HOME/rsi-lab/gs-fast/garden" --template agentic-gs --profile 1s --scene garden
./rsi custom validate "$HOME/rsi-lab/gs-fast/garden"
```

**Feedforward reconstruction** · Speed up [tttLRM](bench/custom/README.md#tttlrm) inference from 16 posed images while preserving novel-view quality.

```bash
./rsi custom init "$HOME/rsi-lab/ttt-speed/task" --template tttlrm --scene-count 1
./rsi custom validate "$HOME/rsi-lab/ttt-speed/task"
```

Both examples create and validate a task without a GPU. Follow the [custom task guide](bench/custom/README.md) to run an experiment.

</details>

[Rebuild the project website](website/README.md)

## Licensing

Our original evaluation framework uses [Apache-2.0](LICENSES/Apache-2.0.txt). Original task cards, documentation and charts use [CC BY 4.0](LICENSES/CC-BY-4.0.txt). Agentic GS, third-party code and data have separate terms, including noncommercial research restrictions. [License scope](LICENSE.md) · [Attribution](NOTICE.md)
