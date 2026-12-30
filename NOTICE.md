# Licensing and attribution

[中文](NOTICE.zh-CN.md) · [License scope](LICENSE.md) · [Project home](README.md) · [Terms for all eight tasks](bench/docs/gaussian-splatting/THIRD_PARTY.md)

**RSI-3D uses different licenses for different components.** This guide identifies the applicable notices. It grants no additional rights. Where a license covers only part of a project, check the terms of the other parts you intend to use.

## Code

| Component | Terms to check |
| --- | --- |
| Original RSI-3D contributions | Copyright 2026 RSI-3D Team. The [license scope](LICENSE.md) and [file list](LICENSES/scope.json) cover original evaluation software under Apache-2.0 and original task cards, documentation and charts under CC BY 4.0. The [native renderer](bench/harness/gaussian-splatting/native/dynamic/fixed/LICENSE.md) in the harness has separate terms. |
| FastGS, Scaffold-GS and Agentic GS | The [FastGS MIT license](open-research/agentic-gs/third_party/LICENSE-FastGS) covers the corresponding additions. Inherited Gaussian Splatting code remains subject to [noncommercial research and evaluation terms](bench/docs/gaussian-splatting/notices/fastgs-training/LICENSE_ORIGINAL.md). See [Scaffold-GS](bench/docs/gaussian-splatting/notices/scaffold-rendering/LICENSE.md), [Agentic GS](open-research/agentic-gs/LICENSE.md) and the [Fast and Light attribution notes](open-research/agentic-gs/NOTICE.md). |
| FreeTimeGS and OMG4 pruning | [FreeTimeGS++](bench/docs/gaussian-splatting/notices/freetimegs-training/LICENSE) permits noncommercial research and educational use and requires prominent notices on modified files. The pruning task uses the benchmark implementation. The original OMG4 codec and authors’ checkpoints are excluded. |
| PERF-GS | Read the [EA license](bench/docs/gaussian-splatting/notices/perf-gs-quality/LICENSE) together with [third-party notices](bench/docs/gaussian-splatting/notices/perf-gs-quality/NOTICE.md). The bundled [NVIDIA STBN sampling data](bench/docs/gaussian-splatting/notices/perf-gs-quality/NVIDIA-STBN/License.txt) carry noncommercial research and evaluation restrictions. |
| tttLRM inference and memory | Adobe limits the covered [source](bench/docs/gaussian-splatting/notices/tttlrm/LICENSE.md) and [model](bench/docs/gaussian-splatting/notices/tttlrm/checkpoint-card.md) to noncommercial academic research and teaching. |
| Historical submissions | Use the [task notices](bench/history/gaussian-splatting/solutions/notices/) and [supplementary attribution](#historical-attribution) with the corresponding source. Check the provenance of additions separately before redistribution. |

## Data, models and media

- The [asset credits](bench/assets/gaussian-splatting/README.md) cover the small files in this checkout. See the [data guide](bench/docs/gaussian-splatting/DATA.md) for external datasets, weights and checkpoints. The original hidden inputs, large weights, videos and four project checkpoints are excluded.
- The README covers show a rendering of the Garden reconstruction from [Mip-NeRF 360](https://jonbarron.info/mipnerf360/). See the [repository figure sources](website/readme/README.md). For the website and figures, consult the [project credits](website/src/credits.txt), [case credits](website/src/agentic-gs/credits.txt) and [chart credits](bench/docs/gaussian-splatting/notices/README-graphics.txt). Check permissions for imagery and media separately. The website media pack is kept outside this checkout.
- [Community projects](open-research/CONTRIBUTORS.md) and linked implementations retain their respective terms.

## Historical attribution

The six distributed files below now include the Inria attribution restored from their respective baselines. The [notice map](bench/history/gaussian-splatting/notice-map.json) records both the distributed and evaluated digests. [Archive verification](bench/history/gaussian-splatting/docs/SOURCES.md#research-distribution) checks the original source bodies in memory. Keep the applicable licenses and notices with the code when redistributing it.

| Baseline file | Archived revisions |
| --- | --- |
| [FastGS training · train.py](bench/history/gaussian-splatting/solutions/fastgs-training/baseline/train.py) | [Kimi K3.2 Flash](bench/history/gaussian-splatting/solutions/fastgs-training/kimi-k3.2-flash/changes/train.py) |
| [FastGS training · camera_utils.py](bench/history/gaussian-splatting/solutions/fastgs-training/baseline/utils/camera_utils.py) | [Kimi K3.2 Flash](bench/history/gaussian-splatting/solutions/fastgs-training/kimi-k3.2-flash/changes/utils/camera_utils.py) |
| [FastGS rendering · gaussian_renderer](bench/history/gaussian-splatting/solutions/fastgs-rendering/baseline/gaussian_renderer/__init__.py) | [Gemini Helium](bench/history/gaussian-splatting/solutions/fastgs-rendering/gemini-helium-xhigh/changes/gaussian_renderer/__init__.py) · [Kimi K3.2 Flash](bench/history/gaussian-splatting/solutions/fastgs-rendering/kimi-k3.2-flash/changes/gaussian_renderer/__init__.py) |
| [Scaffold-GS rendering · gaussian_renderer](bench/history/gaussian-splatting/solutions/scaffold-rendering/baseline/gaussian_renderer/__init__.py) | [Gemini 4 Neon](bench/history/gaussian-splatting/solutions/scaffold-rendering/gemini-4-neon-xhigh/changes/gaussian_renderer/__init__.py) · [Kimi K3.2 Flash](bench/history/gaussian-splatting/solutions/scaffold-rendering/kimi-k3.2-flash/changes/gaussian_renderer/__init__.py) |

```text
#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
```
