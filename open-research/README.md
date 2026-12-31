# Open Research

[RSI-3D](../README.md) · [中文](README.zh-CN.md) · [Contributors](CONTRIBUTORS.md) · [Contribute](../CONTRIBUTING.md)

Each project defines its own experiment. Only official tasks contribute to the [benchmark leaderboard](../bench/README.md#leaderboard).

<a id="results"></a>

## Research Projects

[Community projects](community/README.md) · [Share a project](submissions/README.md)

### [Agentic GS Fast](agentic-gs/README.md#agentic-gs-fast) · RSI-3D Team

The 1 s model averaged 0.876 s of fitting and 29.125 dB PSNR across 13 development scenes at seed 0. Timing starts after the inputs are ready.

### [Agentic GS Pose-Free](agentic-gs/README.md#agentic-gs-pose-free) · RSI-3D Team

Across 13 development scenes, the 1 s profile averaged 0.911 s and 29.090 dB PSNR. The 10 s profile averaged 9.666 s and 29.699 dB. Timing starts with RGB on the GPU.

### [Agentic GS Light](agentic-gs/README.md#agentic-gs-light) · RSI-3D Team

At the 8 MB target, the compressed scenes averaged 7.814 MB and 29.263 dB PSNR across 13 development scenes at seed 0.

### [Agentic GS Stream](https://github.com/RSI-3D/RSI-3D/tree/main/open-research/agentic-gs/variants/stream) · RSI-3D Team

At 100 Mbps, six N3DV scenes averaged 33.02 dB PSNR, 20.28 ms for reconstruction and encoding and 0.665 ms for decoding. Times are steady-state measurements on one RTX 4090 with local delivery.

### [Agentic GS Compact](agentic-gs/README.md#agentic-gs-compact) · RSI-3D Team

With a 4 MB cap, the 1 s pipeline averaged 0.904 s from RGB upload to file delivery, 3.945 MB and 28.198 dB across 13 development scenes.

[How Agentic GS developed](agentic-gs/study/README.md) · [Reproduce the results](agentic-gs/README.md#quickstart)

<a id="open-questions"></a>

## Open Problems

These are proposals for future study. Follow a reference link to inspect a possible starting point.

### Optimization-Based 3D Reconstruction

| Topic | Research question | Reference |
| --- | --- | --- |
| Real-Time 4D | Can a moving scene be reconstructed in real time without looking ahead? | — |
| Sparse-View 3D | How much detail can a few calibrated views recover? | — |
| Sparse-View 4D | How few cameras can capture fast motion without ghosting? | — |
| Progressive Streaming | Which parts of a scene should arrive first on a slow connection? | — |

### Feedforward 3D Reconstruction

| Topic | Research question | Reference |
| --- | --- | --- |
| Long-Video Reconstruction | How many frames can a 24 GB GPU reconstruct in one pass? | [StreamVGGT](https://github.com/wzzheng/StreamVGGT) |
| Faster Camera Pose Estimation | Can we recover camera poses for an entire photo collection faster? | [VGGT](https://github.com/facebookresearch/vggt) |
| Novel Views from Sparse Inputs | Can two photos produce sharper novel views at the same inference cost? | [DepthSplat](https://github.com/cvg/depthsplat) |

### 3D Understanding

| Topic | Research question | Reference |
| --- | --- | --- |
| Repeated Object Queries | Can one scene encoding serve many object queries? | [ScanRefer](https://github.com/daveredrum/ScanRefer) |
| 3D Instance Segmentation | Can a scan separate adjacent chairs without counting one chair twice? | [Mask3D](https://github.com/JonasSchult/Mask3D) |
| Low-Latency LiDAR Detection | Can we cut detection delays in crowded scenes without missing more pedestrians? | [CenterPoint](https://github.com/tianweiy/CenterPoint) |

### 3D Generation

| Topic | Research question | Reference |
| --- | --- | --- |
| Faster Image-to-Mesh Generation | Can we turn a photo into a 3D mesh faster without losing detail? | [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) |
| Texture Seam Reduction | How can we remove visible seams where textures from different views meet? | [Hunyuan3D-Paint](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/hy3dgen/texgen/pipelines.py) |
| Lightweight 3D Assets | How many triangles can we remove while keeping thin parts intact? | [TRELLIS](https://github.com/microsoft/TRELLIS/blob/main/trellis/utils/postprocessing_utils.py) |

[Full proposals and evaluation ideas](catalog.json) · [Propose a task](submissions/task-proposal.md) · [Share a project](submissions/case-study.md)

## Contributors

**RSI-3D Team**

- Agentic GS Fast · Reconstruction algorithm and evaluation
- Agentic GS Pose-Free · Camera estimation, reconstruction and evaluation
- Agentic GS Light · Scene compression and quality evaluation
- Agentic GS Stream · Online reconstruction, codec and evaluation
- Agentic GS Compact · Unposed reconstruction and independent coding

[All credits](CONTRIBUTORS.md) · [How to contribute](../CONTRIBUTING.md)
