# 开放研究

[RSI-3D](../README.zh-CN.md) · [English](README.md) · [贡献者](CONTRIBUTORS.md) · [参与研究](../CONTRIBUTING.zh-CN.md)

每个项目独立设计实验。只有正式评测任务的结果计入[基准排行榜](../bench/README.zh-CN.md#排行榜)。

<a id="已有结果"></a>

## 研究项目

[社区项目](community/README.zh-CN.md) · [分享研究项目](submissions/README.zh-CN.md)

### [Agentic GS Fast](agentic-gs/README.zh-CN.md#agentic-gs-fast) · RSI-3D Team

在 13 个开发场景上，1 秒版平均拟合时间为 0.876 秒，平均 PSNR 为 29.125 dB。使用种子 0，从输入就绪后开始计时。

### [Agentic GS Pose-Free](agentic-gs/README.zh-CN.md#agentic-gs-pose-free) · RSI-3D Team

在 13 个开发场景上，1 秒档平均耗时 0.911 秒，PSNR 为 29.090 dB。10 秒档为 9.666 秒、29.699 dB。从 RGB 已在显存中开始计时。

### [Agentic GS Light](agentic-gs/README.zh-CN.md#agentic-gs-light) · RSI-3D Team

在 8 MB 的目标体积下，13 个开发场景平均占用 7.814 MB，平均 PSNR 为 29.263 dB，种子为 0。

### [Agentic GS Stream](https://github.com/RSI-3D/RSI-3D/tree/main/open-research/agentic-gs/variants/stream) · RSI-3D Team

100 Mbps 档在 N3DV 六景上平均 PSNR 为 33.02 dB。单张 RTX 4090 本机交付，稳态重建与编码平均 20.28 ms，解码平均 0.665 ms。

### [Agentic GS Compact](agentic-gs/README.zh-CN.md#agentic-gs-compact) · RSI-3D Team

1 秒方案在 4 MB 上限下，从 RGB 上传到文件交付平均用时 0.904 秒。13 个开发场景平均为 3.945 MB、28.198 dB。

[Agentic GS 研究过程](agentic-gs/study/README.zh-CN.md) · [复现实验](agentic-gs/README.zh-CN.md#快速开始)

<a id="开放选题"></a>

## 开放问题

以下问题供进一步研究。参考实现链接指向可选的代码起点。

### 3D 重建（优化式）

| 选题 | 研究问题 | 参考实现 |
| --- | --- | --- |
| 实时四维重建 | 只用当前和过去的视频帧，能否实时重建动态场景？ | — |
| 稀疏视角三维重建 | 只用少量已标定的视角，能还原多少场景细节？ | — |
| 稀疏视角四维重建 | 减少相机数量后，怎样避免快速运动的物体出现重影？ | — |
| 渐进式传输 | 带宽有限时，先传输场景的哪些部分最有用？ | — |

### 3D 重建（前馈式）

| 选题 | 研究问题 | 参考实现 |
| --- | --- | --- |
| 长视频连续重建 | 一张 24 GB 显卡能连续重建多少帧？ | [StreamVGGT](https://github.com/wzzheng/StreamVGGT) |
| 相机位姿估计加速 | 如何更快地估计上百张照片的相机位姿？ | [VGGT](https://github.com/facebookresearch/vggt) |
| 稀疏输入的新视角合成 | 只给两张照片，推理时间不变，能否让新视角更清晰？ | [DepthSplat](https://github.com/cvg/depthsplat) |

### 3D 理解

| 选题 | 研究问题 | 参考实现 |
| --- | --- | --- |
| 语言引导的三维定位 | 找完沙发再找茶几，还要重新编码整间房吗？ | [ScanRefer](https://github.com/daveredrum/ScanRefer) |
| 三维实例分割 | 怎样分开紧挨着的椅子，又不把一把椅子拆成两把？ | [Mask3D](https://github.com/JonasSchult/Mask3D) |
| 激光雷达目标检测加速 | 在拥挤路段，怎样降低检测延迟，又不增加行人漏检率？ | [CenterPoint](https://github.com/tianweiy/CenterPoint) |

### 3D 生成

| 选题 | 研究问题 | 参考实现 |
| --- | --- | --- |
| 单图生成网格加速 | 单图生成三维网格，怎样提速又保住细节？ | [Hunyuan3D-2](https://github.com/Tencent-Hunyuan/Hunyuan3D-2) |
| 纹理接缝修复 | 如何消除多视角纹理拼接处的色差？ | [Hunyuan3D-Paint](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/blob/main/hy3dgen/texgen/pipelines.py) |
| 轻量化三维资产 | 模型减面时，怎样保住细小的结构？ | [TRELLIS](https://github.com/microsoft/TRELLIS/blob/main/trellis/utils/postprocessing_utils.py) |

[完整选题与评测建议](catalog.json) · [提出任务](submissions/task-proposal.md) · [分享研究项目](submissions/case-study.md)

## 贡献者

**RSI-3D Team**

- Agentic GS Fast · 重建算法与评测
- Agentic GS Pose-Free · 相机估计、重建与评测
- Agentic GS Light · 场景压缩与画质评测
- Agentic GS Stream · 在线重建、编解码与评测
- Agentic GS Compact · 无位姿重建与独立编码

[完整署名](CONTRIBUTORS.md) · [参与指南](../CONTRIBUTING.zh-CN.md)
