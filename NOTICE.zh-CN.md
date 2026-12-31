# 许可与署名

[English](NOTICE.md) · [授权范围](LICENSE.zh-CN.md) · [项目首页](README.zh-CN.md) · [八项任务分发清单](bench/docs/gaussian-splatting/RELEASE.zh-CN.md)

**RSI-3D 按组件适用不同许可。** 本页提供查阅入口，不授予额外权利。使用或再分发前，请查阅所用代码、模型和数据的完整条款。

## 代码

| 组件 | 适用范围 |
| --- | --- |
| 团队原创部分 | 版权所有 © 2026 RSI-3D Team。[授权范围](LICENSE.zh-CN.md)和[逐文件清单](LICENSES/scope.json)列明采用 Apache-2.0 的原创评测软件和采用 CC BY 4.0 的原创任务卡、文档与图表。评测环境内的[动态场景光栅器](bench/harness/gaussian-splatting/native/dynamic/fixed/LICENSE.md)另有条款。 |
| FastGS、Scaffold-GS 与 Agentic GS | [FastGS 的 MIT 许可](open-research/agentic-gs/third_party/LICENSE-FastGS)适用于相应新增部分。继承的 [3DGS 代码](bench/docs/gaussian-splatting/notices/fastgs-training/LICENSE_ORIGINAL.md)保留非商业研究与评估限制。另见 [Scaffold-GS 许可](bench/docs/gaussian-splatting/notices/scaffold-rendering/LICENSE.md)、[Agentic GS 许可](open-research/agentic-gs/LICENSE.md)与 [Agentic GS 各变体的来源和修改说明](open-research/agentic-gs/NOTICE.md)。 |
| FreeTimeGS 与 OMG4 剪枝 | [FreeTimeGS++](bench/docs/gaussian-splatting/notices/freetimegs-training/LICENSE) 限非商业研究和教育用途，修改后的文件须醒目标明变更。剪枝任务采用项目实现，未附 OMG4 原版编解码器及作者权重。 |
| PERF-GS | 同时查阅 [EA 许可](bench/docs/gaussian-splatting/notices/perf-gs-quality/LICENSE)和[第三方声明](bench/docs/gaussian-splatting/notices/perf-gs-quality/NOTICE.md)。随附的 [NVIDIA STBN 采样数据](bench/docs/gaussian-splatting/notices/perf-gs-quality/NVIDIA-STBN/License.txt)有非商业研究与评估限制。 |
| tttLRM 推理与显存 | Adobe 对相应[源码](bench/docs/gaussian-splatting/notices/tttlrm/LICENSE.md)与[模型](bench/docs/gaussian-splatting/notices/tttlrm/checkpoint-card.md)的授权限于非商业学术研究和教学。 |
| 历史提交 | 已在[六处归档文件](NOTICE.md#historical-attribution)中恢复对应基线的 Inria 版权头。[署名映射](bench/results/gaussian-splatting/notice-map.json)保留分发文件与原始提交的两份摘要。分发时请保留[各任务声明](bench/results/gaussian-splatting/solutions/notices/)，另行核对新增代码来源。 |

## 数据、权重与展示素材

- 随库的小型文件见[资源署名](bench/assets/gaussian-splatting/README.md)。原始隐藏数据、视频、大型模型权重及四份项目检查点均未放入源码仓库。外部资源按[下载指南](bench/docs/gaussian-splatting/DOWNLOAD.zh-CN.md)分别取得。
- README 封面展示了 [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) 中 Garden 场景的重建结果。仓库插图见[图表来源](website/readme/README.md)。字体、图标及图表的来源见[主页署名](website/src/credits.txt)、[案例署名](website/src/agentic-gs/credits.txt)和[图表署名](bench/docs/gaussian-splatting/notices/README-graphics.txt)。网站媒体包独立存放，画面和视频的展示与传播权限需单独确认。
- [社区项目](open-research/CONTRIBUTORS.md)和外部参考实现各自适用原有条款。
