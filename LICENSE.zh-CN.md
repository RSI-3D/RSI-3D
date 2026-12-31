# RSI-3D 分组件许可

[English](LICENSE.md) · [逐文件清单](LICENSES/scope.json) · [第三方许可与署名](NOTICE.zh-CN.md)

版权所有 © 2026 RSI-3D Team。团队按以下方式授权原创部分。[文件清单](LICENSES/scope.json)使用相对于仓库根目录的路径。授权只覆盖团队对所列材料享有的权利。请按实际使用的文件和内容查阅条款。

## 评测框架 · Apache-2.0

清单中 `Apache-2.0` 项下的原创软件采用 [Apache License 2.0](LICENSES/Apache-2.0.txt)。范围包括清单列明的命令行入口、Agent 适配器、实验调度、评测与计分、自定义任务工具、结果复核和测试代码。所列文档中的原创可执行示例也采用 Apache-2.0。

完整条款涵盖版权与专利授权、再分发条件、担保和责任限制。再分发时需附许可全文，保留适用的署名及声明，并按第 4 条标明修改。

## 任务卡、文档与图表 · CC BY 4.0

清单中 `CC-BY-4.0` 项下的原创文字、任务描述、任务定义和图表设计采用[知识共享署名 4.0 国际许可](LICENSES/CC-BY-4.0.txt)。混合文档只授权其中的团队原创部分。第三方内容、内嵌字体、图标、商标、外部图片和底层数据集各自沿用原条款。

分享时请注明 RSI-3D Team，按适用条款保留声明、标明改动，并在可行时提供来源和许可链接。翻译图表时可采用以下署名。

> 改编自 RSI-3D Team 的 [RSI-3D](https://github.com/RSI-3D/RSI-3D)，采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。已翻译图表标签。

## 单独适用的条款

- **Agentic GS Fast、Light、Pose-Free 和 Compact 的算法代码**沿用 [Gaussian-Splatting License](open-research/agentic-gs/LICENSE.md)，限非商业研究和评估。请同时保留 [FastGS 声明](open-research/agentic-gs/third_party/LICENSE-FastGS)与[其他组件条款](open-research/agentic-gs/NOTICE.md)。
- **Agentic GS Stream** 仅限非商业研究与教育使用。请保留 [FreeTimeGS++ 许可](bench/docs/gaussian-splatting/notices/freetimegs-training/LICENSE)与[来源和修改声明](open-research/agentic-gs/variants/stream/NOTICE.md)所列的组件条款。
- **基线、原生算子及历史提交**沿用各自适用的上游许可和声明。详见[八项任务清单](bench/docs/gaussian-splatting/RELEASE.zh-CN.md)、[归档许可](bench/results/gaussian-splatting/solutions/notices/)和[文件署名](NOTICE.md#historical-attribution)。其中 [Adobe Research License](bench/docs/gaussian-splatting/notices/tttlrm/LICENSE.md) 所覆盖的 tttLRM 材料仅限非商业学术研究与教学。
- **数据、权重、检查点、图像与视频**需分别确认使用和传播权限。请查阅[资源署名](bench/assets/gaussian-splatting/README.md)和[图表来源](website/readme/README.md)。运行评测或下载资源不改变原有条款。

上述授权不为清单以外的材料、第三方作品或商标授予额外权利。组合使用时需同时遵守各组件的条款，评测框架的许可不代表整套基准可商用。具体权利义务以各许可原文为准。
