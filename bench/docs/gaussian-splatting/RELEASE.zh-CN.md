# RSI-3D Bench v1 分发清单

这份候选包按**非商业学术研究和教学**的用途整理。每项材料仍适用自己的许可。带有研究用途限制的部分不能统一改标 MIT 或 Apache-2.0。公开下载、开源许可和商业使用许可是三个不同的问题。

## 八道题可以放什么

“随包”指代码目录内含相应文件、许可和署名。四份自训检查点已另行整理，本地保留，尚未发布。“自行获取”表示包内只给出外部来源、申请方法或本地生成步骤。八题的评测器和修改过的基线入口都在包内。

| 任务 | 随包的代码及资源 | 获取数据和权重 |
| --- | --- | --- |
| FastGS 训练 | 修改版训练、CUDA 和评测源码。[FastGS MIT](https://github.com/fastgs/FastGS/blob/main/LICENSE) 只覆盖相应部分，沿用的 [3DGS](https://github.com/fastgs/FastGS/blob/main/LICENSE_ORIGINAL.md)、光栅器和 KNN 保留非商业限制 | 自行获取 Room、Garden、Truck。训练从场景输入开始 |
| FreeTimeGS 训练 | 按 [FreeTimeGS++ 第 2、3 条](https://github.com/zhixiongzuo/FreeTimeGSPlusPlus/blob/main/LICENSE) 保留原声明，标明修改。包含相机标定和配置 | 两段视频从上游获取，两份初始化从独立检查点包导入。正常跑题无需获取 RoMa、UFM、MEMFOF 的原始预训练权重 |
| PERF-GS 画质 | [EA 源码许可](https://github.com/electronicarts/perf-gs/blob/master/LICENSE)、[第三方声明](https://github.com/electronicarts/perf-gs/blob/master/NOTICE.md) 及 [NVIDIA STBN](https://github.com/NVIDIA-RTX/STBN/blob/main/License.txt) 各自适用。采样表仅按研究评测用途分发 | 同 FastGS 训练 |
| Scaffold-GS 渲染 | [非商业研究许可](https://github.com/city-super/Scaffold-GS/blob/main/LICENSE.md) 下的渲染源码、加载器和 CUDA 模块 | 三个静态场景自行获取。[训练锚点和 MLP](https://github.com/city-super/Scaffold-GS#training)或导入已获授权的兼容检查点 |
| FastGS 渲染 | 修改版渲染及计时源码，条款同 FastGS 训练 | 三个静态场景自行获取。用[本地脚本](../../tools/gaussian-splatting/train_fastgs.py)重新训练 PLY 或导入已有检查点 |
| OMG4 剪枝 | 本项目的梯度排序、剪枝恢复和评测实现，随包小型颜色校正参数。视频从上游获取，两份高斯模型从独立包导入 | [原项目](https://github.com/MinShirley/OMG4)未查到覆盖整个仓库的明确许可，未附原版完整编解码器和[作者权重](https://drive.google.com/drive/folders/1WB7WYOUlvemfYZE35lkl_WV4fiF3p68v?usp=sharing)。本题不依赖这两项 |
| tttLRM 推理 | [源码](https://github.com/cwchenwang/tttLRM/blob/main/LICENSE.md)及 [Full 权重](https://huggingface.co/chenwang/tttLRM)按 Adobe Research License 第 1.1–1.3 条分发，限非商业学术研究和教学。模型文件从上游获取。[Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small)，适用 Apache-2.0 | 自行申请 DL3DV-Benchmark |
| tttLRM 显存 | 与推理共用同一份源码和权重，另有显存与主机资源测量程序 | 同上，复用同一份数据 |

## 需要用户自己取得的资源

| 资源 | 获取入口 | 原因和放置路径 |
| --- | --- | --- |
| Room、Garden | [Mip-NeRF 360 主页](https://jonbarron.info/mipnerf360/) · [Part 1](https://storage.googleapis.com/gresearch/refraw360/360_v2.zip) | 项目页和这份压缩包的目录未见明确的数据再分发授权。保守处理。分别放入 `static/room` 和 `static/garden` |
| Truck | [许可页](https://www.tanksandtemples.org/license/) · [官方数据](https://www.tanksandtemples.org/download/) · [Inria COLMAP 版](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip) | 同一页面列出 CC BY 4.0，又在授权段要求向第三方提供数据前取得书面许可。取得澄清前不镜像。使用者按适用条款取得后放入 `static/truck` |
| DL3DV | [申请入口](https://huggingface.co/datasets/DL3DV/DL3DV-Benchmark) · [使用条款](https://github.com/DL3DV-10K/Dataset/blob/main/License.md) | 除 CC BY-NC 4.0 外还有审批与签署要求。第 4 条限制转交。仅提供 15 个场景 ID、本地转换和视角选择代码。图像与相机数据放入 `posed` |
| 静态场景的训练结果 | [FastGS 训练](../../tools/gaussian-splatting/train_fastgs.py) · [Scaffold-GS 训练](https://github.com/city-super/Scaffold-GS#training) | 原实验 PLY、锚点和 MLP 对应具体场景，尚未确认可单独分发。这里按保守方案处理，不推断所有训练输出都受数据条款限制。路径为 `fastgs` 和 `scaffold` |
| 感知指标的特征网络 | [AlexNet](https://download.pytorch.org/models/alexnet-owt-7be5be79.pth) · [VGG16](https://download.pytorch.org/models/vgg16-397923af.pth) | [Torchvision 说明](https://docs.pytorch.org/vision/stable/models.html)提示预训练模型可能有独立使用条件。未确认这两个文件的再分发授权。放入 `metrics` 或使用已有 Torch 缓存 |

上述路径都相对于 `RSI_INPUTS`。运行 `./rsi prepare --plan` 可按任务查链接，`./rsi prepare --inputs "$RSI_INPUTS"` 只读本地来源。指标依赖中的 [LPIPS v0.1 VGG 小型系数](https://github.com/richzhang/PerceptualSimilarity/blob/master/LICENSE)已经随包，不能用它替代 VGG16。

## 代码与外部资源的核验

- 代码目录保留 [21 个小文件](../../harness/gaussian-splatting/conf/redistributed.json)，包括相机元数据、颜色校正参数、场景配置与 LPIPS 系数。[资源署名](../../assets/gaussian-splatting/README.md)随附。
- 运行 `./rsi download --only upstream` 从 [Neural 3D Video](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0) 下载两段原始视频，并获取 tttLRM Full 和 Depth Anything V2 Small 的固定版本。原始视频适用 [CC BY-NC 4.0](https://github.com/facebookresearch/Neural_3D_Video/blob/main/LICENSE)。
- 四份自训检查点通过独立目录或 ZIP 获取。`./rsi download --only checkpoints --offline --checkpoints /path/to/checkpoints.zip` 只导入这些文件。详见[独立资源清单](../../harness/gaussian-splatting/conf/downloads.json)和[下载指南](DOWNLOAD.zh-CN.md)。
- `./rsi verify` 离线核验代码与历史成绩，`./rsi verify --assets` 同时验证 8 个大文件的本地缓存。两种方式均不上传数据。
- 原始隐藏测试输入继续保密。重训渲染检查点后应重新校准。历史成绩仍可用归档测量复算。

## 对外提供前

1. 保留完整的 [notices](notices)、[分组件条款](THIRD_PARTY.md)和代码内的声明。只用 GitHub 候选仓库根目录构建代码包，旧离线运行库、全量素材包和本地输入目录不在分发范围。
2. 原创评测工具及原创任务卡、文档、图表分别采用 Apache-2.0 与 CC BY 4.0，详见[项目许可](../../../LICENSE.zh-CN.md)和[逐文件清单](../../../LICENSES/scope.json)。[六处归档代码](../../../NOTICE.md#historical-attribution)已恢复 Inria 版权头。仍需按来源核对历史补丁与第三方素材。
3. 若目标是商业演示、商业服务或允许公司用基准开发产品，须另行检查研究用途限制并取得所需许可，尤其是 Adobe、Inria、FreeTimeGS++、NVIDIA STBN 和非商业数据。此清单面向工程交付，未取得额外书面授权。

[安装与导入](DATA.md) · [GPU 环境](ENVIRONMENT.md) · [验证范围](VALIDATION.md) · [机器可读的外部链接](../../harness/gaussian-splatting/conf/sources.json)
