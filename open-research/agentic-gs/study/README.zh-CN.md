# 从 FastGS 的一次提交到 Agentic GS

[RSI-3D](../../../README.zh-CN.md) · [English](README.md) · [运行代码](../README.zh-CN.md#快速开始) · [数据和计时](../docs/PROTOCOL.md)

**Agent 能从过去的实验中学到什么？** [基准评测](../../../bench/README.zh-CN.md)检验冻结后的算法在未见场景上能否保持收益。这个案例进一步研究，后续 Agent 在新约束下能否复用其他实验的经验。

## 1. 从已验证的改进出发

五组实验都从 GPT-6.3 Astra 的 [FastGS 入选方案](../../../bench/history/gaussian-splatting/solutions/fastgs-training/gpt-6.3-astra/README.md)出发。它在基准隐藏场景上的训练加速比为 15.182×。[101 次开发记录](benchmark-dev.csv)和[隐藏复测结果](benchmark.csv)可与 Bench 原始测量逐项核对。在仓库根目录运行以下命令可还原该版本。

```bash
./rsi checkout fastgs-training --from-agent gpt-6.3-astra --out ./candidate
```

## 2. 改变可查阅的实验记录

五组沿用相同起始代码、模型和 1 秒目标。每种条件独立研发一次，均使用 GPT-6.3 Astra 最高推理强度、公开搜索和一张 RTX 4090，研发预算为 6 小时。各组按综合分选出版本，下表展示入选版本的平均 PSNR。

| 组别 | 可用资料 | PSNR |
| --- | --- | ---: |
| A | 无历史资料 | 27.451 dB |
| B | 单模型，524 条完整记录 | 27.227 dB |
| C | 五个模型，76 份精选提交 | **27.835 dB** |
| D | 五个模型，2,041 条完整记录 | 27.429 dB |
| E | 单模型，12 份精选提交，后补对照 | 27.302 dB |

C 组比 A 组高 0.384 dB，D 组低 0.022 dB。这个差异值得继续研究，尤其是 Agent 如何筛选和验证可复用的改动。每组只跑过一次，尚不足以断言精选资料普遍更优。[C 组资料索引](archive-C.csv)包含早期任务，仅提供标识，其中部分任务未进入本期八题榜单。

[实验记录](experiments.csv) · [逐场景结果](scenes.csv) · [校准数据](calibration.csv)

## 3. Agentic GS Fast · 跨训练时限复验

三个分支都从 C 组第 14 版出发，在第 2 和第 4 小时交换代码与记录。[过滤策略交接实验](filter-handoffs.csv)展示了后续分支怎样复验早期改动。固定代码后重复训练可以观察训练波动，每种条件下的研发过程只进行了一次。

| 预算 | 入选代码 | 平均拟合耗时 | PSNR |
| ---: | --- | ---: | ---: |
| 0.5 秒 | [源码](../variants/0.5s/rsi_model.py) | 0.453 秒 | 28.576 dB |
| 1 秒 | [源码](../variants/1s/rsi_model.py) | 0.876 秒 | 29.125 dB |
| 10 秒 | [源码](../variants/10s/rsi_model.py) | 9.734 秒 | 29.466 dB |

全部 13 个场景在开发时可见。主评测使用种子 0，在 378 个留出视角上测量。计时从 GPU 输入就绪开始，到模型同步交付为止，排除数据加载、位姿估计与公共初始化。

[起点与定稿](final-rsi.csv) · [逐场景](final-rsi-scenes.csv) · [时限对照](time-control.csv) · [存储分配](allocation-control.csv) · [训练回放](training-scenes.csv) · [方法对比](performance.csv)

## 4. Agentic GS Light · 按目标体积压缩

[Agentic GS Light](../variants/light/) 采用 **Solo17**（记录中为 `S17`）。单个 Agent 从 [Fast 1 秒档](../variants/1s/) 的第 20012 次提交出发，在一张 RTX 4090 上研发 24 小时，最终选中第 17 次提交。每景只需一次拟合，从大到小剪枝与微调，按档位为几何和外观分配精度，导出 11 份可独立解码的文件。13 景均值在 2 MB 档为 1.951 MB、28.700 dB，在 8 MB 档为 7.814 MB、29.263 dB。其余方案作为历史对照。

[研发过程](compression-development.csv) · [各组对照](compression-arms.csv) · [逐场景](compression-scenes.csv) · [最终测量](../reference/compression.csv) · [复现与回放](../docs/VALIDATION.md)
