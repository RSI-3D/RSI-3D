# RSI-3D Bench

**高斯泼溅赛道 · 2026 年 12 月 28 日官网结果版**  
RSI-3D Bench Team · [高斯泼溅赛道](../../tracks/gaussian-splatting/README.zh-CN.md) · [English](README.md)

本目录对应官网的 11 个 Agent、8 项任务与 88 份最终提名。每个 Agent 的名义开发预算为 19 小时。开发阶段用种子 0，隐藏集对每份提名独立复测种子 1、2、3。

此目录仅用于复核已发布的结果。新实验请从 [v1 正式任务卡](../../tasks/gaussian-splatting/) 和[运行指南](../../docs/gaussian-splatting/RUN.zh-CN.md)开始。

## 快速复核

在本目录运行以下命令。Python 3.10 及以上即可，无需 GPU、下载数据或调用模型。

```sh
python3 -m rsi3d verify
python3 -m rsi3d leaderboard
python3 -m rsi3d leaderboard --strict
python3 -m rsi3d findings
python3 -m rsi3d inspect fastgs-training gpt-6.3-astra
```

默认按官网显示的实测成绩计分，包括 4 项未通过约束的结果。严格模式将这 4 项计为零。两个模式都对八题等权平均。运行 `python3 -m rsi3d leaderboard --out ./recomputed` 可在新目录导出综合排名和逐项得分。

[历史原卡](README.md#archived-prompts) · [提名索引](data/index.csv) · [各题成绩](data/results.csv) · [实验轨迹](data/trajectories.csv) · [计分公式](docs/PROTOCOL.md) · [源码还原](docs/SOURCES.md)

## 查阅提名源码

[88 份源码索引](solutions/README.md)将每个成绩链接到中英文方法摘要和对应代码。以下命令在本目录还原 GPT-6.3 Astra 的 FastGS 训练第 101 次提交。

```sh
python3 -m rsi3d verify --sources
python3 -m rsi3d checkout fastgs-training gpt-6.3-astra ./candidate
python3 -m rsi3d checkout fastgs-training gpt-6.3-astra ./overlay --variant submitted
```

第一条命令核验原始提交与叠加基线后的版本摘要。第二条导出评测用的可编辑文件。第三条导出当时提交的文件集合。导出保留 FreeTimeGS++ 变更声明和六处恢复的 Inria 版权头。[署名映射](notice-map.json)用于在内存中核验原始正文，实际重测以含声明的文件计算版本标识。输出目录必须事先不存在。

## 阅读时注意

- 22 份不同的开发任务卡按内容去重，原文存入 `archive/<任务>/cards/`。每个模型看到的任务卡由索引中的哈希确定。历史卡上的测试条款用于理解当时的反馈。官网最终判定以[结果版协议](docs/PROTOCOL.md)为准。
- 复算从匿名逐景、逐种子的成对测量开始。离线工具能检查每项得分及是否过线，无法重新生成训练耗时或画面。真实 GPU 训练、推理和渲染需要另行准备对应版本的评测环境、数据、权重与校准。
- 归档中保留了上游项目代码和许可文本。新实验可参考[赛道运行指南](../../docs/gaussian-splatting/RUN.zh-CN.md)。请先核对第三方材料的再分发条件。继续评测新 Agent 时应隔离历史解题源码。
