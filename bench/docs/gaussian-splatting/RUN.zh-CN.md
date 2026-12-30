# 运行首个实验

[项目介绍](../../tracks/gaussian-splatting/README.zh-CN.md) · [English](RUN.md) · [评测协议](PROTOCOL.md)

以 FastGS 渲染为例。以下命令均在仓库根目录执行。前三步无需模型账号。只想复核官网成绩时，直接用 [CPU 快速上手](../../tracks/gaussian-splatting/README.zh-CN.md#快速上手)。

### 查看正式任务卡

`./rsi card fastgs-rendering` 可以离线查看 v1 任务说明、通用规则和以往的 Dev 基线结果。正式开发前，评测器会在指定 GPU 上校准原版的种子 0–4，并把种子 0 的配对基线、五种子画质均值和样本标准差写进 `TASK.md`。PERF-GS 还列出各场景的时间上限。这些准备工作不占开发预算。

`./rsi leaderboard` 从[已发布的测量记录](../../results/gaussian-splatting/README.zh-CN.md)复算成绩。归档中的原始提示词仅供核查。

## 1. 检查环境与输入

按 [GPU 环境说明](ENVIRONMENT.md)准备 x86-64 Linux、空闲的 RTX 4090（24 GiB）、CUDA Toolkit 12.6、Bubblewrap、GNU tar 和 zstd。参阅[分组件许可](RELEASE.zh-CN.md)与[下载指南](DOWNLOAD.zh-CN.md)。本题只需静态数据、渲染检查点和指标网络，无需下载其他任务的视频和模型。

```bash
export RSI_HOME="$HOME/rsi-data/v1"
export RSI_INPUTS="$HOME/rsi-inputs"
export RSI_CUDA=/usr/local/cuda-12.6
./rsi --version
./rsi verify
./rsi setup --tasks fastgs-rendering --check
./rsi doctor --host-only --tasks fastgs-rendering --gpu 0
./rsi prepare --tasks fastgs-rendering --plan
```

查看[来源与文件位置](DATA.md)，将 Room、Garden、Truck 放在 `$RSI_INPUTS/static` 下，将两个感知指标的特征网络放在 `$RSI_INPUTS/metrics` 下。确认使用权限后也可以运行 `./rsi download --only metrics` 下载这两个网络。已获授权的兼容 PLY 放在 `$RSI_INPUTS/fastgs` 下即可跳过训练脚本。没有检查点时，下面的 `train_fastgs.py` 会在本地逐景训练。

本例只需静态场景环境，无需配置 4D 或前馈模型。如果系统 Python 缺少 `ensurepip` 或 `Python.h`，可以补齐系统依赖，也可安装 uv 后使用 `./rsi setup --tasks fastgs-rendering --python-provider uv`。已有三个场景的 FastGS 模型时可跳过训练命令。

## 2. 在 GPU 上试跑

```bash
./rsi setup --tasks fastgs-rendering
./rsi prepare --tasks fastgs-training
python3 -B bench/tools/gaussian-splatting/train_fastgs.py --gpu 0
./rsi prepare --tasks fastgs-rendering
./rsi doctor --tasks fastgs-rendering --gpu 0
./rsi smoke fastgs-rendering --scene truck --gpu 0
./rsi develop fastgs-rendering --agent baseline --probe --gpu 0
```

`smoke` 测量单个场景。随后离线基线适配器会检查排队、代码冻结、评测与回执。两者均为诊断，不参与正式提名。

## 3. 复现一次提交

请使用新目录。省略 `--from-agent` 可取得可编辑的起始代码。基线校准使用五个种子，按显卡与输入分别缓存，支持断点续跑。渲染任务每个场景、每个种子计时五次。

```bash
./rsi checkout fastgs-rendering --from-agent gpt-6.3-astra --out ./my-renderer
./rsi check fastgs-rendering --repo ./my-renderer
./rsi smoke fastgs-rendering --repo ./my-renderer --scene truck --gpu 0
./rsi calibrate --tasks fastgs-rendering --gpu 0
./rsi card fastgs-rendering --gpu 0
./rsi evaluate fastgs-rendering --repo ./my-renderer --split dev --gpu 0
./rsi evaluate fastgs-rendering --repo ./my-renderer --split replay --gpu 0
```

Dev 使用种子 0。Replay 在开发场景上复测种子 1、2、3。Test 需要[独立的本地测试集](DATA.md#running-a-private-test)。更换检查点或显卡后要重新校准。原始隐藏场景保持私有，官网成绩可通过[归档测量记录](../../results/gaussian-splatting/README.zh-CN.md)复核。

## 4. 启动编程 Agent

启动时自动完成或复用本机校准。默认的 `--split replay` 在开发场景上复测，适合本地验证。要测未见场景，请先准备[独立测试集](DATA.md#running-a-private-test)，再改用 `--split test`。

这一步会调用真实模型，可能产生费用。请按 [Agent 接入指南](AGENTS.md)设置模型名和凭据，密钥保存在仓库外。

```bash
./rsi run --tasks fastgs-rendering --agent codex --model "$MODEL" \
  --pass-env CODEX_API_KEY --gpu 0 --split replay --out ./run-render
```

## 运行完整赛道

先补齐运行环境，再按[数据准备指南](DATA.md)准备 Scaffold-GS 检查点和 DL3DV 数据。将 `RSI_CHECKPOINTS` 指向单独提供的检查点 ZIP 或解压目录，并核对[下载计划](DOWNLOAD.zh-CN.md)。

```bash
./rsi download --plan
./rsi download
./rsi download --verify-only
./rsi setup --tasks all
./rsi prepare --tasks all --plan
./rsi prepare --tasks all
./rsi doctor --tasks all --gpu 0
python3 -B bench/tools/gaussian-splatting/prepare_data.py --tasks all
./rsi run --tasks all --agent codex --model "$MODEL" \
  --pass-env CODEX_API_KEY --gpu 0 --split replay --out ./my-run
```

可以将 `all` 换成逗号分隔的任务 ID。单卡时八项任务依次执行，每个 Agent 的研究预算合计 19 小时，校准和复测时间另计。工作区、回执、提名和复测结果按任务保存。缺失的提名会记录在 `summary.json`。详见[验证范围](VALIDATION.md)。
