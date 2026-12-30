# 自定义三维任务

[English](README.md) · **简体中文** · [RSI-3D](../../README.zh-CN.md) · [Agent 配置](../docs/gaussian-splatting/AGENTS.md)

只要有可修改的起始代码和可衡量的目标，就可以使用 RSI-3D 的 Agent 环境研究三维视觉问题。你定义实验，Agent 修改代码并根据每次提交的反馈继续迭代。评测器选出最佳合格版本，再用你指定的种子复测。

| 起点 | 研究问题示例 | 模板 |
| --- | --- | --- |
| [自己的算法](#接入自己的算法) | 保持召回率的同时加速三维检测，或在保留形状细节的前提下生成更小的网格。 | `python` |
| [优化式重建](#agentic-gs) | 在限定训练时间内提高画质，或压缩重建结果。 | `agentic-gs` |
| [前馈式重建](#tttlrm) | 从 16 张图像重建场景，在保持新视角画质的前提下加速推理。 | `tttlrm` |

每个任务包含可编辑的起始代码 `baseline/`、任务卡 `instruction.md`、实验配置 `task.json` 和评测器 `evaluate.py`。可以先创建并校验任务，运行评测时再准备环境。本地成绩与正式排行榜分开。

<a id="接入自己的网络"></a>

## 接入自己的算法

通用模板 `python` 允许你自行定义评测接口。将 `SOURCE_DIR` 设为可编辑源码目录，`EVALUATOR` 设为调用算法并输出指标的 Python 脚本。算法本身也可以用 C++ 或 CUDA 等语言实现。

从仓库根目录执行。以下示例使用一张 GPU、开发数据目录 `DEV_DATA` 和 Python 环境 `TASK_ENV`。CPU 任务省略 `--cuda` 和 `--gpu 0`。

```bash
LAB="$HOME/rsi-lab/my-task"
./rsi custom init "$LAB/task" --template python --cuda \
  --baseline "$SOURCE_DIR" --evaluator "$EVALUATOR"
```

在 `instruction.md` 里说明研究问题和允许修改的范围，在 `task.json` 中设置场景、种子、预算和评测指标。模板默认最大化 `score`。例如，要让三维目标检测更快，同时保持每个场景的召回率不低于 90%，只需修改以下三个字段。

```json
{
  "objective": "seconds",
  "direction": "min",
  "constraints": {"recall": {"min": 0.90}}
}
```

评测器对每个种子运行一次 `python3 -B /evaluate.py /request.json /out/metrics.json`。从 `sys.argv[1]` 读取包含 `seed`、`scenes` 和 `parameters` 的请求，从 `/src` 加载待测代码。开发数据位于 `/dev-data`（也可读取 `RSI_DATA`），任务目录下的 `support/` 会以只读方式挂载到 `/support`，临时文件写入 `/out`。

将结果写入 `sys.argv[2]`。下面是上述检测任务的单场景输出示例。

```json
{"metrics":{"seconds":1.52},"scenes":{"dev":{"seconds":1.52,"recall":0.93}}}
```

保存配置后，校验任务并评测起始代码。

```bash
./rsi custom validate "$LAB/task"
./rsi custom evaluate "$LAB/task" --gpu 0 --out "$LAB/base" \
  --data "$DEV_DATA" --venv "$TASK_ENV"
```

所有指标应为有限数值，每个请求的场景都要返回一行，并包含所有受约束的指标。由脚本定义汇总方法和参照值，宿主计算余量并选优。要让 Agent 开始优化，请使用 `custom run`，保留数据和环境参数，按[客户端配置](../docs/gaussian-splatting/AGENTS.md#live-clients)指定 `--agent`，并为 `--out` 选择新的目录。

源码目录中不放软链接、权重、凭据或编译产物。[快照规则](source.py)限制每个源码树最多 4,096 个文件、合计 32 MiB。Python 模板中的 Agent 和评测器都能读取完整的 `--data`，请只挂载允许开发时查看的资料。此模式下评测脚本与候选代码共享离线沙箱，独立测试应另用可信的评测器。请妥善保管实验日志。

## Agentic GS

**单场景离线试跑。** 按[数据说明](../../open-research/agentic-gs/docs/PROTOCOL.md#data)将 Garden 放在 `$GS_DATA/mip_nerf360/garden`。按实际位置设置以下三个路径，分别指向数据、Python 环境和 VGG16 权重。可复用 `./rsi setup static` 建好的环境，也可以用[独立的 Agentic GS 环境](../../open-research/agentic-gs/README.zh-CN.md#快速开始)。独立环境的 Python 可执行文件和库应在该环境或 `/usr` 下，确保隔离评测时可见。

```bash
LAB="$HOME/rsi-lab/gs-fast"
export RSI_CUDA=/usr/local/cuda-12.6
GS_DATA="$HOME/gs-data"
GS_ENV="${RSI_HOME:-$HOME/.local/share/rsi-3d/v1}/runtime/static"
VGG16="$HOME/.cache/torch/hub/checkpoints/vgg16-397923af.pth"
./rsi custom init "$LAB/garden" --template agentic-gs --profile 1s --scene garden
./rsi custom validate "$LAB/garden"
./rsi custom run "$LAB/garden" --agent baseline --offline --gpu 0 \
  --data "$GS_DATA" --venv "$GS_ENV" --vgg "$VGG16" --out "$LAB/check"
```

已准备好基准数据时，VGG16 权重也可以使用 `$RSI_HOME/shared/perceptual/hub/checkpoints/vgg16-397923af.pth`。要让 Agent 修改代码，可将 `--agent baseline --offline` 替换为 `--agent codex --model "$MODEL" --effort high --pass-env CODEX_API_KEY`，并换用新的输出目录。创建时省略 `--scene garden` 即为全部 13 景。可多次使用 `--scene` 指定子集，另加 `--references DIR` 让 Agent 查阅整理好的资料。

Agent 可以修改所选版本的 CUDA 内核和渲染器。每次评测都在新目录中编译，使用固定的公共引擎和[评测脚本](templates/agentic-gs/evaluate.py)。Fast 提供 `0.5s`、`1s`、`10s` 三档，在逐场景限时下综合考虑画质、渲染速度和高斯数量。Light 采用 Solo17。创建任务时选择 `--profile light` 或 `--profile solo17`，每景拟合一次并输出 11 份文件，按实际体积计算 0.5–8 MB 区间的率失真得分。默认开发 6 小时，使用 13 个开发场景，沿用案例的单种子设置，以种子 0 再测一次。可改 `replay_seeds`，也可在创建时加 `--scene-count 1` 先试跑。历史资料由研究者通过 `--references` 自行指定。

## tttLRM

仅在运行这个示例的 GPU 评测时，才需自行配置前馈模型环境。

**固定网络权重和 16 张带相机位姿的输入图像，能否在保持新视角画质的同时缩短三维重建耗时？** Agent 负责修改 tttLRM Full 的前馈推理代码。评测器接收模型输出的高斯，从留出视角进行渲染并检查画质。

### 1. 创建任务

在 Linux 上使用 Python 3.10 或更高版本，从仓库根目录运行。下面先创建一个单场景实验。创建和校验任务定义时无需 GPU、数据集或模型 API。

```bash
LAB="$HOME/rsi-lab/ttt-speed"
./rsi custom init "$LAB/task" --template tttlrm --scene-count 1
./rsi custom validate "$LAB/task"
```

| `$LAB/task` 中的文件 | 由研究者定义 |
| --- | --- |
| [instruction.md](templates/tttlrm/instruction.md) | 研究问题、允许修改的范围和必须保留的接口 |
| [task.json](templates/tttlrm/task.json) | 场景、种子、开发时长、优化目标、优化方向和约束 |
| [baseline/model.py](../baselines/gaussian-splatting/tttlrm/model.py) | Agent 的起始代码，也是计算加速比的参照 |
| [evaluate.py](templates/tttlrm/evaluate.py) | 如何把同场景、同种子的两组测量转换为指标 |

省略 `--scene-count` 即可使用全部 15 个 DL3DV 开发场景。用 `--baseline DIR` 可指定另一份接口兼容的 `model.py`。比较不同候选时，保持起始版本固定。

**试着修改研究问题。** 如果关心跨场景的稳定性，可以让 Agent 最大化加速最少的场景的加速比。创建多场景任务，在 `evaluate()` 返回前插入下面这行，同时更新 `instruction.md` 并重新校验。

```python
metrics["speedup"] = min(row["speedup"] for row in scenes.values())
```

如果关心绝对延迟，在 `task.json` 中设置 `"objective": "seconds"` 和 `"direction": "min"`。`minutes` 控制开发预算，`timeout_seconds` 控制单次单种子评测的最长时间。可把自定义选项写入 `parameters`。

### 2. 准备 GPU 和数据

先按[主机环境要求](../docs/gaussian-splatting/ENVIRONMENT.md#host)安装依赖，按 [DL3DV 授权与目录说明](../docs/gaussian-splatting/DATA.md#feedforward-tasks)取得数据。tttLRM 模板复用原有运行环境，需要一张 24 GiB RTX 4090、Bubblewrap 和完整的开发集资源。单场景试跑只减少评测量，仍需准备全部 15 个场景。已有环境可以复用原路径，直接执行最后的检查。

```bash
export RSI_HOME="$HOME/rsi-data/v1" RSI_INPUTS="$HOME/rsi-inputs"
export RSI_CUDA=/usr/local/cuda-12.6
mkdir -p "$RSI_INPUTS"
./rsi setup --tasks tttlrm-inference --check
./rsi download --tasks tttlrm-inference
# 阅读画质评测权重的使用条款后下载
./rsi download --only metrics
./rsi setup --tasks tttlrm-inference
python3 -B bench/tools/gaussian-splatting/convert_dl3dv.py "$HOME/dl3dv"
./rsi prepare --tasks tttlrm-inference
./rsi doctor --tasks tttlrm-inference --gpu 0
```

### 3. 用已有提交离线回放

可以先用一份[仓库中的推理实现](../results/gaussian-splatting/solutions/tttlrm-inference/gemini-4-carbon-high/README.md)检查整条流程。[离线脚本](templates/tttlrm/replay_submission.sh)把已有实现复制到工作区，提交并读取回执。若首次未满足本地约束，会再提交起始版本。可通过选中版本的哈希确认实际复测的代码。这一步不调用大模型。

```bash
./rsi checkout tttlrm-inference --from-agent gemini-4-carbon-high --out "$LAB/prior"
./rsi custom run "$LAB/task" --gpu 0 --agent script --offline \
  --script bench/custom/templates/tttlrm/replay_submission.sh \
  --references "$LAB/prior" --out "$LAB/replay"
cat "$LAB/replay/summary.json"
```

单独测起始代码可用 `./rsi custom evaluate "$LAB/task" --gpu 0 --out "$LAB/base"`。添加 `--repo DIR` 可测指定源码，添加 `--scene ID` 可做单场景诊断。

### 4. 让 Agent 自主优化

按 [Agent 配置](../docs/gaussian-splatting/AGENTS.md#live-clients)准备独立可执行的客户端，在当前终端设置 `MODEL` 和 `CODEX_API_KEY`。以下命令会实际调用模型。每次实验用新的 `--out` 目录。

```bash
./rsi custom run "$LAB/task" --gpu 0 --out "$LAB/search" \
  --agent codex --model "$MODEL" --effort high --pass-env CODEX_API_KEY
```

默认开发预算为 120 分钟，可用 `--minutes 30` 缩短。也支持已单独登录的 `--agent agy --model "$MODEL" --profile "$AGENT_HOME"`、自有脚本 `--agent script --script FILE` 或只提交原版的 `--agent baseline --offline`。用 `--references DIR` 可以让 Agent 在 `/references` 只读查阅指定的历史资料。请移除资料中的凭据、私有数据和无关文件。脚本和在线客户端默认可联网，加 `--offline` 可关闭。评测器始终离线。

**Agent 在环境中做什么？** 它读取[通用规则](AGENT.md)，修改 `/work/src/model.py`，运行 `python /tools/check_submission.py` 检查文件，再用 `python /tools/request.py SCENE_ID` 做诊断，或用 `python /tools/request.py` 提交完整评测。编译、诊断和等待评测都计入预算。宿主为每次提交冻结源码，只从完整评测通过的版本中选优，同分取较早的一次。若没有合格版本，会保留回执并在复测前停止。

### 5. 查看结果

| `$LAB/search/` 下的文件 | 用途 |
| --- | --- |
| `definition/` 和 `experiment.json` | 冻结的任务定义、基线、评测脚本和哈希 |
| `reference/seed-*/measurement/result.json` | tttLRM 各种子的基线实测，位于 Agent 开发计时之外 |
| `dev/TASK.md` 和 `dev/run.json` | 实际任务卡、预算、选中版本和客户端报告的用量 |
| `dev/responses/*.json` 和 `dev/trials/*/frozen/` | 每次回执及其对应源码 |
| `dev/nomination/` 和 `frozen/` | 选中的版本及校验哈希后的复测版本 |
| `summary.json` 和 `final/result.json` | 开发结果、复测结论和逐种子测量 |

宿主从交付输入开始计时，收到封存的 FP32 高斯缓冲区时停止。加载权重、预热、保存文件、进程退出和独立画质评测都在计时区间外。默认按同种子、同场景的基线耗时除以候选耗时，再对场景加速比取算术平均。

示例要求每个场景、每个种子上 PSNR 下降不超过 **0.10 dB**、SSIM 下降不超过 **0.002**、LPIPS 增加不超过 **0.002**、峰值显存不超过 **23 GiB**。在 `runs[].margins` 中，负数指出未达标的项目和差额。系统冻结种子 0 上的最优合格版本，在相同场景上按种子 1、2、3 复测。最终目标取各种子的算术平均，所有种子上的逐场景约束均须满足。

这些阈值仅供本地实验使用。同场景换种子检验的是可重复性。未见场景的泛化能力由[正式评测协议](../docs/gaussian-splatting/PROTOCOL.md)单独检验，本地实验不计入排行榜。

如果希望先查看提名，可把 `custom run` 换成 `custom develop`。开发记录此时直接保存在 `--out` 下。检查后执行 `./rsi custom evaluate "$LAB/search/definition" --repo "$LAB/search/nomination" --split replay --gpu 0 --out "$LAB/check"` 即可复测。
