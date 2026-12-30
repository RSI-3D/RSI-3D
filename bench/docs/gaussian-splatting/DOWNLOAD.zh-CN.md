# 高斯泼溅赛道的数据与检查点

[赛道首页](../../tracks/gaussian-splatting/README.zh-CN.md) · [English](DATA.md) · [逐题许可](RELEASE.zh-CN.md) · [完整运行指南](RUN.zh-CN.md)

以下 `./rsi` 命令在仓库根目录或 `bench/tracks/gaussian-splatting/` 内都可执行。仅复核历史成绩时运行 `./rsi verify`，无需模型、数据、GPU 或账号。所有大文件都保存在代码树外。

## 先查看本题需要什么

```bash
export RSI_HOME="$HOME/rsi-data/v1"
export RSI_INPUTS="$HOME/rsi-inputs"
./rsi download --tasks freetimegs-training --plan
./rsi prepare --tasks freetimegs-training --plan
```

`download` 管理已固定字节数和 SHA-256 的外部文件。`prepare` 从已校验的本地文件构建评测输入。`--plan` 不联网、不写缓存。省略 `--tasks` 表示全部八题，也可以用逗号列出多题。

| 任务 | 下载器管理的文件 | 其他输入 |
| --- | --- | --- |
| FastGS 训练、PERF-GS 画质 | 无额外大文件 | 自行获取 Room、Garden、Truck |
| FastGS、Scaffold-GS 渲染 | 无额外大文件 | 同上，另备对应的渲染检查点 |
| FreeTimeGS 训练 | 两个视频 ZIP、两份 `init.pt` | 相机元数据及配置在代码中 |
| OMG4 剪枝 | 共用两个视频 ZIP、两份 `gaussians.pt` | 匹配的颜色校正参数在代码中 |
| tttLRM 推理、显存 | 共用 Full 和 Depth Anything V2 Small | 先申请 DL3DV 数据并完成转换 |

## 取得大文件

四个上游文件约 4.21 GB，四份本项目检查点约 520 MB。查看[文件大小、链接与校验值](../../harness/gaussian-splatting/conf/downloads.json)。在有相应使用权限的前提下选择所需命令。

```bash
# 两个视频 ZIP 和两个公开模型文件
./rsi download --only upstream

# 使用独立的本地检查点 ZIP，也可填解压后的目录
export RSI_CHECKPOINTS=/path/to/RSI-3D-Bench-v1-checkpoints.zip
./rsi download --only checkpoints --offline

# 离线核对全部 8 个文件
./rsi download --verify-only
```

也可以只运行 `./rsi download --tasks tttlrm-inference`，或在设置 `RSI_CHECKPOINTS` 后运行 `./rsi download --tasks omg4-pruning`。两项动态任务可按任意顺序准备。第二次只需补齐相应模型，复用已解码的视频。

检查点尚未公开托管。没有本地来源时，脚本会明确列出缺失项。仅使用其他任务时不需要这四份检查点。可选的 `--hf-endpoint https://hf-mirror.com` 只替换两个上游模型的下载域名，保留固定版本和 SHA-256。

## 离线、续传与校验

- `./rsi download --offline --source /path/to/upstream --checkpoints "$RSI_CHECKPOINTS"` 可完全离线导入。上游目录可以保留 `n3dv/` 和 `weights/` 的结构，也可以平铺四个官方文件。检查点目录或 ZIP 内应直接包含 `n3dv/coffee/` 和 `n3dv/beef/`。
- 缓存位于 `$RSI_HOME/downloads/gaussian-splatting-v1/`。已校验的文件会被跳过。中断后重新执行同一命令，服务器支持 Range 时会续传。下载器在大小和 SHA-256 都正确后才替换成品。
- `./rsi download --verify-only` 只检查缓存。`./rsi verify --assets` 额外核对源码、21 个随仓库的小文件与历史成绩。`./rsi prepare --verify-only` 检查已安装数据，须先安装相应环境。
- 评测使用的 AlexNet 和 VGG16 独立处理。可使用自己的 Torch 缓存，或确认有使用权限后运行 `./rsi download --only metrics`。通过 `./rsi download --only metrics --verify-only` 单独校验。
- `./rsi download` 不代为申请 DL3DV，不镜像静态数据或第三方场景检查点。详见[来源与目录布局](DATA.md)和[许可清单](RELEASE.zh-CN.md)。

完成下载后，请按[运行指南](RUN.zh-CN.md)安装环境，执行 `./rsi prepare --tasks 任务名`。
