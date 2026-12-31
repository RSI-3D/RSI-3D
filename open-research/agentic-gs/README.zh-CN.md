<picture>
  <source media="(max-width: 620px)" srcset="docs/figures/cover-zh-mobile.png">
  <img alt="Agentic GS · 快速重建与高效压缩。封面为 Garden 场景的三维高斯中心。" src="docs/figures/cover-zh.png" width="100%">
</picture>

<p align="center">
  <a href="README.md">English</a>&nbsp;·&nbsp;<strong>中文</strong>
  &emsp;<a href="../../README.zh-CN.md">RSI-3D</a> &nbsp;·&nbsp; <a href="study/README.zh-CN.md">研究记录</a> &nbsp;·&nbsp;
  <a href="#agentic-gs-fast">Fast</a>&nbsp;·&nbsp;<a href="#agentic-gs-light">Light</a>&nbsp;·&nbsp;<a href="#agentic-gs-compact">Compact</a>&nbsp;·&nbsp;<a href="#agentic-gs-stream">Stream</a>&nbsp;·&nbsp;<a href="#快速开始">运行</a>&nbsp;·&nbsp;<a href="docs/VALIDATION.md">复现</a>
</p>

**Agentic GS** 涵盖静态重建、模型压缩与动态场景传输。**Agentic GS Fast** 用带位姿的照片和稀疏点云重建场景，训练时限可选 **0.5、1 或 10 秒**。**Agentic GS Light** 从 Fast 的 1 秒档代码出发，每个场景拟合一次，按 **0.4–10 MB** 的 11 个目标体积导出可独立解码的文件。**Compact** 用无位姿照片估计相机并在选定的时间与体积预算下独立编码。

<a id="重建速度"></a>

## Agentic GS Fast

<picture>
  <source media="(max-width: 620px) and (prefers-color-scheme: dark)" srcset="docs/figures/training-zh-mobile-dark.png">
  <source media="(max-width: 620px)" srcset="docs/figures/training-zh-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/training-zh-dark.png">
  <img alt="13 个场景上的训练耗时与 PSNR。半秒版为 28.576 dB，1 秒版为 29.125 dB，10 秒版为 29.466 dB。" src="docs/figures/training-zh.png" width="100%">
</picture>

在单张 RTX 4090 上，1 秒版平均用 **0.876 秒**达到 **29.125 dB**。图中为 13 个开发场景的等权均值，种子 0。计时从公共 GPU 输入就绪开始，到模型完成显存交付为止。

[SSIM](docs/figures/training-ssim-zh.png) · [LPIPS](docs/figures/training-lpips-zh.png) · [Mip-NeRF 360](docs/figures/training-mip360-zh.png) · [图表数据](reference/training-comparison.csv)

<details>
<summary>三个重建版本的完整指标</summary>

| 重建版本 | 平均训练时间 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 渲染 FPS ↑ |
|---|---:|---:|---:|---:|---:|
| 0.5s | 0.453 秒 | 28.576 | 0.8467 | 0.1633 | 1,952 |
| 1s | 0.876 秒 | 29.125 | 0.8614 | 0.1468 | 2,341 |
| 10s | 9.734 秒 | 29.466 | 0.8757 | 0.1535 | 1,598 |

[逐场景结果](reference/reconstruction.csv) · [训练计时协议](docs/PROTOCOL.md#data-flow-and-clocks)

</details>

## Agentic GS Light

<picture>
  <source media="(max-width: 620px) and (prefers-color-scheme: dark)" srcset="docs/figures/light-zh-mobile-dark.png">
  <source media="(max-width: 620px)" srcset="docs/figures/light-zh-mobile.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/light-zh-dark.png">
  <img alt="Agentic GS Light 与六种压缩方法的文件大小及 PSNR 对比。蓝线为 11 个实测码率点。" src="docs/figures/light-zh.png" width="100%">
</picture>

本版 Light 采用入选的 [Solo17](reference/versions.json)。模型从大到小逐档剪枝和微调。在 13 个场景上，2 MB 档平均为 **1.951 MB、28.700 dB**，8 MB 档平均为 **7.814 MB、29.263 dB**。横轴采用实际文件大小，外部方法沿用各自的评测协议。

[SSIM](docs/figures/light-ssim-zh.png) · [LPIPS](docs/figures/light-lpips-zh.png) · [Mip-NeRF 360](docs/figures/light-mip360-zh.png) · [图表数据](reference/size-comparison.csv)

<details>
<summary>全部 11 个码率点的完整指标</summary>

| 目标档位 (MB) | 实际大小 (MB) | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
|---:|---:|---:|---:|---:|
| 0.4 | 0.391263 | 27.012 | 0.7568 | 0.3406 |
| 0.5 | 0.488142 | 27.293 | 0.7689 | 0.3259 |
| 0.707107 | 0.690440 | 27.720 | 0.7870 | 0.3029 |
| 1 | 0.974968 | 28.080 | 0.8039 | 0.2806 |
| 1.41421 | 1.386822 | 28.417 | 0.8202 | 0.2585 |
| 2 | 1.950920 | 28.700 | 0.8334 | 0.2385 |
| 2.82843 | 2.759866 | 28.924 | 0.8450 | 0.2193 |
| 4 | 3.842334 | 29.104 | 0.8544 | 0.2017 |
| 5.65685 | 5.499609 | 29.208 | 0.8608 | 0.1877 |
| 8 | 7.814319 | 29.263 | 0.8645 | 0.1778 |
| 10 | 9.546158 | 29.248 | 0.8648 | 0.1763 |

1 MB 按 1,000,000 字节计算。[逐景结果](reference/compression.csv) · [压缩计分协议](docs/PROTOCOL.md#agentic-gs-light)

</details>

## Agentic GS Compact

**Compact 1 秒版**在 4 MB 上限下，平均用 **0.904 秒**交付 **3.945 MB** 的独立文件，平均 PSNR 为 **28.198 dB**。主计时包括上传、相机估计、重建和编码。每个体积独立从 RGB 重新拟合。

![Agentic GS Compact](docs/figures/compact-zh.png)

下表统一采用 **8 MB 上限**。每档覆盖 13 个开发场景和 42、0、1、2 四个种子，± 为四个种子均值之间的样本标准差。

| 时间预算 | 版本 | 交付时间 | 实际体积 | PSNR ± SD ↑ | SSIM ↑ | LPIPS ↓ | FPS ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| 0.5 s | #131 | 0.461 s | 7.970 MB | 27.260 ± 0.059 | 0.7941 | 0.2855 | 3,243 |
| 1 s | #89 | 0.901 s | 7.722 MB | 28.276 ± 0.012 | 0.8291 | 0.2431 | 2,925 |
| 10 s | #97 | 9.330 s | 7.807 MB | 29.151 ± 0.011 | 0.8587 | 0.1922 | 2,622 |

所有照片参与相机估计，只有训练视角参与外观拟合。0.5 秒档按各个种子、各个体积的 13 景均值判定，其余两档逐文件计时。781 次尝试共交付 780 份文件。1 秒档的 Room 8 MB 有一次重试，Treehill 4 MB 的 1.177 秒超时记录保留在均值中。

[全部 15 个点](reference/compact-summary.csv) · [逐景测量](reference/compact.csv) · [协议和用法](docs/COMPACT.md) · [发布复核](docs/VALIDATION.md#compact)

在本目录按[快速开始](#快速开始)安装基础依赖，准备一个只含 `images/` 照片目录的场景即可。可输入 JPEG 和 PNG。

```bash
python benchmark.py --reference --profiles compact --four-seeds
python -m pip install -r requirements-compact.txt
python build.py --only compact -j 4
python agentic_gs.py compact --scene data/mip_nerf360/garden --seconds 1 --bytes 4000000 --seed 42 --out runs/compact
python agentic_gs.py evaluate --model runs/compact --scene data/mip_nerf360/garden --lpips
python agentic_gs.py render --model runs/compact --out runs/compact-views
```

## Agentic GS Stream

**100 Mbps** 演示档在 N3DV 六景上平均达到 **33.02 dB PSNR** 和 **0.0937 LPIPS**。单张 RTX 4090 以 30 Hz 接收 17–20 路同步画面。稳态重建与编码平均耗时 **20.28 ms**，客户端解码 **0.665 ms**。网络传输耗时另计。客户端按包更新高斯，无需重新拟合。

[复现指南与源码](variants/stream/README.zh-CN.md) · [10–100 Mbps 七档实测](reference/stream.csv) · [数据包格式](variants/stream/LGS1.md) · [使用条款](variants/stream/NOTICE.md)

在仓库根目录运行 `./rsi open-research agentic-gs stream --reference`，即可离线核验 42 条码流。下文的 13 景实验与静态场景命令适用于 Fast 和 Light。

## 复现结果

Fast 和 Light 图中报告 13 个开发场景、种子 0 的原始测量。Fast 三档重训的平均 PSNR 与定稿值最多相差 **0.010 dB**。Light 的 143 份文件共 4,158 帧，解码结果逐像素匹配。

[逐景重训结果](docs/reproduction.csv) · [存档回放核对](docs/replay.csv) · [验证报告](docs/VALIDATION.md) · [数据与计时协议](docs/PROTOCOL.md)

只想查看公开成绩时，可以直接用 CPU 运行以下命令，无需下载数据集。

```bash
./rsi open-research agentic-gs --reference
```

## 快速开始

以下命令均从仓库的 `open-research/agentic-gs/` 目录执行。

实测环境为 Linux x86-64、Python 3.10、GCC/G++ 11、CUDA Toolkit 12.6、PyTorch 2.4.0+cu121、单张 24 GB RTX 4090。把 `nvcc` 和 `g++` 加入 `PATH`。PyTorch 自带运行库，编译需要系统中的 CUDA 开发工具和头文件。

先在当前目录执行 `python3 benchmark.py --reference`，只用标准库即可复算归档数字。GPU 复现需要 Python 3.10 和 venv 支持。Ubuntu 缺少相关组件时可安装 `python3.10-venv` 和 `python3.10-dev`。如果已安装 uv，可将下方第一条命令改为 `uv venv --python 3.10 --seed .venv`。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip check
python -m unittest discover -s tests
python build.py --arch 89 -j 2
```

[锁定依赖](requirements-lock.txt)适用于 Linux x86-64。也可用 [requirements.txt](requirements.txt) 让 pip 自行解析间接依赖。解压后执行 `sha256sum -c SHA256SUMS` 可校验文件。

用 `python build.py --only fast` 编译 Fast 三个档位，或用 `python build.py --only 1s` 只编译 1 秒档。其他型号显卡需调整 `--arch` 并重编译，本次验证的架构为 SM 89。

### 复现单个场景

Fast 从公共输入就绪后开始计时。即使种子相同，限时训练也可能停在不同的迭代步。单景结果请对照[逐场景记录](reference/reconstruction.csv)中的同一行。首页数据为 13 景均值。

使用 [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) 原始照片，或使用 [Tanks & Temples 和 Deep Blending](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip) 的 3DGS 预处理版本。以 Garden 为例，场景目录下需要 `images/` 和 `sparse/0/` 中的 `cameras.bin`、`images.bin`、`points3D.bin`。请保留原始图像和稀疏模型，不需要生成 PLY。

首次试跑只需要 Garden。`--lpips` 会用到 VGG16。离线运行前，请将已获授权的 `vgg16-397923af.pth` 放在 `$HOME/.cache/torch/hub/checkpoints/` 或 `$TORCH_HOME/hub/checkpoints/`。暂时没有权重时可以去掉 `--lpips`，仍可查看 PSNR 和 SSIM。综合得分需要 LPIPS。

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
SCENE=data/mip_nerf360/garden

python agentic_gs.py inspect --scene "$SCENE"
python agentic_gs.py train --profile 1s --scene "$SCENE" --out runs/garden-1s
python agentic_gs.py evaluate --scene "$SCENE" --model runs/garden-1s --lpips
python agentic_gs.py render --model runs/garden-1s --out runs/views-1s
```

切换 `--profile 0.5s` 或 `--profile 10s` 即可测试其他版本，每次训练使用新目录。`fit.json` 记录训练耗时、是否超时、输入和模型哈希。`metrics.json` 记录留出视角画质、三轮计时和逐帧 RGB 哈希。首次使用 `--lpips` 需要已有 VGG16 缓存或允许下载权重，离线试跑可先去掉此选项。

### 压缩与独立解码

只编译压缩版本可以运行 `python build.py --only light`。下面演示单点压缩。`--bytes` 接受 400,000 到 10,000,000 之间的整数字节上限，单点导出超限会报错。省略时默认 2 MB。

```bash
python agentic_gs.py compress --scene "$SCENE" --bytes 2000000 --out runs/garden-light
python agentic_gs.py evaluate --scene "$SCENE" --model runs/garden-light --lpips
python agentic_gs.py render --model runs/garden-light/model/scene.bin \
  --cameras runs/garden-light/cameras.json --out runs/views-light
python tests/verify_render.py runs/garden-1s runs/garden-light
```

Agentic GS Light 的全部场景数据都在 `scene.bin` 中。解码时只需这个文件和待渲染的相机参数。重建模型则需保留 `model/` 中的 `manifest.json` 和 `data.bin`，使用对应版本的渲染器。最后一条命令把模型和相机单独复制到临时目录，重新渲染并核对每一帧。

### 完整评测

`fast` 覆盖三个训练时限，也可以单独选择 `0.5s`、`1s` 或 `10s`。`light` 和 `solo17` 指向同一份代码。详见[版本记录](reference/versions.json)和[源码校验清单](reference/source-files.csv)。

```bash
# 只复算定稿成绩，无需 GPU 和数据集
python benchmark.py --reference --profiles fast
python benchmark.py --reference --profiles light

# 使用 CPU 核对 13 景的划分、输入分辨率和稀疏点云
python benchmark.py --check-inputs --data data

# Garden 的全部 11 个码率点
python benchmark.py --data data --out runs/example --profiles light --scenes garden

# 只跑压缩，13 个场景 × 11 个码率点
python benchmark.py --data data --out runs/light --profiles light

# Fast 训练 39 次，Light 拟合 13 次并导出 143 份文件，中断后重复同一命令即可
python benchmark.py --data data --out runs/full
python benchmark.py --out runs/full --summarize-only
```

批跑默认每景共享一次拟合，导出 11 个目标档位。可追加 `--rates 500000 2000000 8000000` 只测指定档位。每个码流保存在 `输出目录/场景名/light-字节数/model/scene.bin`。不训练直接复算完整压缩曲线可用 `python benchmark.py --reference --profiles light`。

全部定稿模型合计约 10.2 GB，请为数据集和临时文件另留空间。完整目录和计分公式见[评测协议](docs/PROTOCOL.md)。可用 `--profiles 1s`、`--profiles light`、`--scenes garden room` 限定任务。输出根目录下的 `results.csv` 和 `summary.json` 对应本次选择的范围。仅测部分码率时，缺少 0.5 至 8 MB 区间覆盖会保留单点结果，综合分留空。

### 自定义 Agent 实验

在 RSI-3D 仓库根目录，按[自定义任务指南](../../bench/custom/README.zh-CN.md#agentic-gs)从 Fast 或 Light 的任一版本开始优化。可以自行设置开发预算、评分方式和允许 Agent 查阅的历史资料。每次实验的记录单独保存。

## 使用范围

代码沿用上游非商业研究与评测许可，详见 [LICENSE.md](LICENSE.md) 和 [NOTICE.md](NOTICE.md)。数据集和评测权重由原提供方授权，均未打包。
