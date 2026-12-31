# Agentic GS Stream

[English](README.md) · [Agentic GS](../../README.zh-CN.md) · [码流格式](LGS1.md) · [逐景结果](../../reference/stream.csv) · [使用条款](NOTICE.md)

Stream 从同步、已标定的多视角视频逐帧重建动态三维高斯。发送端只使用当前帧和历史状态。客户端收到高斯参数更新包后，即可从指定视角渲染，无需优化高斯参数。

**演示和默认设置均采用 100 Mbps 高斯码流**。在 N3DV 六景上，100 Mbps 档平均 PSNR 为 **33.02 dB**，LPIPS 为 **0.0937**，稳态上传、重建与编码合计 **20.28 ms/帧**，解码 **0.665 ms/帧**。每条流在单张 RTX 4090 上以 30 Hz 输入，测量范围限于本机，不含网络传输。

## 离线核验

以下命令均在 RSI-3D 仓库根目录执行。复算归档数据只需要 Python 3.10 或更高版本。

~~~bash
./rsi open-research agentic-gs stream --reference
~~~

程序从 [12,600 条逐帧记录](../../reference/stream-frames.csv)复算实发字节数、画质、耗时和逐帧限时，核对 [42 条码流的汇总表](../../reference/stream.csv)。各景等权平均。

| 目标 Mbps | 实际 Mbps | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ | 重建与编码 ms | 解码 ms |
|---:|---:|---:|---:|---:|---:|---:|
| **100** | **99.9975** | **33.02** | **0.9444** | **0.0937** | **20.28** | **0.665** |
| 70 | 69.9972 | 32.99 | 0.9441 | 0.0943 | 20.12 | 0.543 |
| 45 | 44.9972 | 32.93 | 0.9434 | 0.0954 | 19.86 | 0.391 |
| 30 | 29.9987 | 32.80 | 0.9421 | 0.0975 | 19.95 | 0.361 |
| 25 | 24.9979 | 32.73 | 0.9415 | 0.0990 | 20.16 | 0.336 |
| 16 | 15.9989 | 32.46 | 0.9393 | 0.1038 | 19.49 | 0.289 |
| 10 | 9.9991 | 31.95 | 0.9356 | 0.1115 | 18.68 | 0.287 |

## 安装与编译

验证环境为 Linux x86-64、Python 3.10、PyTorch 2.4.0+cu121、GCC 11、CUDA Toolkit 12.6 和 RTX 4090。编译需要完整工具链中的 `nvcc`，已验证 SM 89。若已安装 [Agentic GS 的锁定依赖](../../requirements-lock.txt)，只需补装 `opencv-python-headless==4.11.0.86`。

~~~bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r open-research/agentic-gs/variants/stream/requirements.txt
python -m pip check
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
./rsi open-research agentic-gs build --only stream --arch 89 -j 2
~~~

## 准备 N3DV

从 [Neural 3D Video 官方发布页](https://github.com/facebookresearch/Neural_3D_Video/releases/tag/v1.0)按[数据许可](https://github.com/facebookresearch/Neural_3D_Video/blob/main/LICENSE)获取场景。可先只下载 Coffee Martini。保留原始场景目录名和相机文件名，`--scene` 指向直接包含 `poses_bounds.npy` 与 `cam*.mp4` 的目录。

| 目录 | 训练相机数 | 结果表场景名 |
|---|---:|---|
| `coffee_martini` | 17 | coffee |
| `cook_spinach` | 19 | spinach |
| `cut_roasted_beef` | 19 | beef |
| `flame_salmon_1` | 18 | flame_salmon_1 |
| `flame_steak` | 20 | flame_steak |
| `sear_steak` | 20 | sear |

位姿按文件名排序后的行号对应视频，相机编号允许缺号。所有场景都留出 cam00 评测。Cook Spinach 对齐位姿后排除 cam20，训练使用 cam01 至 cam19。取每路视频的第 0–299 帧，按面积平均缩放到 1352 × 1014 RGB8。发送端不接收留出相机的位姿和图像。

## 编码、评测与自由视角回放

请为每次运行指定新目录。可先给编码命令加 `--frames 3` 快速检查环境。短片段仍按完整 10 秒预算分配字节，因此不报告平均码率。去掉 `--lpips` 可跳过 AlexNet 权重。启用该项时，torchvision 首次运行可能会下载 `alexnet-owt-7be5be79.pth`。离线运行可预先将其放入 `$TORCH_HOME/hub/checkpoints/` 或默认的 `~/.cache/torch/hub/checkpoints/`。

~~~bash
SCENE=data/coffee_martini
OUT=runs/coffee-100
./rsi open-research agentic-gs stream inspect --scene "$SCENE"
./rsi open-research agentic-gs stream encode --scene "$SCENE" --mbps 100 --out "$OUT"
./rsi open-research agentic-gs stream evaluate --scene "$SCENE" \
  --input "$OUT/stream.lgs1" --lpips --out "$OUT/metrics.json"
./rsi open-research agentic-gs stream render --input "$OUT/stream.lgs1" \
  --cameras "$OUT/camera.json" --out "$OUT/views"
~~~

- `stream.lgs1` 按顺序保存数值更新包。`summary.json` 分列实际载荷和落盘文件大小。每帧额外的 4 字节本地长度前缀计入文件大小。码率按所有高斯数据包的实际字节计算，包含包头、字典、权重和更新记录。
- `camera.json` 是示例查询视角。可以提供一个固定相机，或按帧提供等长的相机列表。每项包含 4×4 世界到相机矩阵 `w2c` 和以输出像素为单位的 3×3 针孔内参 `K`。独立回放只需码流和查询相机。导出 PNG 的路径使用 NumPy、Pillow 和 CUDA 播放器，无需 PyTorch、训练图像或原场景目录。
- `sender.csv` 保存逐帧耗时。默认每次缓存 12 组同步图像，可用 `--buffer-frames` 和 `--workers` 调整内存与 CPU 开销。发送端计时不含原始 MP4 解码、写盘、画质评测和 PNG 导出。
- 切换码率时修改 `--mbps` 并指定新目录。每条流的总字节预算固定，起始包可以大于平均包大小，后续帧根据剩余可用字节分配更新。

## 按 30 Hz 联跑

~~~bash
./rsi open-research agentic-gs stream encode --scene "$SCENE" \
  --mbps 100 --paced --out runs/coffee-paced
~~~

`--paced` 在主机内存中预载整段视频，再按每秒 30 帧的时钟依次进行重建、编码、解码和 cam00 渲染。300 帧的输入图像约占 21–25 GB，另需运行空间。汇总会列出首帧后超时的帧号，以及从计划输入时刻到 GPU 出图的实际耗时，包含排队。画质用 `evaluate` 对保存的码流单独评测。每个进程只运行一条流。

原始实验使用独立的发送端和客户端进程，计入进程间交接，并在第二个客户端检查重放一致性。公开工具在同一进程内直接交接数据包，计时会有差异。播放器的固定工作区为 96 MiB，显示缓冲区和 CUDA 上下文另计。归档中的 512 MiB 客户端上限包含这两部分。发送端或 LPIPS 评测器与播放器共用进程时，不能把整个进程的显存当作独立客户端开销。

首帧发送端限时 200 ms，后续每帧限时 1/30 秒。稳态耗时取第 60–299 帧均值。画质按 300 帧的浮点 RGB 逐帧评测后取均值，先于 PNG 转换。PSNR 的数据范围为 [0, 1]，SSIM 用反射填充的 11×11 高斯窗，LPIPS 用 AlexNet。固定种子为 0。CUDA 调度和按时间结束的优化循环会使新一轮结果略有差异。六景均用于研究开发，评测留出的是各景内的 cam00 视角。

## 公开版复测

在 RTX 4090 上从原始相机视频出发，使用 `--paced` 各跑 300 帧。Coffee Martini 的 100 Mbps 档为 28.86 dB、LPIPS 0.1235。Cook Spinach 的 10 Mbps 档为 32.77 dB、LPIPS 0.1059。两次首帧均在 200 ms 内，后续各 299 帧发送端全部满足逐帧时限。[本次复测记录](../../docs/stream-reproduction.csv)与上方的六景归档结果分开保存。

## 实现入口

[发送端](sender/stream_model.py)通过[多视图立体匹配](sender/stereo.py)初始化几何，使用全部训练相机跟踪运动，再轮换真实相机做[光度优化](sender/rsi_model.py)，补充[合成视角监督](sender/synthesis.py)和量化误差校正。[编码器](sender/live_codec.py)和 [CUDA 打包器](sender/codec.cu)选择绝对高斯、增量或字典索引。[客户端](player/lgs.py)校验数据包后执行[固定的 CUDA 更新与渲染](player/player.cu)。回放从第 0 帧开始，按序消费更新包。

另见[版本摘要](../../reference/versions.json)、[代码来源与许可](NOTICE.md)和 [CPU 测试](../../tests/test_stream.py)。
