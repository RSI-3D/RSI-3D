# GPT-6.3 Astra · FreeTimeGS training

Ran 29,200 steps. For the first 58.5%, each 2×2 block contributed one random pixel. A 16-thread prefetcher filled 96 buffers. The method fused motion gradients with Adam, updated higher-order harmonics and perceptual loss less often, and averaged parameters at the end.

29,200 步，前 58.5% 的步数每个 2×2 区域随机取一个像素，后段恢复。16 线程预取、96 个缓冲槽，融合运动梯度和 Adam，降低高阶球谐及感知损失更新频率，最后平均参数。

Development nomination `run-0090` · Hidden pass · Mean 13.502×

Effective source SHA-256 `d42219764518472feff385cd624b42f3cf33d269c874a72b3a0d4e9220df8233`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout freetimegs-training --from-agent gpt-6.3-astra --out ./candidate
```

Changes relative to the task baseline

- [`__init__.py`](changes/__init__.py)
- [`__main__.py`](changes/__main__.py)
- [`build.py`](changes/build.py)
- [`engine.py`](changes/engine.py)
- [`features.cuh`](changes/features.cuh)
- [`fit_ops.cu`](changes/fit_ops.cu)
- [`perceptual.py`](changes/perceptual.py)
- [`sampling.py`](changes/sampling.py)
- [`settings.py`](changes/settings.py)
- [`train.py`](changes/train.py)
