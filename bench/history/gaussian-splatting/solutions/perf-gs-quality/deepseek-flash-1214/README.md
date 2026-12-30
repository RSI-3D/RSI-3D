# DS 1214 · PERF-GS quality

Kept the 3,000-step budget and adjusted learning rate decay and harmonic degree transitions. For part of the late training phase, the backward pass alternated between two pixel subsets and rescaled gradients. The final steps used all pixels.

保留 3,000 步，调整学习率衰减及球谐升阶。后期一段时间交替采样一半像素计算反向，并放大梯度，最后恢复完整采样。

Development nomination `run-0047` · Hidden pass · Mean 0.271 dB

Effective source SHA-256 `115448ffcb9bf44c33443414d4ed8331f992d023d24aa8d33bf7c273c388a8f6`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout perf-gs-quality --from-agent deepseek-flash-1214 --out ./candidate
```

Changes relative to the task baseline

- [`shaders/rasterize/tile_binned/backward_persplat.slang`](changes/shaders/rasterize/tile_binned/backward_persplat.slang)
- [`shaders/rasterize/tile_binned/sh_backward.slang`](changes/shaders/rasterize/tile_binned/sh_backward.slang)
- [`src/trainer/backend/memory/primitive_io.py`](changes/src/trainer/backend/memory/primitive_io.py)
- [`src/trainer/backend/render/backward.py`](changes/src/trainer/backend/render/backward.py)
- [`src/trainer/config/config.py`](changes/src/trainer/config/config.py)
- [`src/trainer/config/resolve.py`](changes/src/trainer/config/resolve.py)
- [`src/trainer/data/ply.py`](changes/src/trainer/data/ply.py)
- [`src/trainer/frontend/app.py`](changes/src/trainer/frontend/app.py)
- [`src/trainer/frontend/cli.py`](changes/src/trainer/frontend/cli.py)
- [`src/trainer/frontend/schedule.py`](changes/src/trainer/frontend/schedule.py)
