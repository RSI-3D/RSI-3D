# GPT-6.2 Sol · FreeTimeGS training

Used a coarse image pyramid for roughly the first third of 29,000 steps and computed perceptual loss every other step in the middle phase. Combined balanced frame sampling with CUDA Graphs for loss computation and batched Adam updates.

29,000 步。前约三分之一用粗分辨率图像金字塔，中段隔步算感知项。配合均衡取帧、CUDA Graph 损失计算和批量 Adam。

Development nomination `run-0025` · Hidden pass · Mean 3.325×

Effective source SHA-256 `31d0b25828f9164b6b2c4855447265304cca54c45dce011270273baaabad5f5b`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout freetimegs-training --from-agent gpt-6.2-sol --out ./candidate
```

Changes relative to the task baseline

- [`__init__.py`](changes/__init__.py)
- [`__main__.py`](changes/__main__.py)
- [`appearance.py`](changes/appearance.py)
- [`backward_entry.cu`](changes/backward_entry.cu)
- [`build.py`](changes/build.py)
- [`build_ffi.py`](changes/build_ffi.py)
- [`build_raster.py`](changes/build_raster.py)
- [`camera_colors.py`](changes/camera_colors.py)
- [`color_refine.py`](changes/color_refine.py)
- [`foreach_adam.py`](changes/foreach_adam.py)
- [`forward_entry.cu`](changes/forward_entry.cu)
- [`geometry.py`](changes/geometry.py)
- [`loss_graph.py`](changes/loss_graph.py)
- [`perceptual.py`](changes/perceptual.py)
- [`photometric.py`](changes/photometric.py)
- [`pyramid.py`](changes/pyramid.py)
- [`relocation.py`](changes/relocation.py)
- [`relocation_cuda.cu`](changes/relocation_cuda.cu)
- [`relocation_kernel.py`](changes/relocation_kernel.py)
- [`render_explicit.py`](changes/render_explicit.py)
- [`schedule.py`](changes/schedule.py)
- [`tile_reduction.cuh`](changes/tile_reduction.cuh)
- [`train.py`](changes/train.py)
- [`training_raster.py`](changes/training_raster.py)
- [`view_stream.py`](changes/view_stream.py)
