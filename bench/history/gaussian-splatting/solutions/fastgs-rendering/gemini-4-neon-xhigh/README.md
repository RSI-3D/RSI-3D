# Gemini 4 Neon · FastGS rendering

Reordered Gaussians and built cluster bounding boxes. Split writes by projected footprint, chose sorting and blending kernels by tile population, and reused buffers.

重排高斯并建立簇包围盒，按投影覆盖大小拆分写入路径，根据单块点数切换排序与混合内核，复用缓存。

Development nomination `run-0023` · Hidden pass · Mean 2.785×

Effective source SHA-256 `f84805fcfd4b73b71ae994127ea911ac49c26c4be52dc92aba13d7b30fe9cfda`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-rendering --from-agent gemini-4-neon-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`gaussian_renderer/fast_render_ext.cpp`](changes/gaussian_renderer/fast_render_ext.cpp)
- [`gaussian_renderer/fast_render_kernels.cu`](changes/gaussian_renderer/fast_render_kernels.cu)
- [`gaussian_renderer/fast_render_kernels.h`](changes/gaussian_renderer/fast_render_kernels.h)
