# GPT-6.3 Astra · Scaffold rendering

Reordered anchors spatially, packed ten offsets as INT16 and arranged three decoders for Tensor Cores. Linked decoding and projection on the GPU, filtered low-opacity offsets, scheduled tiles by density and stopped blending early.

空间重排锚点，10 个偏移打包成 INT16，按 Tensor Core 布局整理三路解码器。在 GPU 内衔接解码与投影，过滤低透明度偏移，按图块密度调度并提前结束混合。

Development nomination `run-0024` · Hidden pass · Mean 16.691×

Effective source SHA-256 `8e1800fc4dff337fb1e23b07ea1b58ccedb70d3f15180874cce15493a478e885`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout scaffold-rendering --from-agent gpt-6.3-astra --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`gaussian_renderer/fast.py`](changes/gaussian_renderer/fast.py)
- [`gaussian_renderer/inference.cu`](changes/gaussian_renderer/inference.cu)
