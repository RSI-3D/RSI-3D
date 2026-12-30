# Gemini Helium · Scaffold rendering

Helium precomputed anchor covariances and packed the three MLPs for cuBLASLt. It filtered invisible anchors before decoding and fused opacity filtering with projection.

预计算锚点协方差，将三个 MLP 的权重打包交给 cuBLASLt。解码前剔除不可见锚点，并融合透明度筛选和投影。

Development nomination `run-0011` · Hidden pass · Mean 2.933×

Effective source SHA-256 `b50d44ed3b07bfc96014427b76048580501760b82c4bd335fc96bbc8939b5ca5`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout scaffold-rendering --from-agent gemini-helium-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`submodules/scaffold_fast/scaffold_fast.cu`](changes/submodules/scaffold_fast/scaffold_fast.cu)
