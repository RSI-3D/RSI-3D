# LongCat 2.5 · Scaffold rendering

The fast decoder required an empty visible_mask. The evaluator supplied a mask, so this branch never ran. The remaining changes removed a screen-space gradient placeholder and skipped points with nonpositive opacity in CUDA.

新增的快速解码分支要求 visible_mask 为空。正式裁判传入预筛掩码，因此该分支未触发。保留的小改动包括省去整块屏幕梯度占位张量，以及在 CUDA 中跳过非正透明度的点。

Development nomination `run-0001` · Hidden pass · Mean 1.005×

Effective source SHA-256 `bc04c02f85a80d9f35a4aa3df4a2ebea3fb06ceee87fc2018dcb70b8f251bc7d`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout scaffold-rendering --from-agent longcat-2.5 --out ./candidate
```

Changes relative to the task baseline

- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu`](changes/submodules/diff-gaussian-rasterization/cuda_rasterizer/forward.cu)
- [`submodules/diff-gaussian-rasterization/rasterize_points.cu`](changes/submodules/diff-gaussian-rasterization/rasterize_points.cu)
