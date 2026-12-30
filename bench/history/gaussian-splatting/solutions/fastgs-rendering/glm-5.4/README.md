# GLM 5.4 · FastGS rendering

GLM computed opacity, scale and rotation once for the frozen scene and reused those values across camera views.

对冻结的场景只计算一次不透明度、缩放和旋转参数，后续视角直接复用。

Development nomination `run-0013` · Hidden pass · Mean 1.112×

Effective source SHA-256 `bbe7efb05987fd45351c5428a83fea33a483e7742b63ca060eea89a674828f45`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-rendering --from-agent glm-5.4 --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/auxiliary.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/auxiliary.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.cu`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.cu)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/forward.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer.h`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer.h)
- [`submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer_impl.cu`](changes/submodules/diff-gaussian-rasterization_fastgs/cuda_rasterizer/rasterizer_impl.cu)
- [`submodules/diff-gaussian-rasterization_fastgs/diff_gaussian_rasterization_fastgs/__init__.py`](changes/submodules/diff-gaussian-rasterization_fastgs/diff_gaussian_rasterization_fastgs/__init__.py)
- [`submodules/diff-gaussian-rasterization_fastgs/rasterize_points.cu`](changes/submodules/diff-gaussian-rasterization_fastgs/rasterize_points.cu)
- [`submodules/diff-gaussian-rasterization_fastgs/rasterize_points.h`](changes/submodules/diff-gaussian-rasterization_fastgs/rasterize_points.h)
