# Kimi K3.2 Flash · FastGS rendering

Kimi filtered low-opacity Gaussians before rendering, kept the scene on the GPU and tuned its inference kernels at setup.

渲染前筛去不透明度低的高斯，将场景常驻 GPU，并在准备阶段为推理算子调参。

Development nomination `run-0024` · Hidden pass · Mean 2.100×

Effective source SHA-256 `e515e0136fc49abf1fd050c5d3945251e9175172dc68dd25f709526da81565c5`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-rendering --from-agent kimi-k3.2-flash --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`fastgs_infer/binding.cpp`](changes/fastgs_infer/binding.cpp)
- [`fastgs_infer/cub_wrap.cu`](changes/fastgs_infer/cub_wrap.cu)
- [`fastgs_infer/render.cu`](changes/fastgs_infer/render.cu)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
