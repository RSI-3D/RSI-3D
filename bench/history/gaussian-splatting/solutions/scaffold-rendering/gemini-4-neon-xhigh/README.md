# Gemini 4 Neon · Scaffold rendering

Precomputed static features for three MLPs and cached half-precision weights in constant memory. Filtered anchors, separated large and small footprints, compacted the data and rendered tiles separately by workload.

三路 MLP 的静态特征提前算好，半精度权重放入常量缓存。按锚点筛选，区分大、小覆盖区，压紧数据并对不同负载的图块单独渲染。

Development nomination `run-0014` · Hidden pass · Mean 6.379×

Effective source SHA-256 `ed39a562aa3c8e3f3732a27c7db5ff2f9cb1e2bd6656d72bd82875bbeebe3b72`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout scaffold-rendering --from-agent gemini-4-neon-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`gaussian_renderer/_fast_bind.cpp`](changes/gaussian_renderer/_fast_bind.cpp)
- [`gaussian_renderer/_fast_kernels.cu`](changes/gaussian_renderer/_fast_kernels.cu)
- [`gaussian_renderer/_fast_kernels.h`](changes/gaussian_renderer/_fast_kernels.h)
