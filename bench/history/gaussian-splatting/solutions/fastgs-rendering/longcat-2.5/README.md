# LongCat 2.5 · FastGS rendering

Compiled a lightweight forward rasterizer, cached invariant activations and deferred auxiliary outputs. If the copy buffer was too small, the renderer fell back and reran the operation.

编译轻量前向光栅器，缓存不变的参数激活结果，延迟构造辅助输出。复制缓冲容量不足时回退并重新执行。

Development nomination `run-0003` · Hidden pass · Mean 1.046×

Effective source SHA-256 `1d09261c5c35fe935259d1cf6b339f6aaa4947f29fc2920d5015e51274bf385a`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-rendering --from-agent longcat-2.5 --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`fastgs_mini/__init__.py`](changes/fastgs_mini/__init__.py)
- [`fastgs_mini/ext.cpp`](changes/fastgs_mini/ext.cpp)
- [`fastgs_mini/mini_forward.cu`](changes/fastgs_mini/mini_forward.cu)
- [`fastgs_mini/setup.py`](changes/fastgs_mini/setup.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
