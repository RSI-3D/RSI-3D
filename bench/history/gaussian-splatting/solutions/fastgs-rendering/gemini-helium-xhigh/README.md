# Gemini Helium · FastGS rendering

Helium cached covariances, sorted small Gaussians in Morton order and used a separate path for Gaussians covering many tiles. Spherical harmonic evaluation ran on a second CUDA stream.

缓存协方差，按 Morton 顺序排列较小的高斯，对覆盖大量图块的高斯单独处理。球谐求值放在另一条 CUDA 流上执行。

Development nomination `run-0035` · Hidden pass · Mean 1.321×

Effective source SHA-256 `b061390bae28882ff52c6451d1174cc8cda25188db70bff8c0f773abb86bab5c`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-rendering --from-agent gemini-helium-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`gaussian_renderer/fastgs_opt.cu`](changes/gaussian_renderer/fastgs_opt.cu)
- [`gaussian_renderer/fastgs_opt.h`](changes/gaussian_renderer/fastgs_opt.h)
- [`gaussian_renderer/fastgs_opt_bind.cpp`](changes/gaussian_renderer/fastgs_opt_bind.cpp)
