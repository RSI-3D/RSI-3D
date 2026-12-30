# GLM 5.4 · PERF-GS quality

GLM adjusted the learning rates for scale and rotation, changed when higher spherical harmonic bands become active and adjusted the fraction of Gaussians retained after growth.

调整缩放与旋转参数的学习率和球谐升阶时机，并修改增密结束后保留的高斯比例。

Development nomination `run-0012` · Hidden pass · Mean 0.188 dB

Effective source SHA-256 `e8d2b6d061d4f1520235b214370ac17d0489c8bc47b8ee34fdfa03a6d3231110`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout perf-gs-quality --from-agent glm-5.4 --out ./candidate
```

Changes relative to the task baseline

- [`src/trainer/config/resolve.py`](changes/src/trainer/config/resolve.py)
- [`src/trainer/frontend/app.py`](changes/src/trainer/frontend/app.py)
- [`src/trainer/frontend/cli.py`](changes/src/trainer/frontend/cli.py)
- [`src/trainer/frontend/evaluation/post_training.py`](changes/src/trainer/frontend/evaluation/post_training.py)
- [`src/trainer/frontend/settings.py`](changes/src/trainer/frontend/settings.py)
