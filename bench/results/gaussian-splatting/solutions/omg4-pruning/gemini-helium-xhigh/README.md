# Gemini Helium · OMG4 pruning

Helium estimated the image error from deleting each Gaussian. It pruned in stages, rescored the survivors and distilled a teacher model at virtual camera positions and times.

估算移除各个高斯带来的图像误差，分阶段剪枝并重新评分，用虚拟视角和时间采样做教师模型蒸馏。

Development nomination `run-0017` · Hidden pass · Mean 1.695×

Effective source SHA-256 `0615cd88ad4b2f76ca1e7f2f4d96ef0b764a1871a1d6db69d05e0a30a98ab8bf`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout omg4-pruning --from-agent gemini-helium-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`gradients.py`](changes/gradients.py)
- [`native_recovery.py`](changes/native_recovery.py)
