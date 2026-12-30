# Gemini Helium · tttLRM inference

Helium skipped an unused depth pass, deduplicated virtual cameras and used INT8 attention. A GPU top-k operation kept the most opaque 36% of Gaussians.

跳过未使用的深度分支，合并重复的虚拟视角，采用 INT8 注意力。在 GPU 上保留透明度参数值最高的 36% 高斯。

Development nomination `run-0023` · Hidden pass · Mean 3.743×

Effective source SHA-256 `a1c6b6fa34cc3310c2161e704912a649c6fef9131081c5999094607d9703782d`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-inference --from-agent gemini-helium-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
