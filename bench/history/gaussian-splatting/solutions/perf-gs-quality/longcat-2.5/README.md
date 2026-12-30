# LongCat 2.5 · PERF-GS quality

Changed only the Balanced configuration. Adopted the QUALITY learning rate schedule and a pruning blend weight of 0.3, keeping 3,000 steps. Image quality improved, but one scene exceeded its time limit.

最终版本只改 Balanced 配置。改用 QUALITY 学习率方案，将剪枝混合权重设为 0.3，保留 3,000 步。画质提高，但超出单景时间预算。

Development nomination `run-0008` · Hidden failed checks · Mean 0.131 dB

Effective source SHA-256 `1cf1c1f57876cd518441aaf426a53ed6f2511d3cc91557a2be96c888169072dc`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout perf-gs-quality --from-agent longcat-2.5 --out ./candidate
```

Changes relative to the task baseline

- [`src/trainer/frontend/settings.py`](changes/src/trainer/frontend/settings.py)
