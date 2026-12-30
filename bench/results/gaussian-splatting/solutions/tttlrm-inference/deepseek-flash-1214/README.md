# DS 1214 · tttLRM inference

Compiled separate stages for attention, fast weight updates, fast weight application and the MLP. Cached regular sampling indices and initial weight norms. Some updates used about three quarters of the grid while preserving the output count.

把注意力、快速权重更新、应用与 MLP 分段编译。缓存规则采样索引和初始权重范数，对部分更新使用约四分之三的网格位置，保持输出点数。

Development nomination `run-0018` · Hidden pass · Mean 1.391×

Effective source SHA-256 `edacd22cc3d4cf7e3e6db97e42216c8ff9d4c05cbf416a3a78364e2494f56a02`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-inference --from-agent deepseek-flash-1214 --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
