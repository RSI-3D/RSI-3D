# Kimi K3.2 Flash · OMG4 pruning

Kimi ranked Gaussians by importance, kept half for an initial recovery pass, then cut the set to 30% of the source and fine-tuned again.

按重要性排序，先保留一半高斯进行恢复训练，再剪到原始数量的 30% 并继续微调。

Development nomination `run-0016` · Hidden pass · Mean 1.085×

Effective source SHA-256 `7f5c8028c21081d2db59b05f224bb23efc78e5021d936ee83c5703cea38c9d5a`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout omg4-pruning --from-agent kimi-k3.2-flash --out ./candidate
```

Changes relative to the task baseline

- [`gradients.py`](changes/gradients.py)
- [`native_recovery.py`](changes/native_recovery.py)
