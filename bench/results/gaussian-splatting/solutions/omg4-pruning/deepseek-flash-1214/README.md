# DS 1214 · OMG4 pruning

Combined rankings by view, absolute temporal gradient and opacity. Retained 115,000 points and trained for 10,000 recovery steps. Both PSNR and LPIPS missed their thresholds.

合并视角、时间梯度绝对值和透明度三种排名，取并集式高分，保留 115,000 点后恢复 10,000 步。PSNR 和 LPIPS 均超线。

Development nomination `run-0024` · Hidden failed checks · Mean 1.415×

Effective source SHA-256 `92ea895b24b55163b27f28233b7c9cc0ce10aa85dd28c0a556ff8014869d54c8`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout omg4-pruning --from-agent deepseek-flash-1214 --out ./candidate
```

Changes relative to the task baseline

- [`gradients.py`](changes/gradients.py)
- [`native_recovery.py`](changes/native_recovery.py)
