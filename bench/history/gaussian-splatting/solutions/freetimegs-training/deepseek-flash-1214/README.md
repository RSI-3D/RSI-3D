# DS 1214 · FreeTimeGS training

Kept all 30,000 steps. Overlapped frame reads with GPU work, optimized LPIPS backpropagation and switched selected parameters to sparse Adam after warm-up to skip updates for Gaussians with no contribution.

保持 30,000 步。重叠读帧与 GPU 计算，优化 LPIPS 反传，并在预热后对部分参数使用稀疏 Adam，减少无贡献高斯的更新。

Development nomination `run-0009` · Hidden pass · Mean 1.423×

Effective source SHA-256 `daaa236d5011d24e85b049fbff4628f41949a422114ab474d0b3d83adcc925d6`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout freetimegs-training --from-agent deepseek-flash-1214 --out ./candidate
```

Changes relative to the task baseline

- [`__main__.py`](changes/__main__.py)
- [`lpips_backward.py`](changes/lpips_backward.py)
- [`optim.py`](changes/optim.py)
- [`schedule.py`](changes/schedule.py)
- [`train.py`](changes/train.py)
