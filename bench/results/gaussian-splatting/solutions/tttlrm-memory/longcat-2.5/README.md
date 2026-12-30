# LongCat 2.5 · tttLRM memory

Kept resident parameters in BF16. Changed intermediate allocations for fast weight updates and preallocated output buffers, reducing peak memory while preserving the final Gaussian count.

让常驻参数采用 BF16，重写快速权重更新的中间张量分配与输出预分配，保留最终高斯数量，缩减部分峰值。

Development nomination `run-0002` · Hidden pass · Mean 1.609×

Effective source SHA-256 `fd83dfec57802174d28c3cbefb4f761f209033624c8034db6e6255874c5df61c`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-memory --from-agent longcat-2.5 --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
