# GPT-6.2 Astra · tttLRM inference

Combined duplicate inputs and queries, applied row-wise quantization in Triton and used INT8 attention. Fused fast weight updates, filtered by opacity and local visibility, then packed the output in one pass.

折叠重复输入与查询，Triton 逐行量化和 INT8 注意力，融合快速权重更新。根据透明度和局部可见性筛选，再一次打包输出。

Development nomination `run-0014` · Hidden pass · Mean 2.801×

Effective source SHA-256 `1cb28a1c8eb757a10d36076ad9bf227b0ff08ee9c47b44fc14e6f08ac422c2e6`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-inference --from-agent gpt-6.2-astra --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
