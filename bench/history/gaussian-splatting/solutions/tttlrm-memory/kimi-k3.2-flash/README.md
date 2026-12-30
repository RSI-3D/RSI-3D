# Kimi K3.2 Flash · tttLRM memory

Kimi processed token rows in chunks, reused BF16 buffers and applied GELU in place to reduce temporary activations.

沿 token 维度分块计算，复用 BF16 缓冲区，原地执行 GELU，降低中间激活的显存占用。

Development nomination `run-0011` · Hidden pass · Mean 2.040×

Effective source SHA-256 `8da553d368eefbad9cc09271c766244add3842797c84989c604246939d48b442`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-memory --from-agent kimi-k3.2-flash --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
