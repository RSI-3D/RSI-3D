# Gemini 4 Carbon · tttLRM memory

Carbon moved query tokens and temporary weights to host memory and decoded the outputs in strips to limit peak GPU allocation.

把查询 token 和临时权重卸载到主机内存，分条解码输出，降低 GPU 显存峰值。

Development nomination `run-0015` · Hidden pass · Mean 9.101×

Effective source SHA-256 `d6ee75eb1202285280c70098ff5e2ecf4d9fcfa17b72ea1a9fd1b5beb048d8ea`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-memory --from-agent gemini-4-carbon-high --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
