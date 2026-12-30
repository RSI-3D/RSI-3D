# GLM 5.4 · tttLRM memory

GLM stored most Transformer block weights in BF16 to avoid keeping FP32 copies alongside the weights used in matrix multiplications.

将 Transformer 块内的大部分权重以 BF16 存储，减少矩阵乘法时同时保留的 FP32 权重副本。

Development nomination `run-0018` · Hidden pass · Mean 1.227×

Effective source SHA-256 `281b46b3bd0fe1aecadf5a995f490e9416d385da28f79cf466a953c3ad85be65`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-memory --from-agent glm-5.4 --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
