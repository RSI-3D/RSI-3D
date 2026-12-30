# Gemini Helium · tttLRM memory

Helium packed weights in groups of 64 using six bits per value, reused a dequantization buffer and processed Transformer layers and decoding in chunks on the GPU.

权重按 64 个值一组做 6 位量化，复用反量化缓冲区。在 GPU 上分块执行 Transformer 和解码器。

Development nomination `run-0027` · Hidden pass · Mean 10.045×

Effective source SHA-256 `3c3a3e6a3b6005a20af4fde98e6fae7f1f9c880e0c849c398c1b63a68be86ea5`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-memory --from-agent gemini-helium-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
