# Gemini 4 Neon · tttLRM inference

Used half-precision matrix multiplication, INT8 attention and checkerboard sampling in intermediate layers. Estimated opacity quantiles from samples and gathered FP32 Gaussian parameters directly in Triton.

用半精度矩阵乘和 INT8 注意力，在中间层使用棋盘格采样减少计算。抽样估计透明度分位数，Triton 直接收集为 FP32 高斯。

Development nomination `run-0009` · Hidden pass · Mean 3.211×

Effective source SHA-256 `522a74af0117049d4ecaefcdfe7551c42bab62857cf4159e5adde8f14bf880f2`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-inference --from-agent gemini-4-neon-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
