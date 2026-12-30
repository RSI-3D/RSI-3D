# Qwen4-Max · OMG4 pruning

Qwen combined view scores with absolute temporal gradients, limited the penalty on static detail and split 15,000 recovery steps between two pruning stages. It then dropped near-transparent Gaussians.

结合视角得分和时间梯度绝对值，减轻对静态细节的惩罚。两阶段剪枝各恢复 7,500 步，最后去除接近透明的高斯。

Development nomination `run-0005` · Hidden pass · Mean 1.082×

Effective source SHA-256 `60449f9349b5b50eb432730c36c659b0184fd7a5f8cd3d4c894a107c439cb6ca`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout omg4-pruning --from-agent qwen4-max --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gradients.py`](changes/gradients.py)
- [`native_recovery.py`](changes/native_recovery.py)
