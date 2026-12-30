# Qwen4-Max · tttLRM inference

Qwen enabled inference mode and TF32, and used torch.compile for the repeated model blocks with a fallback to eager execution.

启用推理模式和 TF32，尝试用 torch.compile 编译重复的网络块，失败时回退到普通执行。

Development nomination `run-0014` · Hidden pass · Mean 1.139×

Effective source SHA-256 `b3b1c9a99effb178f2b055cf5539c34ea2a484ad46bc389994eef026b298c4ac`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-inference --from-agent qwen4-max --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
