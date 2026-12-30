# GLM 5.4 · tttLRM inference

GLM selected Gaussians by opacity before transforming the decoded attributes. Only the retained Gaussians went through the remaining operations.

提前按不透明度筛选高斯，只对保留下来的高斯执行后续属性变换。

Development nomination `run-0008` · Hidden pass · Mean 1.160×

Effective source SHA-256 `1bad93f9c02cbf615891dadfb98801059db6395b4d3fae2cce43b7cf7ecb2d80`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-inference --from-agent glm-5.4 --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
