# LongCat 2.5 · tttLRM inference

Detected exact matches between input views and virtual queries to avoid duplicate encoding. Tried compiling repeated blocks, retained a fallback path and preserved the original output size.

检测输入和虚拟查询完全重复的情况，避免双份编码。尝试编译重复模型块，保留常规执行回退和原输出规模。

Development nomination `run-0003` · Hidden pass · Mean 1.625×

Effective source SHA-256 `cacde8f68d31774d21c5ffbdbd2e3ca662c523af3995911eafd0dd474e0dadf8`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout tttlrm-inference --from-agent longcat-2.5 --out ./candidate
```

Changes relative to the task baseline

- [`model.py`](changes/model.py)
