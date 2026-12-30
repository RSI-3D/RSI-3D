# LongCat 2.5 · FreeTimeGS training

Kept all 30,000 steps. Checked whether the memory-mapped RGB data was cached and read it sequentially on a cold start to reduce page faults during random frame access.

保持 30,000 步。探测 RGB 内存映射文件，冷缓存时顺序预读，降低训练中随机读帧的缺页代价。

Development nomination `run-0004` · Hidden pass · Mean 1.096×

Effective source SHA-256 `26540347be72cf715865b7e9cdc022a231ddcd91329d0d9c96c1097c5690416b`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout freetimegs-training --from-agent longcat-2.5 --out ./candidate
```

Changes relative to the task baseline

- [`__init__.py`](changes/__init__.py)
- [`train.py`](changes/train.py)
