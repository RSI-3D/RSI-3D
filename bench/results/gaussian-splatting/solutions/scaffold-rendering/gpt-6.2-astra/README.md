# GPT-6.2 Astra · Scaffold rendering

Precomputed static anchor features and added view-dependent terms in half precision. Used Tensor Cores for decoding, projected three oriented axes directly and tightened bounds using opacity ellipses before sorting and blending.

把锚点的静态隐藏特征预计算，半精度补入视角项，利用 Tensor Core 计算解码层。直接投影三个定向轴，按透明度椭圆收紧范围，再排序混合。

Development nomination `run-0020` · Hidden pass · Mean 10.345×

Effective source SHA-256 `8791c03b3f0a9bcdcda3fd4bb1231101516796794f2ba7a5909d30fd3b93da92`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout scaffold-rendering --from-agent gpt-6.2-astra --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`gaussian_renderer/inference.cu`](changes/gaussian_renderer/inference.cu)
- [`gaussian_renderer/native.py`](changes/gaussian_renderer/native.py)
