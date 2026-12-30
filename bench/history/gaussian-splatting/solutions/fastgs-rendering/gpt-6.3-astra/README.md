# GPT-6.3 Astra · FastGS rendering

Precomputed covariances and footprints and quantized harmonic coefficients to INT8. Sorted in 16×16 tiles and split them into 8×8 subtiles. Blended pairs in half precision, tightened bounds and stopped early based on transmittance.

预计算协方差和覆盖范围，球谐量化为 INT8。16×16 块内排序再分到 8×8 子块，用半精度成对混合，收紧覆盖范围并按透射率提前退出。

Development nomination `run-0044` · Hidden pass · Mean 5.197×

Effective source SHA-256 `7c598b5e713e278fc50bb2f5c2de5a7a9dbfa3ea689a96c8136f53bceb8a6b4c`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-rendering --from-agent gpt-6.3-astra --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`gaussian_renderer/fast.py`](changes/gaussian_renderer/fast.py)
- [`gaussian_renderer/inference.cu`](changes/gaussian_renderer/inference.cu)
