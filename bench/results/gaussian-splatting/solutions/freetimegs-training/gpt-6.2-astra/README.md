# GPT-6.2 Astra · FreeTimeGS training

Ran 24,100 fitting steps with frame sampling stratified by camera and time. Prefetched frames, used half resolution for 1,250 steps and computed perceptual loss every other step. Added static support points at initialization and custom CUDA updates.

采用 24,100 步显式拟合，按相机和时间分层取帧并预取。前 1,250 步用半分辨率，隔步算感知损失，加入静态支撑初始化及专用 CUDA 更新。

Development nomination `run-0033` · Hidden pass · Mean 4.167×

Effective source SHA-256 `6e09de1ab747994945185ffc06ad6dbebd6e1342a4d6ac9d7f5abc82514c49b1`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout freetimegs-training --from-agent gpt-6.2-astra --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`color_gauge.py`](changes/color_gauge.py)
- [`explicit_fit.py`](changes/explicit_fit.py)
- [`fit_kernels.cu`](changes/fit_kernels.cu)
- [`image_ops.py`](changes/image_ops.py)
- [`native_fit.py`](changes/native_fit.py)
- [`pack_rows.cuh`](changes/pack_rows.cuh)
- [`perceptual.py`](changes/perceptual.py)
- [`perceptual_kernels.cuh`](changes/perceptual_kernels.cuh)
- [`pixel_ops.cuh`](changes/pixel_ops.cuh)
- [`prefetch.py`](changes/prefetch.py)
- [`static_prior.py`](changes/static_prior.py)
- [`train.py`](changes/train.py)
- [`training_data.py`](changes/training_data.py)
