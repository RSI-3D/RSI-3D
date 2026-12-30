# GPT-6.3 Astra · FastGS training

Cut training from 30,000 to 9,420 steps. Training began at half resolution, cycled through pixels in 2×2 blocks and finished on full images. Custom CUDA kernels handled projection, blending, backpropagation and Adam. The method updated higher-order spherical harmonics less often and averaged the final eight parameter snapshots.

把 30,000 步压到 9,420 步。先半分辨率，再轮换采样 2×2 像素块，末段回到整图。自写 CUDA 投影、混合、反向和 Adam，低频更新高阶球谐，末尾平均 8 份参数。

Development nomination `run-0101` · Hidden pass · Mean 15.182×

Effective source SHA-256 `fb504b5b0d0ceff93411e3a8f60f3e44d5f63f3c4e1c1a6ed1fe6d5a3a10e724`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-training --from-agent gpt-6.3-astra --out ./candidate
```

Changes relative to the task baseline

- [`blend.cuh`](changes/blend.cuh)
- [`build.py`](changes/build.py)
- [`kernels.cu`](changes/kernels.cu)
- [`model.cuh`](changes/model.cuh)
- [`native.py`](changes/native.py)
- [`project.cuh`](changes/project.cuh)
- [`scene/colmap_loader.py`](changes/scene/colmap_loader.py)
- [`scene/gaussian_model.py`](changes/scene/gaussian_model.py)
- [`scene/jpeg.py`](changes/scene/jpeg.py)
- [`scene/training_views.py`](changes/scene/training_views.py)
- [`sort.cpp`](changes/sort.cpp)
- [`train.py`](changes/train.py)
