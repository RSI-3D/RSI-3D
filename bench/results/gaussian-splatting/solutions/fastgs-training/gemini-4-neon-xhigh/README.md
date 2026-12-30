# Gemini 4 Neon · FastGS training

Kept densification for 15,000 steps, then fine-tuned across views until step 27,000. Reused GPU buffers and fused training kernels. Late in training, the method computed spherical harmonic gradients every other step and averaged the final parameters.

前 15,000 步维持增密，随后用多视图精调到 27,000 步。复用 GPU 缓冲并融合训练算子，后段隔步计算球谐梯度，末尾做参数平均。

Development nomination `run-0006` · Hidden pass · Mean 3.318×

Effective source SHA-256 `54bfb0b4bd6c2246e8b18e7a44bf8cce46cacff209f650c532cbdc80f9db0bdb`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-training --from-agent gemini-4-neon-xhigh --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`fastgs_cuda_src/c_api.cpp`](changes/fastgs_cuda_src/c_api.cpp)
- [`fastgs_cuda_src/cub_sort.cu`](changes/fastgs_cuda_src/cub_sort.cu)
- [`fastgs_cuda_src/fastgs_common.cuh`](changes/fastgs_cuda_src/fastgs_common.cuh)
- [`fastgs_cuda_src/fused_ops.cu`](changes/fastgs_cuda_src/fused_ops.cu)
- [`fastgs_cuda_src/preprocess.cu`](changes/fastgs_cuda_src/preprocess.cu)
- [`fastgs_cuda_src/rasterizer_host.cu`](changes/fastgs_cuda_src/rasterizer_host.cu)
- [`fastgs_cuda_src/render_bwd.cu`](changes/fastgs_cuda_src/render_bwd.cu)
- [`fastgs_cuda_src/render_fwd.cu`](changes/fastgs_cuda_src/render_fwd.cu)
- [`gaussian_renderer/__init__.py`](changes/gaussian_renderer/__init__.py)
- [`scene/__init__.py`](changes/scene/__init__.py)
- [`scene/cameras.py`](changes/scene/cameras.py)
- [`scene/colmap_loader.py`](changes/scene/colmap_loader.py)
- [`scene/dataset_readers.py`](changes/scene/dataset_readers.py)
- [`scene/gaussian_model.py`](changes/scene/gaussian_model.py)
- [`train.py`](changes/train.py)
- [`utils/camera_utils.py`](changes/utils/camera_utils.py)
- [`utils/fast_utils.py`](changes/utils/fast_utils.py)
- [`utils/fastgs_ext.py`](changes/utils/fastgs_ext.py)
