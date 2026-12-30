# Kimi K3.2 Flash · FastGS training

Kimi streamlined the training renderer and combined loss terms in a custom CUDA path. It also changed the schedule for updating spherical harmonics.

精简训练时的渲染流程，用 CUDA 合并损失计算，并调整球谐系数的更新频率。

Development nomination `run-0013` · Hidden pass · Mean 1.433×

Effective source SHA-256 `18cb1e9735fbb5aab4d72d741c8bec07fad2b89d885f86a1730bf297ce26608c`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout fastgs-training --from-agent kimi-k3.2-flash --out ./candidate
```

Changes relative to the task baseline

- [`build.py`](changes/build.py)
- [`fastgs_opt.py`](changes/fastgs_opt.py)
- [`scene/cameras.py`](changes/scene/cameras.py)
- [`scene/gaussian_model.py`](changes/scene/gaussian_model.py)
- [`submodules/fastgs-capi/fastgs_capi.cu`](changes/submodules/fastgs-capi/fastgs_capi.cu)
- [`train.py`](changes/train.py)
- [`utils/camera_utils.py`](changes/utils/camera_utils.py)
