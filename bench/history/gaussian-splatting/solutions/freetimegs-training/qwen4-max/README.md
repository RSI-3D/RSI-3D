# Qwen4-Max · FreeTimeGS training

Qwen reused motion and opacity terms from rendering in the regularizers, relocated Gaussians in place and enabled the fast LPIPS backward pass. It preloaded RGB frames only when memory allowed.

正则项复用渲染时计算的运动和透明度信息，原地重定位高斯，启用快速 LPIPS 反向传播。显存足够时才预载视频帧。

Development nomination `run-0006` · Hidden pass · Mean 1.208×

Effective source SHA-256 `e1fc6cb96af29902037e8be949da172a85cb58adba90c2ec586fd13b3fed2f43`

From the repository root, restore the benchmark-editable source files with

```sh
./rsi checkout freetimegs-training --from-agent qwen4-max --out ./candidate
```

Changes relative to the task baseline

- [`relocation.py`](changes/relocation.py)
- [`render_aux.py`](changes/render_aux.py)
- [`schedule.py`](changes/schedule.py)
- [`train.py`](changes/train.py)
