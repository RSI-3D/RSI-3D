import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import fast_rgb
from ftgspp.utils import Config
from fused_ssim import fused_ssim

scene = sys.argv[1]
root = Path(__file__).resolve().parents[2]
source = root / 'omg4/weights' / scene
output = Path(os.environ['FTGS_RUN_DIR']) / scene
output.mkdir(parents=True, exist_ok=True)
config = Config.load(source / 'config.toml')
data = MultiViewData.load_memmap(config.data.memmap_path)
model = Gaussians.load(source / 'gaussians.pt').cuda()
correctors = torch.load(source / 'color_correctors.pt', weights_only=False).cuda().requires_grad_(False)

cameras = list(config.data.train_cameras.into_range())
N = len(model)
F = 300
s0 = data[0, cameras[0]]
H, W = int(s0.height), int(s0.width)
del s0

try:
    rgb_path = Path(config.data.memmap_path) / '_tensordict' / 'rgb.memmap'
    n_cam_total = rgb_path.stat().st_size // (F * H * W * 3)
    mm = np.memmap(rgb_path, dtype=np.uint8, mode='r', shape=(F, n_cam_total, H, W, 3))
    buf = np.empty((len(cameras), H, W, 3), dtype=np.uint8)
    t_w0 = time.perf_counter()
    for f in range(F):
        np.copyto(buf, mm[f, cameras], casting='no')
    del buf, mm
    print(f'page cache warm in {time.perf_counter() - t_w0:.2f}s', flush=True)
except Exception as e:
    print('warm failed:', repr(e), flush=True)

view_grad = torch.zeros(N, device='cuda')
time_grad = torch.zeros_like(view_grad)

frames = list(range(0, F, 3))
torch.cuda.synchronize()
t0 = time.perf_counter()
for frame in frames:
    for camera in cameras:
        s = data[frame, camera].cuda()
        model.zero_grad(set_to_none=True)
        image, _, aux = fast_rgb(model, s.time, s.w2c[None], s.intrinsic[None], (s.height, s.width))
        pred = correctors([camera], image)
        target = s.rgb.float()[None] / 255.0
        loss = 0.8 * (pred - target).abs().mean() + 0.2 * (
            1 - fused_ssim(pred.permute(0, 3, 1, 2).contiguous(), target.permute(0, 3, 1, 2).contiguous(), padding='valid')
        )
        loss.backward()
        view_grad += aux['means2d'].grad[:, :2].norm(dim=1)
        if model.times.grad is not None:
            time_grad += model.times.grad.detach().flatten()

torch.cuda.synchronize()
sec = time.perf_counter() - t0
print(f'scoring done {len(frames)*len(cameras)} views in {sec:.2f}s', flush=True)
torch.save(dict(view=view_grad.cpu(), temporal=time_grad.cpu(), seconds=sec), output / 'scores.pt')
