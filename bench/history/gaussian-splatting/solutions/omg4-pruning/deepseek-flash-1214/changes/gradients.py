import os
import sys
import time
from pathlib import Path

import torch
from ftgspp.data.utils import MultiViewData
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import fast_rgb
from ftgspp.utils import Config
from fused_ssim import fused_ssim

scene = sys.argv[1]
root = Path(__file__).resolve().parents[2]
source = root/'omg4/weights'/scene
output = Path(os.environ['FTGS_RUN_DIR'])/scene
output.mkdir(parents=True, exist_ok=True)
config = Config.load(source/'config.toml')
data = MultiViewData.load_memmap(config.data.memmap_path)
model = Gaussians.load(source/'gaussians.pt').cuda()
correctors = torch.load(source/'color_correctors.pt', weights_only=False).cuda().requires_grad_(False)
view_grad = torch.zeros(len(model), device='cuda')
time_grad = torch.zeros_like(view_grad)
time_grad_abs = torch.zeros_like(view_grad)
opacity_grad = torch.zeros_like(view_grad)
started=time.perf_counter()
dumped_aux = False
for frame in range(300):
    for camera in config.data.train_cameras.into_range():
        sample = data[frame,camera].cuda()
        model.zero_grad(set_to_none=True)
        image, _, aux = fast_rgb(model, sample.time, sample.w2c[None], sample.intrinsic[None], (sample.height,sample.width))
        if not dumped_aux:
            print("aux keys:", sorted(aux.keys()), flush=True)
            dumped_aux = True
        target = sample.rgb.float()/255
        prediction=correctors([camera],image)
        loss=.8*(prediction[0]-target).abs().mean()+.2*(1-fused_ssim(prediction.permute(0,3,1,2).contiguous(),target.permute(2,0,1)[None].contiguous(),padding='valid'))
        loss.backward()
        view_grad += aux['means2d'].grad[:,:2].norm(dim=1)
        tg = model.times.grad.detach().flatten()
        time_grad += tg
        time_grad_abs += tg.abs()
        op = model.opacities.detach().sigmoid().flatten()
        og = model.opacities.grad.detach().flatten()
        opacity_grad += og.abs() / (1 - op).clamp_min(1e-3)
torch.save(dict(view=view_grad.cpu(),temporal=time_grad.cpu(),temporal_abs=time_grad_abs.cpu(),opacity=opacity_grad.cpu(),seconds=time.perf_counter()-started), output/'scores.pt')
elapsed = time.perf_counter() - started
quantiles = torch.tensor([.1,.25,.5,.75,.9], device=view_grad.device)
print(
    f"gradient scoring: {elapsed:.2f}s, observations={300*len(config.data.train_cameras.into_range())}, "
    f"view_q={torch.quantile(view_grad,quantiles).tolist()}, "
    f"temporal_abs_q={torch.quantile(time_grad_abs,quantiles).tolist()}, "
    f"opacity_q={torch.quantile(opacity_grad,quantiles).tolist()}",
    flush=True,
)
