import os
from pathlib import Path
_ext = Path(__file__).resolve().parent / '.ext'
if _ext.exists():
    os.environ['TORCH_EXTENSIONS_DIR'] = str(_ext)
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
source = root / 'omg4' / 'weights' / scene
output = Path(os.environ['FTGS_RUN_DIR']) / scene
output.mkdir(parents=True, exist_ok=True)
config = Config.load(source / 'config.toml')
data = MultiViewData.load_memmap(config.data.memmap_path)
model = Gaussians.load(source / 'gaussians.pt').cuda()
correctors = torch.load(source / 'color_correctors.pt', weights_only=False).cuda().requires_grad_(False)

view_grad = torch.zeros(len(model), device='cuda')
time_grad = torch.zeros_like(view_grad)
started = time.perf_counter()
# Uniform temporal subsampling keeps the score pass short while still covering
# the full clip.  Absolute temporal gradients avoid cancelling motion evidence.
for frame in range(config.data.frames.start, config.data.frames.stop, 4):
    for camera in config.data.train_cameras.into_range():
        sample = data[frame, camera].cuda()
        model.zero_grad(set_to_none=True)
        image, _, aux = fast_rgb(model, sample.time, sample.w2c[None], sample.intrinsic[None], (sample.height, sample.width))
        target = sample.rgb.float() / 255
        prediction = correctors([camera], image)
        loss = .8 * (prediction[0] - target).abs().mean() + .2 * (1 - fused_ssim(prediction.permute(0, 3, 1, 2).contiguous(), target.permute(2, 0, 1)[None].contiguous(), padding='valid'))
        loss.backward()
        view_grad += aux['means2d'].grad[:, :2].norm(dim=1)
        time_grad += model.times.grad.detach().flatten().abs()
    print(frame, flush=True)
torch.save(dict(view=view_grad.cpu(), temporal=time_grad.cpu(), seconds=time.perf_counter() - started), output / 'scores.pt')
