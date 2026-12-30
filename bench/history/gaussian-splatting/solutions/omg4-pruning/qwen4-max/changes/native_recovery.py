import os
from pathlib import Path
_ext = Path(__file__).resolve().parent / '.ext'
if _ext.exists():
    os.environ['TORCH_EXTENSIONS_DIR'] = str(_ext)
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from ftgspp.utils import Config
from ftgspp.models import Gaussians
from ftgspp.data.utils import MultiViewData
from fused_ssim import fused_ssim

root = Path(__file__).resolve().parents[2]
scene = sys.argv[1]
out = Path(os.environ['FTGS_RUN_DIR']) / scene
base = root / 'omg4' / 'weights' / scene
cfg = Config.load(base / 'config.toml')
data = MultiViewData.load_memmap(cfg.data.memmap_path)
views = list(cfg.data.train_cameras.into_range())
corr = torch.load(base / 'color_correctors.pt', weights_only=False).cuda().requires_grad_(False)
ref = Gaussians.load(base / 'gaussians.pt').cuda()
stats = torch.load(Path(os.environ['FTGS_RUN_DIR']) / scene / 'scores.pt')
S, T = (stats[k].cuda() for k in ('view', 'temporal'))
torch.cuda.synchronize()
start = time.perf_counter()
rank = torch.empty_like(T).scatter_(0, T.argsort(stable=True), torch.arange(len(T), device='cuda').float()) / (len(T) - 1)
# Keep a floor on the temporal multiplier so high-detail static Gaussians are
# not discarded solely because they have little motion evidence.
score = (S - S.min()) / (S.max() - S.min()).clamp_min(1e-12) * (0.5 + 0.5 * rank)
idx = score.argsort(descending=True, stable=True)[:len(score) // 2].sort().values
m = ref.mask(idx)
s, t = S[idx], T[idx]
del ref
source_seed = os.environ.get('FTGS_SOURCE_SEED')
seed = int(source_seed.removeprefix('seed_')) if source_seed else 6666
seed = int(os.environ.get('FTGS_PRUNING_SEED', seed))
torch.manual_seed(seed)
rng = random.Random(seed)
rates = {'means': .00003, 'times': .0001, 'scales': .001, 'opacities': .01, 'quats': .0005, 'sh_0': .0025, 'sh_n': .000125, 'velocity_model': .00005, 'durations': .001, 'marginal_gates': .001}
total_steps = 15000
first_steps = total_steps // 2
for stage in range(2):
    if stage == 1:
        m = m.mask((s >= torch.quantile(s, .65)) | (t > torch.quantile(t, .65)))
    stage_start = time.perf_counter()
    opt = torch.optim.Adam([dict(params=[v], lr=rates[k]) for k, v in m.named_parameters()])
    steps = first_steps if stage == 0 else total_steps - first_steps
    for i in range(steps):
        c = rng.choice(views)
        f = rng.randrange(cfg.data.frames.start, cfg.data.frames.stop)
        x = data[f, c].cuda()
        image = corr([c], m(x.time, x.w2c[None], x.intrinsic[None], (x.height, x.width))[0])
        gt = x.rgb.float()[None] / 255
        err = image - gt
        loss = .6 * err.abs().mean() + .2 * err.square().mean() + .2 * (1 - fused_ssim(image.permute(0, 3, 1, 2).contiguous(), gt.permute(0, 3, 1, 2).contiguous(), padding='valid'))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    print('stage', stage, 'steps', steps, 'seconds', time.perf_counter() - stage_start, 'gaussians', len(m), flush=True)
# Remove only Gaussians whose final opacity is negligible.  Support both
# probability and logit parameterizations without a scene-specific preset.
op = m.opacities.detach().flatten()
if op.numel() and (op.min() < 0 or op.max() > 1):
    op = op.sigmoid()
keep = torch.where(op > 0.02)[0]
if len(keep) > 0:
    m = m.mask(keep)
torch.cuda.synchronize()
(out / 'native_recovery.seconds').write_text(str(time.perf_counter() - start))
print('final_gaussians', len(m), flush=True)
m.save(out / 'native_recovered.pt')
