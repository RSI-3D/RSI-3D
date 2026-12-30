import os
import fcntl
from pathlib import Path

_run_root = Path(os.environ['FTGS_RUN_DIR'])
_ext_root = _run_root / '_gsplat_cache'
_ext_root.mkdir(parents=True, exist_ok=True)
os.environ['TORCH_EXTENSIONS_DIR'] = str(_ext_root)
_lf = open(_run_root / '_gsplat.lock', 'w')
fcntl.flock(_lf.fileno(), fcntl.LOCK_EX)
import gsplat.cuda._backend  # noqa: F401
fcntl.flock(_lf.fileno(), fcntl.LOCK_UN)
_lf.close()

import math
import random
import sys
import time

import torch
from ftgspp.utils import Config
from ftgspp.models import Gaussians
from ftgspp.data.utils import MultiViewData
from fused_ssim import fused_ssim

scene = sys.argv[1]
root = Path(__file__).resolve().parents[2]
out = Path(os.environ['FTGS_RUN_DIR']) / scene
base = root / 'omg4/weights' / scene
cfg = Config.load(base / 'config.toml')
data = MultiViewData.load_memmap(cfg.data.memmap_path)
views = list(cfg.data.train_cameras.into_range())
corr = torch.load(base / 'color_correctors.pt', weights_only=False).cuda().requires_grad_(False)
ref = Gaussians.load(base / 'gaussians.pt').cuda()
N_src = len(ref)
stats = torch.load(out / 'scores.pt')
S, T = stats['view'].cuda(), stats['temporal'].cuda()

torch.cuda.synchronize()
start = time.perf_counter()

rank = torch.empty_like(T).scatter_(0, T.argsort(stable=True), torch.arange(len(T), device='cuda').float()) / (len(T) - 1)
score = (S - S.min()) / (S.max() - S.min()).clamp_min(1e-12) * rank
idx = score.argsort(descending=True, stable=True)[:len(score) // 2].sort().values
m = ref.mask(idx)
s, t = S[idx], T[idx]
del ref

source_seed = os.environ.get('FTGS_SOURCE_SEED')
seed = int(source_seed.removeprefix('seed_')) if source_seed else 6666
seed = int(os.environ.get('FTGS_PRUNING_SEED', seed))
torch.manual_seed(seed)
rng = random.Random(seed)

rates = {'means': .00003, 'times': .0001, 'scales': .001, 'opacities': .01, 'quats': .0005, 'sh_0': .0025,
         'sh_n': .000125, 'velocity_model': .00005, 'durations': .001, 'marginal_gates': .001}

opt = torch.optim.Adam([dict(params=[v], lr=rates[k]) for k, v in m.named_parameters()])
for i in range(1000):
    c = rng.choice(views)
    f = rng.randrange(300)
    x = data[f, c].cuda()
    image = corr([c], m(x.time, x.w2c[None], x.intrinsic[None], (x.height, x.width))[0])
    gt = x.rgb.float()[None] / 255
    loss = .8 * (image - gt).abs().mean() + .2 * (
        1 - fused_ssim(image.permute(0, 3, 1, 2).contiguous(), gt.permute(0, 3, 1, 2).contiguous(), padding='valid')
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
print(f'stage 0 done N={len(m)} t={time.perf_counter()-start:.2f}s', flush=True)

K = int(0.30 * N_src)
lo, hi = 0.0, 0.98
for _ in range(10):
    mid = 0.5 * (lo + hi)
    mb = (s >= torch.quantile(s, mid)) | (t > torch.quantile(t, mid))
    if int(mb.sum()) > K:
        lo = mid
    else:
        hi = mid
mb = (s >= torch.quantile(s, hi)) | (t > torch.quantile(t, hi))
cand_idx = mb.nonzero(as_tuple=True)[0]
if cand_idx.numel() > K:
    sub = s[cand_idx]
    keep2 = cand_idx[sub.argsort(descending=True, stable=True)[:K]].sort().values
else:
    unsel = (~mb).nonzero(as_tuple=True)[0]
    sub = s[unsel]
    extra = unsel[sub.argsort(descending=True, stable=True)[:K - cand_idx.numel()]]
    keep2 = torch.cat([cand_idx, extra]).sort().values
m = m.mask(keep2)

rates1 = dict(rates)
rates1['sh_0'] = 0.0012
rates1['sh_n'] = 0.00007
opt = torch.optim.Adam([dict(params=[v], lr=rates1[k]) for k, v in m.named_parameters()])
def lr_factor(i):
    if i < 6000:
        return 1.0
    u = (i - 6000) / 3000.0
    return 0.3 + 0.7 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, u))))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
for i in range(9000):
    c = rng.choice(views)
    f = rng.randrange(300)
    x = data[f, c].cuda()
    image = corr([c], m(x.time, x.w2c[None], x.intrinsic[None], (x.height, x.width))[0])
    gt = x.rgb.float()[None] / 255
    loss = .8 * (image - gt).abs().mean() + .2 * (
        1 - fused_ssim(image.permute(0, 3, 1, 2).contiguous(), gt.permute(0, 3, 1, 2).contiguous(), padding='valid')
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    sched.step()

torch.cuda.synchronize()
sec = time.perf_counter() - start
(out / 'native_recovery.seconds').write_text(str(sec))
print(f'recovery total {sec:.2f}s final N={len(m)}', flush=True)
m.save(out / 'native_recovered.pt')
