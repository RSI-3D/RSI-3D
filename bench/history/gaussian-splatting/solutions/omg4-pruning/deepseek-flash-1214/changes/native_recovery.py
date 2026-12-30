import json
import os
import random
import sys
import time
from pathlib import Path
import torch
from ftgspp.utils import Config
from ftgspp.models import Gaussians
from ftgspp.models.fast_rgb import fast_rgb
from ftgspp.data.utils import MultiViewData
from fused_ssim import fused_ssim

root=Path(__file__).resolve().parents[2]
scene=sys.argv[1]
out=Path(os.environ['FTGS_RUN_DIR'])/scene
base=root/'omg4/weights'/scene
cfg=Config.load(base/'config.toml')
data=MultiViewData.load_memmap(cfg.data.memmap_path)
views=list(cfg.data.train_cameras.into_range())
corr=torch.load(base/'color_correctors.pt',weights_only=False).cuda().requires_grad_(False)
ref=Gaussians.load(base/'gaussians.pt').cuda()
stats=torch.load(Path(os.environ['FTGS_RUN_DIR'])/scene/'scores.pt')
S,T=(stats[k].cuda() for k in ('view','temporal_abs'))
O=stats['opacity'].cuda()
print(
    f"source stats: opacity_q={torch.quantile(ref.opacities.sigmoid(),torch.tensor([.1,.25,.5,.75,.9],device='cuda')).tolist()}, "
    f"scale_q={torch.quantile(ref.scales.exp().mean(1),torch.tensor([.1,.25,.5,.75,.9],device='cuda')).tolist()}, "
    f"view_nonzero={(S>0).float().mean().item():.4f}, temporal_nonzero={(T!=0).float().mean().item():.4f}",
    flush=True,
)
torch.cuda.synchronize()
start=time.perf_counter()
def rank_of(value):
    return torch.empty_like(value).scatter_(
        0, value.argsort(stable=True), torch.arange(len(value), device='cuda').float()
    ) / (len(value)-1)

view_rank = rank_of(S)
time_rank = rank_of(T)
opacity_rank = rank_of(O)
rank_union = torch.maximum(torch.maximum(view_rank, time_rank), opacity_rank)
score = rank_union + 0.02 * (view_rank + time_rank + opacity_rank)
idx = score.argsort(descending=True, stable=True)[:int(len(score)*0.23)].sort().values
m=ref.mask(idx)
s,t=S[idx],T[idx]
del ref
source_seed=os.environ.get('FTGS_SOURCE_SEED')
seed=int(source_seed.removeprefix('seed_')) if source_seed else 6666
seed=int(os.environ.get('FTGS_PRUNING_SEED',seed))
torch.manual_seed(seed)
rng=random.Random(seed)
rates={'means':.00005,'times':.00012,'scales':.002,'opacities':.015,'quats':.0007,'sh_0':.0025,'sh_n':.000125,'velocity_model':.0001,'durations':.0015,'marginal_gates':.001}
reference_steps = int(os.environ.get('FTGS_RECOVERY_STEPS', '10000'))
total_steps = reference_steps
stage_start = time.perf_counter()
opt=torch.optim.Adam([dict(params=[v],lr=rates[k]) for k,v in m.named_parameters()])
for i in range(total_steps):
    c=rng.choice(views);f=rng.randrange(300);x=data[f,c].cuda()
    image, _, _ = fast_rgb(m,x.time,x.w2c[None],x.intrinsic[None],(x.height,x.width))
    image=corr([c],image)
    gt=x.rgb.float()[None]/255
    loss=.7*(image-gt).abs().mean()+.3*(1-fused_ssim(image.permute(0,3,1,2).contiguous(),gt.permute(0,3,1,2).contiguous(),padding='valid'))
    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
print(
    f"recovery: {time.perf_counter()-stage_start:.2f}s, gaussians={len(m)}, steps={total_steps}",
    flush=True,
)
torch.cuda.synchronize()
elapsed = time.perf_counter()-start
(out/'native_recovery.seconds').write_text(str(elapsed))
print(f"native recovery: {elapsed:.2f}s, total_steps={total_steps}", flush=True)
m.save(out/'native_recovered.pt')
